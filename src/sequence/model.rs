use std::ops::Range;

use crate::errors::{InstructionModelError, InstructionModelResult};
use crate::instruction_model::{ScratchPlan, build_instructions};
use crate::instruction_model_info::{InstructionModelInfo, OutputSlices, SequenceInfo};
use crate::instruction_model_validation as validation;
use crate::instructions::Instruction;
use crate::sequence::state::{SequenceState, StepState};
use crate::utils::dot::Dense;

mod execute;
mod plan;
mod replay;

/// Maximum absolute error allowed when replaying an exported sequence.
pub const SEQUENCE_VALIDATION_TOLERANCE: f32 = 1e-3;

// The last attention layer only needs to store K and V when no readout is requested.
struct FeedTail {
    kv_dot: Option<(usize, Dense)>,
    kv_ptr: usize,
    slot: usize,
    row: usize,
}

/// A validated format-2 program for token IDs or continuous feature vectors.
///
/// Each stream owns a [`SequenceState`]. An immutable model can serve many streams concurrently.
///
/// ```
/// use instmodel_inference::{InstructionModelInfo, SequenceModel, argmax_allowed};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// # let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/sequence/plain.json");
/// let info: InstructionModelInfo = serde_json::from_str(&std::fs::read_to_string(path)?)?;
/// let model = SequenceModel::new(info)?; // validates, replays validation_sequences
/// let mut state = model.new_state();
/// let mut token = 3;
/// for _ in 0..10 {
///     let logits = model.step(&mut state, token)?; // next-token logits
///     token = argmax_allowed(logits, &[0, 1, 2]).unwrap_or(0);
/// }
/// let saved = state.to_bytes();
/// let restored = model.state_from_bytes(&saved)?; // continues bit-identically
/// assert_eq!(restored.position(), 10);
/// # Ok(())
/// # }
/// ```
pub struct SequenceModel {
    instructions: Vec<Box<dyn Instruction>>,
    buffer_len: usize,
    scratch: ScratchPlan,
    feed_prefix: usize,
    feed_tail: Option<FeedTail>,
    output: Range<usize>,
    output_slices: OutputSlices,
    sequence: SequenceInfo,
    windows: Vec<usize>,
    needs_rollback: bool,
    fingerprint: u64,
}

impl std::fmt::Debug for SequenceModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SequenceModel")
            .field("instructions", &self.instructions.len())
            .field("vocab_size", &self.vocab_size())
            .field("input_size", &self.input_size())
            .field("output_size", &self.output_size())
            .field("max_positions", &self.max_positions())
            .field("rolling", &self.rolling())
            .field("windows", &self.windows)
            .field("scanners", &self.sequence.scanners)
            .field("fingerprint", &format_args!("{:#018x}", self.fingerprint))
            .finish()
    }
}

impl SequenceModel {
    /// Validates the program and replays all token and feature validation cases.
    pub fn new(info: InstructionModelInfo) -> InstructionModelResult<Self> {
        let not_sequence = |reason: &str| InstructionModelError::NotSequenceModel {
            reason: reason.to_string(),
        };
        if info.format_version != Some(2) {
            return Err(not_sequence("format_version must be 2"));
        }
        let missing = || not_sequence("the sequence block is missing");
        let sequence = info.sequence.as_ref().ok_or_else(missing)?;
        let feature_size = validation::validate_inputs(&info)?;
        let sizes = &info.computation_buffer_sizes;
        validation::validate_sequence_info(sequence, sizes, feature_size)?;
        if sequence.scanners > info.instructions.len() {
            return Err(InstructionModelError::InvalidSequenceInfo {
                reason: "more scanners than instructions".into(),
            });
        }
        let mut indexes = Vec::with_capacity(sizes.len());
        let buffer_len = validation::calculate_computation_buffer_indexes(sizes, &mut indexes)?;
        validation::validate_required_memory(buffer_len)?;
        let (instructions, _) = build_instructions(&info, &indexes, sizes, Some(sequence))?;
        let windows = plan::windows(&info, sequence);
        let needs_rollback = plan::needs_rollback(&info, sequence);
        validation::validate_cache(sequence, &windows, needs_rollback)?;
        let (feed_prefix, feed_tail) = plan::plan_feed(&info, &indexes, sequence);
        let output_start = *indexes
            .last()
            .ok_or(InstructionModelError::NoLayersProvided)?;
        let model = Self {
            instructions,
            buffer_len,
            scratch: ScratchPlan::new(&info, &indexes, feature_size),
            feed_prefix,
            feed_tail,
            output: output_start..buffer_len,
            windows,
            needs_rollback,
            fingerprint: plan::fingerprint(&info),
            output_slices: info.output_slices.unwrap_or_default(),
            sequence: info.sequence.ok_or_else(missing)?,
        };
        model.replay(
            info.validation_sequences.as_deref().unwrap_or_default(),
            info.validation_feature_sequences
                .as_deref()
                .unwrap_or_default(),
        )?;
        Ok(model)
    }

    /// Token names indexed by ID, empty for continuous models.
    pub fn vocabulary(&self) -> &[String] {
        &self.sequence.vocabulary
    }

    pub fn vocab_size(&self) -> usize {
        self.vocabulary().len()
    }

    /// Width of one continuous input row. Token programs return `None`.
    pub fn input_size(&self) -> Option<usize> {
        self.sequence.input_size
    }

    /// Number of outputs per step, independent of vocabulary size.
    pub fn output_size(&self) -> usize {
        self.output.len()
    }

    pub fn output_names(&self) -> Option<&[String]> {
        self.sequence.output_names.as_deref()
    }

    pub fn output_slices(&self) -> &OutputSlices {
        &self.output_slices
    }

    pub fn output_slice<'a>(&self, name: &str, output: &'a [f32]) -> Option<&'a [f32]> {
        crate::instruction_model_info::output_slice(&self.output_slices, name, output)
    }

    /// Context capacity. A fixed-length stream rejects inputs beyond this count.
    pub fn max_positions(&self) -> usize {
        self.sequence.max_positions
    }

    /// Whether a stream can evict old positions and continue beyond [`Self::max_positions`].
    pub fn rolling(&self) -> bool {
        self.sequence.rolling
    }

    pub fn config(&self) -> &serde_json::Value {
        &self.sequence.config
    }

    pub fn metadata(&self) -> &serde_json::Value {
        &self.sequence.metadata
    }

    /// Preallocates all storage needed to execute a stream without further allocation.
    pub fn new_state(&self) -> SequenceState {
        let step = StepState::new(
            self.max_positions(),
            &self.sequence.kv_slots,
            self.sequence.scanners,
            self.rolling(),
            &self.windows,
        );
        SequenceState {
            fingerprint: self.fingerprint,
            buffer: vec![0.0; self.buffer_len],
            rollback: self.needs_rollback.then(|| Box::new(step.clone())),
            step,
        }
    }

    /// Restores a saved stream if the model fingerprint and cache layout match.
    pub fn state_from_bytes(&self, bytes: &[u8]) -> InstructionModelResult<SequenceState> {
        let mut state = self.new_state();
        state.restore(bytes)?;
        Ok(state)
    }
}
