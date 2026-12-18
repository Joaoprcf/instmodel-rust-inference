use crate::errors::{InstructionModelError, InstructionModelResult};
use crate::instruction_model_info::{InstructionInfo, InstructionModelInfo, SequenceInfo};
use crate::instructions::{Instruction, ModelContext};
use crate::utils::dot::Dense;

use super::FeedTail;

pub(super) fn build_instructions(
    info: &InstructionModelInfo,
    computation_buffer_indexes: &[usize],
    computation_buffer_sizes: &[usize],
    sequence: &SequenceInfo,
) -> InstructionModelResult<Vec<Box<dyn Instruction>>> {
    let context = ModelContext {
        computation_buffer_indexes,
        computation_buffer_sizes,
        weights: &info.weights,
        bias: &info.bias,
        parameters: info.parameters.as_deref().unwrap_or(&[]),
        maps: info.maps.as_deref().unwrap_or(&[]),
        sequence: Some(sequence),
    };

    let mut instructions = Vec::with_capacity(info.instructions.len());
    let mut used_weights = vec![false; context.weights.len()];
    let mut used_parameters = vec![false; context.parameters.len()];
    let mut used_maps = vec![false; context.maps.len()];
    let mut kv_slot_users = vec![0usize; sequence.kv_slots.len()];
    let mut scanner_users = vec![0usize; sequence.scanners];

    for instruction_info in &info.instructions {
        instructions.push(context.create(instruction_info)?);
        match instruction_info {
            InstructionInfo::Dot(i) => used_weights[i.weights] = true,
            InstructionInfo::Attention(i) => used_weights[i.weights] = true,
            InstructionInfo::Embedding(i) => used_weights[i.weights] = true,
            InstructionInfo::ElemWiseAdd(i) => used_parameters[i.parameters] = true,
            InstructionInfo::ElemWiseMul(i) => used_parameters[i.parameters] = true,
            InstructionInfo::LayerNorm(i) => {
                used_parameters[i.gain] = true;
                used_parameters[i.bias] = true;
            }
            InstructionInfo::ClipElementwise(i) => {
                for idx in [i.parameters_min, i.parameters_max].into_iter().flatten() {
                    used_parameters[idx] = true;
                }
            }
            InstructionInfo::MapTransform(i) => used_maps[i.map] = true,
            InstructionInfo::CausalAttention(i) => kv_slot_users[i.slot] += 1,
            InstructionInfo::SegmentFeatures(i) => scanner_users[i.scanner] += 1,
            _ => {}
        }
    }

    if let Some(index) = used_weights.iter().position(|used| !used) {
        return Err(InstructionModelError::UnusedWeights { index });
    }
    if let Some(index) = used_parameters.iter().position(|used| !used) {
        return Err(InstructionModelError::UnusedParameters { index });
    }
    if let Some(index) = used_maps.iter().position(|used| !used) {
        return Err(InstructionModelError::UnusedMap { index });
    }
    for (state, users) in [
        ("key/value slot", &kv_slot_users),
        ("scanner", &scanner_users),
    ] {
        if let Some(index) = users.iter().position(|&count| count == 0) {
            return Err(InstructionModelError::UnusedSequenceState {
                state: state.to_string(),
                index,
            });
        }
        if let Some(index) = users.iter().position(|&count| count > 1) {
            return Err(InstructionModelError::SharedSequenceState {
                state: state.to_string(),
                index,
            });
        }
    }

    Ok(instructions)
}

pub(super) fn windows(info: &InstructionModelInfo, sequence: &SequenceInfo) -> Vec<usize> {
    let mut windows = vec![sequence.max_positions; sequence.kv_slots.len()];
    for instruction in &info.instructions {
        if let InstructionInfo::CausalAttention(ca) = instruction
            && let Some(width) = ca.window
        {
            windows[ca.slot] = width;
        }
    }
    windows
}

// Only dynamic embedding lookups can fail after cache writes in a validated program.
pub(super) fn needs_rollback(info: &InstructionModelInfo, sequence: &SequenceInfo) -> bool {
    if sequence.scanners == 0 && sequence.kv_slots.is_empty() {
        return false;
    }
    let mut bounds = vec![None; info.computation_buffer_sizes.len()];
    if sequence.input_size.is_none() {
        bounds[0] = Some(sequence.vocabulary.len());
    }
    for op in &info.instructions {
        if let InstructionInfo::Embedding(e) = op
            && bounds[e.input].is_none_or(|rows| rows > info.weights[e.weights].len())
        {
            return true;
        }
        bounds[op.output()] = match op {
            InstructionInfo::SegmentFeatures(s) => Some(s.rows),
            _ => None,
        };
    }
    false
}

// Every skipped instruction must be stateless and infallible.
pub(super) fn plan_feed(
    info: &InstructionModelInfo,
    indexes: &[usize],
    sequence: &SequenceInfo,
) -> (usize, Option<FeedTail>) {
    let full = (info.instructions.len(), None);
    let Some(last) = info
        .instructions
        .iter()
        .rposition(InstructionInfo::is_stateful)
    else {
        return full;
    };
    if info.instructions[last + 1..].iter().any(|i| {
        matches!(
            i,
            InstructionInfo::Embedding(_) | InstructionInfo::MapTransform(_)
        )
    }) {
        return full;
    }
    let InstructionInfo::CausalAttention(ca) = &info.instructions[last] else {
        return (last + 1, None);
    };
    let slot = &sequence.kv_slots[ca.slot];
    let q_size = slot.heads * slot.head_dim;
    let row = slot.kv_heads * slot.head_dim;
    let kv_ptr = indexes[ca.input] + q_size;
    let mut prefix = last;
    let mut kv_dot = None;
    if last > 0
        && let InstructionInfo::Dot(dot) = &info.instructions[last - 1]
        && dot.output == ca.input
        && dot.input != dot.output
        && dot.activation.is_none()
        && info.instructions[..last]
            .iter()
            .all(|i| !i.get_inputs().contains(&ca.input))
    {
        prefix = last - 1;
        kv_dot = Some((
            indexes[dot.input],
            Dense::new(
                &info.weights[dot.weights][q_size..],
                &info.bias[dot.weights][q_size..],
            ),
        ));
    }
    (
        prefix,
        Some(FeedTail {
            kv_dot,
            kv_ptr,
            slot: ca.slot,
            row,
        }),
    )
}

// Include behavior and layout, excluding labels and reference outputs.
pub(super) fn fingerprint(info: &InstructionModelInfo) -> u64 {
    let mut hash = Fnv::default();
    hash.bytes(b"instmodel-sequence-v1");
    hash.usize(info.computation_buffer_sizes.len());
    for &size in &info.computation_buffer_sizes {
        hash.usize(size);
    }
    // Instruction structs serialize deterministically (fixed field order, no maps).
    match serde_json::to_vec(&info.instructions) {
        Ok(json) => hash.bytes(&json),
        Err(_) => hash.bytes(b"?"),
    }
    let parameters = info.parameters.as_deref().unwrap_or(&[]);
    for group in [info.bias.as_slice(), parameters] {
        hash.usize(group.len());
        for vector in group {
            hash.floats(vector);
        }
    }
    hash.usize(info.weights.len());
    for matrix in &info.weights {
        hash.usize(matrix.len());
        for row in matrix {
            hash.floats(row);
        }
    }
    let maps = info.maps.as_deref().unwrap_or(&[]);
    hash.usize(maps.len());
    for map in maps {
        let mut entries: Vec<_> = map.iter().collect();
        entries.sort_by(|a, b| a.0.cmp(b.0));
        hash.usize(entries.len());
        for (key, values) in entries {
            hash.str(key);
            hash.floats(values);
        }
    }
    if let Some(sequence) = &info.sequence {
        if let Some(width) = sequence.input_size {
            hash.bytes(b"features");
            hash.usize(width);
        }
        if sequence.rolling {
            hash.bytes(b"rolling");
        }
        hash.usize(sequence.max_positions);
        hash.usize(sequence.scanners);
        hash.usize(sequence.kv_slots.len());
        for slot in &sequence.kv_slots {
            hash.usize(slot.heads);
            hash.usize(slot.kv_heads);
            hash.usize(slot.head_dim);
        }
        hash.usize(sequence.vocabulary.len());
        for token in &sequence.vocabulary {
            hash.str(token);
        }
    }
    hash.0
}

struct Fnv(u64);

impl Default for Fnv {
    fn default() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
}

impl Fnv {
    fn bytes(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn usize(&mut self, value: usize) {
        self.bytes(&(value as u64).to_le_bytes());
    }

    fn str(&mut self, value: &str) {
        self.usize(value.len());
        self.bytes(value.as_bytes());
    }

    fn floats(&mut self, values: &[f32]) {
        self.usize(values.len());
        for value in values {
            self.bytes(&value.to_le_bytes());
        }
    }
}
