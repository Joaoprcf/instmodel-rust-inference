use std::collections::HashMap;

use crate::errors::InstructionModelError;
use crate::instruction_model_info::{InstructionInfo, SequenceInfo};
use crate::instruction_model_validation::validate_instruction;

use super::{
    ActivationInstruction, AddBufferHeadsInstruction, AttentionInstruction,
    CausalAttentionInstruction, ClipElementwiseInstruction, CopyInstruction, CopyMaskedInstruction,
    DotInstruction, ElemWiseAddInstruction, ElemWiseBuffersAddInstruction,
    ElemWiseBuffersMulInstruction, ElemWiseMulInstruction, EmbeddingInstruction, Instruction,
    LayerNormInstruction, MapTransformInstruction, MultiplyBufferHeadsInstruction,
    ReduceSumInstruction, SegmentFeaturesInstruction,
};

/// Validates `instruction_info` against the model context and builds the executable
/// instruction. Stateful instructions (SEGMENT_FEATURES, CAUSAL_ATTENTION) need the
/// model's `sequence` block and are rejected here with
/// [`InstructionModelError::MissingSequenceState`].
pub fn create_instruction(
    instruction_info: &InstructionInfo,
    computation_buffer_indexes: &[usize],
    computation_buffer_sizes: &[usize],
    weights: &[Vec<Vec<f32>>],
    bias: &[Vec<f32>],
    parameters: &[Vec<f32>],
    maps: &[HashMap<String, Vec<f32>>],
) -> Result<Box<dyn Instruction>, InstructionModelError> {
    let context = ModelContext {
        computation_buffer_indexes,
        computation_buffer_sizes,
        weights,
        bias,
        parameters,
        maps,
        sequence: None,
    };
    context.create(instruction_info)
}

/// Everything an instruction may reference, borrowed from one model definition.
pub(crate) struct ModelContext<'a> {
    pub(crate) computation_buffer_indexes: &'a [usize],
    pub(crate) computation_buffer_sizes: &'a [usize],
    pub(crate) weights: &'a [Vec<Vec<f32>>],
    pub(crate) bias: &'a [Vec<f32>],
    pub(crate) parameters: &'a [Vec<f32>],
    pub(crate) maps: &'a [HashMap<String, Vec<f32>>],
    pub(crate) sequence: Option<&'a SequenceInfo>,
}

impl ModelContext<'_> {
    /// Validates and builds one instruction (see [`create_instruction`]).
    pub(crate) fn create(
        &self,
        instruction_info: &InstructionInfo,
    ) -> Result<Box<dyn Instruction>, InstructionModelError> {
        let ModelContext {
            computation_buffer_indexes,
            computation_buffer_sizes,
            weights,
            bias,
            parameters,
            maps,
            sequence,
        } = *self;
        validate_instruction(
            instruction_info,
            computation_buffer_sizes,
            weights,
            bias,
            parameters,
            maps,
            sequence,
        )?;
        let ptr = |buffer: usize| computation_buffer_indexes[buffer];
        let size = |buffer: usize| computation_buffer_sizes[buffer];

        Ok(match instruction_info {
            InstructionInfo::Dot(info) => Box::new(DotInstruction::new(
                ptr(info.input),
                ptr(info.output),
                size(info.output),
                &weights[info.weights],
                &bias[info.weights],
                info.activation,
            )?),
            InstructionInfo::Copy(info) => Box::new(CopyInstruction::new(
                ptr(info.input),
                ptr(info.output) + info.internal_index,
                size(info.input),
            )),
            InstructionInfo::CopyMasked(info) => Box::new(CopyMaskedInstruction::new(
                ptr(info.input),
                ptr(info.output),
                &info.indexes,
            )),
            InstructionInfo::Activation(info) => Box::new(ActivationInstruction::new(
                info.activation,
                ptr(info.input),
                size(info.input),
            )),
            InstructionInfo::ElemWiseAdd(info) => Box::new(ElemWiseAddInstruction::new(
                ptr(info.input),
                size(info.input),
                &parameters[info.parameters],
            )),
            InstructionInfo::ElemWiseMul(info) => Box::new(ElemWiseMulInstruction::new(
                ptr(info.input),
                size(info.input),
                &parameters[info.parameters],
            )),
            InstructionInfo::ClipElementwise(info) => Box::new(ClipElementwiseInstruction::new(
                ptr(info.input),
                size(info.input),
                info.parameters_min.map(|idx| parameters[idx].clone()),
                info.parameters_max.map(|idx| parameters[idx].clone()),
            )),
            InstructionInfo::MapTransform(info) => Box::new(MapTransformInstruction::new(
                ptr(info.input) + info.internal_input_index,
                ptr(info.output) + info.internal_output_index,
                info.size,
                &maps[info.map],
                &info.default_value,
            )),
            InstructionInfo::ElemWiseBuffersAdd(info) => {
                Box::new(ElemWiseBuffersAddInstruction::new(
                    info.input.iter().map(|&idx| ptr(idx)).collect(),
                    ptr(info.output),
                    size(info.output),
                ))
            }
            InstructionInfo::ElemWiseBuffersMul(info) => {
                Box::new(ElemWiseBuffersMulInstruction::new(
                    info.input.iter().map(|&idx| ptr(idx)).collect(),
                    ptr(info.output),
                    size(info.output),
                ))
            }
            InstructionInfo::ReduceSum(info) => Box::new(ReduceSumInstruction::new(
                ptr(info.input),
                ptr(info.output),
                size(info.input),
            )),
            InstructionInfo::Attention(info) => Box::new(AttentionInstruction::new(
                ptr(info.input),
                ptr(info.key),
                ptr(info.output),
                size(info.output),
                &weights[info.weights],
                &bias[info.weights],
            )?),
            InstructionInfo::MultiplyBufferHeads(info) => {
                let (data, heads) = (info.input[0], info.input[1]);
                Box::new(MultiplyBufferHeadsInstruction::new(
                    ptr(data),
                    ptr(heads),
                    ptr(info.output),
                    size(data),
                    size(heads),
                )?)
            }
            InstructionInfo::AddBufferHeads(info) => {
                let (data, heads) = (info.input[0], info.input[1]);
                Box::new(AddBufferHeadsInstruction::new(
                    ptr(data),
                    ptr(heads),
                    ptr(info.output),
                    size(data),
                    size(heads),
                )?)
            }
            InstructionInfo::Embedding(info) => Box::new(EmbeddingInstruction::new(
                ptr(info.input) + info.internal_input_index,
                ptr(info.output),
                size(info.output),
                &weights[info.weights],
                &bias[info.weights],
            )),
            InstructionInfo::LayerNorm(info) => Box::new(LayerNormInstruction::new(
                ptr(info.input),
                ptr(info.output),
                size(info.output),
                &parameters[info.gain],
                &parameters[info.bias],
                info.epsilon,
            )),
            InstructionInfo::SegmentFeatures(info) => Box::new(SegmentFeaturesInstruction::new(
                ptr(info.input),
                ptr(info.output),
                &info.members,
                &info.openers,
                info.rows,
                info.scanner,
            )),
            InstructionInfo::CausalAttention(info) => {
                let slot = sequence
                    .and_then(|sequence| sequence.kv_slots.get(info.slot))
                    .ok_or(InstructionModelError::KvSlotIndexOutOfBounds { index: info.slot })?;
                Box::new(CausalAttentionInstruction::new(
                    ptr(info.input),
                    ptr(info.output),
                    info.heads,
                    info.kv_heads,
                    slot.head_dim,
                    info.slot,
                ))
            }
        })
    }
}
