use crate::activation::Activation;
use crate::errors::{InstructionModelError, InstructionModelResult};
use crate::instruction_model_info::{InstructionInfo, InstructionModelInfo};
use crate::instruction_model_validation as validation;
use crate::instructions::attention_instruction::apply_softmax_query;
use crate::instructions::embedding_instruction::apply_row;
use crate::instructions::{
    ActivationInstruction, AddBufferHeadsInstruction, ClipElementwiseInstruction, CopyInstruction,
    CopyMaskedInstruction, ElemWiseAddInstruction, ElemWiseBuffersAddInstruction,
    ElemWiseBuffersMulInstruction, ElemWiseMulInstruction, Instruction, LayerNormInstruction,
    MapTransformInstruction, MultiplyBufferHeadsInstruction, ReduceSumInstruction,
};
use crate::params::ParamLayout;
use crate::utils::dot::{DotKernel, gemv_forward};

#[derive(Clone, Copy)]
pub(crate) struct DenseOp {
    pub(crate) input_ptr: usize,
    pub(crate) output_ptr: usize,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) weight_offset: usize,
    pub(crate) bias_offset: usize,
    pub(crate) activation: Option<Activation>,
    pub(crate) kernel: DotKernel,
}

#[derive(Clone, Copy)]
pub(crate) struct AttentionOp {
    pub(crate) query_ptr: usize,
    pub(crate) key_ptr: usize,
    pub(crate) output_ptr: usize,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) weight_offset: usize,
    pub(crate) bias_offset: usize,
    pub(crate) kernel: DotKernel,
}

#[derive(Clone, Copy)]
pub(crate) struct EmbeddingOp {
    pub(crate) id_ptr: usize,
    pub(crate) output_ptr: usize,
    pub(crate) dim: usize,
    pub(crate) rows: usize,
    pub(crate) weight_offset: usize,
}

/// Static-dispatch stateless instruction backed by a shared flat θ arena.
pub(crate) enum CompiledOp {
    Dot(DenseOp),
    Attention(AttentionOp),
    Embedding(EmbeddingOp),
    Copy(CopyInstruction),
    CopyMasked(CopyMaskedInstruction),
    Activation(ActivationInstruction),
    ElemWiseAdd(ElemWiseAddInstruction),
    ElemWiseMul(ElemWiseMulInstruction),
    ClipElementwise(ClipElementwiseInstruction),
    MapTransform(Box<MapTransformInstruction>),
    ElemWiseBuffersAdd(ElemWiseBuffersAddInstruction),
    ElemWiseBuffersMul(ElemWiseBuffersMulInstruction),
    ReduceSum(ReduceSumInstruction),
    MultiplyBufferHeads(MultiplyBufferHeadsInstruction),
    AddBufferHeads(AddBufferHeadsInstruction),
    LayerNorm(LayerNormInstruction),
    Custom(Box<dyn Instruction>),
}

impl CompiledOp {
    #[inline(always)]
    pub(crate) fn apply(
        &self,
        buffer: &mut [f32],
        theta: &[f32],
    ) -> Result<(), InstructionModelError> {
        match self {
            CompiledOp::Dot(op) => {
                let weights = &theta[op.weight_offset..op.weight_offset + op.rows * op.cols];
                let bias = &theta[op.bias_offset..op.bias_offset + op.rows];
                let out = gemv_forward(
                    op.kernel,
                    weights,
                    bias,
                    op.cols,
                    buffer,
                    op.input_ptr,
                    op.output_ptr,
                );
                if let Some(act) = op.activation {
                    act.apply_in_place(out);
                }
                Ok(())
            }
            CompiledOp::Attention(op) => {
                let weights = &theta[op.weight_offset..op.weight_offset + op.rows * op.cols];
                let bias = &theta[op.bias_offset..op.bias_offset + op.rows];
                gemv_forward(
                    op.kernel,
                    weights,
                    bias,
                    op.cols,
                    buffer,
                    op.key_ptr,
                    op.output_ptr,
                );
                apply_softmax_query(buffer, op.query_ptr, op.output_ptr, op.rows);
                Ok(())
            }
            CompiledOp::Embedding(op) => {
                let table = &theta[op.weight_offset..op.weight_offset + op.rows * op.dim];
                apply_row(buffer, op.id_ptr, op.output_ptr, op.dim, op.rows, table)
            }
            CompiledOp::Copy(op) => op.apply(buffer),
            CompiledOp::CopyMasked(op) => op.apply(buffer),
            CompiledOp::Activation(op) => op.apply(buffer),
            CompiledOp::ElemWiseAdd(op) => op.apply(buffer),
            CompiledOp::ElemWiseMul(op) => op.apply(buffer),
            CompiledOp::ClipElementwise(op) => op.apply(buffer),
            CompiledOp::MapTransform(op) => op.apply(buffer),
            CompiledOp::ElemWiseBuffersAdd(op) => op.apply(buffer),
            CompiledOp::ElemWiseBuffersMul(op) => op.apply(buffer),
            CompiledOp::ReduceSum(op) => op.apply(buffer),
            CompiledOp::MultiplyBufferHeads(op) => op.apply(buffer),
            CompiledOp::AddBufferHeads(op) => op.apply(buffer),
            CompiledOp::LayerNorm(op) => op.apply(buffer),
            CompiledOp::Custom(op) => op.apply(buffer),
        }
    }

    pub(crate) fn try_clone(&self, instruction_index: usize) -> InstructionModelResult<Self> {
        Ok(match self {
            CompiledOp::Dot(op) => CompiledOp::Dot(*op),
            CompiledOp::Attention(op) => CompiledOp::Attention(*op),
            CompiledOp::Embedding(op) => CompiledOp::Embedding(*op),
            CompiledOp::Copy(op) => CompiledOp::Copy(op.clone()),
            CompiledOp::CopyMasked(op) => CompiledOp::CopyMasked(op.clone()),
            CompiledOp::Activation(op) => CompiledOp::Activation(op.clone()),
            CompiledOp::ElemWiseAdd(op) => CompiledOp::ElemWiseAdd(op.clone()),
            CompiledOp::ElemWiseMul(op) => CompiledOp::ElemWiseMul(op.clone()),
            CompiledOp::ClipElementwise(op) => CompiledOp::ClipElementwise(op.clone()),
            CompiledOp::MapTransform(op) => CompiledOp::MapTransform(op.clone()),
            CompiledOp::ElemWiseBuffersAdd(op) => CompiledOp::ElemWiseBuffersAdd(op.clone()),
            CompiledOp::ElemWiseBuffersMul(op) => CompiledOp::ElemWiseBuffersMul(op.clone()),
            CompiledOp::ReduceSum(op) => CompiledOp::ReduceSum(op.clone()),
            CompiledOp::MultiplyBufferHeads(op) => CompiledOp::MultiplyBufferHeads(op.clone()),
            CompiledOp::AddBufferHeads(op) => CompiledOp::AddBufferHeads(op.clone()),
            CompiledOp::LayerNorm(op) => CompiledOp::LayerNorm(op.clone()),
            CompiledOp::Custom(op) => CompiledOp::Custom(
                op.clone_box()
                    .ok_or(InstructionModelError::CloneUnsupported { instruction_index })?,
            ),
        })
    }
}

/// Validates and lowers every stateless instruction against `layout`.
pub(crate) fn build_compiled(
    info: &InstructionModelInfo,
    indexes: &[usize],
    sizes: &[usize],
    layout: &ParamLayout,
) -> InstructionModelResult<Vec<CompiledOp>> {
    let parameters = info.parameters.as_deref().unwrap_or(&[]);
    let maps = info.maps.as_deref().unwrap_or(&[]);
    let kernel = DotKernel::detect();
    let ptr = |b: usize| indexes[b];
    let size = |b: usize| sizes[b];

    let mut ops = Vec::with_capacity(info.instructions.len());
    let mut used_slots = vec![false; layout.slot_count()];
    let mut used_parameters = vec![false; parameters.len()];
    let mut used_maps = vec![false; maps.len()];

    for inst in &info.instructions {
        validation::validate_instruction_ref(
            inst,
            sizes,
            validation::WeightsRef::Shapes(&layout.weight_shapes),
            parameters,
            maps,
            None,
        )?;
        let op =
            match inst {
                InstructionInfo::Dot(i) => {
                    used_slots[i.weights] = true;
                    CompiledOp::Dot(DenseOp {
                        input_ptr: ptr(i.input),
                        output_ptr: ptr(i.output),
                        rows: size(i.output),
                        cols: size(i.input),
                        weight_offset: layout.slot_weight_range(i.weights).start,
                        bias_offset: layout.slot_bias_range(i.weights).start,
                        activation: i.activation,
                        kernel,
                    })
                }
                InstructionInfo::Attention(i) => {
                    used_slots[i.weights] = true;
                    CompiledOp::Attention(AttentionOp {
                        query_ptr: ptr(i.input),
                        key_ptr: ptr(i.key),
                        output_ptr: ptr(i.output),
                        rows: size(i.output),
                        cols: size(i.key),
                        weight_offset: layout.slot_weight_range(i.weights).start,
                        bias_offset: layout.slot_bias_range(i.weights).start,
                        kernel,
                    })
                }
                InstructionInfo::Embedding(i) => {
                    used_slots[i.weights] = true;
                    CompiledOp::Embedding(EmbeddingOp {
                        id_ptr: ptr(i.input) + i.internal_input_index,
                        output_ptr: ptr(i.output),
                        dim: size(i.output),
                        rows: layout.weight_shapes[i.weights][0],
                        weight_offset: layout.slot_weight_range(i.weights).start,
                    })
                }
                InstructionInfo::Copy(i) => CompiledOp::Copy(CopyInstruction::new(
                    ptr(i.input),
                    ptr(i.output) + i.internal_index,
                    size(i.input),
                )),
                InstructionInfo::CopyMasked(i) => CompiledOp::CopyMasked(
                    CopyMaskedInstruction::new(ptr(i.input), ptr(i.output), &i.indexes),
                ),
                InstructionInfo::Activation(i) => CompiledOp::Activation(
                    ActivationInstruction::new(i.activation, ptr(i.input), size(i.input)),
                ),
                InstructionInfo::ElemWiseAdd(i) => {
                    used_parameters[i.parameters] = true;
                    CompiledOp::ElemWiseAdd(ElemWiseAddInstruction::new(
                        ptr(i.input),
                        size(i.input),
                        &parameters[i.parameters],
                    ))
                }
                InstructionInfo::ElemWiseMul(i) => {
                    used_parameters[i.parameters] = true;
                    CompiledOp::ElemWiseMul(ElemWiseMulInstruction::new(
                        ptr(i.input),
                        size(i.input),
                        &parameters[i.parameters],
                    ))
                }
                InstructionInfo::ClipElementwise(i) => {
                    for idx in [i.parameters_min, i.parameters_max].into_iter().flatten() {
                        used_parameters[idx] = true;
                    }
                    CompiledOp::ClipElementwise(ClipElementwiseInstruction::new(
                        ptr(i.input),
                        size(i.input),
                        i.parameters_min.map(|idx| parameters[idx].clone()),
                        i.parameters_max.map(|idx| parameters[idx].clone()),
                    ))
                }
                InstructionInfo::MapTransform(i) => {
                    used_maps[i.map] = true;
                    CompiledOp::MapTransform(Box::new(MapTransformInstruction::new(
                        ptr(i.input) + i.internal_input_index,
                        ptr(i.output) + i.internal_output_index,
                        i.size,
                        &maps[i.map],
                        &i.default_value,
                    )))
                }
                InstructionInfo::ElemWiseBuffersAdd(i) => {
                    CompiledOp::ElemWiseBuffersAdd(ElemWiseBuffersAddInstruction::new(
                        i.input.iter().map(|&idx| ptr(idx)).collect(),
                        ptr(i.output),
                        size(i.output),
                    ))
                }
                InstructionInfo::ElemWiseBuffersMul(i) => {
                    CompiledOp::ElemWiseBuffersMul(ElemWiseBuffersMulInstruction::new(
                        i.input.iter().map(|&idx| ptr(idx)).collect(),
                        ptr(i.output),
                        size(i.output),
                    ))
                }
                InstructionInfo::ReduceSum(i) => CompiledOp::ReduceSum(ReduceSumInstruction::new(
                    ptr(i.input),
                    ptr(i.output),
                    size(i.input),
                )),
                InstructionInfo::MultiplyBufferHeads(i) => {
                    let (data, heads) = (i.input[0], i.input[1]);
                    CompiledOp::MultiplyBufferHeads(MultiplyBufferHeadsInstruction::new(
                        ptr(data),
                        ptr(heads),
                        ptr(i.output),
                        size(data),
                        size(heads),
                    )?)
                }
                InstructionInfo::AddBufferHeads(i) => {
                    let (data, heads) = (i.input[0], i.input[1]);
                    CompiledOp::AddBufferHeads(AddBufferHeadsInstruction::new(
                        ptr(data),
                        ptr(heads),
                        ptr(i.output),
                        size(data),
                        size(heads),
                    )?)
                }
                InstructionInfo::LayerNorm(i) => {
                    used_parameters[i.gain] = true;
                    used_parameters[i.bias] = true;
                    CompiledOp::LayerNorm(LayerNormInstruction::new(
                        ptr(i.input),
                        ptr(i.output),
                        size(i.output),
                        &parameters[i.gain],
                        &parameters[i.bias],
                        i.epsilon,
                    ))
                }
                InstructionInfo::SegmentFeatures(_) | InstructionInfo::CausalAttention(_) => {
                    unreachable!("stateful instructions rejected before compilation")
                }
            };
        ops.push(op);
    }

    if let Some(index) = used_slots.iter().position(|used| !used) {
        return Err(InstructionModelError::UnusedWeights { index });
    }
    if let Some(index) = used_parameters.iter().position(|used| !used) {
        return Err(InstructionModelError::UnusedParameters { index });
    }
    if let Some(index) = used_maps.iter().position(|used| !used) {
        return Err(InstructionModelError::UnusedMap { index });
    }
    Ok(ops)
}
