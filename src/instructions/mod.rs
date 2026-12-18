//! Executable instructions operating on a unified computation buffer.

use crate::errors::InstructionModelError;
use crate::sequence::StepState;

pub mod activation_instruction;
pub mod add_buffer_heads_instruction;
pub mod attention_instruction;
pub mod causal_attention_instruction;
pub mod clip_elementwise_instruction;
pub mod copy_instruction;
pub mod copy_masked_instruction;
pub mod dot_instruction;
pub mod elem_wise_add_instruction;
pub mod elem_wise_buffers_add_instruction;
pub mod elem_wise_buffers_mul_instruction;
pub mod elem_wise_mul_instruction;
pub mod embedding_instruction;
pub mod layer_norm_instruction;
pub mod map_transform_instruction;
pub mod multiply_buffer_heads_instruction;
pub mod reduce_sum_instruction;
pub mod segment_features_instruction;

pub use activation_instruction::ActivationInstruction;
pub use add_buffer_heads_instruction::AddBufferHeadsInstruction;
pub use attention_instruction::AttentionInstruction;
pub use causal_attention_instruction::CausalAttentionInstruction;
pub use clip_elementwise_instruction::ClipElementwiseInstruction;
pub use copy_instruction::CopyInstruction;
pub use copy_masked_instruction::CopyMaskedInstruction;
pub use dot_instruction::DotInstruction;
pub use elem_wise_add_instruction::ElemWiseAddInstruction;
pub use elem_wise_buffers_add_instruction::ElemWiseBuffersAddInstruction;
pub use elem_wise_buffers_mul_instruction::ElemWiseBuffersMulInstruction;
pub use elem_wise_mul_instruction::ElemWiseMulInstruction;
pub use embedding_instruction::EmbeddingInstruction;
pub use layer_norm_instruction::LayerNormInstruction;
pub use map_transform_instruction::MapTransformInstruction;
pub use multiply_buffer_heads_instruction::MultiplyBufferHeadsInstruction;
pub use reduce_sum_instruction::ReduceSumInstruction;
pub use segment_features_instruction::SegmentFeaturesInstruction;

/// One executable step over the unified computation buffer.
pub trait Instruction: Send + Sync {
    /// First buffer index written by [`Instruction::apply`].
    fn output_ptr(&self) -> usize;

    /// Number of values written at [`Instruction::output_ptr`].
    fn data_size(&self) -> usize;

    fn apply(&self, unified_computation_buffer: &mut [f32]) -> Result<(), InstructionModelError>;

    /// Runs the instruction for one token of a sequence, reading and updating the
    /// per-sequence `state` (see [`crate::SequenceModel::step`]). Stateless instructions
    /// keep this default, which calls [`Instruction::apply`]; stateful ones return
    /// [`InstructionModelError::MissingSequenceState`] from `apply`.
    fn apply_with_state(
        &self,
        unified_computation_buffer: &mut [f32],
        state: &mut StepState,
    ) -> Result<(), InstructionModelError> {
        let _ = state;
        self.apply(unified_computation_buffer)
    }

    /// Overwrites dense parameters (row-major weights, then bias); only DOT, ATTENTION and
    /// EMBEDDING support it, others return [`InstructionModelError::ThetaUnsupported`].
    fn set_dense_params(
        &mut self,
        _weights: &[f32],
        _bias: &[f32],
    ) -> Result<(), InstructionModelError> {
        Err(InstructionModelError::ThetaUnsupported {
            reason: "instruction owns no dense parameters".to_string(),
        })
    }

    /// Reads dense parameters; same support as [`Instruction::set_dense_params`].
    fn read_dense_params(
        &self,
        _weights: &mut [f32],
        _bias: &mut [f32],
    ) -> Result<(), InstructionModelError> {
        Err(InstructionModelError::ThetaUnsupported {
            reason: "instruction owns no dense parameters".to_string(),
        })
    }

    /// Boxed copy; `None` for external implementations that do not override it.
    fn clone_box(&self) -> Option<Box<dyn Instruction>> {
        None
    }
}

/// `output_ptr`, `data_size` and `clone_box` for structs with those two fields.
macro_rules! instruction_common {
    () => {
        fn output_ptr(&self) -> usize {
            self.output_ptr
        }

        fn data_size(&self) -> usize {
            self.data_size
        }

        fn clone_box(&self) -> Option<Box<dyn $crate::instructions::Instruction>> {
            Some(Box::new(self.clone()))
        }
    };
}
use instruction_common;

macro_rules! param_elementwise_instruction {
    ($(#[$doc:meta])* $name:ident, $op:tt) => {
        $(#[$doc])*
        #[derive(Clone)]
        pub struct $name {
            output_ptr: usize,
            data_size: usize,
            parameters: Vec<f32>,
        }

        impl $name {
            pub fn new(output_ptr: usize, data_size: usize, parameters: &[f32]) -> Self {
                Self {
                    output_ptr,
                    data_size,
                    parameters: parameters.to_vec(),
                }
            }
        }

        impl $crate::instructions::Instruction for $name {
            $crate::instructions::instruction_common!();

            fn apply(&self, buffer: &mut [f32]) -> Result<(), $crate::errors::InstructionModelError> {
                let values = &mut buffer[self.output_ptr..self.output_ptr + self.data_size];
                for (v, &p) in values.iter_mut().zip(&self.parameters) {
                    *v $op p;
                }
                Ok(())
            }
        }
    };
}
use param_elementwise_instruction;

macro_rules! buffers_elementwise_instruction {
    ($(#[$doc:meta])* $name:ident, $op:tt) => {
        $(#[$doc])*
        #[derive(Clone)]
        pub struct $name {
            input_ptrs: Vec<usize>,
            output_ptr: usize,
            data_size: usize,
        }

        impl $name {
            pub fn new(input_ptrs: Vec<usize>, output_ptr: usize, data_size: usize) -> Self {
                Self {
                    input_ptrs,
                    output_ptr,
                    data_size,
                }
            }
        }

        impl $crate::instructions::Instruction for $name {
            $crate::instructions::instruction_common!();

            fn apply(&self, buffer: &mut [f32]) -> Result<(), $crate::errors::InstructionModelError> {
                let [first, rest @ ..] = self.input_ptrs.as_slice() else {
                    return Err($crate::errors::InstructionModelError::InsufficientInputBuffers);
                };
                if rest.is_empty() {
                    return Err($crate::errors::InstructionModelError::InsufficientInputBuffers);
                }
                for i in 0..self.data_size {
                    let mut acc = buffer[first + i];
                    for &ptr in rest {
                        acc $op buffer[ptr + i];
                    }
                    buffer[self.output_ptr + i] = acc;
                }
                Ok(())
            }
        }
    };
}
use buffers_elementwise_instruction;

macro_rules! buffer_heads_instruction {
    ($(#[$doc:meta])* $name:ident, $op:tt) => {
        $(#[$doc])*
        #[derive(Clone)]
        pub struct $name {
            data_ptr: usize,
            heads_ptr: usize,
            output_ptr: usize,
            data_size: usize,
            num_heads: usize,
            head_dim: usize,
        }

        impl $name {
            pub fn new(
                data_ptr: usize,
                heads_ptr: usize,
                output_ptr: usize,
                data_size: usize,
                heads_size: usize,
            ) -> Result<Self, $crate::errors::InstructionModelError> {
                if heads_size == 0 || !data_size.is_multiple_of(heads_size) {
                    return Err($crate::errors::InstructionModelError::InvalidBufferHeadsSize {
                        data_size,
                        heads_size,
                    });
                }
                Ok(Self {
                    data_ptr,
                    heads_ptr,
                    output_ptr,
                    data_size,
                    num_heads: heads_size,
                    head_dim: data_size / heads_size,
                })
            }
        }

        impl $crate::instructions::Instruction for $name {
            $crate::instructions::instruction_common!();

            fn apply(&self, buffer: &mut [f32]) -> Result<(), $crate::errors::InstructionModelError> {
                for head in 0..self.num_heads {
                    let head_value = buffer[self.heads_ptr + head];
                    for i in head * self.head_dim..(head + 1) * self.head_dim {
                        buffer[self.output_ptr + i] = buffer[self.data_ptr + i] $op head_value;
                    }
                }
                Ok(())
            }
        }
    };
}
use buffer_heads_instruction;

mod factory;
pub(crate) use factory::ModelContext;
pub use factory::create_instruction;

/// Borrows `buf[src..src + src_len]` and `buf[dst..dst + dst_len]` together, or `None`
/// when the ranges overlap.
pub(crate) fn split_src_dst(
    buf: &mut [f32],
    src: usize,
    src_len: usize,
    dst: usize,
    dst_len: usize,
) -> Option<(&[f32], &mut [f32])> {
    if src + src_len <= dst {
        let (head, tail) = buf.split_at_mut(dst);
        Some((&head[src..src + src_len], &mut tail[..dst_len]))
    } else if dst + dst_len <= src {
        let (head, tail) = buf.split_at_mut(src);
        Some((&tail[..src_len], &mut head[dst..dst + dst_len]))
    } else {
        None
    }
}

#[cfg(test)]
mod tests;
