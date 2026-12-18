use super::*;
use crate::instruction_model_info::{
    ActivationInstructionInfo, AddBufferHeadsInstructionInfo, AttentionInstructionInfo,
    ClipElementwiseInstructionInfo, CopyMaskedInstructionInfo, DotInstructionInfo,
    ElemWiseAddInstructionInfo, ElemWiseBuffersAddInstructionInfo,
    ElemWiseBuffersMulInstructionInfo, ElemWiseMulInstructionInfo, EmbeddingInstructionInfo,
    LayerNormInstructionInfo, MapTransformInstructionInfo, MultiplyBufferHeadsInstructionInfo,
    ReduceSumInstructionInfo,
};

impl Planner {
    fn emit_buffers_op(
        &mut self,
        input_indexes: &[usize],
        op: &'static str,
        is_add: bool,
    ) -> Result<usize, GraphError> {
        if input_indexes.len() < 2 {
            return Err(GraphError::InsufficientOperands {
                op,
                minimum: 2,
                got: input_indexes.len(),
            });
        }
        let expected = self.buffer_sizes[input_indexes[0]];
        for &input in &input_indexes[1..] {
            if self.buffer_sizes[input] != expected {
                return Err(GraphError::OperandSizeMismatch {
                    op,
                    expected,
                    got: self.buffer_sizes[input],
                });
            }
        }
        let output = self.alloc(expected, op)?;
        let instruction = if is_add {
            InstructionInfo::ElemWiseBuffersAdd(ElemWiseBuffersAddInstructionInfo {
                input: input_indexes.to_vec(),
                output,
            })
        } else {
            InstructionInfo::ElemWiseBuffersMul(ElemWiseBuffersMulInstructionInfo {
                input: input_indexes.to_vec(),
                output,
            })
        };
        self.instructions.push(instruction);
        Ok(output)
    }

    fn emit_heads_op(
        &mut self,
        input_indexes: &[usize],
        op: &'static str,
        is_add: bool,
    ) -> Result<usize, GraphError> {
        let data = input_indexes[0];
        let heads = input_indexes[1];
        let data_size = self.buffer_sizes[data];
        let heads_size = self.buffer_sizes[heads];
        if !data_size.is_multiple_of(heads_size) {
            return Err(GraphError::HeadsNotDivisible {
                data_size,
                heads_size,
            });
        }
        let output = self.alloc(data_size, op)?;
        let instruction = if is_add {
            InstructionInfo::AddBufferHeads(AddBufferHeadsInstructionInfo {
                input: vec![data, heads],
                output,
            })
        } else {
            InstructionInfo::MultiplyBufferHeads(MultiplyBufferHeadsInstructionInfo {
                input: vec![data, heads],
                output,
            })
        };
        self.instructions.push(instruction);
        Ok(output)
    }

    /// Emits the instruction(s) for `node` (all operands already compiled) and
    /// returns the computation-buffer index holding its value.
    pub(super) fn emit(
        &mut self,
        node: &Buffer,
        states: &HashMap<BufferId, VisitState>,
        consumer_edges: &HashMap<BufferId, usize>,
        output_id: BufferId,
    ) -> Result<usize, GraphError> {
        let Some(op) = node.producer() else {
            return Err(GraphError::Internal {
                message: "emit called on a producerless buffer".to_string(),
            });
        };

        let mut input_indexes = Vec::with_capacity(node.inputs().len());
        for input in node.inputs() {
            match states.get(&input.id()).copied() {
                Some(VisitState::Done(index)) => input_indexes.push(index),
                _ => {
                    return Err(GraphError::Internal {
                        message: "operand emitted after its consumer".to_string(),
                    });
                }
            }
        }

        match op {
            Op::Dense {
                weight,
                out_size,
                activation,
            } => {
                let input_index = input_indexes[0];
                let input_size = self.buffer_sizes[input_index];
                let slot = self.weight_slot(*weight, [*out_size, input_size])?;
                let output = self.alloc(*out_size, "dense")?;
                self.instructions
                    .push(InstructionInfo::Dot(DotInstructionInfo {
                        input: input_index,
                        output,
                        weights: slot,
                        activation: *activation,
                    }));
                Ok(output)
            }
            Op::Embedding {
                weight,
                rows,
                column,
            } => {
                let input = input_indexes[0];
                let width = self.buffer_sizes[input];
                if *column >= width {
                    return Err(GraphError::EmbeddingColumn {
                        column: *column,
                        width,
                    });
                }
                if *rows == 0 {
                    return Err(GraphError::ZeroSizedBuffer {
                        op: "embedding table",
                    });
                }
                let output = self.alloc(node.size(), "embedding")?;
                let weights = self.weight_slot(*weight, [*rows, node.size()])?;
                self.instructions
                    .push(InstructionInfo::Embedding(EmbeddingInstructionInfo {
                        input,
                        output,
                        weights,
                        internal_input_index: *column,
                    }));
                Ok(output)
            }
            Op::LayerNorm {
                gain,
                bias,
                epsilon,
            } => {
                if !epsilon.is_finite() || *epsilon < 0.0 {
                    return Err(InstructionModelError::InvalidEpsilon { epsilon: *epsilon }.into());
                }
                let input = input_indexes[0];
                let output = self.alloc(node.size(), "layer_norm")?;
                let gain = self.push_constant(gain, node.size())?;
                let bias = self.push_constant(bias, node.size())?;
                self.instructions
                    .push(InstructionInfo::LayerNorm(LayerNormInstructionInfo {
                        input,
                        output,
                        gain,
                        bias,
                        epsilon: *epsilon,
                    }));
                Ok(output)
            }
            Op::Concat => {
                if input_indexes.is_empty() {
                    return Err(GraphError::InsufficientOperands {
                        op: "concat",
                        minimum: 1,
                        got: 0,
                    });
                }
                let total = node.size();
                let output = self.alloc(total, "concat")?;
                let mut internal_index = 0usize;
                for &input in &input_indexes {
                    self.instructions
                        .push(InstructionInfo::Copy(CopyInstructionInfo {
                            input,
                            output,
                            internal_index,
                        }));
                    internal_index += self.buffer_sizes[input];
                }
                Ok(output)
            }
            Op::Gather { indexes } => {
                if indexes.is_empty() {
                    return Err(GraphError::EmptyGather);
                }
                let input = input_indexes[0];
                let input_size = self.buffer_sizes[input];
                for &index in indexes {
                    if index >= input_size {
                        return Err(GraphError::GatherIndexOutOfBounds { index, input_size });
                    }
                }
                let output = self.alloc(indexes.len(), "gather")?;
                self.instructions
                    .push(InstructionInfo::CopyMasked(CopyMaskedInstructionInfo {
                        input,
                        output,
                        indexes: indexes.clone(),
                    }));
                Ok(output)
            }
            Op::Activation { activation } => {
                let target = self.in_place_target(
                    node,
                    input_indexes[0],
                    consumer_edges,
                    output_id,
                    "activation",
                )?;
                self.instructions
                    .push(InstructionInfo::Activation(ActivationInstructionInfo {
                        input: target,
                        activation: *activation,
                    }));
                Ok(target)
            }
            Op::Clip { min, max } => {
                if min.is_none() && max.is_none() {
                    return Err(GraphError::ClipWithoutBounds);
                }
                let size = self.buffer_sizes[input_indexes[0]];
                let parameters_min = match min {
                    Some(bound) => Some(self.push_constant(bound, size)?),
                    None => None,
                };
                let parameters_max = match max {
                    Some(bound) => Some(self.push_constant(bound, size)?),
                    None => None,
                };
                let target = self.in_place_target(
                    node,
                    input_indexes[0],
                    consumer_edges,
                    output_id,
                    "clip",
                )?;
                self.instructions.push(InstructionInfo::ClipElementwise(
                    ClipElementwiseInstructionInfo {
                        input: target,
                        parameters_min,
                        parameters_max,
                    },
                ));
                Ok(target)
            }
            Op::AddConst { value } => {
                let size = self.buffer_sizes[input_indexes[0]];
                let parameters = self.push_constant(value, size)?;
                let target = self.in_place_target(
                    node,
                    input_indexes[0],
                    consumer_edges,
                    output_id,
                    "add_const",
                )?;
                self.instructions
                    .push(InstructionInfo::ElemWiseAdd(ElemWiseAddInstructionInfo {
                        input: target,
                        parameters,
                    }));
                Ok(target)
            }
            Op::MulConst { value } => {
                let size = self.buffer_sizes[input_indexes[0]];
                let parameters = self.push_constant(value, size)?;
                let target = self.in_place_target(
                    node,
                    input_indexes[0],
                    consumer_edges,
                    output_id,
                    "mul_const",
                )?;
                self.instructions
                    .push(InstructionInfo::ElemWiseMul(ElemWiseMulInstructionInfo {
                        input: target,
                        parameters,
                    }));
                Ok(target)
            }
            Op::AddBuffers => self.emit_buffers_op(&input_indexes, "add", true),
            Op::MulBuffers => self.emit_buffers_op(&input_indexes, "mul", false),
            Op::AddHeads => self.emit_heads_op(&input_indexes, "add_heads", true),
            Op::MulHeads => self.emit_heads_op(&input_indexes, "mul_heads", false),
            Op::ReduceSum => {
                let output = self.alloc(1, "reduce_sum")?;
                self.instructions
                    .push(InstructionInfo::ReduceSum(ReduceSumInstructionInfo {
                        input: input_indexes[0],
                        output,
                    }));
                Ok(output)
            }
            Op::Attention { weight } => {
                let query = input_indexes[0];
                let key = input_indexes[1];
                let query_size = self.buffer_sizes[query];
                let key_size = self.buffer_sizes[key];
                let slot = self.weight_slot(*weight, [query_size, key_size])?;
                let output = self.alloc(query_size, "attention")?;
                self.instructions
                    .push(InstructionInfo::Attention(AttentionInstructionInfo {
                        input: query,
                        key,
                        output,
                        weights: slot,
                    }));
                Ok(output)
            }
            Op::MapTransform { map, default_value } => {
                for (map_key, value) in map {
                    if value.len() != default_value.len() {
                        return Err(GraphError::MapValueLengthMismatch {
                            key: map_key.clone(),
                            expected: default_value.len(),
                            got: value.len(),
                        });
                    }
                }
                let map_index = self.maps.len();
                self.maps.push(map.clone());
                let output = self.alloc(default_value.len(), "map_transform")?;
                self.instructions.push(InstructionInfo::MapTransform(
                    MapTransformInstructionInfo {
                        input: input_indexes[0],
                        output,
                        internal_input_index: 0,
                        internal_output_index: 0,
                        map: map_index,
                        size: default_value.len(),
                        default_value: default_value.clone(),
                    },
                ));
                Ok(output)
            }
        }
    }
}
