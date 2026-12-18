use super::{
    GPU_MODEL_MAGIC, GPU_MODEL_VERSION, GpuModel, HEADER_SIZE_F32S, MAX_GPU_COMPUTE_BUFFER,
};
use crate::errors::InstructionModelError;
use crate::gpu::errors::{GpuModelError, GpuModelResult};
use crate::gpu::gpu_instruction::GpuInstruction;
use crate::instruction_model_info::{InstructionInfo, InstructionModelInfo};
use crate::instruction_model_validation as validation;

fn model_error(e: InstructionModelError) -> GpuModelError {
    GpuModelError::InvalidModelBinary {
        message: e.to_string(),
    }
}

pub(super) struct GpuModelBuilder<'a> {
    info: &'a InstructionModelInfo,
    computation_buffer_indexes: Vec<usize>,
    computation_buffer_sizes: Vec<usize>,
    weights_data: Vec<f32>,
    parameters_data: Vec<f32>,
    instructions: Vec<GpuInstruction>,
    weights_offsets: Vec<u32>,
    params_offsets: Vec<u32>,
}

impl<'a> GpuModelBuilder<'a> {
    pub(super) fn new(info: &'a InstructionModelInfo) -> GpuModelResult<Self> {
        let computation_buffer_sizes = info.computation_buffer_sizes.clone();
        if computation_buffer_sizes.is_empty() {
            return Err(model_error(InstructionModelError::NoLayersProvided));
        }
        let mut computation_buffer_indexes = Vec::with_capacity(computation_buffer_sizes.len());
        let current_idx = validation::calculate_computation_buffer_indexes(
            &computation_buffer_sizes,
            &mut computation_buffer_indexes,
        )
        .map_err(model_error)?;

        if current_idx > MAX_GPU_COMPUTE_BUFFER {
            return Err(GpuModelError::ComputeBufferTooLarge {
                required: current_idx,
                max_size: MAX_GPU_COMPUTE_BUFFER,
            });
        }

        Ok(Self {
            info,
            computation_buffer_indexes,
            computation_buffer_sizes,
            weights_data: Vec::new(),
            parameters_data: Vec::new(),
            instructions: Vec::new(),
            weights_offsets: Vec::new(),
            params_offsets: Vec::new(),
        })
    }

    pub(super) fn build(&mut self) -> GpuModelResult<GpuModel> {
        self.collect_weights_and_params()?;
        self.build_instructions()?;

        let compute_buffer_size = self.computation_buffer_indexes.last().unwrap()
            + self.computation_buffer_sizes.last().unwrap();
        let output_start = *self.computation_buffer_indexes.last().unwrap();
        let output_size = *self.computation_buffer_sizes.last().unwrap();
        let feature_size = self.calculate_feature_size()?;

        let instructions_offset = HEADER_SIZE_F32S;
        let weights_offset =
            instructions_offset + self.instructions.len() * GpuInstruction::SIZE_U32S;
        let params_offset = weights_offset + self.weights_data.len();

        let mut data = vec![
            f32::from_bits(GPU_MODEL_MAGIC),
            f32::from_bits(GPU_MODEL_VERSION),
            f32::from_bits(feature_size as u32),
            f32::from_bits(output_size as u32),
            f32::from_bits(compute_buffer_size as u32),
            f32::from_bits(self.instructions.len() as u32),
            f32::from_bits(instructions_offset as u32),
            f32::from_bits(weights_offset as u32),
            f32::from_bits(self.weights_data.len() as u32),
            f32::from_bits(params_offset as u32),
            f32::from_bits(self.parameters_data.len() as u32),
            f32::from_bits(output_start as u32),
        ];

        let full_model_size_index = data.len();
        data.push(0.0);

        for inst in &self.instructions {
            data.extend_from_slice(&inst.to_f32_array());
        }
        data.extend_from_slice(&self.weights_data);
        data.extend_from_slice(&self.parameters_data);
        data[full_model_size_index] = f32::from_bits(data.len() as u32);

        Ok(GpuModel {
            data,
            feature_size,
            output_size,
            compute_buffer_size,
            output_start,
            weights_offset,
            weights_len: self.weights_data.len(),
        })
    }

    fn calculate_feature_size(&self) -> GpuModelResult<usize> {
        let feature_size = if self.info.features.is_none() && self.info.feature_size.is_none() {
            self.computation_buffer_sizes[0]
        } else {
            validation::calculate_feature_size(self.info).map_err(model_error)?
        };
        validation::validate_feature_size(feature_size, &self.computation_buffer_sizes)
            .map_err(|e| model_error(e.into()))?;
        Ok(feature_size)
    }

    fn collect_weights_and_params(&mut self) -> GpuModelResult<()> {
        if self.info.bias.len() != self.info.weights.len() {
            return Err(model_error(InstructionModelError::BiasWeightsMismatch));
        }
        for (slot, (weights_matrix, bias_vec)) in self
            .info
            .weights
            .iter()
            .zip(self.info.bias.iter())
            .enumerate()
        {
            if bias_vec.len() != weights_matrix.len() {
                return Err(model_error(
                    InstructionModelError::BiasWeightsSizeMismatch {
                        index: slot,
                        bias_size: bias_vec.len(),
                        weights_size: weights_matrix.len(),
                    },
                ));
            }
            let cols = weights_matrix.first().map_or(0, Vec::len);
            for (row_index, row) in weights_matrix.iter().enumerate() {
                if row.len() != cols {
                    return Err(model_error(InstructionModelError::JaggedWeightsMatrix {
                        slot,
                        row: row_index,
                        expected: cols,
                        got: row.len(),
                    }));
                }
            }
            let offset = self.weights_data.len() as u32;
            self.weights_offsets.push(offset);

            for row in weights_matrix {
                self.weights_data.extend_from_slice(row);
            }
            self.weights_data.extend_from_slice(bias_vec);
        }

        if let Some(params) = &self.info.parameters {
            for param_vec in params {
                let offset = self.parameters_data.len() as u32;
                self.params_offsets.push(offset);
                self.parameters_data.extend_from_slice(param_vec);
            }
        }

        Ok(())
    }

    fn build_instructions(&mut self) -> GpuModelResult<()> {
        let info = self.info;
        let sizes = &info.computation_buffer_sizes;
        let parameters = info.parameters.as_deref().unwrap_or(&[]);
        let maps = info.maps.as_deref().unwrap_or(&[]);
        for (idx, inst_info) in info.instructions.iter().enumerate() {
            if let InstructionInfo::Attention(_)
            | InstructionInfo::MapTransform(_)
            | InstructionInfo::SegmentFeatures(_)
            | InstructionInfo::CausalAttention(_) = inst_info
            {
                return Err(GpuModelError::UnsupportedInstruction {
                    instruction_type: format!("{inst_info:?}"),
                });
            }
            validation::validate_instruction(
                inst_info,
                sizes,
                &info.weights,
                &info.bias,
                parameters,
                maps,
                None,
            )
            .map_err(|e| match e {
                InstructionModelError::WeightsIndexOutOfBounds { .. } => {
                    GpuModelError::MissingWeights {
                        instruction_index: idx,
                    }
                }
                InstructionModelError::ParametersIndexOutOfBounds { .. } => {
                    GpuModelError::MissingParameters {
                        instruction_index: idx,
                    }
                }
                e => GpuModelError::InvalidInstruction {
                    instruction_index: idx,
                    message: e.to_string(),
                },
            })?;
            let gpu_inst = self.convert_instruction(inst_info, idx)?;
            self.instructions.push(gpu_inst);
        }
        Ok(())
    }

    fn push_pointer_payload(&mut self, pointers: &[u32]) -> u32 {
        let offset = self.parameters_data.len() as u32;
        self.parameters_data
            .extend(pointers.iter().map(|&pointer| f32::from_bits(pointer)));
        offset
    }

    fn buffers_pointer_payload(&mut self, inputs: &[usize]) -> (u32, u32) {
        let pointers: Vec<u32> = inputs.iter().map(|&b| self.ptr(b)).collect();
        (self.push_pointer_payload(&pointers), pointers.len() as u32)
    }

    // Casts below are lossless: `new` bounds every offset by MAX_GPU_COMPUTE_BUFFER.
    fn ptr(&self, buffer: usize) -> u32 {
        self.computation_buffer_indexes[buffer] as u32
    }

    fn size(&self, buffer: usize) -> u32 {
        self.computation_buffer_sizes[buffer] as u32
    }

    fn convert_instruction(
        &mut self,
        info: &InstructionInfo,
        idx: usize,
    ) -> GpuModelResult<GpuInstruction> {
        Ok(match info {
            InstructionInfo::Dot(i) => GpuInstruction::dot(
                self.ptr(i.input),
                self.ptr(i.output),
                self.size(i.output),
                self.weights_offsets[i.weights],
                self.size(i.input),
                i.activation,
            ),
            InstructionInfo::Activation(i) => {
                GpuInstruction::activation(self.ptr(i.input), self.size(i.input), i.activation)
            }
            InstructionInfo::ElemWiseAdd(i) => GpuInstruction::elem_wise_add(
                self.ptr(i.input),
                self.size(i.input),
                self.params_offsets[i.parameters],
            ),
            InstructionInfo::ElemWiseMul(i) => GpuInstruction::elem_wise_mul(
                self.ptr(i.input),
                self.size(i.input),
                self.params_offsets[i.parameters],
            ),
            InstructionInfo::Copy(i) => GpuInstruction::copy(
                self.ptr(i.input),
                self.ptr(i.output) + i.internal_index as u32,
                self.size(i.input),
            ),
            InstructionInfo::CopyMasked(i) => {
                if i.indexes.is_empty() {
                    return Err(GpuModelError::InvalidInstruction {
                        instruction_index: idx,
                        message: "COPY_MASKED requires at least one index".to_string(),
                    });
                }
                let base = self.ptr(i.input);
                let pointers: Vec<u32> = i.indexes.iter().map(|&x| base + x as u32).collect();
                let offset = self.push_pointer_payload(&pointers);
                GpuInstruction::copy_masked(offset, pointers.len() as u32, self.ptr(i.output))
            }
            InstructionInfo::ClipElementwise(i) => GpuInstruction::clip_elementwise(
                self.ptr(i.input),
                self.size(i.input),
                i.parameters_min.map(|p| self.params_offsets[p]),
                i.parameters_max.map(|p| self.params_offsets[p]),
            ),
            InstructionInfo::ElemWiseBuffersAdd(i) => {
                let (offset, count) = self.buffers_pointer_payload(&i.input);
                GpuInstruction::elem_wise_buffers_add(
                    self.ptr(i.output),
                    self.size(i.output),
                    offset,
                    count,
                )
            }
            InstructionInfo::ElemWiseBuffersMul(i) => {
                let (offset, count) = self.buffers_pointer_payload(&i.input);
                GpuInstruction::elem_wise_buffers_mul(
                    self.ptr(i.output),
                    self.size(i.output),
                    offset,
                    count,
                )
            }
            InstructionInfo::MultiplyBufferHeads(i) => GpuInstruction::multiply_buffer_heads(
                self.ptr(i.input[0]),
                self.ptr(i.output),
                self.size(i.input[0]),
                self.ptr(i.input[1]),
                self.size(i.input[1]),
            ),
            InstructionInfo::AddBufferHeads(i) => GpuInstruction::add_buffer_heads(
                self.ptr(i.input[0]),
                self.ptr(i.output),
                self.size(i.input[0]),
                self.ptr(i.input[1]),
                self.size(i.input[1]),
            ),
            InstructionInfo::ReduceSum(i) => GpuInstruction::reduce_sum(
                self.ptr(i.input),
                self.ptr(i.output),
                self.size(i.input),
            ),
            InstructionInfo::LayerNorm(i) => GpuInstruction::layer_norm(
                self.ptr(i.input),
                self.ptr(i.output),
                self.size(i.output),
                self.params_offsets[i.gain],
                self.params_offsets[i.bias],
                i.epsilon,
            ),
            InstructionInfo::Embedding(i) => {
                let rows = self.info.weights[i.weights].len();
                if rows == 0 {
                    return Err(GpuModelError::InvalidInstruction {
                        instruction_index: idx,
                        message: "EMBEDDING requires at least one table row".to_string(),
                    });
                }
                GpuInstruction::embedding(
                    self.ptr(i.input) + i.internal_input_index as u32,
                    self.ptr(i.output),
                    self.size(i.output),
                    self.weights_offsets[i.weights],
                    rows as u32,
                )
            }
            InstructionInfo::Attention(_)
            | InstructionInfo::MapTransform(_)
            | InstructionInfo::SegmentFeatures(_)
            | InstructionInfo::CausalAttention(_) => {
                unreachable!("rejected by build_instructions")
            }
        })
    }
}
