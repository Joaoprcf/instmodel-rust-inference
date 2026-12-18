mod program;
mod scratch;
mod topology;
pub(crate) use scratch::ScratchPlan;

use crate::errors::{InstructionModelError, InstructionModelResult, ParallelPredictResult};
use crate::high_performance_execution_utils::ParallelExecutionGraph;
use crate::instruction_model_info::InstructionModelInfo;
use crate::instruction_model_validation as validation;
use crate::instructions::Instruction;
use crate::parallel_predict::{ParallelPredictOutput, PredictConfig, execute_parallel_predict};
use crate::params::ParamLayout;
use program::CompiledOp;

thread_local! {
    static PREDICT_SCRATCH_BUFFER: std::cell::RefCell<Vec<f32>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Inference engine executing a validated instruction sequence over one unified buffer.
pub struct InstructionModel {
    pub(crate) scratch: ScratchPlan,
    pub(crate) ops: Vec<CompiledOp>,
    pub(crate) theta: Vec<f32>,
    pub(crate) param_layout: Option<ParamLayout>,
    pub(crate) output_slices: crate::OutputSlices,
    pub(crate) feature_size: usize,
    pub(crate) computation_buffer_sizes: Vec<usize>,
    pub(crate) computation_buffer_indexes: Vec<usize>,
    pub(crate) output_index_start: usize,
    pub(crate) output_index_end: usize,
    pub(crate) parallel_graph: ParallelExecutionGraph,
}

impl InstructionModel {
    /// Validates `instruction_model_info` (including its `validation_data`, if any) and builds the model.
    ///
    /// Models with stateful instructions (SEGMENT_FEATURES, CAUSAL_ATTENTION) fail with
    /// [`InstructionModelError::StatefulInstruction`]; run them with [`crate::SequenceModel`].
    pub fn new(instruction_model_info: InstructionModelInfo) -> InstructionModelResult<Self> {
        validate_stateless_header(&instruction_model_info)?;
        let feature_size = validation::validate_inputs(&instruction_model_info)?;
        let layout = ParamLayout::from_info(&instruction_model_info)?;
        let theta = ParamLayout::flatten_from_info(&instruction_model_info);
        Self::assemble(instruction_model_info, feature_size, layout, theta)
    }

    /// Builds a model from a topology definition and a flat canonical θ vector without jagged
    /// weight allocations.
    ///
    /// `topology` may omit `weights` and `bias` when every weight slot is referenced by `DOT` or
    /// `ATTENTION`; models with an untied `EMBEDDING` must keep template weights to specify row count.
    pub fn from_topology_and_theta(
        topology: InstructionModelInfo,
        theta: &[f32],
    ) -> InstructionModelResult<Self> {
        validate_stateless_header(&topology)?;
        if topology.computation_buffer_sizes.is_empty() {
            return Err(InstructionModelError::NoLayersProvided);
        }
        if topology.computation_buffer_sizes.contains(&0) {
            return Err(InstructionModelError::InvalidLayerSize);
        }
        let layout = topology::infer_layout(&topology)?;
        if theta.len() != layout.total {
            return Err(InstructionModelError::ThetaLengthMismatch {
                expected: layout.total,
                got: theta.len(),
            });
        }
        let feature_size =
            validation::validate_topology_inputs(&topology, layout.slot_count(), layout.total)?;
        Self::assemble(topology, feature_size, layout, theta.to_vec())
    }

    fn assemble(
        info: InstructionModelInfo,
        feature_size: usize,
        layout: ParamLayout,
        theta: Vec<f32>,
    ) -> InstructionModelResult<Self> {
        let mut model = Self::with_layout(
            info.computation_buffer_sizes.clone(),
            Vec::new(),
            feature_size,
        )?;
        validation::validate_required_memory(model.output_index_end)?;
        model.ops = program::build_compiled(
            &info,
            &model.computation_buffer_indexes,
            &model.computation_buffer_sizes,
            &layout,
        )?;
        model.scratch = ScratchPlan::new(&info, &model.computation_buffer_indexes, feature_size);
        model.theta = theta;
        model.param_layout = Some(layout);
        model.parallel_graph = ParallelExecutionGraph::build(
            &info.instructions,
            model.computation_buffer_sizes.len(),
        )?;

        if let Some(validation_data) = &info.validation_data {
            model.validate_model(
                &validation_data.inputs,
                &validation_data.expected_outputs,
                1e-5,
            )?;
        }

        model.output_slices = info.output_slices.unwrap_or_default();
        Ok(model)
    }

    /// Builds a model from pre-built instructions, skipping instruction validation (tests only).
    pub fn new_for_test(
        computation_buffer_sizes: Vec<usize>,
        instructions: Vec<Box<dyn Instruction>>,
        feature_size: usize,
    ) -> InstructionModelResult<Self> {
        if computation_buffer_sizes.is_empty() {
            return Err(InstructionModelError::NoLayersProvided);
        }
        validation::validate_feature_size(feature_size, &computation_buffer_sizes)?;
        let ops = instructions.into_iter().map(CompiledOp::Custom).collect();
        Self::with_layout(computation_buffer_sizes, ops, feature_size)
    }

    fn with_layout(
        computation_buffer_sizes: Vec<usize>,
        ops: Vec<CompiledOp>,
        feature_size: usize,
    ) -> InstructionModelResult<Self> {
        let mut computation_buffer_indexes = Vec::new();
        let output_index_end = validation::calculate_computation_buffer_indexes(
            &computation_buffer_sizes,
            &mut computation_buffer_indexes,
        )?;
        let output_size = computation_buffer_sizes[computation_buffer_sizes.len() - 1];
        Ok(InstructionModel {
            scratch: ScratchPlan::default(),
            ops,
            theta: Vec::new(),
            param_layout: None,
            feature_size,
            output_index_start: output_index_end.saturating_sub(output_size),
            output_index_end,
            computation_buffer_sizes,
            computation_buffer_indexes,
            parallel_graph: ParallelExecutionGraph {
                nodes: Vec::new(),
                root_indices: Vec::new(),
                is_parallelizable: false,
                buffer_last_nodes: Vec::new(),
            },
            output_slices: crate::OutputSlices::new(),
        })
    }

    /// Borrows a named head from one output row.
    pub fn output_slice<'a>(&self, name: &str, output: &'a [f32]) -> Option<&'a [f32]> {
        crate::instruction_model_info::output_slice(&self.output_slices, name, output)
    }

    pub fn output_slices(&self) -> &crate::OutputSlices {
        &self.output_slices
    }

    /// Feature count declared by `features` (`name[n]` counts n) or `feature_size`.
    pub fn calculate_feature_size(
        instruction_model_info: &InstructionModelInfo,
    ) -> InstructionModelResult<usize> {
        validation::calculate_feature_size(instruction_model_info)
    }

    /// Runs `inputs` and fails on the first output differing from `outputs` by more than `delta`.
    pub fn validate_model(
        &mut self,
        inputs: &[Vec<f32>],
        outputs: &[Vec<f32>],
        delta: f32,
    ) -> InstructionModelResult<()> {
        if inputs.len() != outputs.len() {
            return Err(InstructionModelError::InputOutputCountMismatch);
        }

        let mut temporary_buffer = vec![0.0f32; self.output_index_end];
        let last_layer_size =
            self.computation_buffer_sizes[self.computation_buffer_sizes.len() - 1];

        for (i, (input, expected_output)) in inputs.iter().zip(outputs.iter()).enumerate() {
            if input.len() != self.feature_size {
                return Err(InstructionModelError::ValidationInputSizeMismatch {
                    provided: input.len(),
                    expected: self.feature_size,
                });
            }
            if expected_output.len() != last_layer_size {
                return Err(InstructionModelError::ValidationOutputSizeMismatch {
                    index: i,
                    provided: expected_output.len(),
                    expected: last_layer_size,
                });
            }

            let actual = self.predict_into(input, &mut temporary_buffer)?;
            for (j, &computed) in actual.iter().enumerate() {
                if !computed.is_finite()
                    || !expected_output[j].is_finite()
                    || (expected_output[j] - computed).abs() > delta
                {
                    return Err(InstructionModelError::ValidationMismatch {
                        case_number: i,
                        inputs: input.clone(),
                        expected: expected_output.clone(),
                        computed: actual[..=j].to_vec(),
                    });
                }
            }
        }

        Ok(())
    }

    /// Unified buffer length required by [`Self::predict_with_buffer`] and [`Self::predict_into`].
    pub fn required_memory(&self) -> usize {
        self.output_index_end
    }

    /// Runs the model in place; inputs occupy the buffer start, outputs the last buffer.
    pub fn predict_with_buffer(
        &self,
        unified_computation_buffer: &mut [f32],
    ) -> InstructionModelResult<()> {
        if unified_computation_buffer.len() < self.output_index_end {
            return Err(InstructionModelError::ComputationBufferTooSmall {
                buffer_size: unified_computation_buffer.len(),
                required_size: self.output_index_end,
            });
        }

        self.scratch.initialize(unified_computation_buffer);
        for op in &self.ops {
            op.apply(unified_computation_buffer, &self.theta)?;
        }

        Ok(())
    }

    /// Runs one sample into a caller-owned scratch buffer without allocating and borrows the output.
    pub fn predict_into<'s>(
        &self,
        input: &[f32],
        scratch: &'s mut [f32],
    ) -> InstructionModelResult<&'s [f32]> {
        if input.len() != self.feature_size {
            return Err(InstructionModelError::ValidationInputSizeMismatch {
                provided: input.len(),
                expected: self.feature_size,
            });
        }
        if scratch.len() < self.output_index_end {
            return Err(InstructionModelError::ComputationBufferTooSmall {
                buffer_size: scratch.len(),
                required_size: self.output_index_end,
            });
        }
        scratch[..self.feature_size].copy_from_slice(input);
        self.predict_with_buffer(scratch)?;
        Ok(&scratch[self.output_index_start..self.output_index_end])
    }

    /// Runs one sample using a thread-local scratch buffer and returns the output.
    pub fn predict(&self, input: &[f32]) -> InstructionModelResult<Vec<f32>> {
        if input.len() != self.feature_size {
            return Err(InstructionModelError::ValidationInputSizeMismatch {
                provided: input.len(),
                expected: self.feature_size,
            });
        }

        PREDICT_SCRATCH_BUFFER.with(|scratch| {
            let mut scratch_buffer = scratch.borrow_mut();
            if scratch_buffer.len() < self.output_index_end {
                scratch_buffer.resize(self.output_index_end, 0.0f32);
            }
            self.predict_into(input, scratch_buffer.as_mut_slice())
                .map(<[f32]>::to_vec)
        })
    }

    /// Last output value.
    pub fn predict_single(&self, input: &[f32]) -> InstructionModelResult<f32> {
        let output = self.predict(input)?;
        Ok(output[output.len() - 1])
    }

    /// Predicts outputs for multiple samples in parallel.
    pub fn predict_parallel(
        &self,
        inputs: &[f32],
        config: PredictConfig,
    ) -> ParallelPredictResult<ParallelPredictOutput> {
        execute_parallel_predict(self, inputs, &config)
    }

    /// Output `index` read from a buffer filled by [`Self::predict_with_buffer`].
    pub fn get_output(&self, unified_computation_buffer: &[f32], index: usize) -> f32 {
        unified_computation_buffer[self.output_index_start + index]
    }

    /// Returns the size of the input layer.
    pub fn get_feature_size(&self) -> usize {
        self.feature_size
    }

    /// Returns the size of the output layer.
    pub fn get_output_size(&self) -> usize {
        self.computation_buffer_sizes[self.computation_buffer_sizes.len() - 1]
    }

    /// Returns the start index of the output layer in the computation buffer.
    pub fn get_output_index_start(&self) -> usize {
        self.output_index_start
    }

    /// Returns the computation buffer sizes.
    pub fn get_computation_buffer_sizes(&self) -> &[usize] {
        &self.computation_buffer_sizes
    }

    /// Returns the computation buffer indexes.
    pub fn get_computation_buffer_indexes(&self) -> &[usize] {
        &self.computation_buffer_indexes
    }

    /// Returns whether the model can benefit from parallel execution.
    pub fn is_parallelizable(&self) -> bool {
        self.parallel_graph.is_parallelizable
    }

    /// Returns a reference to the parallel execution graph.
    pub fn get_parallel_graph(&self) -> &ParallelExecutionGraph {
        &self.parallel_graph
    }
}

fn validate_stateless_header(info: &InstructionModelInfo) -> InstructionModelResult<()> {
    if let Some(version) = info
        .format_version
        .filter(|version| !(1..=2).contains(version))
    {
        return Err(InstructionModelError::UnsupportedFormatVersion { version });
    }
    if let Some((instruction_index, instruction)) = info
        .instructions
        .iter()
        .enumerate()
        .find(|(_, instruction)| instruction.is_stateful())
    {
        return Err(InstructionModelError::StatefulInstruction {
            instruction_index,
            instruction_type: instruction.type_name().to_string(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests;
