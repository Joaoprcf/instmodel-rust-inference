use super::validate_buffer_index;
use crate::errors::{InstructionModelError, InstructionModelResult};
use crate::instruction_model_info::{InstructionInfo, SequenceInfo};
use std::collections::HashMap;

fn fits(offset: usize, len: usize, size: usize) -> bool {
    offset.checked_add(len).is_some_and(|end| end <= size)
}

pub(crate) enum WeightsRef<'a> {
    Jagged(&'a [Vec<Vec<f32>>], &'a [Vec<f32>]),
    Shapes(&'a [[usize; 2]]),
}

/// Checks every buffer, weight, parameter, map and sequence-state reference of one instruction.
pub(crate) fn validate_instruction(
    instruction: &InstructionInfo,
    sizes: &[usize],
    weights: &[Vec<Vec<f32>>],
    bias: &[Vec<f32>],
    parameters: &[Vec<f32>],
    maps: &[HashMap<String, Vec<f32>>],
    sequence: Option<&SequenceInfo>,
) -> InstructionModelResult<()> {
    validate_instruction_ref(
        instruction,
        sizes,
        WeightsRef::Jagged(weights, bias),
        parameters,
        maps,
        sequence,
    )
}

pub(crate) fn validate_instruction_ref(
    instruction: &InstructionInfo,
    sizes: &[usize],
    weights: WeightsRef<'_>,
    parameters: &[Vec<f32>],
    maps: &[HashMap<String, Vec<f32>>],
    sequence: Option<&SequenceInfo>,
) -> InstructionModelResult<()> {
    for input in instruction.get_inputs() {
        validate_buffer_index("input", input, sizes.len())?;
    }
    validate_buffer_index("output", instruction.output(), sizes.len())?;

    let check_parameters = |index: usize, layer: usize| {
        let params = parameters
            .get(index)
            .ok_or(InstructionModelError::ParametersIndexOutOfBounds { index })?;
        if params.len() != sizes[layer] {
            return Err(InstructionModelError::ParametersSizeMismatch {
                index: layer,
                params_size: params.len(),
                layer_size: sizes[layer],
            });
        }
        Ok(())
    };

    match instruction {
        InstructionInfo::Dot(info) => {
            if info.input == info.output {
                return Err(InstructionModelError::SameInputOutputIndexes {
                    instruction_type: "DOT".to_string(),
                });
            }
            validate_dense(info.weights, info.input, info.output, sizes, weights)
        }
        InstructionInfo::Attention(info) => {
            if info.input == info.output {
                return Err(InstructionModelError::SameInputOutputIndexes {
                    instruction_type: "ATTENTION".to_string(),
                });
            }
            let (query_size, output_size) = (sizes[info.input], sizes[info.output]);
            if query_size != output_size {
                return Err(InstructionModelError::InputBufferSizeMismatch {
                    index: info.input,
                    actual_size: query_size,
                    expected_size: output_size,
                });
            }
            validate_dense(info.weights, info.key, info.output, sizes, weights)
        }
        InstructionInfo::Copy(info) => {
            let (data_size, output_size) = (sizes[info.input], sizes[info.output]);
            if !fits(info.internal_index, data_size, output_size) {
                return Err(InstructionModelError::InternalIndexOutOfBounds {
                    internal_index: info.internal_index,
                    data_size,
                    output_size,
                });
            }
            Ok(())
        }
        InstructionInfo::CopyMasked(info) => {
            if info.input == info.output {
                return Err(InstructionModelError::SameInputOutputIndexes {
                    instruction_type: "COPY_MASKED".to_string(),
                });
            }
            let (input_size, output_size) = (sizes[info.input], sizes[info.output]);
            if info.indexes.len() > output_size {
                return Err(InstructionModelError::TooManyInternalIndexes {
                    indexes_size: info.indexes.len(),
                    output_size,
                });
            }
            if let Some(&invalid_index) = info.indexes.iter().find(|&&i| i >= input_size) {
                return Err(InstructionModelError::InternalIndexOutOfInputBounds {
                    input_size,
                    invalid_index,
                });
            }
            Ok(())
        }
        InstructionInfo::ElemWiseAdd(info) => check_parameters(info.parameters, info.input),
        InstructionInfo::ElemWiseMul(info) => check_parameters(info.parameters, info.input),
        InstructionInfo::ClipElementwise(info) => [info.parameters_min, info.parameters_max]
            .into_iter()
            .flatten()
            .try_for_each(|index| check_parameters(index, info.input)),
        InstructionInfo::MapTransform(info) => {
            if info.map >= maps.len() {
                return Err(InstructionModelError::MapIndexOutOfBounds { index: info.map });
            }
            if info.internal_input_index >= sizes[info.input] {
                return Err(InstructionModelError::InternalInputIndexOutOfBounds {
                    index: info.internal_input_index,
                });
            }
            if !fits(info.internal_output_index, info.size, sizes[info.output]) {
                return Err(InstructionModelError::InternalOutputIndexOutOfBounds {
                    internal_output_index: info.internal_output_index,
                    data_size: info.size,
                    output_size: sizes[info.output],
                });
            }
            if info.size == 0 {
                return Err(InstructionModelError::InvalidMapSize);
            }
            if info.default_value.len() != info.size {
                return Err(InstructionModelError::DefaultValuesSizeMismatch {
                    default_size: info.default_value.len(),
                    data_size: info.size,
                });
            }
            if let Some(value) = maps[info.map].values().find(|row| row.len() != info.size) {
                return Err(InstructionModelError::MapValuesSizeMismatch {
                    map_value_size: value.len(),
                    data_size: info.size,
                });
            }
            if let Some(key) = maps[info.map]
                .keys()
                .find(|key| key.parse::<i32>().is_err())
            {
                return Err(InstructionModelError::InvalidMapKey {
                    map_index: info.map,
                    key: key.clone(),
                });
            }
            Ok(())
        }
        InstructionInfo::ElemWiseBuffersAdd(info) => {
            validate_same_sizes(&info.input, info.output, sizes)
        }
        InstructionInfo::ElemWiseBuffersMul(info) => {
            validate_same_sizes(&info.input, info.output, sizes)
        }
        InstructionInfo::MultiplyBufferHeads(info) => {
            validate_heads(&info.input, info.output, sizes)
        }
        InstructionInfo::AddBufferHeads(info) => validate_heads(&info.input, info.output, sizes),
        InstructionInfo::Activation(_) => Ok(()),
        InstructionInfo::ReduceSum(info) => {
            if sizes[info.output] != 1 {
                return Err(InstructionModelError::OutputBufferSizeMismatch {
                    index: info.output,
                    actual_size: sizes[info.output],
                    expected_size: 1,
                });
            }
            Ok(())
        }
        InstructionInfo::Embedding(info) => {
            let width = sizes[info.output];
            let bad_col = match weights {
                WeightsRef::Jagged(matrices, _) => matrices
                    .get(info.weights)
                    .ok_or(InstructionModelError::WeightsIndexOutOfBounds {
                        index: info.weights,
                    })?
                    .iter()
                    .find(|row| row.len() != width)
                    .map(Vec::len),
                WeightsRef::Shapes(shapes) => {
                    let &[rows, cols] = shapes.get(info.weights).ok_or(
                        InstructionModelError::WeightsIndexOutOfBounds {
                            index: info.weights,
                        },
                    )?;
                    (rows > 0 && cols != width).then_some(cols)
                }
            };
            if info.internal_input_index >= sizes[info.input] {
                return Err(InstructionModelError::InternalInputIndexOutOfBounds {
                    index: info.internal_input_index,
                });
            }
            if let Some(expected_size) = bad_col {
                return Err(InstructionModelError::OutputBufferSizeMismatch {
                    index: info.output,
                    actual_size: width,
                    expected_size,
                });
            }
            Ok(())
        }
        InstructionInfo::LayerNorm(info) => {
            let size = sizes[info.input];
            if sizes[info.output] != size {
                return Err(InstructionModelError::OutputBufferSizeMismatch {
                    index: info.output,
                    actual_size: sizes[info.output],
                    expected_size: size,
                });
            }
            if !(info.epsilon.is_finite() && info.epsilon >= 0.0) {
                return Err(InstructionModelError::InvalidEpsilon {
                    epsilon: info.epsilon,
                });
            }
            check_parameters(info.gain, info.input)?;
            check_parameters(info.bias, info.input)
        }
        InstructionInfo::SegmentFeatures(info) => {
            let sequence = sequence.ok_or_else(|| missing_state(instruction))?;
            if info.scanner >= sequence.scanners {
                return Err(InstructionModelError::ScannerIndexOutOfBounds {
                    index: info.scanner,
                });
            }
            if info.rows == 0 {
                return Err(InstructionModelError::InvalidSegmentRows);
            }
            if sizes[info.output] != 2 {
                return Err(InstructionModelError::OutputBufferSizeMismatch {
                    index: info.output,
                    actual_size: sizes[info.output],
                    expected_size: 2,
                });
            }
            Ok(())
        }
        InstructionInfo::CausalAttention(info) => {
            let sequence = sequence.ok_or_else(|| missing_state(instruction))?;
            if let Some(window) = info.window
                && !(1..=sequence.max_positions).contains(&window)
            {
                return Err(InstructionModelError::InvalidSequenceInfo {
                    reason: format!(
                        "slot {} window {window} outside 1..={}",
                        info.slot, sequence.max_positions
                    ),
                });
            }
            let slot = sequence
                .kv_slots
                .get(info.slot)
                .ok_or(InstructionModelError::KvSlotIndexOutOfBounds { index: info.slot })?;
            if (info.heads, info.kv_heads) != (slot.heads, slot.kv_heads) {
                return Err(InstructionModelError::AttentionHeadsMismatch {
                    slot: info.slot,
                    heads: info.heads,
                    kv_heads: info.kv_heads,
                    slot_heads: slot.heads,
                    slot_kv_heads: slot.kv_heads,
                });
            }
            // validate_sequence_info checked the full query, key and value width.
            let input_size = (slot.heads + 2 * slot.kv_heads) * slot.head_dim;
            let output_size = slot.heads * slot.head_dim;
            if sizes[info.input] != input_size {
                return Err(InstructionModelError::InputBufferSizeMismatch {
                    index: info.input,
                    actual_size: sizes[info.input],
                    expected_size: input_size,
                });
            }
            if sizes[info.output] != output_size {
                return Err(InstructionModelError::OutputBufferSizeMismatch {
                    index: info.output,
                    actual_size: sizes[info.output],
                    expected_size: output_size,
                });
            }
            Ok(())
        }
    }
}

fn missing_state(instruction: &InstructionInfo) -> InstructionModelError {
    InstructionModelError::MissingSequenceState {
        instruction_type: instruction.type_name().to_string(),
    }
}

fn validate_dense(
    slot: usize,
    input: usize,
    output: usize,
    sizes: &[usize],
    weights: WeightsRef<'_>,
) -> InstructionModelResult<()> {
    let (input_size, output_size) = (sizes[input], sizes[output]);
    let (rows, bias_size, bad_col) = match weights {
        WeightsRef::Jagged(matrices, biases) => {
            let (Some(m), Some(b)) = (matrices.get(slot), biases.get(slot)) else {
                return Err(InstructionModelError::WeightsIndexOutOfBounds { index: slot });
            };
            let bad = m.iter().find(|r| r.len() != input_size).map(Vec::len);
            (m.len(), b.len(), bad)
        }
        WeightsRef::Shapes(shapes) => {
            let &[r, c] = shapes
                .get(slot)
                .ok_or(InstructionModelError::WeightsIndexOutOfBounds { index: slot })?;
            (r, r, (c != input_size).then_some(c))
        }
    };
    if rows != output_size {
        return Err(InstructionModelError::WeightsRowSizeMismatch {
            weights_rows: rows,
            output_size,
        });
    }
    if bias_size != output_size {
        return Err(InstructionModelError::BiasOutputSizeMismatch {
            bias_index: slot,
            output_index: output,
            bias_size,
            output_size,
        });
    }
    if let Some(weights_columns) = bad_col {
        return Err(InstructionModelError::WeightsColumnSizeMismatch {
            input_index: input,
            weights_columns,
            input_size,
        });
    }
    Ok(())
}

fn validate_same_sizes(
    inputs: &[usize],
    output: usize,
    sizes: &[usize],
) -> InstructionModelResult<()> {
    if inputs.len() < 2 {
        return Err(InstructionModelError::InsufficientInputBuffers);
    }
    match inputs.iter().find(|&&i| sizes[i] != sizes[output]) {
        Some(&index) => Err(InstructionModelError::InputBufferSizeMismatch {
            index,
            actual_size: sizes[index],
            expected_size: sizes[output],
        }),
        None => Ok(()),
    }
}

fn validate_heads(inputs: &[usize], output: usize, sizes: &[usize]) -> InstructionModelResult<()> {
    let &[data, heads] = inputs else {
        return Err(InstructionModelError::InsufficientInputBuffers);
    };
    let (data_size, heads_size) = (sizes[data], sizes[heads]);
    if heads_size == 0 || !data_size.is_multiple_of(heads_size) {
        return Err(InstructionModelError::InvalidBufferHeadsSize {
            data_size,
            heads_size,
        });
    }
    if sizes[output] != data_size {
        return Err(InstructionModelError::InputBufferSizeMismatch {
            index: data,
            actual_size: data_size,
            expected_size: sizes[output],
        });
    }
    Ok(())
}
