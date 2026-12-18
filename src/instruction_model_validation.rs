//! Construction-time validation for [`crate::InstructionModel`] and the GPU serializer.

use crate::errors::{
    BufferIndexOutOfBoundsError, ComputationBufferSizeExceedsLimitError, FeatureSizeMismatchError,
    InstructionModelError, InstructionModelResult, InvalidFeatureSizeError,
    ValidationInputOutputMismatchError,
};
use crate::instruction_model_info::{InstructionModelInfo, SequenceInfo, ValidationData};

pub(crate) const MAX_COMPUTATION_BUFFER_SIZE: usize = 1_000_000;
pub(crate) const MAX_WEIGHT_SIZE: usize = 10_000_000;

/// Total feature count from `features` (`name` = 1, `name[n]` = n) or `feature_size`.
pub(crate) fn calculate_feature_size(
    instruction_model_info: &InstructionModelInfo,
) -> InstructionModelResult<usize> {
    let Some(features) = instruction_model_info
        .features
        .as_ref()
        .filter(|names| !names.is_empty())
    else {
        return instruction_model_info
            .feature_size
            .ok_or(InstructionModelError::MissingFeatures);
    };
    let total_size = feature_width(features)?;
    validate_declared_feature_size(instruction_model_info.feature_size, total_size)?;
    Ok(total_size)
}

pub(crate) fn feature_width(features: &[String]) -> InstructionModelResult<usize> {
    let mut total_size = 0usize;
    for feature in features {
        let invalid = || InstructionModelError::InvalidFeatureFormat {
            feature: feature.clone(),
        };
        let count = match feature.find('[') {
            None if feature.contains(']') => return Err(invalid()),
            None => 1,
            Some(open) => {
                let number = feature[open + 1..].strip_suffix(']').ok_or_else(invalid)?;
                if open == 0
                    || feature[..open].contains(']')
                    || !number.bytes().all(|b| b.is_ascii_digit())
                {
                    return Err(invalid());
                }
                match number.parse::<usize>() {
                    Ok(n) if n > 0 => n,
                    _ => return Err(invalid()),
                }
            }
        };
        total_size = total_size.checked_add(count).ok_or_else(invalid)?;
    }
    Ok(total_size)
}

/// Validates that the feature size exactly fills one or more leading buffers.
pub(crate) fn validate_feature_size(
    feature_size: usize,
    buffer_sizes: &[usize],
) -> std::result::Result<(), InvalidFeatureSizeError> {
    let mut accumulated = 0usize;
    let mut accumulated_capacities = Vec::new();

    for &capacity in buffer_sizes {
        accumulated = accumulated.saturating_add(capacity);
        accumulated_capacities.push(accumulated);
        match accumulated.cmp(&feature_size) {
            std::cmp::Ordering::Equal => return Ok(()),
            std::cmp::Ordering::Greater => break,
            std::cmp::Ordering::Less => {}
        }
    }

    Err(InvalidFeatureSizeError {
        expected: feature_size,
        actual: accumulated,
        capacities: accumulated_capacities,
    })
}

/// Model-level checks that do not depend on individual instructions; returns the feature size.
pub(crate) fn validate_inputs(
    instruction_model_info: &InstructionModelInfo,
) -> InstructionModelResult<usize> {
    let info = instruction_model_info;
    validate_header_and_layers(info)?;
    if info.bias.len() != info.weights.len() {
        return Err(InstructionModelError::BiasWeightsMismatch);
    }
    if info.instructions.is_empty() {
        return Err(InstructionModelError::NoInstructionsProvided);
    }
    if info.bias.len() > info.instructions.len() {
        return Err(InstructionModelError::TooManyWeightsForInstructions);
    }

    let mut calculated_size = 0usize;
    for (i, (bias_vec, weights)) in info.bias.iter().zip(&info.weights).enumerate() {
        if bias_vec.len() != weights.len() {
            return Err(InstructionModelError::BiasWeightsSizeMismatch {
                index: i,
                bias_size: bias_vec.len(),
                weights_size: weights.len(),
            });
        }
        calculated_size = calculated_size
            .saturating_add(bias_vec.len())
            .saturating_add(weights.iter().map(Vec::len).sum::<usize>());
    }
    validate_topology_tail(info, calculated_size)
}

/// Model-level checks for flat-θ construction (weights/bias come from `theta` and `layout`).
pub(crate) fn validate_topology_inputs(
    info: &InstructionModelInfo,
    slot_count: usize,
    weight_values: usize,
) -> InstructionModelResult<usize> {
    validate_header_and_layers(info)?;
    if info.instructions.is_empty() {
        return Err(InstructionModelError::NoInstructionsProvided);
    }
    if slot_count > info.instructions.len() {
        return Err(InstructionModelError::TooManyWeightsForInstructions);
    }
    validate_topology_tail(info, weight_values)
}

fn validate_header_and_layers(info: &InstructionModelInfo) -> InstructionModelResult<()> {
    if info.features.is_none() && info.feature_size.is_none() {
        return Err(InstructionModelError::MissingFeatures);
    }
    if info.computation_buffer_sizes.is_empty() {
        return Err(InstructionModelError::NoLayersProvided);
    }
    if info.computation_buffer_sizes.first() == Some(&0) {
        return Err(InstructionModelError::InvalidLayerSize);
    }
    Ok(())
}

fn validate_topology_tail(
    info: &InstructionModelInfo,
    weight_values: usize,
) -> InstructionModelResult<usize> {
    if weight_values > MAX_WEIGHT_SIZE {
        return Err(InstructionModelError::WeightSizeExceedsLimit {
            actual: weight_values,
            max: MAX_WEIGHT_SIZE,
        });
    }

    if let Some(slices) = &info.output_slices {
        let width = *info
            .computation_buffer_sizes
            .last()
            .ok_or(InstructionModelError::NoLayersProvided)?;
        for (name, &[offset, length]) in slices {
            if name.is_empty()
                || length == 0
                || offset.checked_add(length).is_none_or(|end| end > width)
            {
                return Err(InstructionModelError::InvalidOutputSlice {
                    name: name.clone(),
                    offset,
                    length,
                    width,
                });
            }
        }
    }
    let feature_size = calculate_feature_size(info)?;
    validate_feature_size(feature_size, &info.computation_buffer_sizes)?;
    validate_validation_data_lengths(info.validation_data.as_ref())?;
    Ok(feature_size)
}

pub(crate) fn validate_required_memory(
    output_index_end: usize,
) -> std::result::Result<(), ComputationBufferSizeExceedsLimitError> {
    if output_index_end > MAX_COMPUTATION_BUFFER_SIZE {
        return Err(ComputationBufferSizeExceedsLimitError {
            actual: output_index_end,
            max: MAX_COMPUTATION_BUFFER_SIZE,
        });
    }
    Ok(())
}

pub(crate) fn validate_declared_feature_size(
    declared: Option<usize>,
    computed: usize,
) -> std::result::Result<(), FeatureSizeMismatchError> {
    if let Some(expected) = declared.filter(|&fs| fs != computed) {
        return Err(FeatureSizeMismatchError {
            expected,
            actual: computed,
        });
    }
    Ok(())
}

pub(crate) fn validate_validation_data_lengths(
    validation_data: Option<&ValidationData>,
) -> std::result::Result<(), ValidationInputOutputMismatchError> {
    if validation_data.is_some_and(|vd| vd.inputs.len() != vd.expected_outputs.len()) {
        return Err(ValidationInputOutputMismatchError);
    }
    Ok(())
}

/// Fills `computation_buffer_indexes` with each buffer's start offset and returns the
/// total size. Saturates on overflow so the caller's size limit rejects it.
pub(crate) fn calculate_computation_buffer_indexes(
    computation_buffer_sizes: &[usize],
    computation_buffer_indexes: &mut Vec<usize>,
) -> InstructionModelResult<usize> {
    let mut index = 0usize;

    for &computation_buffer_size in computation_buffer_sizes {
        if computation_buffer_size == 0 {
            return Err(InstructionModelError::InvalidLayerSize);
        }
        computation_buffer_indexes.push(index);
        index = index.saturating_add(computation_buffer_size);
    }

    if index == 0 {
        return Err(InstructionModelError::InvalidUnifiedBufferSize);
    }

    Ok(index)
}

pub(crate) fn validate_buffer_index(
    label: &str,
    buffer_index: usize,
    max_size: usize,
) -> std::result::Result<(), BufferIndexOutOfBoundsError> {
    if buffer_index >= max_size {
        return Err(BufferIndexOutOfBoundsError {
            label: label.to_string(),
            index: buffer_index,
        });
    }
    Ok(())
}

mod instruction;
pub(crate) use instruction::{WeightsRef, validate_instruction, validate_instruction_ref};

/// Largest key/value cache, in f32 values per state (1 GiB).
pub(crate) const MAX_KV_CACHE_VALUES: usize = 1 << 28;

pub(crate) fn validate_sequence_info(
    sequence: &SequenceInfo,
    sizes: &[usize],
    feature_size: usize,
) -> InstructionModelResult<()> {
    let invalid = |reason: String| Err(InstructionModelError::InvalidSequenceInfo { reason });
    let width = sequence.input_size.unwrap_or(1);
    if width == 0 || sizes.first() != Some(&width) || feature_size != width {
        return invalid(format!(
            "input width {width}, buffer 0 {:?}, feature_size {feature_size}",
            sizes.first()
        ));
    }
    let outputs = *sizes
        .last()
        .ok_or(InstructionModelError::NoLayersProvided)?;
    if let Some(names) = &sequence.output_names
        && names.len() != outputs
    {
        return invalid(format!(
            "{} output names for {outputs} outputs",
            names.len()
        ));
    }
    let output_size = sequence.config.get("output_size").filter(|v| !v.is_null());
    if sequence.input_size.is_some() {
        if !sequence.vocabulary.is_empty() || sequence.scanners != 0 {
            return invalid("continuous input cannot use a vocabulary or token scanners".into());
        }
    } else if sequence.vocabulary.is_empty()
        || sequence.vocabulary.len() > MAX_COMPUTATION_BUFFER_SIZE
        || (output_size.is_none()
            && sequence.output_names.is_none()
            && sequence.vocabulary.len() != outputs)
    {
        return invalid(format!(
            "vocabulary has {} tokens for {outputs} outputs",
            sequence.vocabulary.len()
        ));
    }
    if let Some(declared) = output_size
        && declared.as_u64() != Some(outputs as u64)
    {
        return invalid(format!(
            "config.output_size {declared} disagrees with {outputs} outputs"
        ));
    }
    if sequence.max_positions == 0 || sequence.max_positions >= u32::MAX as usize {
        return invalid(format!(
            "max_positions must be in [1, {}), got {}",
            u32::MAX,
            sequence.max_positions
        ));
    }
    for (index, slot) in sequence.kv_slots.iter().enumerate() {
        if slot.heads == 0
            || slot.kv_heads == 0
            || slot.head_dim == 0
            || !slot.heads.is_multiple_of(slot.kv_heads)
        {
            return invalid(format!(
                "kv slot {index} needs heads, kv_heads and head_dim >= 1 with kv_heads dividing heads, got {slot:?}"
            ));
        }
        if slot
            .kv_heads
            .checked_mul(2)
            .and_then(|kv| slot.heads.checked_add(kv))
            .and_then(|heads| heads.checked_mul(slot.head_dim))
            .is_none()
        {
            return invalid(format!("attention dimensions overflow for slot {index}"));
        }
    }
    Ok(())
}

pub(crate) fn validate_cache(
    sequence: &SequenceInfo,
    windows: &[usize],
    backup: bool,
) -> InstructionModelResult<()> {
    let scanner_values = sequence
        .max_positions
        .saturating_add(1)
        .saturating_mul(sequence.scanners)
        .saturating_mul(3);
    let scores = windows.iter().copied().max().unwrap_or_default();
    let mut values = scanner_values.saturating_add(scores);
    for (slot, &window) in sequence.kv_slots.iter().zip(windows) {
        let capacity = if sequence.rolling {
            window
        } else {
            sequence.max_positions
        };
        let row = slot.kv_heads * slot.head_dim;
        values = values.saturating_add(row.saturating_mul(capacity).saturating_mul(2));
    }
    if backup {
        values = values.saturating_mul(2);
    }
    if values > MAX_KV_CACHE_VALUES {
        return Err(InstructionModelError::InvalidSequenceInfo {
            reason: format!("state requires {values} values, maximum {MAX_KV_CACHE_VALUES}"),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests;
