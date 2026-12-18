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
    let Some(features) = &instruction_model_info.features else {
        return instruction_model_info
            .feature_size
            .ok_or(InstructionModelError::MissingFeatures);
    };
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
                if open == 0 || feature[..open].contains(']') || number.contains(['[', ']']) {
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
    validate_declared_feature_size(instruction_model_info.feature_size, total_size)?;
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
    if info.features.is_none() && info.feature_size.is_none() {
        return Err(InstructionModelError::MissingFeatures);
    }
    if info.computation_buffer_sizes.is_empty() {
        return Err(InstructionModelError::NoLayersProvided);
    }
    if info.bias.len() != info.weights.len() {
        return Err(InstructionModelError::BiasWeightsMismatch);
    }
    if info.instructions.is_empty() {
        return Err(InstructionModelError::NoInstructionsProvided);
    }
    if info.bias.len() > info.instructions.len() {
        return Err(InstructionModelError::TooManyWeightsForInstructions);
    }

    let mut calculated_size = 0;
    for (i, (bias_vec, weights)) in info.bias.iter().zip(&info.weights).enumerate() {
        if bias_vec.len() != weights.len() {
            return Err(InstructionModelError::BiasWeightsSizeMismatch {
                index: i,
                bias_size: bias_vec.len(),
                weights_size: weights.len(),
            });
        }
        calculated_size += bias_vec.len() + weights.iter().map(Vec::len).sum::<usize>();
    }
    if calculated_size > MAX_WEIGHT_SIZE {
        return Err(InstructionModelError::WeightSizeExceedsLimit {
            actual: calculated_size,
            max: MAX_WEIGHT_SIZE,
        });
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
    computation_buffer_indexes.push(0);
    let mut index = computation_buffer_sizes[0];

    for &computation_buffer_size in computation_buffer_sizes.iter().skip(1) {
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
pub(crate) use instruction::validate_instruction;

/// Largest key/value cache, in f32 values per state (1 GiB).
pub(crate) const MAX_KV_CACHE_VALUES: usize = 1 << 28;

/// Checks the `sequence` block against the buffer layout: the token buffer has size 1,
/// the logits buffer one entry per vocabulary token, and the caches fit in memory.
pub(crate) fn validate_sequence_info(
    sequence: &SequenceInfo,
    sizes: &[usize],
) -> InstructionModelResult<()> {
    let invalid = |reason: String| Err(InstructionModelError::InvalidSequenceInfo { reason });
    if sizes.first() != Some(&1) {
        return invalid("buffer 0 must have size 1 (the token id)".to_string());
    }
    let logits = sizes[sizes.len() - 1];
    if sequence.vocabulary.len() != logits {
        return invalid(format!(
            "vocabulary has {} tokens but the logits buffer has {logits} values",
            sequence.vocabulary.len()
        ));
    }
    if sequence.max_positions == 0 || sequence.max_positions >= u32::MAX as usize {
        return invalid(format!(
            "max_positions must be in [1, {}), got {}",
            u32::MAX,
            sequence.max_positions
        ));
    }
    let mut cache_values = 0usize;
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
        let values = slot
            .heads
            .checked_add(slot.kv_heads.saturating_mul(2))
            .and_then(|width| width.checked_mul(slot.head_dim))
            .and_then(|_| slot.kv_heads.checked_mul(slot.head_dim))
            .and_then(|row| row.checked_mul(2 * sequence.max_positions))
            .filter(|&values| values <= MAX_KV_CACHE_VALUES);
        cache_values = match values.and_then(|v| cache_values.checked_add(v)) {
            Some(total) if total <= MAX_KV_CACHE_VALUES => total,
            _ => {
                return invalid(format!(
                    "key/value caches exceed {MAX_KV_CACHE_VALUES} values per state"
                ));
            }
        };
    }
    Ok(())
}

#[cfg(test)]
mod tests;
