use crate::errors::{InstructionModelError, InstructionModelResult};
use crate::instruction_model_info::{InstructionInfo, InstructionModelInfo};
use crate::instruction_model_validation as validation;
use crate::params::ParamLayout;

/// Derives `ParamLayout` from template weights or infers dense slot shapes from a weightless topology.
pub(crate) fn infer_layout(info: &InstructionModelInfo) -> InstructionModelResult<ParamLayout> {
    if !info.weights.is_empty() || !info.bias.is_empty() {
        return ParamLayout::from_info(info);
    }
    let sizes = &info.computation_buffer_sizes;
    let mut shapes: Vec<Option<[usize; 2]>> = Vec::new();
    let mut record = |slot: usize, rows: usize, cols: usize, input_index: usize| {
        if slot >= info.instructions.len() {
            return Err(InstructionModelError::TooManyWeightsForInstructions);
        }
        if slot >= shapes.len() {
            shapes.resize(slot + 1, None);
        }
        match shapes[slot] {
            None => shapes[slot] = Some([rows, cols]),
            Some([prev_rows, _]) if prev_rows != rows => {
                return Err(InstructionModelError::WeightsRowSizeMismatch {
                    weights_rows: prev_rows,
                    output_size: rows,
                });
            }
            Some([_, prev_cols]) if prev_cols != cols => {
                return Err(InstructionModelError::WeightsColumnSizeMismatch {
                    input_index,
                    weights_columns: prev_cols,
                    input_size: cols,
                });
            }
            Some(_) => {}
        }
        Ok(())
    };
    let mut embedding_slots = Vec::new();
    for inst in &info.instructions {
        for input in inst.get_inputs() {
            validation::validate_buffer_index("input", input, sizes.len())?;
        }
        validation::validate_buffer_index("output", inst.output(), sizes.len())?;
        match inst {
            InstructionInfo::Dot(d) => record(d.weights, sizes[d.output], sizes[d.input], d.input)?,
            InstructionInfo::Attention(a) => {
                record(a.weights, sizes[a.output], sizes[a.key], a.key)?
            }
            InstructionInfo::Embedding(e) => embedding_slots.push(e.weights),
            _ => {}
        }
    }
    for slot in embedding_slots {
        if shapes.get(slot).and_then(|s| *s).is_none() {
            return Err(InstructionModelError::ThetaUnsupported {
                reason: format!(
                    "weight slot {slot} is used only by EMBEDDING; provide template weights for row count"
                ),
            });
        }
    }
    let mut resolved = Vec::with_capacity(shapes.len());
    let mut total = 0usize;
    for (index, shape) in shapes.into_iter().enumerate() {
        let [rows, cols] = shape.ok_or(InstructionModelError::UnusedWeights { index })?;
        let slot_vals = rows
            .checked_mul(cols)
            .and_then(|w| w.checked_add(rows))
            .ok_or(InstructionModelError::WeightSizeExceedsLimit {
                actual: usize::MAX,
                max: validation::MAX_WEIGHT_SIZE,
            })?;
        total = total.saturating_add(slot_vals);
        resolved.push([rows, cols]);
    }
    if total > validation::MAX_WEIGHT_SIZE {
        return Err(InstructionModelError::WeightSizeExceedsLimit {
            actual: total,
            max: validation::MAX_WEIGHT_SIZE,
        });
    }
    Ok(ParamLayout::from_shapes(&resolved))
}
