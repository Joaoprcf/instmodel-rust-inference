use super::{SEQUENCE_VALIDATION_TOLERANCE, SequenceModel};
use crate::errors::{InstructionModelError as Error, InstructionModelResult as Result};
use crate::instruction_model_info::{ValidationFeatureSequence, ValidationSequence};
use crate::sequence::first_max;

impl SequenceModel {
    pub(super) fn replay(
        &self,
        tokens: &[ValidationSequence],
        features: &[ValidationFeatureSequence],
    ) -> Result<()> {
        let predict_tokens = self
            .config()
            .get("output_size")
            .is_none_or(serde_json::Value::is_null);
        for (index, case) in tokens.iter().enumerate() {
            self.check_shape(index, case.tokens.len(), &case.logits)?;
            let mut state = self.new_state();
            for (position, (&id, expected)) in case.tokens.iter().zip(&case.logits).enumerate() {
                let row = self.step(&mut state, id)?;
                compare(index, position, row, expected, predict_tokens)?;
            }
        }
        for (index, case) in features.iter().enumerate() {
            self.check_shape(index, case.features.len(), &case.outputs)?;
            let mut state = self.new_state();
            for (position, (input, expected)) in case.features.iter().zip(&case.outputs).enumerate()
            {
                let row = self.step_features(&mut state, input)?;
                compare(index, position, row, expected, false)?;
            }
        }
        Ok(())
    }

    fn check_shape(&self, sequence: usize, count: usize, outputs: &[Vec<f32>]) -> Result<()> {
        let malformed = |reason| Error::ValidationSequenceShape { sequence, reason };
        if count == 0 || count != outputs.len() {
            return Err(malformed(format!(
                "expected nonempty paired rows, got {count} inputs and {} outputs",
                outputs.len()
            )));
        }
        if !self.rolling() && count > self.max_positions() {
            return Err(malformed(format!(
                "{count} inputs exceed max_positions {}",
                self.max_positions()
            )));
        }
        if let Some((index, row)) = outputs
            .iter()
            .enumerate()
            .find(|(_, r)| r.len() != self.output_size())
        {
            return Err(malformed(format!(
                "output row {index} has {} entries, expected {}",
                row.len(),
                self.output_size()
            )));
        }
        Ok(())
    }
}

fn compare(
    sequence: usize,
    position: usize,
    actual: &[f32],
    expected: &[f32],
    predict_tokens: bool,
) -> Result<()> {
    let max_error = actual
        .iter()
        .zip(expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, |worst, error| {
            if error.is_finite() {
                worst.max(error)
            } else {
                f32::INFINITY
            }
        });
    let argmax = |row: &[f32]| first_max(row.iter().copied().enumerate()).unwrap_or_default();
    let (computed_argmax, expected_argmax) = (argmax(actual), argmax(expected));
    if max_error > SEQUENCE_VALIDATION_TOLERANCE
        || (predict_tokens && computed_argmax != expected_argmax)
    {
        return Err(Error::SequenceValidationMismatch {
            sequence,
            position,
            max_error,
            computed_argmax,
            expected_argmax,
        });
    }
    Ok(())
}
