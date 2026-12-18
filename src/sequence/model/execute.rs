use super::SequenceModel;
use crate::errors::{InstructionModelError as Error, InstructionModelResult as Result};
use crate::sequence::SequenceState;

enum Inputs<'a> {
    Tokens(&'a [u32]),
    Features(&'a [f32]),
}

enum Readout<'a> {
    Step,
    Feed,
    Rows(&'a mut [f32]),
    Final,
}

impl SequenceModel {
    /// Consumes one token and borrows its output row. Errors leave the stream unchanged.
    pub fn step<'s>(&self, state: &'s mut SequenceState, token: u32) -> Result<&'s [f32]> {
        self.execute(state, Inputs::Tokens(&[token]), Readout::Step)?;
        Ok(&state.buffer[self.output.clone()])
    }

    /// Consumes one continuous feature vector and borrows its output row.
    pub fn step_features<'s>(
        &self,
        state: &'s mut SequenceState,
        features: &[f32],
    ) -> Result<&'s [f32]> {
        self.execute(state, Inputs::Features(features), Readout::Step)?;
        Ok(&state.buffer[self.output.clone()])
    }

    /// Advances a token prefix, skipping computation that cannot affect the next step.
    pub fn feed(&self, state: &mut SequenceState, tokens: &[u32]) -> Result<()> {
        self.execute(state, Inputs::Tokens(tokens), Readout::Feed)
    }

    /// Advances complete, consecutive feature rows without computing their readouts.
    pub fn feed_features(&self, state: &mut SequenceState, features: &[f32]) -> Result<()> {
        self.execute(state, Inputs::Features(features), Readout::Feed)
    }

    /// Writes consecutive readout rows, one per token, to a caller-sized output slice.
    pub fn run(&self, state: &mut SequenceState, tokens: &[u32], output: &mut [f32]) -> Result<()> {
        self.execute(state, Inputs::Tokens(tokens), Readout::Rows(output))
    }

    /// Consumes row-major features. On error the stream is unchanged and output may be partial.
    pub fn run_features(
        &self,
        state: &mut SequenceState,
        features: &[f32],
        output: &mut [f32],
    ) -> Result<()> {
        self.execute(state, Inputs::Features(features), Readout::Rows(output))
    }

    /// Resets `state`, feeds prefix tokens, and borrows the final token's output without allocating.
    pub fn predict_tokens<'s>(
        &self,
        state: &'s mut SequenceState,
        tokens: &[u32],
    ) -> Result<&'s [f32]> {
        self.execute(state, Inputs::Tokens(tokens), Readout::Final)?;
        Ok(&state.buffer[self.output.clone()])
    }

    /// Resets `state`, feeds prefix feature rows, and borrows the final row's output without allocating.
    pub fn predict_features<'s>(
        &self,
        state: &'s mut SequenceState,
        features: &[f32],
    ) -> Result<&'s [f32]> {
        self.execute(state, Inputs::Features(features), Readout::Final)?;
        Ok(&state.buffer[self.output.clone()])
    }

    fn validate_rows(&self, inputs: &Inputs<'_>, single: bool) -> Result<usize> {
        match (self.input_size(), inputs) {
            (None, Inputs::Tokens(tokens)) => {
                if let Some(&token) = tokens.iter().find(|&&id| id as usize >= self.vocab_size()) {
                    return Err(Error::TokenOutOfVocabulary {
                        token,
                        vocab_size: self.vocab_size(),
                    });
                }
                Ok(tokens.len())
            }
            (Some(width), Inputs::Features(rows)) => {
                if !rows.len().is_multiple_of(width) || (single && rows.len() != width) {
                    return Err(Error::SequenceInputSize {
                        expected: width,
                        provided: rows.len(),
                    });
                }
                if let Some(index) = rows.iter().position(|v| !v.is_finite()) {
                    return Err(Error::NonFiniteSequenceInput { index });
                }
                Ok(rows.len() / width)
            }
            (Some(_), _) => Err(Error::SequenceInputMode {
                expected: "features",
                provided: "tokens",
            }),
            (None, _) => Err(Error::SequenceInputMode {
                expected: "tokens",
                provided: "features",
            }),
        }
    }

    fn execute(
        &self,
        state: &mut SequenceState,
        inputs: Inputs<'_>,
        mut readout: Readout<'_>,
    ) -> Result<()> {
        if state.fingerprint != self.fingerprint {
            return Err(Error::SequenceStateModelMismatch {
                expected: self.fingerprint,
                found: state.fingerprint,
            });
        }
        let count = self.validate_rows(&inputs, matches!(readout, Readout::Step))?;
        let is_final = matches!(readout, Readout::Final);
        let width = self.input_size().unwrap_or(1);
        if is_final && count == 0 {
            return Err(Error::SequenceInputSize {
                expected: width,
                provided: 0,
            });
        }
        let saved = state.position();
        let start = if is_final { 0 } else { saved };
        let end = start
            .checked_add(count)
            .filter(|&end| self.rolling() || end <= self.max_positions())
            .ok_or(Error::SequenceFull {
                max_positions: self.max_positions(),
            })?;
        let output_size = self.output_size();
        if let Readout::Rows(out) = &readout
            && count.checked_mul(output_size) != Some(out.len())
        {
            return Err(Error::SequenceOutputSize {
                rows: count,
                width: output_size,
                provided: out.len(),
            });
        }
        if count == 0 {
            return Ok(());
        }

        let backup =
            state.rollback.is_some() && ((is_final && saved > 0) || state.step.evicted_at(end));
        if backup && let Some(scratch) = state.rollback.as_mut() {
            state.step.save_into(scratch);
        }
        if is_final {
            state.reset();
        }
        for row in 0..count {
            let feed = match readout {
                Readout::Feed => true,
                Readout::Final => row + 1 < count,
                Readout::Step | Readout::Rows(_) => false,
            };
            let buffer = &mut state.buffer;
            self.scratch.initialize(buffer);
            match inputs {
                Inputs::Tokens(tokens) => buffer[0] = tokens[row] as f32,
                Inputs::Features(rows) => {
                    buffer[..width].copy_from_slice(&rows[row * width..(row + 1) * width])
                }
            }
            if let Err(error) = self.advance(state, feed) {
                if backup && let Some(scratch) = state.rollback.as_mut() {
                    std::mem::swap(&mut state.step, scratch);
                } else if saved == 0 {
                    state.reset();
                } else {
                    state.step.position = saved;
                }
                return Err(error);
            }
            if let Readout::Rows(out) = &mut readout {
                out[row * output_size..(row + 1) * output_size]
                    .copy_from_slice(&state.buffer[self.output.clone()]);
            }
        }
        Ok(())
    }

    fn advance(&self, state: &mut SequenceState, feed: bool) -> Result<()> {
        let buffer = state.buffer.as_mut_slice();
        let instructions = if feed {
            &self.instructions[..self.feed_prefix]
        } else {
            &self.instructions
        };
        for instruction in instructions {
            instruction.apply_with_state(buffer, &mut state.step)?;
        }
        if feed && let Some(tail) = &self.feed_tail {
            if let Some((input_ptr, dense)) = &tail.kv_dot {
                dense.forward(buffer, *input_ptr, tail.kv_ptr);
            }
            let cache = state
                .step
                .slots
                .get_mut(tail.slot)
                .filter(|cache| cache.row == tail.row)
                .ok_or(Error::KvSlotIndexOutOfBounds { index: tail.slot })?;
            let kv = &buffer[tail.kv_ptr..tail.kv_ptr + 2 * tail.row];
            cache.write(state.step.position, state.step.rolling, kv)?;
        }
        // The entire batch's end was checked before the first cache write.
        state.step.position += 1;
        Ok(())
    }
}
