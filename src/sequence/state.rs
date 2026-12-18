use crate::errors::InstructionModelError;

mod cache;
pub use cache::StepState;

/// One feature scanner after some number of tokens.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ScannerState {
    pub(crate) prev_member: bool,
    pub(crate) prev_run: bool,
    pub(crate) ordinal: u32,
    pub(crate) index: u32,
}

/// The caller-owned state of one sequence for a [`crate::SequenceModel`].
///
/// Rolling attention slots retain only their active windows. A reset invalidates all
/// retained rows. Steps use preallocated storage and clones have independent histories.
#[derive(Debug, Clone)]
pub struct SequenceState {
    pub(crate) fingerprint: u64,
    pub(crate) buffer: Vec<f32>,
    pub(crate) step: StepState,
    pub(crate) rollback: Option<Box<StepState>>,
}

const MAGIC: &[u8; 4] = b"IMSQ";
const LAYOUT_VERSION: u32 = 1;
const HEADER_LEN: usize = 4 + 4 + 8 + 8 + 4 + 4;
const SCANNER_ENTRY_LEN: usize = 1 + 4 + 4;

impl SequenceState {
    /// Absolute position, including inputs evicted from rolling caches.
    pub fn position(&self) -> usize {
        self.step.position
    }

    /// Maximum retained context. Rolling streams may continue beyond it.
    pub fn max_positions(&self) -> usize {
        self.step.max_positions()
    }

    /// Rewinds to a prefix. After eviction a rolling stream can only reset or stay put.
    pub fn truncate(&mut self, position: usize) -> Result<(), InstructionModelError> {
        if position > self.step.position {
            return Err(InstructionModelError::TruncatePastPosition {
                requested: position,
                position: self.step.position,
            });
        }
        if position == 0 {
            self.reset();
        } else if position < self.position() && self.step.evicted_at(self.position()) {
            return Err(InstructionModelError::SequenceHistoryEvicted {
                requested: position,
                position: self.position(),
            });
        } else {
            self.step.position = position;
        }
        Ok(())
    }

    /// Forgets every token, as a new state would.
    pub fn reset(&mut self) {
        self.step.position = 0;
        for history in &mut self.step.scanners {
            history[0] = ScannerState::default();
        }
    }

    /// Serializes the used part of the state (layout version 1, little-endian).
    ///
    /// The header stores the absolute position. Each slot stores its retained rows in
    /// physical order. Restore with [`crate::SequenceModel::state_from_bytes`].
    pub fn to_bytes(&self) -> Vec<u8> {
        let position = self.step.position;
        let cached: usize = self
            .step
            .slots
            .iter()
            .map(|cache| cache.used(position))
            .sum();
        let last = position.min(self.max_positions());
        let mut bytes = Vec::with_capacity(
            HEADER_LEN + 2 * 4 * cached + self.step.scanners.len() * (last + 1) * SCANNER_ENTRY_LEN,
        );
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&LAYOUT_VERSION.to_le_bytes());
        bytes.extend_from_slice(&self.fingerprint.to_le_bytes());
        bytes.extend_from_slice(&(position as u64).to_le_bytes());
        bytes.extend_from_slice(&(self.step.slots.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&(self.step.scanners.len() as u32).to_le_bytes());
        for cache in &self.step.slots {
            for values in [&cache.keys, &cache.values] {
                for value in &values[..cache.used(position)] {
                    bytes.extend_from_slice(&value.to_le_bytes());
                }
            }
        }
        for history in &self.step.scanners {
            for entry in &history[..=last] {
                bytes.push(u8::from(entry.prev_member) | (u8::from(entry.prev_run) << 1));
                bytes.extend_from_slice(&entry.ordinal.to_le_bytes());
                bytes.extend_from_slice(&entry.index.to_le_bytes());
            }
        }
        bytes
    }

    /// Fills `self`, a fresh state of the model with `fingerprint`, from [`Self::to_bytes`].
    pub(crate) fn restore(&mut self, bytes: &[u8]) -> Result<(), InstructionModelError> {
        let invalid = |reason: &str| InstructionModelError::InvalidSequenceState {
            reason: reason.to_string(),
        };
        let mut reader = Reader { bytes };
        if reader.take(4)? != MAGIC {
            return Err(invalid("missing IMSQ header"));
        }
        let version = reader.u32()?;
        if version != LAYOUT_VERSION {
            return Err(InstructionModelError::InvalidSequenceState {
                reason: format!("layout version {version} is not {LAYOUT_VERSION}"),
            });
        }
        let fingerprint = reader.u64()?;
        if fingerprint != self.fingerprint {
            return Err(InstructionModelError::SequenceStateModelMismatch {
                expected: self.fingerprint,
                found: fingerprint,
            });
        }
        let position = usize::try_from(reader.u64()?)
            .ok()
            .filter(|&position| self.step.rolling || position <= self.step.max_positions())
            .ok_or_else(|| invalid("position exceeds max_positions"))?;
        if reader.u32()? as usize != self.step.slots.len()
            || reader.u32()? as usize != self.step.scanners.len()
        {
            return Err(invalid("slot or scanner count differs from the model"));
        }
        let last = position.min(self.max_positions());
        for cache in &mut self.step.slots {
            let used = cache.used(position);
            for values in [&mut cache.keys, &mut cache.values] {
                let raw = reader.take(4 * used)?;
                for (value, chunk) in values.iter_mut().zip(raw.as_chunks::<4>().0) {
                    *value = f32::from_le_bytes(*chunk);
                }
            }
        }
        for history in &mut self.step.scanners {
            for entry in &mut history[..=last] {
                let flags = reader.take(1)?[0];
                if flags > 0b11 {
                    return Err(invalid("unknown scanner flags"));
                }
                *entry = ScannerState {
                    prev_member: flags & 1 != 0,
                    prev_run: flags & 2 != 0,
                    ordinal: reader.u32()?,
                    index: reader.u32()?,
                };
            }
        }
        if !reader.bytes.is_empty() {
            return Err(invalid("trailing bytes"));
        }
        self.step.position = position;
        Ok(())
    }
}

/// Little-endian reader that fails with a typed error on truncated input.
struct Reader<'a> {
    bytes: &'a [u8],
}

impl<'a> Reader<'a> {
    fn take(&mut self, len: usize) -> Result<&'a [u8], InstructionModelError> {
        if len > self.bytes.len() {
            return Err(InstructionModelError::InvalidSequenceState {
                reason: "truncated".to_string(),
            });
        }
        let (head, tail) = self.bytes.split_at(len);
        self.bytes = tail;
        Ok(head)
    }

    fn u32(&mut self) -> Result<u32, InstructionModelError> {
        let raw = self.take(4)?;
        Ok(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
    }

    fn u64(&mut self) -> Result<u64, InstructionModelError> {
        let raw = self.take(8)?;
        let mut array = [0u8; 8];
        array.copy_from_slice(raw);
        Ok(u64::from_le_bytes(array))
    }
}
