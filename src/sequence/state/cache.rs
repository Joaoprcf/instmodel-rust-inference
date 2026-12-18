use std::ops::Range;

use super::ScannerState;
use crate::errors::{InstructionModelError, InstructionModelResult};
use crate::instruction_model_info::KvSlotInfo;

#[derive(Debug)]
pub(crate) struct KvCache {
    pub(crate) row: usize,
    pub(crate) keys: Vec<f32>,
    pub(crate) values: Vec<f32>,
    window: usize,
    capacity: usize,
}

impl KvCache {
    pub(super) fn used(&self, position: usize) -> usize {
        position.min(self.capacity) * self.row
    }

    // The returned range spans the active key/value rows in physical order.
    pub(crate) fn write(
        &mut self,
        position: usize,
        rolling: bool,
        kv: &[f32],
    ) -> InstructionModelResult<Range<usize>> {
        let index = if rolling {
            position % self.capacity
        } else {
            position
        };
        if index >= self.capacity {
            return Err(InstructionModelError::SequenceFull {
                max_positions: self.capacity,
            });
        }
        let start = index * self.row;
        let (key, value) = kv.split_at(self.row);
        self.keys[start..start + self.row].copy_from_slice(key);
        self.values[start..start + self.row].copy_from_slice(value);
        // The softmax sum is invariant to permuting key/value pairs together.
        let end = position.saturating_add(1).min(self.capacity);
        Ok(end.saturating_sub(self.window) * self.row..end * self.row)
    }
}

/// Caller-owned caches and attention scratch space for one step program.
#[derive(Debug)]
pub struct StepState {
    pub(crate) position: usize,
    pub(crate) slots: Vec<KvCache>,
    pub(crate) scanners: Vec<Vec<ScannerState>>,
    pub(crate) scores: Vec<f32>,
    pub(crate) rolling: bool,
    max_positions: usize,
}

impl StepState {
    /// Number of inputs consumed before the current step.
    pub fn position(&self) -> usize {
        self.position
    }

    pub(crate) fn new(
        max_positions: usize,
        kv_slots: &[KvSlotInfo],
        scanners: usize,
        rolling: bool,
        windows: &[usize],
    ) -> Self {
        Self {
            position: 0,
            rolling,
            max_positions,
            slots: kv_slots
                .iter()
                .enumerate()
                .map(|(index, slot)| {
                    let row = slot.kv_heads * slot.head_dim;
                    let window = windows.get(index).copied().unwrap_or(max_positions);
                    let capacity = if rolling { window } else { max_positions };
                    KvCache {
                        row,
                        window,
                        capacity,
                        keys: vec![0.0; row * capacity],
                        values: vec![0.0; row * capacity],
                    }
                })
                .collect(),
            scanners: (0..scanners)
                .map(|_| vec![ScannerState::default(); max_positions + 1])
                .collect(),
            scores: vec![0.0; windows.iter().copied().max().unwrap_or_default()],
        }
    }

    pub(crate) fn max_positions(&self) -> usize {
        self.max_positions
    }

    pub(crate) fn evicted_at(&self, position: usize) -> bool {
        self.rolling
            && ((!self.scanners.is_empty() && position > self.max_positions())
                || self.slots.iter().any(|slot| position > slot.capacity))
    }

    pub(crate) fn save_into(&self, backup: &mut Self) {
        backup.position = self.position;
        for (src, dst) in self.slots.iter().zip(&mut backup.slots) {
            let used = src.used(self.position);
            dst.keys[..used].copy_from_slice(&src.keys[..used]);
            dst.values[..used].copy_from_slice(&src.values[..used]);
        }
        let last = self.position.min(self.max_positions());
        for (src, dst) in self.scanners.iter().zip(&mut backup.scanners) {
            dst[..=last].copy_from_slice(&src[..=last]);
        }
    }

    #[cfg(test)]
    pub(crate) fn for_test(max_positions: usize, scanners: usize) -> Self {
        Self::new(max_positions, &[], scanners, false, &[])
    }

    /// Slots given as `(kv_heads, head_dim)`.
    #[cfg(test)]
    pub(crate) fn for_test_slots(max_positions: usize, slots: &[(usize, usize)]) -> Self {
        let slots: Vec<KvSlotInfo> = slots
            .iter()
            .map(|&(kv_heads, head_dim)| KvSlotInfo {
                heads: kv_heads,
                kv_heads,
                head_dim,
            })
            .collect();
        Self::new(
            max_positions,
            &slots,
            0,
            false,
            &vec![max_positions; slots.len()],
        )
    }
}

impl Clone for StepState {
    fn clone(&self) -> Self {
        let mut copy = Self {
            position: 0,
            rolling: self.rolling,
            max_positions: self.max_positions,
            slots: self
                .slots
                .iter()
                .map(|slot| KvCache {
                    row: slot.row,
                    window: slot.window,
                    capacity: slot.capacity,
                    keys: vec![0.0; slot.keys.len()],
                    values: vec![0.0; slot.values.len()],
                })
                .collect(),
            scanners: self
                .scanners
                .iter()
                .map(|h| vec![ScannerState::default(); h.len()])
                .collect(),
            scores: vec![0.0; self.scores.len()],
        };
        self.save_into(&mut copy);
        copy
    }
}
