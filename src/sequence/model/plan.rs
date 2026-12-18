use crate::instruction_model_info::{InstructionInfo, InstructionModelInfo, SequenceInfo};
use crate::utils::dot::Dense;

use super::FeedTail;

/// True when any instruction may read unwritten buffer entries or write only part of a buffer.
pub(super) fn needs_zero(instructions: &[InstructionInfo], sizes: &[usize]) -> bool {
    let mut written = vec![false; sizes.len()];
    written[0] = true;
    for instruction in instructions {
        if instruction
            .get_inputs()
            .iter()
            .any(|&input| !written[input])
        {
            return true;
        }
        let full_write = match instruction {
            InstructionInfo::Copy(c) => c.internal_index == 0 && sizes[c.input] == sizes[c.output],
            _ => !instruction.supports_partial_write(),
        };
        if !full_write {
            return true;
        }
        written[instruction.output()] = true;
    }
    !written[sizes.len() - 1]
}

/// Computes the shortest instruction prefix that leaves state bit-identical to `step`.
pub(super) fn plan_feed(
    info: &InstructionModelInfo,
    indexes: &[usize],
    sequence: &SequenceInfo,
) -> (usize, Option<FeedTail>) {
    let full = (info.instructions.len(), None);
    let Some(last) = info
        .instructions
        .iter()
        .rposition(InstructionInfo::is_stateful)
    else {
        return full;
    };
    if info.instructions[last + 1..].iter().any(|i| {
        matches!(
            i,
            InstructionInfo::Embedding(_) | InstructionInfo::MapTransform(_)
        )
    }) {
        return full;
    }
    let InstructionInfo::CausalAttention(ca) = &info.instructions[last] else {
        return (last + 1, None);
    };
    let slot = &sequence.kv_slots[ca.slot];
    let q_size = slot.heads * slot.head_dim;
    let row = slot.kv_heads * slot.head_dim;
    let kv_ptr = indexes[ca.input] + q_size;
    let mut prefix = last;
    let mut kv_dot = None;
    if last > 0
        && let InstructionInfo::Dot(dot) = &info.instructions[last - 1]
        && dot.output == ca.input
        && dot.input != dot.output
        && dot.activation.is_none()
        && info.instructions[..last]
            .iter()
            .all(|i| !i.get_inputs().contains(&ca.input))
    {
        prefix = last - 1;
        kv_dot = Some((
            indexes[dot.input],
            Dense::new(
                &info.weights[dot.weights][q_size..],
                &info.bias[dot.weights][q_size..],
            ),
        ));
    }
    (
        prefix,
        Some(FeedTail {
            kv_dot,
            kv_ptr,
            slot: ca.slot,
            row,
        }),
    )
}

/// FNV-1a 64 over everything that affects a step: buffer layout, instructions, weights,
/// bias, parameters, maps and the sequence block's shapes and vocabulary.
pub(super) fn fingerprint(info: &InstructionModelInfo) -> u64 {
    let mut hash = Fnv::default();
    hash.bytes(b"instmodel-sequence-v1");
    hash.usize(info.computation_buffer_sizes.len());
    for &size in &info.computation_buffer_sizes {
        hash.usize(size);
    }
    // Instruction structs serialize deterministically (fixed field order, no maps).
    match serde_json::to_vec(&info.instructions) {
        Ok(json) => hash.bytes(&json),
        Err(_) => hash.bytes(b"?"),
    }
    let parameters = info.parameters.as_deref().unwrap_or(&[]);
    for group in [info.bias.as_slice(), parameters] {
        hash.usize(group.len());
        for vector in group {
            hash.floats(vector);
        }
    }
    hash.usize(info.weights.len());
    for matrix in &info.weights {
        hash.usize(matrix.len());
        for row in matrix {
            hash.floats(row);
        }
    }
    let maps = info.maps.as_deref().unwrap_or(&[]);
    hash.usize(maps.len());
    for map in maps {
        let mut entries: Vec<_> = map.iter().collect();
        entries.sort_by(|a, b| a.0.cmp(b.0));
        hash.usize(entries.len());
        for (key, values) in entries {
            hash.str(key);
            hash.floats(values);
        }
    }
    if let Some(sequence) = &info.sequence {
        hash.usize(sequence.max_positions);
        hash.usize(sequence.scanners);
        hash.usize(sequence.kv_slots.len());
        for slot in &sequence.kv_slots {
            hash.usize(slot.heads);
            hash.usize(slot.kv_heads);
            hash.usize(slot.head_dim);
        }
        hash.usize(sequence.vocabulary.len());
        for token in &sequence.vocabulary {
            hash.str(token);
        }
    }
    hash.0
}

struct Fnv(u64);

impl Default for Fnv {
    fn default() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
}

impl Fnv {
    fn bytes(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn usize(&mut self, value: usize) {
        self.bytes(&(value as u64).to_le_bytes());
    }

    fn str(&mut self, value: &str) {
        self.usize(value.len());
        self.bytes(value.as_bytes());
    }

    fn floats(&mut self, values: &[f32]) {
        self.usize(values.len());
        for value in values {
            self.bytes(&value.to_le_bytes());
        }
    }
}
