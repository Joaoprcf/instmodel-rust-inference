use std::ops::Range;

use crate::instruction_model_info::{InstructionInfo, InstructionModelInfo};

#[derive(Clone, Default)]
pub(crate) struct ScratchPlan(Vec<Range<usize>>);

impl ScratchPlan {
    pub(crate) fn new(info: &InstructionModelInfo, offsets: &[usize], feature_size: usize) -> Self {
        let sizes = &info.computation_buffer_sizes;
        let mut covered: Vec<_> = offsets
            .iter()
            .zip(sizes)
            .map(|(&start, &size)| feature_size.saturating_sub(start).min(size))
            .collect();
        let mut clear = Vec::new();
        let mut require = |id: usize, prefix: &mut usize| {
            if *prefix < sizes[id] {
                clear.push(offsets[id] + *prefix..offsets[id] + sizes[id]);
                *prefix = sizes[id];
            }
        };
        for op in &info.instructions {
            for id in op.get_inputs() {
                require(id, &mut covered[id]);
            }
            let out = op.output();
            let (start, width) = match op {
                InstructionInfo::Copy(copy) => (copy.internal_index, sizes[copy.input]),
                InstructionInfo::CopyMasked(copy) => (0, copy.indexes.len()),
                InstructionInfo::MapTransform(map) => (map.internal_output_index, map.size),
                InstructionInfo::ReduceSum(_) => (0, 1),
                _ => (0, sizes[out]),
            };
            // Only a contiguous prefix is guaranteed to have been written before a read.
            if start <= covered[out] {
                covered[out] = covered[out].max(start + width);
            }
        }
        // Parallel callers can request a slice of any intermediate buffer.
        for (id, prefix) in covered.iter_mut().enumerate() {
            require(id, prefix);
        }
        Self(clear)
    }

    pub(crate) fn initialize(&self, buffer: &mut [f32]) {
        for range in &self.0 {
            buffer[range.clone()].fill(0.0);
        }
    }
}
