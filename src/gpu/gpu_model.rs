//! [`GpuModel`]: an [`InstructionModelInfo`] packed into one f32 blob for WGSL execution.

use crate::gpu::errors::{GpuModelError, GpuModelResult};
use crate::instruction_model_info::InstructionModelInfo;

mod builder;
use builder::GpuModelBuilder;

/// Magic number for GPU model binary format ("GPMI" in little-endian).
pub const GPU_MODEL_MAGIC: u32 = 0x494D5047;

/// Blob format version. Pair blobs with WGSL from the same crate version: older
/// interpreters silently skip unknown opcodes.
pub const GPU_MODEL_VERSION: u32 = 3;

/// Header length in f32s (bitcast u32 fields).
pub const HEADER_SIZE_F32S: usize = 13;

pub const MAX_GPU_COMPUTE_BUFFER: usize = 65536;

/// A model serialized as `[header | instructions | weights (θ order) | parameters]`.
#[derive(Debug, Clone)]
pub struct GpuModel {
    data: Vec<f32>,
    feature_size: usize,
    output_size: usize,
    compute_buffer_size: usize,
    output_start: usize,
    weights_offset: usize,
    weights_len: usize,
}

impl GpuModel {
    /// Validates and serializes `info` (ATTENTION, MAP_TRANSFORM and stateful sequence ops are unsupported).
    /// GPU `EMBEDDING` clamps out-of-range ids (`< 0` or `NaN` to `0`, `>= rows` or `+Inf` to `rows - 1`) instead of erroring.
    pub fn from_info(info: &InstructionModelInfo) -> GpuModelResult<Self> {
        let mut builder = GpuModelBuilder::new(info)?;
        builder.build()
    }

    pub fn as_f32_slice(&self) -> &[f32] {
        &self.data
    }

    pub fn as_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.data)
    }

    /// Blob length in f32s.
    pub fn full_size(&self) -> usize {
        self.data.len()
    }

    pub fn feature_size(&self) -> usize {
        self.feature_size
    }

    pub fn output_size(&self) -> usize {
        self.output_size
    }

    pub fn compute_buffer_size(&self) -> usize {
        self.compute_buffer_size
    }

    pub fn output_start(&self) -> usize {
        self.output_start
    }

    pub fn weights_offset(&self) -> usize {
        self.weights_offset
    }

    /// Length of the weights region, i.e. the model's θ length.
    pub fn theta_len(&self) -> usize {
        self.weights_len
    }

    /// Overwrites the weights region with `theta` (a memcpy; nothing else changes).
    pub fn write_theta(&mut self, theta: &[f32]) -> Result<(), GpuModelError> {
        if theta.len() != self.weights_len {
            return Err(GpuModelError::ThetaLengthMismatch {
                expected: self.weights_len,
                got: theta.len(),
            });
        }
        self.data[self.weights_offset..self.weights_offset + self.weights_len]
            .copy_from_slice(theta);
        Ok(())
    }

    /// Copies the weights region into `theta`.
    pub fn read_theta(&self, theta: &mut [f32]) -> Result<(), GpuModelError> {
        if theta.len() != self.weights_len {
            return Err(GpuModelError::ThetaLengthMismatch {
                expected: self.weights_len,
                got: theta.len(),
            });
        }
        theta.copy_from_slice(
            &self.data[self.weights_offset..self.weights_offset + self.weights_len],
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests;
