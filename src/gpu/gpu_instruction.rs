//! 8-word GPU instruction encoding shared with the WGSL interpreter.

use crate::activation::Activation;

/// Opcode constants matching WGSL definitions.
pub mod opcodes {
    pub const DOT: u32 = 0x01;
    pub const ACTIVATION: u32 = 0x02;
    pub const ELEM_WISE_ADD: u32 = 0x03;
    pub const ELEM_WISE_MUL: u32 = 0x04;
    pub const COPY: u32 = 0x05;
    pub const COPY_MASKED: u32 = 0x06;
    pub const CLIP_ELEMENTWISE: u32 = 0x07;
    pub const ELEM_WISE_BUFFERS_ADD: u32 = 0x08;
    pub const ELEM_WISE_BUFFERS_MUL: u32 = 0x09;
    pub const MULTIPLY_BUFFER_HEADS: u32 = 0x0A;
    pub const ADD_BUFFER_HEADS: u32 = 0x0B;
    pub const REDUCE_SUM: u32 = 0x0C;
    pub const LAYER_NORM: u32 = 0x0D;
    pub const EMBEDDING: u32 = 0x0E;
}

/// Sentinel for an absent bound in CLIP_ELEMENTWISE `param0`/`param1`.
///
/// Params-region offsets start at 0, so absence needs an out-of-band marker;
/// the WGSL interpreter checks against this value before touching the offset.
pub const CLIP_BOUND_NONE: u32 = u32::MAX;

/// Activation type constants matching WGSL definitions.
pub mod activation_types {
    pub const NONE: u32 = 0x00;
    pub const RELU: u32 = 0x01;
    pub const SIGMOID: u32 = 0x02;
    pub const SOFTMAX: u32 = 0x03;
    pub const TANH: u32 = 0x04;
    pub const SQRT: u32 = 0x05;
    pub const LOG: u32 = 0x06;
    pub const LOG10: u32 = 0x07;
    pub const INVERSE: u32 = 0x08;
    pub const GELU: u32 = 0x09;
    pub const SOFTPLUS: u32 = 0x0A;
    pub const EXP: u32 = 0x0B;
    pub const SIGN: u32 = 0x0C;
}

/// Convert Activation enum to GPU activation type.
pub fn activation_to_gpu(activation: Option<Activation>) -> u32 {
    match activation {
        None => activation_types::NONE,
        Some(Activation::Relu) => activation_types::RELU,
        Some(Activation::Sigmoid) => activation_types::SIGMOID,
        Some(Activation::Softmax) => activation_types::SOFTMAX,
        Some(Activation::Tanh) => activation_types::TANH,
        Some(Activation::Sqrt) => activation_types::SQRT,
        Some(Activation::Log) => activation_types::LOG,
        Some(Activation::Log10) => activation_types::LOG10,
        Some(Activation::Inverse) => activation_types::INVERSE,
        Some(Activation::Gelu) => activation_types::GELU,
        Some(Activation::Softplus) => activation_types::SOFTPLUS,
        Some(Activation::Exp) => activation_types::EXP,
        Some(Activation::Sign) => activation_types::SIGN,
    }
}

/// Encoded GPU instruction (32 bytes / 8 u32s).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuInstruction {
    pub opcode: u32,
    pub input_ptr: u32,
    pub output_ptr: u32,
    pub data_size: u32,
    pub param0: u32,
    pub param1: u32,
    pub param2: u32,
    pub reserved: u32,
}

impl GpuInstruction {
    pub const SIZE_BYTES: usize = 32;
    pub const SIZE_U32S: usize = 8;

    pub fn dot(
        input_ptr: u32,
        output_ptr: u32,
        output_size: u32,
        weights_offset: u32,
        input_size: u32,
        activation: Option<Activation>,
    ) -> Self {
        Self {
            opcode: opcodes::DOT,
            input_ptr,
            output_ptr,
            data_size: output_size,
            param0: weights_offset,
            param1: input_size,
            param2: activation_to_gpu(activation),
            reserved: 0,
        }
    }

    pub fn activation(ptr: u32, size: u32, activation: Activation) -> Self {
        Self {
            opcode: opcodes::ACTIVATION,
            input_ptr: ptr,
            output_ptr: ptr,
            data_size: size,
            param0: 0,
            param1: 0,
            param2: activation_to_gpu(Some(activation)),
            reserved: 0,
        }
    }

    pub fn elem_wise_add(ptr: u32, size: u32, params_offset: u32) -> Self {
        Self {
            opcode: opcodes::ELEM_WISE_ADD,
            input_ptr: ptr,
            output_ptr: ptr,
            data_size: size,
            param0: params_offset,
            param1: 0,
            param2: 0,
            reserved: 0,
        }
    }

    pub fn elem_wise_mul(ptr: u32, size: u32, params_offset: u32) -> Self {
        Self {
            opcode: opcodes::ELEM_WISE_MUL,
            input_ptr: ptr,
            output_ptr: ptr,
            data_size: size,
            param0: params_offset,
            param1: 0,
            param2: 0,
            reserved: 0,
        }
    }

    pub fn copy(src_ptr: u32, dst_ptr: u32, size: u32) -> Self {
        Self {
            opcode: opcodes::COPY,
            input_ptr: src_ptr,
            output_ptr: dst_ptr,
            data_size: size,
            param0: 0,
            param1: 0,
            param2: 0,
            reserved: 0,
        }
    }

    /// `pointers_offset` locates a list of `count` bitcast-u32 absolute
    /// compute-buffer indexes in the params region; the interpreter gathers
    /// `output[i] = compute_buffer[pointers[i]]`.
    pub fn copy_masked(pointers_offset: u32, count: u32, output_ptr: u32) -> Self {
        Self {
            opcode: opcodes::COPY_MASKED,
            input_ptr: 0,
            output_ptr,
            data_size: count,
            param0: pointers_offset,
            param1: 0,
            param2: 0,
            reserved: 0,
        }
    }

    /// `min_offset`/`max_offset` are params-region offsets of the per-element
    /// bound vectors; `None` encodes as [`CLIP_BOUND_NONE`].
    pub fn clip_elementwise(
        ptr: u32,
        size: u32,
        min_offset: Option<u32>,
        max_offset: Option<u32>,
    ) -> Self {
        Self {
            opcode: opcodes::CLIP_ELEMENTWISE,
            input_ptr: ptr,
            output_ptr: ptr,
            data_size: size,
            param0: min_offset.unwrap_or(CLIP_BOUND_NONE),
            param1: max_offset.unwrap_or(CLIP_BOUND_NONE),
            param2: 0,
            reserved: 0,
        }
    }

    /// `pointers_offset` locates a list of `input_count` bitcast-u32 absolute
    /// compute-buffer indexes in the params region — one per input buffer.
    pub fn elem_wise_buffers_add(
        output_ptr: u32,
        size: u32,
        pointers_offset: u32,
        input_count: u32,
    ) -> Self {
        Self {
            opcode: opcodes::ELEM_WISE_BUFFERS_ADD,
            input_ptr: 0,
            output_ptr,
            data_size: size,
            param0: pointers_offset,
            param1: input_count,
            param2: 0,
            reserved: 0,
        }
    }

    pub fn elem_wise_buffers_mul(
        output_ptr: u32,
        size: u32,
        pointers_offset: u32,
        input_count: u32,
    ) -> Self {
        Self {
            opcode: opcodes::ELEM_WISE_BUFFERS_MUL,
            input_ptr: 0,
            output_ptr,
            data_size: size,
            param0: pointers_offset,
            param1: input_count,
            param2: 0,
            reserved: 0,
        }
    }

    /// `out[i] = data[i] * heads[i / (data_size / num_heads)]`.
    pub fn multiply_buffer_heads(
        data_ptr: u32,
        output_ptr: u32,
        data_size: u32,
        heads_ptr: u32,
        num_heads: u32,
    ) -> Self {
        Self {
            opcode: opcodes::MULTIPLY_BUFFER_HEADS,
            input_ptr: data_ptr,
            output_ptr,
            data_size,
            param0: heads_ptr,
            param1: num_heads,
            param2: 0,
            reserved: 0,
        }
    }

    pub fn add_buffer_heads(
        data_ptr: u32,
        output_ptr: u32,
        data_size: u32,
        heads_ptr: u32,
        num_heads: u32,
    ) -> Self {
        Self {
            opcode: opcodes::ADD_BUFFER_HEADS,
            input_ptr: data_ptr,
            output_ptr,
            data_size,
            param0: heads_ptr,
            param1: num_heads,
            param2: 0,
            reserved: 0,
        }
    }

    pub fn reduce_sum(input_ptr: u32, output_ptr: u32, input_size: u32) -> Self {
        Self {
            opcode: opcodes::REDUCE_SUM,
            input_ptr,
            output_ptr,
            data_size: input_size,
            param0: 0,
            param1: 0,
            param2: 0,
            reserved: 0,
        }
    }

    pub fn layer_norm(
        input_ptr: u32,
        output_ptr: u32,
        data_size: u32,
        gain_offset: u32,
        bias_offset: u32,
        epsilon: f32,
    ) -> Self {
        Self {
            opcode: opcodes::LAYER_NORM,
            input_ptr,
            output_ptr,
            data_size,
            param0: gain_offset,
            param1: bias_offset,
            param2: epsilon.to_bits(),
            reserved: 0,
        }
    }

    /// Table lookup into `weights[rows][dim]`; out-of-range ids clamp (`< 0` or `NaN` to `0`,
    /// `>= rows` or `+Inf` to `rows - 1`).
    pub fn embedding(
        id_ptr: u32,
        output_ptr: u32,
        dim: u32,
        weights_offset: u32,
        rows: u32,
    ) -> Self {
        Self {
            opcode: opcodes::EMBEDDING,
            input_ptr: id_ptr,
            output_ptr,
            data_size: dim,
            param0: weights_offset,
            param1: rows,
            param2: 0,
            reserved: 0,
        }
    }

    /// Fields bitcast to f32 for packing into the model blob.
    pub fn to_f32_array(&self) -> [f32; Self::SIZE_U32S] {
        [
            f32::from_bits(self.opcode),
            f32::from_bits(self.input_ptr),
            f32::from_bits(self.output_ptr),
            f32::from_bits(self.data_size),
            f32::from_bits(self.param0),
            f32::from_bits(self.param1),
            f32::from_bits(self.param2),
            f32::from_bits(self.reserved),
        ]
    }
}

#[cfg(test)]
mod tests;
