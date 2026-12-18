//! Model-topology-specialized WGSL codegen (lane-sliced shared-memory form).
//!
//! [`get_specialized_wgsl_lanes`] emits a straight-line `predict()` for one
//! packed model blob: the instruction stream is resolved at generation time,
//! so the shader does no per-call instruction decoding, every buffer offset
//! and loop bound is a literal, and constant parameter vectors (element-wise
//! constants, clip bounds, gather pointer lists) are inlined as literals.
//! Only the per-candidate weights are still read from `model_data`, relative
//! to the runtime `model_offset`, so one generated shader serves every
//! candidate of a `PopulationPack` (all candidates share the topology).
//!
//! The generated source is standalone like
//! [`get_instmodel_wgsl_lanes`](crate::gpu::shaders::get_instmodel_wgsl_lanes)
//! (same `compute_buffers` / `CB_LANES` / `cb_index` contract, same
//! `@workgroup_size(CB_LANES)` requirement) and must not be combined with the
//! other variants in one module.

use crate::gpu::errors::GpuModelError;
use crate::gpu::gpu_instruction::{CLIP_BOUND_NONE, activation_types, opcodes};

const HEADER_MAGIC_INDEX: usize = 0;
const HEADER_VERSION_INDEX: usize = 1;
const HEADER_COMPUTE_BUFFER_SIZE_INDEX: usize = 4;
const HEADER_INSTRUCTION_COUNT_INDEX: usize = 5;
const HEADER_INSTRUCTIONS_OFFSET_INDEX: usize = 6;
const HEADER_WEIGHTS_OFFSET_INDEX: usize = 7;
const HEADER_PARAMS_OFFSET_INDEX: usize = 9;
const HEADER_FULL_MODEL_SIZE_INDEX: usize = 12;

const EXPECTED_MAGIC: u32 = crate::gpu::gpu_model::GPU_MODEL_MAGIC;
const SUPPORTED_VERSION: u32 = crate::gpu::gpu_model::GPU_MODEL_VERSION;
const INSTRUCTION_FIELDS: usize = 8;

/// Above this many multiply-accumulate terms a DOT is emitted as literal-bound
/// loops instead of straight-line code, to keep the shader size sane.
const DOT_UNROLL_TERM_LIMIT: u32 = 4096;
/// Element-wise instructions beyond this size do not fit the "small episode
/// model" shape this generator targets.
const ELEMENTWISE_UNROLL_LIMIT: u32 = 1024;

/// Generates a topology-specialized, lane-sliced `predict()` WGSL module for
/// the packed model blob (one candidate's f32 slice — e.g.
/// `&pack_f32[..pack.model_stride()]`).
///
/// See the module docs for the embedding contract. `lanes` must equal the
/// embedding kernel's workgroup size.
pub fn get_specialized_wgsl_lanes(model_blob: &[f32], lanes: u32) -> Result<String, GpuModelError> {
    if lanes == 0 {
        return Err(GpuModelError::InvalidModelBinary {
            message: "lane count must be at least 1".to_string(),
        });
    }
    let blob = Blob { data: model_blob };
    let magic = blob.u32_at(HEADER_MAGIC_INDEX)?;
    if magic != EXPECTED_MAGIC {
        return Err(GpuModelError::InvalidModelBinary {
            message: format!("bad magic 0x{magic:08X} (expected 0x{EXPECTED_MAGIC:08X})"),
        });
    }
    let version = blob.u32_at(HEADER_VERSION_INDEX)?;
    if version != SUPPORTED_VERSION {
        return Err(GpuModelError::InvalidModelBinary {
            message: format!("unsupported blob version {version} (expected {SUPPORTED_VERSION})"),
        });
    }
    let full_size = blob.u32_at(HEADER_FULL_MODEL_SIZE_INDEX)?;
    if (full_size as usize) > model_blob.len() {
        return Err(GpuModelError::InvalidModelBinary {
            message: format!(
                "header declares {full_size} f32s but the blob slice holds {}",
                model_blob.len()
            ),
        });
    }

    let mut emitter = Emitter {
        blob,
        lanes,
        cb_size: blob.u32_at(HEADER_COMPUTE_BUFFER_SIZE_INDEX)?,
        full_size,
        weights_offset: blob.u32_at(HEADER_WEIGHTS_OFFSET_INDEX)?,
        params_offset: blob.u32_at(HEADER_PARAMS_OFFSET_INDEX)?,
        out: String::new(),
    };

    let cb_size = emitter.cb_size;
    let total = cb_size
        .checked_mul(lanes)
        .filter(|t| *t > 0)
        .ok_or_else(|| GpuModelError::InvalidModelBinary {
            message: format!("compute buffer {cb_size} f32s x {lanes} lanes overflows"),
        })?;
    let instruction_count = blob.u32_at(HEADER_INSTRUCTION_COUNT_INDEX)? as usize;
    let instructions_offset = blob.u32_at(HEADER_INSTRUCTIONS_OFFSET_INDEX)? as usize;
    for idx in 0..instruction_count {
        let base = instructions_offset.saturating_add(idx.saturating_mul(INSTRUCTION_FIELDS));
        let inst = Inst {
            opcode: emitter.blob.u32_at(base)?,
            input_ptr: emitter.blob.u32_at(base.saturating_add(1))?,
            output_ptr: emitter.blob.u32_at(base.saturating_add(2))?,
            data_size: emitter.blob.u32_at(base.saturating_add(3))?,
            param0: emitter.blob.u32_at(base.saturating_add(4))?,
            param1: emitter.blob.u32_at(base.saturating_add(5))?,
            param2: emitter.blob.u32_at(base.saturating_add(6))?,
        };
        emitter.emit_instruction(idx, &inst)?;
    }

    Ok(format!(
        "// Specialized instmodel predict (lane-sliced shared-memory variant)\n\
         // Generated for a fixed topology: {instruction_count} instructions, \
         compute buffer {cb_size} f32s, {lanes} lanes\n\n\
         const MAX_COMPUTE_BUFFER: u32 = {cb_size}u;\n\
         const CB_LANES: u32 = {lanes}u;\n\
         var<workgroup> compute_buffers: array<f32, {total}u>;\n\n\
         fn cb_index(buffer_index: u32, lane: u32) -> u32 {{\n\
             return buffer_index * CB_LANES + lane;\n\
         }}\n\n\
         {activations}\n\n\
         {softmax}\n\n\
         fn predict(model_offset: u32, lane: u32) {{\n{body}}}\n",
        activations = include_str!("shaders/activations.wgsl"),
        softmax = LANE_SOFTMAX,
        body = emitter.out,
    ))
}

const LANE_SOFTMAX: &str = "\
// Numerically stable in-place softmax over one lane's buffer range.
fn apply_softmax(lane: u32, start: u32, size: u32) {
    var max_val: f32 = compute_buffers[start * CB_LANES + lane];
    for (var i: u32 = 1u; i < size; i = i + 1u) {
        max_val = max(max_val, compute_buffers[(start + i) * CB_LANES + lane]);
    }
    var sum: f32 = 0.0;
    for (var i: u32 = 0u; i < size; i = i + 1u) {
        let e = exp(compute_buffers[(start + i) * CB_LANES + lane] - max_val);
        compute_buffers[(start + i) * CB_LANES + lane] = e;
        sum = sum + e;
    }
    let inv_sum = 1.0 / sum;
    for (var i: u32 = 0u; i < size; i = i + 1u) {
        compute_buffers[(start + i) * CB_LANES + lane] =
            compute_buffers[(start + i) * CB_LANES + lane] * inv_sum;
    }
}";

#[derive(Copy, Clone)]
struct Blob<'a> {
    data: &'a [f32],
}

impl Blob<'_> {
    fn u32_at(&self, index: usize) -> Result<u32, GpuModelError> {
        self.data
            .get(index)
            .map(|v| v.to_bits())
            .ok_or_else(|| GpuModelError::InvalidModelBinary {
                message: format!("blob read out of range at f32 index {index}"),
            })
    }

    fn f32_at(&self, index: usize) -> Result<f32, GpuModelError> {
        self.data
            .get(index)
            .copied()
            .ok_or_else(|| GpuModelError::InvalidModelBinary {
                message: format!("blob read out of range at f32 index {index}"),
            })
    }
}

struct Inst {
    opcode: u32,
    input_ptr: u32,
    output_ptr: u32,
    data_size: u32,
    param0: u32,
    param1: u32,
    param2: u32,
}

struct Emitter<'a> {
    blob: Blob<'a>,
    lanes: u32,
    cb_size: u32,
    full_size: u32,
    weights_offset: u32,
    params_offset: u32,
    out: String,
}

fn inst_err(instruction_index: usize, message: impl Into<String>) -> GpuModelError {
    GpuModelError::InvalidInstruction {
        instruction_index,
        message: message.into(),
    }
}

/// `base + i`, if it is below `limit`.
fn in_range(base: u32, i: u32, limit: u32, what: &str, idx: usize) -> Result<u32, GpuModelError> {
    base.checked_add(i).filter(|&v| v < limit).ok_or_else(|| {
        inst_err(
            idx,
            format!("{what} {base}+{i} out of range ({limit} f32s)"),
        )
    })
}

fn f32_literal(value: f32, idx: usize) -> Result<String, GpuModelError> {
    if !value.is_finite() {
        return Err(inst_err(
            idx,
            format!("non-finite constant parameter {value} cannot be inlined"),
        ));
    }
    Ok(format!("{value:?}"))
}

/// Combines terms with a binary operator as a balanced tree, so the compiled
/// dependency chain is `log2(n)` deep instead of `n`.
fn balanced_tree(mut terms: Vec<String>, op: &str) -> String {
    if terms.is_empty() {
        return "0.0".to_string();
    }
    while terms.len() > 1 {
        let mut next = Vec::with_capacity(terms.len().div_ceil(2));
        let mut iter = terms.chunks(2);
        for pair in &mut iter {
            match pair {
                [a, b] => next.push(format!("({a} {op} {b})")),
                [a] => next.push(a.clone()),
                _ => {}
            }
        }
        terms = next;
    }
    terms.swap_remove(0)
}

fn activation_expr(activation: u32, expr: String, idx: usize) -> Result<String, GpuModelError> {
    let function = match activation {
        activation_types::NONE => return Ok(expr),
        activation_types::RELU => "activation_relu",
        activation_types::SIGMOID => "activation_sigmoid",
        activation_types::TANH => "activation_tanh",
        activation_types::SQRT => "activation_sqrt",
        activation_types::LOG => "activation_log",
        activation_types::LOG10 => "activation_log10",
        activation_types::INVERSE => "activation_inverse",
        activation_types::GELU => "activation_gelu",
        activation_types::SOFTPLUS => "activation_softplus",
        activation_types::EXP => "activation_exp",
        activation_types::SIGN => "activation_sign",
        other => {
            return Err(inst_err(idx, format!("unknown activation type {other}")));
        }
    };
    Ok(format!("{function}({expr})"))
}

mod detail;

#[cfg(test)]
mod tests;
