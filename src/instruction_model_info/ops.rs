use crate::Activation;
use serde::{Deserialize, Serialize};

/// One instruction, tagged by its JSON `"type"`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum InstructionInfo {
    #[serde(rename = "DOT")]
    Dot(DotInstructionInfo),
    #[serde(rename = "COPY")]
    Copy(CopyInstructionInfo),
    #[serde(rename = "COPY_MASKED")]
    CopyMasked(CopyMaskedInstructionInfo),
    #[serde(rename = "ACTIVATION")]
    Activation(ActivationInstructionInfo),
    #[serde(rename = "ADD_ELEMENTWISE")]
    ElemWiseAdd(ElemWiseAddInstructionInfo),
    #[serde(rename = "MUL_ELEMENTWISE")]
    ElemWiseMul(ElemWiseMulInstructionInfo),
    #[serde(rename = "CLIP_ELEMENTWISE")]
    ClipElementwise(ClipElementwiseInstructionInfo),
    #[serde(rename = "MAP_TRANSFORM")]
    MapTransform(MapTransformInstructionInfo),
    #[serde(rename = "ADD_ELEMENTWISE_BUFFERS")]
    ElemWiseBuffersAdd(ElemWiseBuffersAddInstructionInfo),
    #[serde(rename = "MULTIPLY_ELEMENTWISE_BUFFERS")]
    ElemWiseBuffersMul(ElemWiseBuffersMulInstructionInfo),
    #[serde(rename = "MULTIPLY_BUFFER_HEADS")]
    MultiplyBufferHeads(MultiplyBufferHeadsInstructionInfo),
    #[serde(rename = "ADD_BUFFER_HEADS")]
    AddBufferHeads(AddBufferHeadsInstructionInfo),
    #[serde(rename = "REDUCE_SUM")]
    ReduceSum(ReduceSumInstructionInfo),
    #[serde(rename = "ATTENTION")]
    Attention(AttentionInstructionInfo),
    #[serde(rename = "EMBEDDING")]
    Embedding(EmbeddingInstructionInfo),
    #[serde(rename = "LAYER_NORM")]
    LayerNorm(LayerNormInstructionInfo),
    #[serde(rename = "SEGMENT_FEATURES")]
    SegmentFeatures(SegmentFeaturesInstructionInfo),
    #[serde(rename = "CAUSAL_ATTENTION")]
    CausalAttention(CausalAttentionInstructionInfo),
}

impl InstructionInfo {
    /// Buffer indices read by this instruction.
    pub fn get_inputs(&self) -> Vec<usize> {
        match self {
            InstructionInfo::Dot(info) => vec![info.input],
            InstructionInfo::Copy(info) => vec![info.input],
            InstructionInfo::CopyMasked(info) => vec![info.input],
            InstructionInfo::Activation(info) => vec![info.input],
            InstructionInfo::ElemWiseAdd(info) => vec![info.input],
            InstructionInfo::ElemWiseMul(info) => vec![info.input],
            InstructionInfo::ClipElementwise(info) => vec![info.input],
            InstructionInfo::MapTransform(info) => vec![info.input],
            InstructionInfo::ElemWiseBuffersAdd(info) => info.input.clone(),
            InstructionInfo::ElemWiseBuffersMul(info) => info.input.clone(),
            InstructionInfo::MultiplyBufferHeads(info) => info.input.clone(),
            InstructionInfo::AddBufferHeads(info) => info.input.clone(),
            InstructionInfo::ReduceSum(info) => vec![info.input],
            InstructionInfo::Attention(info) => vec![info.input, info.key],
            InstructionInfo::Embedding(info) => vec![info.input],
            InstructionInfo::LayerNorm(info) => vec![info.input],
            InstructionInfo::SegmentFeatures(info) => vec![info.input],
            InstructionInfo::CausalAttention(info) => vec![info.input],
        }
    }

    /// Buffer index written (the input buffer for in-place instructions).
    pub fn output(&self) -> usize {
        match self {
            InstructionInfo::Dot(info) => info.output,
            InstructionInfo::Copy(info) => info.output,
            InstructionInfo::CopyMasked(info) => info.output,
            InstructionInfo::Activation(info) => info.input,
            InstructionInfo::ElemWiseAdd(info) => info.input,
            InstructionInfo::ElemWiseMul(info) => info.input,
            InstructionInfo::ClipElementwise(info) => info.input,
            InstructionInfo::MapTransform(info) => info.output,
            InstructionInfo::ElemWiseBuffersAdd(info) => info.output,
            InstructionInfo::ElemWiseBuffersMul(info) => info.output,
            InstructionInfo::MultiplyBufferHeads(info) => info.output,
            InstructionInfo::AddBufferHeads(info) => info.output,
            InstructionInfo::ReduceSum(info) => info.output,
            InstructionInfo::Attention(info) => info.output,
            InstructionInfo::Embedding(info) => info.output,
            InstructionInfo::LayerNorm(info) => info.output,
            InstructionInfo::SegmentFeatures(info) => info.output,
            InstructionInfo::CausalAttention(info) => info.output,
        }
    }

    /// The JSON `"type"` name.
    pub fn type_name(&self) -> &'static str {
        match self {
            InstructionInfo::Dot(_) => "DOT",
            InstructionInfo::Copy(_) => "COPY",
            InstructionInfo::CopyMasked(_) => "COPY_MASKED",
            InstructionInfo::Activation(_) => "ACTIVATION",
            InstructionInfo::ElemWiseAdd(_) => "ADD_ELEMENTWISE",
            InstructionInfo::ElemWiseMul(_) => "MUL_ELEMENTWISE",
            InstructionInfo::ClipElementwise(_) => "CLIP_ELEMENTWISE",
            InstructionInfo::MapTransform(_) => "MAP_TRANSFORM",
            InstructionInfo::ElemWiseBuffersAdd(_) => "ADD_ELEMENTWISE_BUFFERS",
            InstructionInfo::ElemWiseBuffersMul(_) => "MULTIPLY_ELEMENTWISE_BUFFERS",
            InstructionInfo::MultiplyBufferHeads(_) => "MULTIPLY_BUFFER_HEADS",
            InstructionInfo::AddBufferHeads(_) => "ADD_BUFFER_HEADS",
            InstructionInfo::ReduceSum(_) => "REDUCE_SUM",
            InstructionInfo::Attention(_) => "ATTENTION",
            InstructionInfo::Embedding(_) => "EMBEDDING",
            InstructionInfo::LayerNorm(_) => "LAYER_NORM",
            InstructionInfo::SegmentFeatures(_) => "SEGMENT_FEATURES",
            InstructionInfo::CausalAttention(_) => "CAUSAL_ATTENTION",
        }
    }

    /// Whether the instruction reads or updates per-sequence state, so that only
    /// [`crate::SequenceModel`] can run it.
    pub fn is_stateful(&self) -> bool {
        matches!(
            self,
            InstructionInfo::SegmentFeatures(_) | InstructionInfo::CausalAttention(_)
        )
    }

    /// Whether the instruction may write only part of its output buffer.
    pub fn supports_partial_write(&self) -> bool {
        matches!(
            self,
            InstructionInfo::Copy(_)
                | InstructionInfo::CopyMasked(_)
                | InstructionInfo::MapTransform(_)
        )
    }
}

/// Dense layer: `output = activation(W @ input + b)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DotInstructionInfo {
    pub input: usize,
    pub output: usize,
    pub weights: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub activation: Option<Activation>,
}

/// Copies the whole input buffer into `output[internal_index..]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CopyInstructionInfo {
    pub input: usize,
    pub output: usize,
    pub internal_index: usize,
}

/// Gathers `input[indexes[i]]` into `output[i]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CopyMaskedInstructionInfo {
    pub input: usize,
    pub output: usize,
    pub indexes: Vec<usize>,
}

/// In-place activation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActivationInstructionInfo {
    pub input: usize,
    pub activation: Activation,
}

/// In-place `input += parameters[parameters]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ElemWiseAddInstructionInfo {
    pub input: usize,
    pub parameters: usize,
}

/// In-place `input *= parameters[parameters]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ElemWiseMulInstructionInfo {
    pub input: usize,
    pub parameters: usize,
}

/// In-place clamp by optional per-element bounds (parameter vector indices); a missing bound is unconstrained.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClipElementwiseInstructionInfo {
    pub input: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parameters_min: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parameters_max: Option<usize>,
}

/// Writes `maps[map][round(input[internal_input_index])]` (or `default`) to `output[internal_output_index..+size]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MapTransformInstructionInfo {
    pub input: usize,
    pub output: usize,
    pub internal_input_index: usize,
    pub internal_output_index: usize,
    pub map: usize,
    pub size: usize,
    #[serde(rename = "default")]
    pub default_value: Vec<f32>,
}

/// Element-wise sum of two or more equally sized buffers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ElemWiseBuffersAddInstructionInfo {
    pub input: Vec<usize>,
    pub output: usize,
}

/// Element-wise product of two or more equally sized buffers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ElemWiseBuffersMulInstructionInfo {
    pub input: Vec<usize>,
    pub output: usize,
}

/// `input = [data, heads]`; multiplies each `data.len() / heads.len()` segment by its head value.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiplyBufferHeadsInstructionInfo {
    pub input: Vec<usize>,
    pub output: usize,
}

/// `input = [data, heads]`; adds each head value to its `data.len() / heads.len()` segment.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AddBufferHeadsInstructionInfo {
    pub input: Vec<usize>,
    pub output: usize,
}

/// Sum of the input buffer into `output[0]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReduceSumInstructionInfo {
    pub input: usize,
    pub output: usize,
}

/// `output = softmax(key @ W.T + b) * input`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttentionInstructionInfo {
    pub input: usize,
    pub key: usize,
    pub output: usize,
    pub weights: usize,
}

/// Writes row `round(input[internal_input_index])` of `weights[weights]` (`[rows][width]`)
/// to `output`. The slot's bias is not used here; a tied readout DOT on the same slot uses
/// it. On CPU, a negative, non-finite, or `>= rows` id returns an error; on GPU, ids clamp
/// (`< 0` or `NaN` to `0`, `>= rows` or `+Inf` to `rows - 1`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingInstructionInfo {
    pub input: usize,
    #[serde(default)]
    pub internal_input_index: usize,
    pub output: usize,
    pub weights: usize,
}

/// `(x - mean) / sqrt(var + epsilon) * parameters[gain] + parameters[bias]`, with the
/// population variance over the whole input buffer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerNormInstructionInfo {
    pub input: usize,
    pub output: usize,
    pub gain: usize,
    pub bias: usize,
    pub epsilon: f32,
}

/// Writes `[ordinal, index]` for the token in `input[0]`, advancing feature scanner
/// `scanner`. A token is in a run when it is in `members`, or in `openers` while the
/// previous token is not a member; `ordinal` counts run starts, `index` is the one-based
/// place in the run (0 outside). Both outputs clamp to `rows - 1`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SegmentFeaturesInstructionInfo {
    pub input: usize,
    pub output: usize,
    pub members: Vec<u32>,
    #[serde(default)]
    pub openers: Vec<u32>,
    pub rows: usize,
    pub scanner: usize,
}

/// Causal self-attention for one token. `input` is `[q | k | v]` with `heads`,
/// `kv_heads` and `kv_heads` heads of the slot's `head_dim`; k and v are appended to
/// key/value slot `slot`, and query head `h` attends over the active window of
/// key/value head `h / (heads / kv_heads)` with scale `head_dim^-0.5`. `output` holds
/// `heads * head_dim` values.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CausalAttentionInstructionInfo {
    pub input: usize,
    pub output: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub slot: usize,
    /// Includes the current position. Absent means the entire retained prefix.
    #[serde(
        default,
        deserialize_with = "super::present",
        skip_serializing_if = "Option::is_none"
    )]
    pub window: Option<usize>,
}
