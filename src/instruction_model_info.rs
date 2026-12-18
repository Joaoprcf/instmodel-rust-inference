//! Serde types for the instruction-model JSON format.

use crate::activation::Activation;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Input rows and expected outputs checked when the model is built.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidationData {
    pub inputs: Vec<Vec<f32>>,
    #[serde(rename = "expected_outputs")]
    pub expected_outputs: Vec<Vec<f32>>,
}

mod ops;
pub use ops::*;

/// Head names map to `[offset, length]` in the last buffer.
pub type OutputSlices = std::collections::BTreeMap<String, [usize; 2]>;

// A missing extension keeps legacy behavior. A present extension must have its declared type.
fn present<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    T::deserialize(deserializer).map(Some)
}

/// Shape of one key/value cache slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvSlotInfo {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
}

/// The `sequence` block of a format-2 model: the state a step program carries between tokens.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SequenceInfo {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub vocabulary: Vec<String>,
    /// A width selects continuous input. Token models omit it.
    #[serde(
        default,
        deserialize_with = "present",
        skip_serializing_if = "Option::is_none"
    )]
    pub input_size: Option<usize>,
    #[serde(
        default,
        deserialize_with = "present",
        skip_serializing_if = "Option::is_none"
    )]
    pub output_names: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub rolling: bool,
    pub max_positions: usize,
    #[serde(default)]
    pub kv_slots: Vec<KvSlotInfo>,
    /// Number of SEGMENT_FEATURES scanners.
    #[serde(default)]
    pub scanners: usize,
    /// Training configuration, including any custom output width.
    #[serde(default)]
    pub config: serde_json::Value,
    /// Free-form data for the caller (e.g. a decoding protocol).
    #[serde(default)]
    pub metadata: serde_json::Value,
}

/// Token IDs and one reference output row per token.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidationSequence {
    pub tokens: Vec<u32>,
    pub logits: Vec<Vec<f32>>,
}

/// Continuous inputs and readouts, one row per step.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidationFeatureSequence {
    pub features: Vec<Vec<f32>>,
    pub outputs: Vec<Vec<f32>>,
}

/// A model in the JSON format. At least one of `features`/`feature_size` is required; if both, they must agree.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct InstructionModelInfo {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub features: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub feature_size: Option<usize>,
    #[serde(rename = "buffer_sizes")]
    pub computation_buffer_sizes: Vec<usize>,
    pub instructions: Vec<InstructionInfo>,
    /// Matrices shaped `[output_size][input_size]`; `bias[i]` pairs with `weights[i]`.
    #[serde(default)]
    pub weights: Vec<Vec<Vec<f32>>>,
    #[serde(default)]
    pub bias: Vec<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Vec<Vec<f32>>>,
    /// MAP_TRANSFORM tables keyed by the integer id as a string.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub maps: Option<Vec<HashMap<String, Vec<f32>>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub validation_data: Option<ValidationData>,
    /// 2 for sequence models; absent (or 1) for plain models.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format_version: Option<u32>,
    /// Per-sequence state of a format-2 step program (see [`crate::SequenceModel`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sequence: Option<SequenceInfo>,
    /// Replayed by [`crate::SequenceModel::new`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub validation_sequences: Option<Vec<ValidationSequence>>,
    #[serde(
        default,
        deserialize_with = "present",
        skip_serializing_if = "Option::is_none"
    )]
    pub validation_feature_sequences: Option<Vec<ValidationFeatureSequence>>,
    #[serde(
        default,
        deserialize_with = "present",
        skip_serializing_if = "Option::is_none"
    )]
    pub output_slices: Option<OutputSlices>,
}

pub(crate) fn output_slice<'a>(
    slices: &OutputSlices,
    name: &str,
    output: &'a [f32],
) -> Option<&'a [f32]> {
    let &[offset, length] = slices.get(name)?;
    if name.is_empty() || length == 0 {
        return None;
    }
    output.get(offset..offset.checked_add(length)?)
}

impl InstructionModelInfo {
    /// Borrows a named head from one output row.
    pub fn output_slice<'a>(&self, name: &str, output: &'a [f32]) -> Option<&'a [f32]> {
        output_slice(self.output_slices.as_ref()?, name, output)
    }

    pub fn builder() -> InstructionModelInfoBuilder {
        InstructionModelInfoBuilder::default()
    }

    /// Sigmoid DOT model from `{feature: weight, "constant": bias}`; `feature_order`, if given,
    /// must be a permutation of the features (default: sorted).
    pub fn from_logistic_regression_model(
        decision_function: HashMap<String, f64>,
        feature_order: Option<Vec<String>>,
    ) -> Result<Self, crate::errors::InstructionModelError> {
        let mut sorted_input_features: Vec<String> = decision_function
            .keys()
            .filter(|k| *k != "constant")
            .cloned()
            .collect();
        sorted_input_features.sort();

        let bias = decision_function.get("constant").copied().unwrap_or(0.0) as f32;

        let model_feature_order = if let Some(order) = feature_order {
            let mut sorted_feature_order = order.clone();
            sorted_feature_order.sort();
            if sorted_feature_order != sorted_input_features {
                return Err(crate::errors::InstructionModelError::InvalidFeatureFormat {
                    feature: format!(
                        "Provided features do not match the expected features from the decision function. Expected: {:?}, but received: {:?}",
                        sorted_input_features, sorted_feature_order
                    ),
                });
            }
            order
        } else {
            sorted_input_features
        };

        let weights_row: Vec<f32> = model_feature_order
            .iter()
            .map(|feature| decision_function.get(feature).copied().unwrap_or(0.0) as f32)
            .collect();

        Ok(InstructionModelInfo {
            features: Some(model_feature_order.clone()),
            feature_size: Some(model_feature_order.len()),
            computation_buffer_sizes: vec![model_feature_order.len(), 1],
            instructions: vec![InstructionInfo::Dot(DotInstructionInfo {
                input: 0,
                output: 1,
                weights: 0,
                activation: Some(Activation::Sigmoid),
            })],
            weights: vec![vec![weights_row]],
            bias: vec![vec![bias]],
            ..Self::default()
        })
    }
}

/// Builds an instruction model with either named features or an explicit input width.
#[derive(Default)]
pub struct InstructionModelInfoBuilder {
    info: InstructionModelInfo,
}

impl InstructionModelInfoBuilder {
    pub fn features(mut self, value: Vec<String>) -> Self {
        self.info.features = Some(value);
        self
    }

    pub fn feature_size(mut self, value: usize) -> Self {
        self.info.feature_size = Some(value);
        self
    }

    pub fn computation_buffer_sizes(mut self, value: Vec<usize>) -> Self {
        self.info.computation_buffer_sizes = value;
        self
    }

    pub fn instructions(mut self, value: Vec<InstructionInfo>) -> Self {
        self.info.instructions = value;
        self
    }

    pub fn weights(mut self, value: Vec<Vec<Vec<f32>>>) -> Self {
        self.info.weights = value;
        self
    }

    pub fn bias(mut self, value: Vec<Vec<f32>>) -> Self {
        self.info.bias = value;
        self
    }

    pub fn parameters(mut self, value: Vec<Vec<f32>>) -> Self {
        self.info.parameters = Some(value);
        self
    }

    pub fn maps(mut self, value: Vec<HashMap<String, Vec<f32>>>) -> Self {
        self.info.maps = Some(value);
        self
    }

    pub fn validation_data(mut self, value: ValidationData) -> Self {
        self.info.validation_data = Some(value);
        self
    }

    pub fn format_version(mut self, value: u32) -> Self {
        self.info.format_version = Some(value);
        self
    }

    pub fn sequence(mut self, value: SequenceInfo) -> Self {
        self.info.sequence = Some(value);
        self
    }

    pub fn validation_sequences(mut self, value: Vec<ValidationSequence>) -> Self {
        self.info.validation_sequences = Some(value);
        self
    }

    pub fn validation_feature_sequences(mut self, value: Vec<ValidationFeatureSequence>) -> Self {
        self.info.validation_feature_sequences = Some(value);
        self
    }

    pub fn output_slices(mut self, value: OutputSlices) -> Self {
        self.info.output_slices = Some(value);
        self
    }

    pub fn build(self) -> Result<InstructionModelInfo, crate::errors::InstructionModelError> {
        if self.info.features.is_none() && self.info.feature_size.is_none() {
            return Err(crate::errors::InstructionModelError::MissingFeatures);
        }

        Ok(self.info)
    }
}
