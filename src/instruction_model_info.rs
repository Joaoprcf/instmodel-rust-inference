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

/// Shape of one key/value cache slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvSlotInfo {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
}

/// The `sequence` block of a format-2 model: the state a step program carries between tokens.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SequenceInfo {
    /// Token names; the logits buffer has one entry per token.
    pub vocabulary: Vec<String>,
    /// Tokens one state can hold.
    pub max_positions: usize,
    #[serde(default)]
    pub kv_slots: Vec<KvSlotInfo>,
    /// Number of SEGMENT_FEATURES scanners.
    #[serde(default)]
    pub scanners: usize,
    /// Training configuration, kept for the caller.
    #[serde(default)]
    pub config: serde_json::Value,
    /// Free-form data for the caller (e.g. a decoding protocol).
    #[serde(default)]
    pub metadata: serde_json::Value,
}

/// A token sequence with the reference next-token logits after every token.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidationSequence {
    pub tokens: Vec<u32>,
    pub logits: Vec<Vec<f32>>,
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
    pub weights: Vec<Vec<Vec<f32>>>,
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
}

impl InstructionModelInfo {
    pub fn builder() -> InstructionModelInfoBuilder {
        InstructionModelInfoBuilder::new()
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
            parameters: None,
            maps: None,
            validation_data: None,
            format_version: None,
            sequence: None,
            validation_sequences: None,
        })
    }
}

/// Builder for InstructionModelInfo.
pub struct InstructionModelInfoBuilder {
    features: Option<Vec<String>>,
    feature_size: Option<usize>,
    computation_buffer_sizes: Vec<usize>,
    instructions: Vec<InstructionInfo>,
    weights: Vec<Vec<Vec<f32>>>,
    bias: Vec<Vec<f32>>,
    parameters: Option<Vec<Vec<f32>>>,
    maps: Option<Vec<HashMap<String, Vec<f32>>>>,
    validation_data: Option<ValidationData>,
    format_version: Option<u32>,
    sequence: Option<SequenceInfo>,
    validation_sequences: Option<Vec<ValidationSequence>>,
}

impl InstructionModelInfoBuilder {
    fn new() -> Self {
        Self {
            features: None,
            feature_size: None,
            computation_buffer_sizes: Vec::new(),
            instructions: Vec::new(),
            weights: Vec::new(),
            bias: Vec::new(),
            parameters: None,
            maps: None,
            validation_data: None,
            format_version: None,
            sequence: None,
            validation_sequences: None,
        }
    }

    pub fn features(mut self, value: Vec<String>) -> Self {
        self.features = Some(value);
        self
    }

    pub fn feature_size(mut self, value: usize) -> Self {
        self.feature_size = Some(value);
        self
    }

    pub fn computation_buffer_sizes(mut self, value: Vec<usize>) -> Self {
        self.computation_buffer_sizes = value;
        self
    }

    pub fn instructions(mut self, value: Vec<InstructionInfo>) -> Self {
        self.instructions = value;
        self
    }

    pub fn weights(mut self, value: Vec<Vec<Vec<f32>>>) -> Self {
        self.weights = value;
        self
    }

    pub fn bias(mut self, value: Vec<Vec<f32>>) -> Self {
        self.bias = value;
        self
    }

    pub fn parameters(mut self, value: Vec<Vec<f32>>) -> Self {
        self.parameters = Some(value);
        self
    }

    pub fn maps(mut self, value: Vec<HashMap<String, Vec<f32>>>) -> Self {
        self.maps = Some(value);
        self
    }

    pub fn validation_data(mut self, value: ValidationData) -> Self {
        self.validation_data = Some(value);
        self
    }

    pub fn format_version(mut self, value: u32) -> Self {
        self.format_version = Some(value);
        self
    }

    pub fn sequence(mut self, value: SequenceInfo) -> Self {
        self.sequence = Some(value);
        self
    }

    pub fn validation_sequences(mut self, value: Vec<ValidationSequence>) -> Self {
        self.validation_sequences = Some(value);
        self
    }

    pub fn build(self) -> Result<InstructionModelInfo, crate::errors::InstructionModelError> {
        if self.features.is_none() && self.feature_size.is_none() {
            return Err(crate::errors::InstructionModelError::MissingFeatures);
        }

        Ok(InstructionModelInfo {
            features: self.features,
            feature_size: self.feature_size,
            computation_buffer_sizes: self.computation_buffer_sizes,
            instructions: self.instructions,
            weights: self.weights,
            bias: self.bias,
            parameters: self.parameters,
            maps: self.maps,
            validation_data: self.validation_data,
            format_version: self.format_version,
            sequence: self.sequence,
            validation_sequences: self.validation_sequences,
        })
    }
}
