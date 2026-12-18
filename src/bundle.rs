use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::errors::BundleError;
use crate::{InstructionModel, InstructionModelInfo, SequenceModel};

pub const BUNDLE_FORMAT: &str = "instmodel-bundle-v1";

/// Wire representation for editing or serializing a bundle before compilation.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct BundleInfo {
    pub format: String,
    pub models: BTreeMap<String, InstructionModelInfo>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<Map<String, Value>>,
}

impl BundleInfo {
    /// Wraps named model specs for serialization or validation by [`ModelBundle::new`].
    pub fn new(models: BTreeMap<String, InstructionModelInfo>) -> Self {
        Self {
            format: BUNDLE_FORMAT.into(),
            models,
            metadata: None,
        }
    }
}

/// Compiled entry selected by the model's format version.
pub enum BundleModel {
    Stateless(InstructionModel),
    Sequence(SequenceModel),
}

/// A bundle becomes available only after every model has passed validation and replay.
pub struct ModelBundle {
    models: BTreeMap<String, BundleModel>,
    pub metadata: Option<Map<String, Value>>,
}

impl ModelBundle {
    pub fn from_slice(json: &[u8]) -> Result<Self, BundleError> {
        Self::new(serde_json::from_slice(json)?)
    }

    pub fn from_reader(reader: impl std::io::Read) -> Result<Self, BundleError> {
        Self::new(serde_json::from_reader(reader)?)
    }

    pub fn new(info: BundleInfo) -> Result<Self, BundleError> {
        if info.format != BUNDLE_FORMAT {
            return Err(BundleError::Format {
                format: info.format,
            });
        }
        if info.models.is_empty() {
            return Err(BundleError::Empty);
        }
        let mut models = BTreeMap::new();
        for (name, spec) in info.models {
            if name.is_empty() {
                return Err(BundleError::EmptyName);
            }
            let model = if spec.sequence.is_some() || spec.format_version == Some(2) {
                SequenceModel::new(spec).map(BundleModel::Sequence)
            } else {
                InstructionModel::new(spec).map(BundleModel::Stateless)
            };
            match model {
                Ok(model) => {
                    models.insert(name, model);
                }
                Err(source) => return Err(BundleError::Model { name, source }),
            }
        }
        Ok(Self {
            models,
            metadata: info.metadata,
        })
    }

    pub fn get(&self, name: &str) -> Option<&BundleModel> {
        self.models.get(name)
    }

    pub fn models(&self) -> &BTreeMap<String, BundleModel> {
        &self.models
    }
}
