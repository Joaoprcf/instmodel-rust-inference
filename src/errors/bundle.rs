use super::InstructionModelError;
use thiserror::Error;

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum BundleError {
    #[error("Cannot decode model bundle: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Unsupported model bundle format {format:?}")]
    Format { format: String },
    #[error("A model bundle requires at least one model")]
    Empty,
    #[error("A model name cannot be empty")]
    EmptyName,
    #[error("Invalid bundled model {name:?}: {source}")]
    Model {
        name: String,
        #[source]
        source: InstructionModelError,
    },
}
