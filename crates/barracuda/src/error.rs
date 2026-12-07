//! The error type of the product.

use thiserror::Error;

/// Everything the product can refuse.
///
/// The headless modes of the binary turn this into an exit code and a line on
/// the standard error; the interface shows the same text.
#[derive(Debug, Error)]
pub enum BarracudaError {
    /// A plain refusal with a message.
    #[error("{0}")]
    Message(String),

    /// A model reference the resolver refused.
    #[error("the model reference {spec} was refused: {reason}")]
    Refused { spec: String, reason: String },

    /// A path that could not be read or written.
    #[error("{path}: {reason}")]
    Io { path: String, reason: String },
}
