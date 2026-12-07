use thiserror::Error;

#[derive(Debug, Error)]
pub enum ModelError {
    /// This build cannot run the model. The reason says what was detected and
    /// what this build runs; it comes from the detector, so it never names an
    /// architecture this file happens to know.
    #[error("{0}")]
    Unsupported(String),
    #[error("metadata error: {0}")]
    Metadata(#[from] gguf::GgufError),
    #[error("missing required tensor {0}")]
    MissingTensor(String),
    #[error("tensor {name} has shape {dims:?}, expected {expected:?}")]
    BadShape { name: String, dims: Vec<u64>, expected: Vec<u64> },
    #[error("tensor {name} uses unsupported quant type id {ty}")]
    UnsupportedQuant { name: String, ty: u32 },
    #[error("tensor {0} is a bias tensor, which qwen3 does not use")]
    UnexpectedBias(String),
    #[error("model does not fit in {available} bytes of VRAM at context {ctx}")]
    DoesNotFit { available: usize, ctx: usize },
}
