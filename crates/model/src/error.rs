use thiserror::Error;

#[derive(Debug, Error)]
pub enum ModelError {
    #[error("unsupported architecture {0:?}, expected qwen3")]
    UnsupportedArch(String),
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
