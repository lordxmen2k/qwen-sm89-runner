use thiserror::Error;

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("gguf error: {0}")]
    Gguf(#[from] gguf::GgufError),
    #[error("kernel error: {0}")]
    Kernel(#[from] kernels::KernelError),
    #[error("missing tensor {0}")]
    MissingTensor(String),
    #[error("tensor {name} uses unsupported quant type id {ty}")]
    UnsupportedQuant { name: String, ty: u32 },
    #[error("unsupported shape: {0}")]
    UnsupportedShape(String),
    #[error("position {pos} exceeds context {ctx}")]
    ContextExceeded { pos: usize, ctx: usize },
}
