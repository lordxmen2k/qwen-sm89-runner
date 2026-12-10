use thiserror::Error;

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("gguf error: {0}")]
    Gguf(#[from] gguf::GgufError),
    #[error("kernel error: {0}")]
    Kernel(#[from] kernels::KernelError),
    #[error("quant error: {0}")]
    Quant(#[from] quant::QuantError),
    #[error("missing tensor {0}")]
    MissingTensor(String),
    #[error("tensor {name} uses unsupported quant type id {ty}")]
    UnsupportedQuant { name: String, ty: u32 },
    #[error("unsupported shape: {0}")]
    UnsupportedShape(String),
    #[error("unsupported model: {0}")]
    Unsupported(String),
    #[error("position {pos} exceeds context {ctx}")]
    ContextExceeded { pos: usize, ctx: usize },
    #[error(
        "tensor {name} needs {bytes} bytes of device memory and the budget is {budget} bytes, \
         so no eviction can make room for it"
    )]
    WeightTooLarge {
        name: String,
        bytes: usize,
        budget: usize,
    },
    #[error("cannot open {path}: {source}")]
    Open {
        path: String,
        source: gguf::GgufError,
    },
    #[error("the device recorded {0} and then held nothing to replay")]
    EmptyRecording(String),
    #[error("a prompt of no tokens has no logits to give")]
    EmptyPrompt,
}
