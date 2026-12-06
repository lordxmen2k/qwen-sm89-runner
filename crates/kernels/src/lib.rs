pub mod cpu_ref;
pub mod cuda;

pub use cpu_ref::{CpuBuf, CpuRefBackend};
pub use cuda::{CudaBackend, CudaBuf};

use thiserror::Error;

use quant::GgmlType;

#[derive(Debug, Error)]
pub enum KernelError {
    #[error("buffer {name} has {got} bytes, expected {want}")]
    BadSize { name: &'static str, got: usize, want: usize },
    #[error("quant error: {0}")]
    Quant(#[from] quant::QuantError),
    #[error("backend error: {0}")]
    Backend(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvDType {
    F16,
    F32,
}

/// Largest absolute difference allowed between a CPU-reference logit and a
/// CUDA logit during verify. f32 accumulation over 4096 terms plus FMA
/// contraction moves logits by a few thousandths; 0.1 leaves room for that
/// without hiding a real bug. Argmax equality is required regardless of this
/// number, and Task 15 records the measured value so the threshold can be
/// tightened once it is known.
pub const VERIFY_MAX_ABS_LOGIT_DIFF: f32 = 0.1;

pub trait Backend {
    type Buf;

    fn alloc(&self, bytes: usize) -> Result<Self::Buf, KernelError>;
    fn upload(&self, dst: &mut Self::Buf, src: &[u8]) -> Result<(), KernelError>;
    fn download(&self, src: &Self::Buf, dst: &mut [u8]) -> Result<(), KernelError>;

    fn gemv(
        &self,
        ty: GgmlType,
        w: &Self::Buf,
        rows: usize,
        cols: usize,
        x: &Self::Buf,
        y: &mut Self::Buf,
    ) -> Result<(), KernelError>;

    fn gather_row(
        &self,
        ty: GgmlType,
        table: &Self::Buf,
        rows: usize,
        cols: usize,
        row: usize,
        out: &mut Self::Buf,
    ) -> Result<(), KernelError>;

    fn rmsnorm(
        &self,
        x: &Self::Buf,
        weight: &Self::Buf,
        len: usize,
        eps: f32,
        out: &mut Self::Buf,
    ) -> Result<(), KernelError>;

    fn rmsnorm_heads(
        &self,
        x: &mut Self::Buf,
        weight: &Self::Buf,
        heads: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<(), KernelError>;

    fn rope_neox(
        &self,
        x: &mut Self::Buf,
        heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos: usize,
        base: f32,
    ) -> Result<(), KernelError>;

    fn attention_decode(
        &self,
        q: &Self::Buf,
        k: &Self::Buf,
        v: &Self::Buf,
        kv_dtype: KvDType,
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        pos: usize,
        out: &mut Self::Buf,
    ) -> Result<(), KernelError>;

    fn kv_write(
        &self,
        k_cache: &mut Self::Buf,
        v_cache: &mut Self::Buf,
        k: &Self::Buf,
        v: &Self::Buf,
        kv_heads: usize,
        key_length: usize,
        value_length: usize,
        pos: usize,
    ) -> Result<(), KernelError>;

    fn softmax_inplace(&self, x: &mut Self::Buf, len: usize) -> Result<(), KernelError>;
    fn silu_mul(
        &self,
        gate: &Self::Buf,
        up: &Self::Buf,
        len: usize,
        out: &mut Self::Buf,
    ) -> Result<(), KernelError>;
    fn add(&self, a: &Self::Buf, b: &Self::Buf, len: usize, out: &mut Self::Buf)
        -> Result<(), KernelError>;
    fn argmax(&self, x: &Self::Buf, len: usize) -> Result<u32, KernelError>;
    fn sync(&self) -> Result<(), KernelError>;

    /// Device bytes this backend has allocated. Backends that do not live on a
    /// device return 0.
    fn device_bytes(&self) -> usize {
        0
    }
}
