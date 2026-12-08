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

    /// Compute `y = W·x` for the `rows × cols` block of the weight tensor `w`
    /// that starts `offset` BYTES into `w`.
    ///
    /// The offset is a byte offset, because an expert slice of a quantized
    /// three-dimensional tensor does not start on an element boundary. It has
    /// to start on a block boundary though: the quantized kernels read whole
    /// ggml blocks, and the f32 and f16 kernels read whole elements, so a
    /// block that started in the middle of one would decode the wrong bytes.
    /// An offset that is not a multiple of the type's block size is refused.
    ///
    /// The weight tensor is read in place. Nothing is copied: the CPU
    /// reference slices the host bytes at the offset, and the CUDA backend
    /// takes a device view over the same range.
    #[allow(clippy::too_many_arguments)]
    fn gemv_at(
        &self,
        ty: GgmlType,
        w: &Self::Buf,
        offset: usize,
        rows: usize,
        cols: usize,
        x: &Self::Buf,
        y: &mut Self::Buf,
    ) -> Result<(), KernelError>;

    /// Compute `y = W·x` for the whole of `w`.
    fn gemv(
        &self,
        ty: GgmlType,
        w: &Self::Buf,
        rows: usize,
        cols: usize,
        x: &Self::Buf,
        y: &mut Self::Buf,
    ) -> Result<(), KernelError> {
        self.gemv_at(ty, w, 0, rows, cols, x, y)
    }

    /// `y[i] += alpha * x[i]` for `len` f32 elements, so an expert output can
    /// be accumulated with its routing weight.
    fn axpy(
        &self,
        alpha: f32,
        x: &Self::Buf,
        y: &mut Self::Buf,
        len: usize,
    ) -> Result<(), KernelError>;

    /// `out[i] = alpha * x[i]` for `len` f32 elements.
    ///
    /// `out` may be the same buffer as `x`: the operation is element-wise, so
    /// each element is read before it is written and the result is the same
    /// either way.
    fn scale(
        &self,
        alpha: f32,
        x: &Self::Buf,
        len: usize,
        out: &mut Self::Buf,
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

/// The shape of one `gemv_at` call: the bytes one row of the block occupies
/// and the bytes the whole block occupies.
pub(crate) struct GemvLayout {
    /// The bytes one row of the block occupies.
    pub row_bytes: usize,
    /// The bytes the whole block occupies.
    pub need: usize,
}

/// The checks every `gemv_at` has to pass, shared by both backends so that
/// the device refuses exactly what the CPU reference refuses.
///
/// The returned layout describes the block that was asked for. A request that
/// does not fit in the buffers it names is an error, never a read past the
/// end of an allocation.
pub(crate) fn gemv_at_layout(
    ty: GgmlType,
    w_len: usize,
    offset: usize,
    rows: usize,
    cols: usize,
    x_len: usize,
    y_len: usize,
) -> Result<GemvLayout, KernelError> {
    // The kernels read whole ggml blocks, so a column count that is not a
    // multiple of the block size is refused rather than truncated.
    let row_bytes = quant::byte_len(ty.id(), cols as u64)?;
    let block_bytes = quant::type_size(ty.id())?;
    if !offset.is_multiple_of(block_bytes) {
        return Err(KernelError::Backend(format!(
            "gemv_at: the offset {offset} is not a multiple of the {ty:?} block size of {block_bytes} bytes"
        )));
    }
    let need = rows.checked_mul(row_bytes).ok_or_else(|| {
        KernelError::Backend("gemv_at: the weight block size does not fit in a usize".into())
    })?;
    let end = offset.checked_add(need).ok_or_else(|| {
        KernelError::Backend(
            "gemv_at: the weight offset plus the block size does not fit in a usize".into(),
        )
    })?;
    if w_len < end {
        return Err(KernelError::BadSize {
            name: "gemv weight",
            got: w_len,
            want: end,
        });
    }
    let x_want = cols.checked_mul(4).ok_or_else(|| {
        KernelError::Backend("gemv_at: the column count does not fit in a usize".into())
    })?;
    if x_len < x_want {
        return Err(KernelError::BadSize {
            name: "gemv x",
            got: x_len,
            want: x_want,
        });
    }
    let y_want = rows.checked_mul(4).ok_or_else(|| {
        KernelError::Backend("gemv_at: the row count does not fit in a usize".into())
    })?;
    if y_len < y_want {
        return Err(KernelError::BadSize {
            name: "gemv y",
            got: y_len,
            want: y_want,
        });
    }
    Ok(GemvLayout { row_bytes, need })
}

