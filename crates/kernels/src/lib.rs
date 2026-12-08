pub mod cpu_ref;
pub mod cuda;

pub use cpu_ref::{CpuBuf, CpuRefBackend};
pub use cuda::{CudaBackend, CudaBuf};

use thiserror::Error;

use quant::GgmlType;

#[derive(Debug, Error)]
pub enum KernelError {
    #[error("buffer {name} has {got} bytes, expected {want}")]
    BadSize {
        name: &'static str,
        got: usize,
        want: usize,
    },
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

/// Everything a rotary embedding needs besides the buffer it rewrites.
///
/// The two conventions of ggml are told apart by the method that is called,
/// not by a field here: the normal one rotates the pairs `(2i, 2i+1)` of a
/// head and the NeoX one the pairs `(i, i + rope_dim/2)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RopeParams {
    /// How many heads the buffer holds.
    pub heads: usize,
    /// The width of one head.
    pub head_dim: usize,
    /// How many elements of a head are rotated. Must be even and no wider than
    /// a head; the rest of a head is left alone.
    pub rope_dim: usize,
    /// The position of the token.
    pub pos: usize,
    /// The frequency base: pair `i` is rotated by `pos * base^(-2i/rope_dim)`.
    pub base: f32,
    /// Linear scaling: every angle is multiplied by it. One means no scaling.
    pub freq_scale: f32,
    /// Magnitude scaling: the sine and cosine of every pair are multiplied by
    /// it. One means no scaling.
    pub mscale: f32,
}

impl RopeParams {
    /// The checks every rotary call has to pass, shared by both backends and
    /// both conventions so that the device refuses exactly what the CPU
    /// reference refuses.
    ///
    /// `Ok(false)` means there is nothing to rotate -- no heads, or a rotary
    /// width of zero -- which is not an error.
    pub(crate) fn check(&self) -> Result<bool, KernelError> {
        if !self.rope_dim.is_multiple_of(2) {
            return Err(KernelError::Backend(format!(
                "rope: the rotary width {} is odd, and a pair needs two elements",
                self.rope_dim
            )));
        }
        if self.rope_dim > self.head_dim {
            return Err(KernelError::Backend(format!(
                "rope: the rotary width {} does not fit in a head of {}",
                self.rope_dim, self.head_dim
            )));
        }
        if !self.base.is_finite() || self.base <= 0.0 {
            return Err(KernelError::Backend(format!(
                "rope: the frequency base {} is not a positive number",
                self.base
            )));
        }
        if !self.freq_scale.is_finite() || !self.mscale.is_finite() {
            return Err(KernelError::Backend(format!(
                "rope: the frequency scale {} or the magnitude scale {} is not a number",
                self.freq_scale, self.mscale
            )));
        }
        Ok(self.heads > 0 && self.rope_dim > 0)
    }

    /// The bytes the buffer has to hold: every head, rotated or not.
    pub(crate) fn bytes(&self) -> Result<usize, KernelError> {
        self.heads
            .checked_mul(self.head_dim)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| {
                KernelError::Backend(
                    "rope: the head count and head width do not fit in a usize".into(),
                )
            })
    }

    /// How many pairs are rotated, which is how many threads the kernel needs.
    pub(crate) fn pairs(&self) -> Result<usize, KernelError> {
        self.heads.checked_mul(self.rope_dim / 2).ok_or_else(|| {
            KernelError::Backend("rope: the pair count does not fit in a usize".into())
        })
    }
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

    /// Copy `src` into `dst` at `offset` bytes, leaving the rest of `dst` as
    /// it was.
    ///
    /// A copy that would run past the end of the buffer is refused and writes
    /// nothing: a buffer of the wrong size must never be written out of
    /// bounds.
    fn upload_at(&self, dst: &mut Self::Buf, offset: usize, src: &[u8]) -> Result<(), KernelError>;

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

    /// Compute `y[e * rows + r] = W_e[r]·x_e` for `count` matrices of
    /// `rows × cols` weights that all live in `w`.
    ///
    /// The matrices are named by `offsets`: `count` byte offsets into `w`, one
    /// per matrix, each a whole number of blocks of the type away from the
    /// start of the buffer. This is the shape a mixture-of-experts layer has:
    /// the experts a token routes to are not neighbours in the buffer, and
    /// computing all of them in one launch is what keeps a token from paying a
    /// launch per expert.
    ///
    /// The offsets are host values: the backend checks them against `w` before
    /// it launches anything, so a matrix that is not inside the buffer is
    /// refused rather than read by a kernel. `y` holds `count * rows` floats.
    ///
    /// `x_stride` is the distance in elements between the vector of one matrix
    /// and the vector of the next: matrix `e` reads `x` from element
    /// `e * x_stride`. A stride of `cols` gives every matrix its own vector --
    /// the down projection of a mixture-of-experts layer, whose input is the
    /// SwiGLU output of every routed expert, one after the other. A stride of
    /// zero gives them all the same vector -- the gate and up projections,
    /// which are all computed from the one activation of the token. `x` must
    /// hold `cols + (count - 1) * x_stride` floats, and an input that is
    /// shorter is refused.
    #[allow(clippy::too_many_arguments)]
    fn gemv_gather(
        &self,
        ty: GgmlType,
        w: &Self::Buf,
        offsets: &[u64],
        rows: usize,
        cols: usize,
        count: usize,
        x_stride: usize,
        x: &Self::Buf,
        y: &mut Self::Buf,
    ) -> Result<(), KernelError>;

    /// `out[i] = Σ_e weights[e] * inputs[e * len + i]` for `count` lists of
    /// `len` f32 elements: the routed experts of a layer, each with the weight
    /// the router gave it.
    fn weighted_sum(
        &self,
        inputs: &Self::Buf,
        weights: &Self::Buf,
        len: usize,
        count: usize,
        out: &mut Self::Buf,
    ) -> Result<(), KernelError>;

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

    /// Rotate the pairs `(2i, 2i+1)` of every head in place: the normal
    /// convention, which llama.cpp uses for `llama`, `deepseek`, `granite` and
    /// the other architectures of its table.
    fn rope_norm(&self, x: &mut Self::Buf, p: RopeParams) -> Result<(), KernelError>;

    /// Rotate the pairs `(i, i + rope_dim/2)` of every head in place: the NeoX
    /// convention, which llama.cpp uses for `qwen3`, `gptneox`, `gemma` and
    /// the other architectures of its table.
    fn rope_neox(&self, x: &mut Self::Buf, p: RopeParams) -> Result<(), KernelError>;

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
    fn add(
        &self,
        a: &Self::Buf,
        b: &Self::Buf,
        len: usize,
        out: &mut Self::Buf,
    ) -> Result<(), KernelError>;
    fn argmax(&self, x: &Self::Buf, len: usize) -> Result<u32, KernelError>;
    fn sync(&self) -> Result<(), KernelError>;

    /// Device bytes this backend has allocated. Backends that do not live on a
    /// device return 0.
    fn device_bytes(&self) -> usize {
        0
    }

    /// What this backend measured since it was created, or `None` when it
    /// does not measure.
    ///
    /// A backend that does not measure reports nothing at all rather than
    /// zeros, so a reader never sees a number that was never taken.
    fn stats(&self) -> Option<BackendStats> {
        None
    }

    /// Forgets the counters, so a measurement starts from zero.
    fn reset_stats(&self) {}
}

/// Where a backend spent its bytes and its time.
///
/// Every field is a count of something this process did. A field is never an
/// estimate: a backend that does not measure returns [`Backend::stats`] of
/// `None` instead of a struct of zeros.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BackendStats {
    /// Bytes copied from the host onto the device.
    pub upload_bytes: u64,
    /// Nanoseconds spent inside those copies, which includes allocating the
    /// device buffer they land in.
    pub upload_nanos: u64,
    /// Bytes copied from the device to the host.
    pub download_bytes: u64,
    /// Nanoseconds spent inside those copies.
    pub download_nanos: u64,
    /// How many kernels were launched.
    pub launches: u64,
    /// How many times the host waited for the device to finish.
    pub syncs: u64,
    /// Nanoseconds the host spent waiting for the device to finish, which is
    /// the work the device had not done when the host asked.
    pub sync_nanos: u64,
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
