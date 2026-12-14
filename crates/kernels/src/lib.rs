pub mod cpu_ref;
pub mod cuda;

pub use cpu_ref::{CpuBuf, CpuRefBackend};
pub use cuda::{CudaBackend, CudaBuf};

use std::cell::Cell;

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

    /// Copies `src` into the buffer `dst` already holds, without replacing it.
    ///
    /// A buffer that is replaced is a new allocation, so anything that
    /// recorded a launch reading the old one would read memory that has been
    /// freed. A buffer that is copied into keeps its address, which is what a
    /// recorded sequence of launches needs.
    fn upload_into(&self, _dst: &mut Self::Buf, _src: &[u8]) -> Result<(), KernelError> {
        Err(Self::unimplemented("upload_into"))
    }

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

    /// Compute `y[b * rows + r] = W[r]·x[b * cols ..]` for `batch` vectors
    /// against the same `rows × cols` weight block: one launch, one pass over
    /// the weights.
    ///
    /// This is the shape a prompt has. A GEMV reads every weight byte to
    /// multiply it by one activation, so a prompt of `batch` tokens reads the
    /// weights `batch` times; here each decoded weight is multiplied by all
    /// `batch` activations, so the weights are read once. `x` holds
    /// `batch * cols` floats and `y` holds `batch * rows` floats; a buffer that
    /// is shorter is refused.
    ///
    /// A row of the answer is the same sum, in the same order, as the GEMV of
    /// the same vector, so a batched row and a GEMV row agree to the last bit
    /// on the CUDA backend.
    fn gemm(
        &self,
        _ty: GgmlType,
        _w: &Self::Buf,
        _rows: usize,
        _cols: usize,
        _batch: usize,
        _x: &Self::Buf,
        _y: &mut Self::Buf,
    ) -> Result<(), KernelError> {
        Err(KernelError::Backend(
            "gemm is not implemented on this backend".into(),
        ))
    }

    /// Compute `y[t * rows + r] = W_e[r]·x[t * cols ..]` for every token `t`
    /// that is routed to matrix `e`: the shape a prompt has in a
    /// mixture-of-experts layer.
    ///
    /// The matrices are named by `offsets`: `count` byte offsets into `w`, one
    /// per matrix, each a whole number of blocks of the type away from the
    /// start of the buffer. The tokens are grouped by matrix: `starts` holds
    /// `count + 1` positions, and the tokens of matrix `e` are
    /// `tokens[starts[e]..starts[e + 1]]`. A matrix with no tokens is skipped,
    /// which is what a prompt of a few tokens against hundreds of experts
    /// looks like.
    ///
    /// One warp owns one row of one matrix and multiplies it by every token of
    /// that matrix, so the row is read once for the whole group instead of
    /// once per token. The group is walked in slices of at most
    /// [`GEMM_MAX_BATCH`] tokens, so a matrix with more tokens than that is
    /// read once per slice.
    ///
    /// `x` holds the activation of every token, `cols` floats each, and `y`
    /// receives `rows` floats per token; a buffer that does not reach the
    /// largest token of `tokens` is refused. A row of the answer is the same
    /// sum, in the same order, as the gathered GEMV of the same matrix and the
    /// same vector.
    #[allow(clippy::too_many_arguments)]
    fn gemm_gather(
        &self,
        _ty: GgmlType,
        _w: &Self::Buf,
        _offsets: &[u64],
        _rows: usize,
        _cols: usize,
        _count: usize,
        _starts: &[u32],
        _tokens: &[u32],
        _x: &Self::Buf,
        _y: &mut Self::Buf,
    ) -> Result<(), KernelError> {
        Err(KernelError::Backend(
            "gemm_gather is not implemented on this backend".into(),
        ))
    }

    /// The same product with the row of the activation and the row of the
    /// answer named apart: entry `i` of a group reads row `x_rows[i]` of `x`
    /// and writes row `y_rows[i]` of `y`.
    ///
    /// This is what a pair of a token and an expert needs. A token that uses
    /// two experts is one row of the activation and two rows of the answer, so
    /// the activation does not have to be copied into a row per pair for the
    /// kernel to find it. The lists are grouped exactly as
    /// [`Self::gemm_gather`] groups them: the entries of matrix `e` are
    /// `x_rows[starts[e]..starts[e + 1]]` and the same positions of `y_rows`.
    ///
    /// A row of the answer is the same sum, in the same order, as the gathered
    /// GEMV of the same matrix and the same vector.
    #[allow(clippy::too_many_arguments)]
    fn gemm_gather_pairs(
        &self,
        _ty: GgmlType,
        _w: &Self::Buf,
        _offsets: &[u64],
        _rows: usize,
        _cols: usize,
        _count: usize,
        _starts: &[u32],
        _x_rows: &[u32],
        _y_rows: &[u32],
        _x: &Self::Buf,
        _y: &mut Self::Buf,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("gemm_gather_pairs"))
    }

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

    /// The same sum for every row of a window at once: row `t` of `out` is
    /// `Σ_e weights[first[t] + e] * inputs[(first[t] + e) * len + i]` over the
    /// `counts[t]` lists that row `t` owns, and a row that owns no list is
    /// zero.
    ///
    /// The backend copies `first` and `counts` into `first_of` and `count_of`
    /// and launches once, so a caller keeps the two device buffers for as long
    /// as it reads windows of this shape. Both lists hold `rows` elements, and
    /// every list a row owns has to lie inside `inputs` and `weights`; one that
    /// does not is refused and nothing is written. The additions of a row
    /// happen in the order of [`Self::weighted_sum`], from a zero, so a row
    /// here is that row summed on its own to the last bit.
    #[allow(clippy::too_many_arguments)]
    fn weighted_sum_rows(
        &self,
        _inputs: &Self::Buf,
        _weights: &Self::Buf,
        _first: &[u32],
        _counts: &[u32],
        _first_of: &mut Self::Buf,
        _count_of: &mut Self::Buf,
        _rows: usize,
        _len: usize,
        _out: &mut Self::Buf,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("weighted_sum_rows"))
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

    // -------------------------------------------------------------------
    // The operations a qwen4exp block needs.
    //
    // Each of them has a default that refuses, so a backend that does not
    // implement one says so instead of doing something else.  The CPU
    // reference implements all of them and is the oracle the device
    // implementation is measured against.
    // -------------------------------------------------------------------

    /// The refusal a backend that does not implement an operation gives.
    fn unimplemented(op: &'static str) -> KernelError {
        KernelError::Backend(format!(
            "{op} is not implemented on this backend, so a qwen4exp block cannot be run on it"
        ))
    }

    /// `out[g * group_len + i] = x[g * group_len + i] / rms(x[g]) * w[g * group_len + i]`
    /// for `groups` groups of `group_len` elements, with `rms` the root mean
    /// square of one group.
    ///
    /// This is the norm a hyper-connection applies: every parallel residual
    /// stream is normalised on its own and scaled with its own weights, so
    /// `weight` holds `groups * group_len` floats and not `group_len`.
    fn rmsnorm_grouped(
        &self,
        _x: &Self::Buf,
        _weight: &Self::Buf,
        _groups: usize,
        _group_len: usize,
        _eps: f32,
        _out: &mut Self::Buf,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("rmsnorm_grouped"))
    }

    /// The same norm for `rows` rows at once: row `t` owns the groups
    /// `t * groups .. (t + 1) * groups` of `x` and of `out`, and reads the
    /// weights of one row.
    ///
    /// The arithmetic of a group is the arithmetic of
    /// [`rmsnorm_grouped`](Self::rmsnorm_grouped) on that group, so a row of a
    /// window and that row on its own agree to the last bit.
    #[allow(clippy::too_many_arguments)]
    fn rmsnorm_grouped_rows(
        &self,
        _x: &Self::Buf,
        _weight: &Self::Buf,
        _groups: usize,
        _group_len: usize,
        _rows: usize,
        _eps: f32,
        _out: &mut Self::Buf,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("rmsnorm_grouped_rows"))
    }

    /// `out[i] = x[i] * sigmoid(y[i])` for `len` f32 elements.
    ///
    /// The gate of a hyper-connection mixer, of a gated delta net and of a
    /// gated attention is a sigmoid and not a silu: the one numerical
    /// difference between this gated delta net and the one before it.
    fn sigmoid_mul(
        &self,
        _x: &Self::Buf,
        _y: &Self::Buf,
        _len: usize,
        _out: &mut Self::Buf,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("sigmoid_mul"))
    }

    /// `out[i] = x[i] * sigmoid(x[i])` for `len` f32 elements.
    fn silu(&self, _x: &Self::Buf, _len: usize, _out: &mut Self::Buf) -> Result<(), KernelError> {
        Err(Self::unimplemented("silu"))
    }

    /// The two halves of the merged projection of a hyper-connection mixer, in
    /// one launch.
    ///
    /// `merged` holds `low_rank + streams` floats. The first `low_rank` are
    /// scaled and go through a silu into `low_activated`; the last `streams`
    /// are scaled into `inject`, which is how the injection rows of a mixer
    /// reach the scatter. A mixer with no injection passes `streams` of zero
    /// and writes nothing into `inject`.
    ///
    /// This is what a scale, two copies and a silu do one after the other, in
    /// the same order, so the answers are the same to the last bit; what it
    /// saves is three launches of a few hundred floats each.
    #[allow(clippy::too_many_arguments)]
    fn mix_split_silu(
        &self,
        _merged: &Self::Buf,
        _scale: f32,
        _low_rank: usize,
        _streams: usize,
        _low_activated: &mut Self::Buf,
        _inject: &mut Self::Buf,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("mix_split_silu"))
    }

    /// The gate of a hyper-connection mixer and the mean of its streams, in one
    /// launch: `out[i] = (1 / streams) * Σ_s normed[s * stream_len + i] *
    /// sigmoid(gate[s * stream_len + i])`.
    ///
    /// This is what a sigmoid gate and a stream mean do one after the other, in
    /// the same order, so the answers are the same to the last bit; what it
    /// saves is a launch over the whole wide residual and the buffer the gate
    /// used to be written into.
    fn mix_gate_mean(
        &self,
        _normed: &Self::Buf,
        _gate: &Self::Buf,
        _streams: usize,
        _stream_len: usize,
        _out: &mut Self::Buf,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("mix_gate_mean"))
    }

    /// The same two halves for `rows` rows at once: row `t` owns the
    /// `low_rank + streams` elements of `merged` that start at
    /// `t * (low_rank + streams)`, the `low_rank` elements of `low_activated`
    /// that start at `t * low_rank` and the `streams` elements of `inject` that
    /// start at `t * streams`.
    ///
    /// The arithmetic of an element is the arithmetic of
    /// [`mix_split_silu`](Self::mix_split_silu) on that row, so a row of a
    /// window and that row on its own agree to the last bit.
    #[allow(clippy::too_many_arguments)]
    fn mix_split_silu_rows(
        &self,
        _merged: &Self::Buf,
        _scale: f32,
        _low_rank: usize,
        _streams: usize,
        _rows: usize,
        _low_activated: &mut Self::Buf,
        _inject: &mut Self::Buf,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("mix_split_silu_rows"))
    }

    /// The gate of a hyper-connection mixer and the mean of its streams, for
    /// `rows` rows at once: row `t` owns the `streams * stream_len` elements of
    /// `normed` and of `gate` that start at `t * streams * stream_len` and the
    /// `stream_len` elements of `out` that start at `t * stream_len`.
    ///
    /// The arithmetic of an element is the arithmetic of
    /// [`mix_gate_mean`](Self::mix_gate_mean) on that row, so a row of a window
    /// and that row on its own agree to the last bit.
    #[allow(clippy::too_many_arguments)]
    fn mix_gate_mean_rows(
        &self,
        _normed: &Self::Buf,
        _gate: &Self::Buf,
        _streams: usize,
        _stream_len: usize,
        _rows: usize,
        _out: &mut Self::Buf,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("mix_gate_mean_rows"))
    }

    /// The silu of the convolution output of a gated delta net, split into the
    /// query, the key and the value, in one launch.
    ///
    /// `x` holds `2 * key_dim + value_dim` floats: the first run is the query,
    /// the second the key and the last the value. Each of the three outputs
    /// receives the silu of its own run.
    ///
    /// This is what a silu and three copies do one after the other, so the
    /// answers are the same to the last bit; what it saves is three launches of
    /// a few thousand floats each.
    fn gdn_split_silu(
        &self,
        _x: &Self::Buf,
        _key_dim: usize,
        _value_dim: usize,
        _q: &mut Self::Buf,
        _k: &mut Self::Buf,
        _v: &mut Self::Buf,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("gdn_split_silu"))
    }

    /// The norm of every head and a scale of the result, in one launch:
    /// `out[h * head_dim + d] = x[h * head_dim + d] * inv * weight[d] * scale`,
    /// where `inv` is the reciprocal of the root mean square of the head.
    ///
    /// `out` may be the buffer `x` is. This is what `rmsnorm_heads` and a scale
    /// do one after the other, with the same order of the multiplications.
    #[allow(clippy::too_many_arguments)]
    fn rmsnorm_heads_scaled(
        &self,
        _x: &Self::Buf,
        _weight: &Self::Buf,
        _heads: usize,
        _head_dim: usize,
        _eps: f32,
        _scale: f32,
        _out: &mut Self::Buf,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("rmsnorm_heads_scaled"))
    }

    /// `out[i] = x[i] * sigmoid(y[y_offset + i])` for `len` f32 elements: the
    /// gate of a gated delta net, whose second operand is a range of a larger
    /// projection.
    ///
    /// This is what a copy of that range and a `sigmoid_mul` do one after the
    /// other, so the answers are the same to the last bit.
    fn sigmoid_mul_offset(
        &self,
        _x: &Self::Buf,
        _y: &Self::Buf,
        _y_offset: usize,
        _len: usize,
        _out: &mut Self::Buf,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("sigmoid_mul_offset"))
    }

    /// `out[i] = 1 / (1 + exp(-x[i]))` for `len` f32 elements.
    ///
    /// The injection weights of a hyper-connection are turned into scatter
    /// weights centred on one with this, so that a zero injection is a plain
    /// residual add.
    fn sigmoid(
        &self,
        _x: &Self::Buf,
        _len: usize,
        _out: &mut Self::Buf,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("sigmoid"))
    }

    /// `out[i] = (1 / streams) * Σ_s x[s * stream_len + i]` for `streams`
    /// streams of `stream_len` f32 elements: the collapse of the parallel
    /// residual streams of a hyper-connection.
    fn stream_mean(
        &self,
        _x: &Self::Buf,
        _streams: usize,
        _stream_len: usize,
        _out: &mut Self::Buf,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("stream_mean"))
    }

    /// `residual[s * stream_len + i] += block[i] * w[s]`: the scatter of a
    /// block output back into the parallel residual streams of a
    /// hyper-connection, each stream scaled by its own weight.
    fn stream_axpy(
        &self,
        _residual: &mut Self::Buf,
        _block: &Self::Buf,
        _w: &Self::Buf,
        _streams: usize,
        _stream_len: usize,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("stream_axpy"))
    }

    /// The same scatter for every row of a window at once:
    /// `residual[t * streams * stream_len + s * stream_len + i] +=
    /// block[t * stream_len + i] * w[t * streams + s]`.
    ///
    /// `residual` holds `rows * streams * stream_len` elements, `block` holds
    /// `rows * stream_len` and `w` holds `rows * streams`. The arithmetic of
    /// an element is the arithmetic of [`Self::stream_axpy`] on its own row,
    /// so a window of rows and a row at a time agree to the last bit. A buffer
    /// that is too small for its part is refused and nothing is written.
    fn stream_axpy_rows(
        &self,
        _residual: &mut Self::Buf,
        _block: &Self::Buf,
        _w: &Self::Buf,
        _rows: usize,
        _streams: usize,
        _stream_len: usize,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("stream_axpy_rows"))
    }

    /// Copy `len` f32 elements from `src` starting at element `src_start` to
    /// `dst` starting at element `dst_start`.
    ///
    /// A range that runs past the end of either buffer is refused and nothing
    /// is written.
    fn copy_range(
        &self,
        _src: &Self::Buf,
        _src_start: usize,
        _dst: &mut Self::Buf,
        _dst_start: usize,
        _len: usize,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("copy_range"))
    }

    /// Split the interleaved query and gate of every head into two buffers.
    ///
    /// `src` holds the query and the gate of a head one after the other, so it
    /// holds `2 * heads * head_dim` elements. `q` receives the query of every
    /// head in order and `gate` the gate of every head in order, so each holds
    /// `heads * head_dim` elements. A buffer that is too small for its part is
    /// refused and nothing is written.
    fn split_q_gate(
        &self,
        _src: &Self::Buf,
        _heads: usize,
        _head_dim: usize,
        _q: &mut Self::Buf,
        _gate: &mut Self::Buf,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("split_q_gate"))
    }

    /// The gate of the recurrence and the beta of the correction of a gated
    /// delta net, from the projection the layer computes and the two small
    /// tensors the file carries.
    ///
    /// `ba` holds `2 * v_heads` elements, the beta of every value head and then
    /// the alpha of every value head. `dt` and `a` hold `v_heads` elements
    /// each, and `gate` and `beta` receive `v_heads` elements each. A buffer
    /// that is too small for its part is refused and nothing is written.
    fn gdn_gate_beta(
        &self,
        _ba: &Self::Buf,
        _dt: &Self::Buf,
        _a: &Self::Buf,
        _v_heads: usize,
        _gate: &mut Self::Buf,
        _beta: &mut Self::Buf,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("gdn_gate_beta"))
    }

    /// `x` scaled by the sigmoid of a value that lives on the device.
    ///
    /// `scalar` holds one element, and `x` and `out` hold `len` elements each.
    /// A buffer that is too small for its part is refused and nothing is
    /// written.
    fn sigmoid_scale(
        &self,
        _scalar: &Self::Buf,
        _x: &Self::Buf,
        _len: usize,
        _out: &mut Self::Buf,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("sigmoid_scale"))
    }

    /// `x` scaled row by row by the sigmoid of a value that lives on the
    /// device: `rows` vectors of `len` elements, and one scalar for each of
    /// them.
    ///
    /// `scalars` holds `rows` elements, and `x` and `out` hold `rows * len`
    /// elements each. The arithmetic of an element is the arithmetic of
    /// [`Self::sigmoid_scale`] on its own row, so a window of vectors and a
    /// vector at a time agree to the last bit. A buffer that is too small for
    /// its part is refused and nothing is written.
    fn sigmoid_scale_rows(
        &self,
        _scalars: &Self::Buf,
        _x: &Self::Buf,
        _rows: usize,
        _len: usize,
        _out: &mut Self::Buf,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("sigmoid_scale_rows"))
    }

    /// Makes sure the buffer a gathered projection copies its offsets into
    /// exists and holds `count` offsets.
    ///
    /// An allocation made while a stream is recording becomes part of the
    /// recording, and a recording that allocates replays once and then fails:
    /// the second replay has nothing to allocate from. So a caller that is about
    /// to record a gather asks for the buffer first, and a gather that would
    /// have to allocate while recording refuses rather than leaving a recording
    /// that dies on its second use.
    fn reserve_gather_offsets(&self, _count: usize) -> Result<(), KernelError> {
        Ok(())
    }

    /// Makes sure the buffer a gathered batched product copies its offsets,
    /// its group starts and its tokens into exists and holds `count` matrices
    /// and `tokens` tokens.
    ///
    /// The reason is the one [`reserve_gather_offsets`](Self::reserve_gather_offsets)
    /// gives: a recording that allocates replays once and then fails.
    fn reserve_gemm_gather(&self, _count: usize, _tokens: usize) -> Result<(), KernelError> {
        Ok(())
    }

    /// Whether this backend can record a sequence of launches and replay it.
    ///
    /// A caller asks this before it starts a recording rather than finding out
    /// from an error in the middle of a token. A backend that cannot record
    /// still refuses [`capture_begin`](Self::capture_begin), so a caller that
    /// does not ask is not misled.
    fn supports_capture(&self) -> bool {
        false
    }

    /// Starts recording what this backend is asked to do, instead of doing it.
    ///
    /// Nothing runs while a backend is recording: a launch is recorded, and
    /// anything that would wait for the device or ask it for memory is an
    /// error. A backend that cannot record says so rather than pretending it
    /// did.
    fn capture_begin(&self) -> Result<(), KernelError> {
        Err(Self::unimplemented("capture_begin"))
    }

    /// Ends the recording and keeps it under `slot`, so a later
    /// [`replay`](Self::replay) of that slot runs the same work with one call.
    fn capture_end(&self, _slot: u32) -> Result<(), KernelError> {
        Err(Self::unimplemented("capture_end"))
    }

    /// Runs what was recorded under `slot`, and says whether anything was.
    ///
    /// A slot that holds nothing is not an error: it is how a caller learns
    /// that it has to do the work itself.
    fn replay(&self, _slot: u32) -> Result<bool, KernelError> {
        Ok(false)
    }

    /// Forgets what was recorded under `slot`, so the next capture of it
    /// records the work again.
    fn forget_capture(&self, _slot: u32) {}

    /// The depthwise causal convolution of a gated delta net over `channels`,
    /// with a kernel of `taps` taps laid out `[tap][channel]` and a rolling
    /// state of the `taps - 1` previous samples of every channel.
    ///
    /// Tap `0` belongs to the oldest sample in the window and tap
    /// `taps - 1` to the current one, which is the order the reference reads
    /// them in.  `state` is advanced to hold the `taps - 1` most recent
    /// samples, oldest first, so the next call sees the same window.
    #[allow(clippy::too_many_arguments)]
    fn conv1d_depthwise(
        &self,
        _state: &mut Self::Buf,
        _x: &Self::Buf,
        _kernel: &Self::Buf,
        _channels: usize,
        _taps: usize,
        _out: &mut Self::Buf,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("conv1d_depthwise"))
    }

    /// One step of the gated delta rule.
    ///
    /// The state of every value head is a `head_dim × head_dim` matrix held
    /// transposed: element `e` of the row for output `d` sits at
    /// `h * head_dim * head_dim + d * head_dim + e`.  For each value head,
    /// with the key head at its own index modulo the key heads -- value head
    /// `h` reads key head `h % k_heads`, so with 16 key heads and 32 value
    /// heads the heads 0 and 16 share key head 0:
    ///
    /// 1. the whole state is multiplied by `gate[h]`;
    /// 2. `p[d] = Σ_e S[d][e] * k[e]` is the prediction the state makes;
    /// 3. `delta[d] = beta[h] * (v[d] - p[d])` is the error, scaled by beta;
    /// 4. `S[d][e] += delta[d] * k[e]` corrects the state along the key;
    /// 5. `out[d] = (1 / sqrt(head_dim)) * Σ_e S[d][e] * q[e]`.
    ///
    /// `q` and `k` hold `k_heads * head_dim` floats, `v` and `out` hold
    /// `v_heads * head_dim`, and `gate` and `beta` hold `v_heads`.
    #[allow(clippy::too_many_arguments)]
    fn gdn_delta_rule(
        &self,
        _q: &Self::Buf,
        _k: &Self::Buf,
        _v: &Self::Buf,
        _gate: &Self::Buf,
        _beta: &Self::Buf,
        _state: &mut Self::Buf,
        _k_heads: usize,
        _v_heads: usize,
        _head_dim: usize,
        _out: &mut Self::Buf,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("gdn_delta_rule"))
    }

    /// The gate of the recurrence and the beta of the correction of every token
    /// of a window: [`gdn_gate_beta`](Self::gdn_gate_beta) with `rows` rows of
    /// `2 * v_heads` floats in `ba` and `rows * v_heads` floats in `gate` and in
    /// `beta`.
    #[allow(clippy::too_many_arguments)]
    fn gdn_gate_beta_rows(
        &self,
        _ba: &Self::Buf,
        _dt: &Self::Buf,
        _a: &Self::Buf,
        _v_heads: usize,
        _rows: usize,
        _gate: &mut Self::Buf,
        _beta: &mut Self::Buf,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("gdn_gate_beta_rows"))
    }

    /// [`conv1d_depthwise`](Self::conv1d_depthwise) for `rows` tokens in a row:
    /// the rows of `x` are `row_stride` floats apart, `out` holds
    /// `rows * channels` floats, and the rolling state advances once for every
    /// token, so the state the window leaves is the state a token at a time
    /// leaves.
    ///
    /// The stride is not the channel count: the convolution reads the first
    /// `channels` floats of a row, and a caller whose rows carry more than the
    /// convolution reads says how far apart the rows are.
    #[allow(clippy::too_many_arguments)]
    fn conv1d_depthwise_rows(
        &self,
        _state: &mut Self::Buf,
        _x: &Self::Buf,
        _kernel: &Self::Buf,
        _channels: usize,
        _taps: usize,
        _rows: usize,
        _row_stride: usize,
        _out: &mut Self::Buf,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("conv1d_depthwise_rows"))
    }

    /// [`gdn_split_silu`](Self::gdn_split_silu) for `rows` tokens: `x` holds
    /// `rows` rows of `2 * key_dim + value_dim` floats, and the query, the key
    /// and the value receive `rows` rows of their own width.
    #[allow(clippy::too_many_arguments)]
    fn gdn_split_silu_rows(
        &self,
        _x: &Self::Buf,
        _key_dim: usize,
        _value_dim: usize,
        _rows: usize,
        _q: &mut Self::Buf,
        _k: &mut Self::Buf,
        _v: &mut Self::Buf,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("gdn_split_silu_rows"))
    }

    /// [`rmsnorm_heads_scaled`](Self::rmsnorm_heads_scaled) for `rows` tokens:
    /// row `t` owns the heads `t * heads .. (t + 1) * heads` of `x` and of
    /// `out`, and reads the weights of one head.
    #[allow(clippy::too_many_arguments)]
    fn rmsnorm_heads_scaled_rows(
        &self,
        _x: &Self::Buf,
        _weight: &Self::Buf,
        _heads: usize,
        _head_dim: usize,
        _rows: usize,
        _eps: f32,
        _scale: f32,
        _out: &mut Self::Buf,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("rmsnorm_heads_scaled_rows"))
    }

    /// [`rmsnorm_heads`](Self::rmsnorm_heads) for `rows` tokens, in place.
    #[allow(clippy::too_many_arguments)]
    fn rmsnorm_heads_rows(
        &self,
        _x: &mut Self::Buf,
        _weight: &Self::Buf,
        _heads: usize,
        _head_dim: usize,
        _rows: usize,
        _eps: f32,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("rmsnorm_heads_rows"))
    }

    /// [`sigmoid_mul_offset`](Self::sigmoid_mul_offset) for `rows` tokens: `x`
    /// and `out` hold `rows * len` floats and the gate of row `t` starts at
    /// `t * y_width + y_offset` of `y`.
    #[allow(clippy::too_many_arguments)]
    fn sigmoid_mul_offset_rows(
        &self,
        _x: &Self::Buf,
        _y: &Self::Buf,
        _y_offset: usize,
        _y_width: usize,
        _len: usize,
        _rows: usize,
        _out: &mut Self::Buf,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("sigmoid_mul_offset_rows"))
    }

    /// [`gdn_delta_rule`](Self::gdn_delta_rule) over `rows` tokens in a row: a
    /// scan, where a token at a time runs `rows` steps.
    ///
    /// `q` and `k` hold `rows` rows of `k_heads * head_dim` floats, `v` and
    /// `out` hold `rows` rows of `v_heads * head_dim`, and `gate` and `beta`
    /// hold `rows * v_heads`. The state is read once and written once for the
    /// whole window, and it is the state a token at a time leaves.
    #[allow(clippy::too_many_arguments)]
    fn gdn_delta_rule_rows(
        &self,
        _q: &Self::Buf,
        _k: &Self::Buf,
        _v: &Self::Buf,
        _gate: &Self::Buf,
        _beta: &Self::Buf,
        _state: &mut Self::Buf,
        _k_heads: usize,
        _v_heads: usize,
        _head_dim: usize,
        _rows: usize,
        _out: &mut Self::Buf,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("gdn_delta_rule_rows"))
    }

    /// Rotate a head with interleaved multi-modal positions, for a text token.
    ///
    /// A text token carries the position of the sequence on the first three
    /// axes and zero on the fourth, so the pairs whose section falls on the
    /// fourth axis are left alone and the others are rotated by the position
    /// of the token.  The pair of a rotated element is the one half the rotary
    /// width away, as in the NeoX convention.
    ///
    /// `sections` are the four section widths of the file.  The sector of a
    /// pair is `pair % (s0 + s1 + s2 + s3)`, and the axis is the one the
    /// reference picks: sector 1 modulo 3 below `3 * s1` is the second axis,
    /// sector 2 modulo 3 below `3 * s2` is the third, sector 0 modulo 3 below
    /// `3 * s0` is the first, and everything else is the fourth.
    fn rope_imrope(
        &self,
        _x: &mut Self::Buf,
        _p: RopeParams,
        _sections: [i64; 4],
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("rope_imrope"))
    }

    /// [`rope_imrope`](Self::rope_imrope) for `rows` tokens, in place: row `r`
    /// is rotated by the position `p.pos + r`, so one launch rotates a window
    /// and every token of it is rotated by its own position.
    fn rope_imrope_rows(
        &self,
        _x: &mut Self::Buf,
        _p: RopeParams,
        _rows: usize,
        _sections: [i64; 4],
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("rope_imrope_rows"))
    }

    /// [`split_q_gate`](Self::split_q_gate) for `rows` tokens: `src` holds
    /// `rows * 2 * heads * head_dim` floats, `q` and `gate` hold `rows * heads *
    /// head_dim` each, and the row of a token is the row of both.
    fn split_q_gate_rows(
        &self,
        _src: &Self::Buf,
        _heads: usize,
        _head_dim: usize,
        _rows: usize,
        _q: &mut Self::Buf,
        _gate: &mut Self::Buf,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("split_q_gate_rows"))
    }

    /// [`indexer_score`](Self::indexer_score) for `rows` tokens: `q` holds
    /// `rows * heads * head_dim` floats and `out` receives `rows * pools`, the
    /// scores of a token at `row * pools`.
    ///
    /// Every token is scored against every pool of `pooled`. A token that
    /// cannot see a pool is masked by the caller, which knows how many pools
    /// existed when the token was read.
    fn indexer_score_rows(
        &self,
        _q: &Self::Buf,
        _pooled: &Self::Buf,
        _heads: usize,
        _head_dim: usize,
        _pools: usize,
        _rows: usize,
        _out: &mut Self::Buf,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("indexer_score_rows"))
    }

    /// `out[p] = (1 / sqrt(head_dim)) * Σ_h relu(q_h · pooled_p)` for `pools`
    /// pooled keys: the score the lightning indexer of a sparse attention
    /// gives a pool.  The head weights are all the same scale, which is what
    /// the reference uses.
    ///
    /// `q` holds `heads * head_dim` floats and `pooled` holds
    /// `pools * head_dim`.
    #[allow(clippy::too_many_arguments)]
    fn indexer_score(
        &self,
        _q: &Self::Buf,
        _pooled: &Self::Buf,
        _heads: usize,
        _head_dim: usize,
        _pools: usize,
        _out: &mut Self::Buf,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("indexer_score"))
    }

    /// [`indexer_score`](Self::indexer_score) with a visibility mask: a pool
    /// that is not visible scores minus infinity, so no selection can pick it.
    #[allow(clippy::too_many_arguments)]
    fn indexer_score_masked(
        &self,
        _q: &Self::Buf,
        _pooled: &Self::Buf,
        _visible: &[bool],
        _heads: usize,
        _head_dim: usize,
        _pools: usize,
        _out: &mut Self::Buf,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("indexer_score_masked"))
    }

    /// The attention of one token over the cells a list names.
    ///
    /// A sparse attention reads only the cells an indexer kept, so the
    /// attention is a loop over a list of cells and not over the whole cache.
    /// `cells` holds the cell numbers in the order they are read; a cell named
    /// twice is read twice, because the list is the sequence the attention runs
    /// over and not a set.
    ///
    /// `q` holds `q_heads * head_dim` floats and `out` receives as many. `k_cache`
    /// and `v_cache` hold the cache of the layer: `kv_heads * head_dim` floats
    /// per cell, the heads of a cell one after the other. Head `h` reads key head
    /// `h / (q_heads / kv_heads)`, so `q_heads` has to be a whole number of
    /// groups of `kv_heads`.
    ///
    /// The cells are host values: a backend checks every one of them against the
    /// cache before it launches anything, so a cell that is not inside the cache
    /// is refused rather than read by a kernel.
    ///
    /// The softmax is over the kept cells alone, with the largest score taken
    /// out first so the exponentials cannot overflow.
    #[allow(clippy::too_many_arguments)]
    fn attention_cells(
        &self,
        _q: &Self::Buf,
        _k_cache: &Self::Buf,
        _v_cache: &Self::Buf,
        _cells: &[u32],
        _q_heads: usize,
        _kv_heads: usize,
        _head_dim: usize,
        _out: &mut Self::Buf,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("attention_cells"))
    }

    /// The attention of a window of tokens, over the cells each token keeps, in
    /// one call.
    ///
    /// `cells` is the list of every token of the window, one token after the
    /// other, and `offsets` says where each of them starts: `offsets` holds one
    /// more number than the window has tokens, its first number is 0, its last
    /// number is the length of `cells`, and it never goes down. The token `t`
    /// reads `cells[offsets[t]..offsets[t + 1]]`, in that order, and a cell named
    /// twice in the list of a token is read twice.
    ///
    /// `q` holds `tokens * q_heads * head_dim` floats, the query of a token
    /// after the query of the token before it, and `out` receives as many in the
    /// same order. The cache and the heads are those of
    /// [`attention_cells`](Self::attention_cells), and the answer of a token is
    /// the answer that kernel gives for that token.
    ///
    /// A backend keeps the scores of one token in the shared memory of a block,
    /// so it refuses a window whose longest list does not fit rather than
    /// reading memory that is not there. A caller that is refused answers the
    /// window a token at a time instead, and says so rather than failing.
    #[allow(clippy::too_many_arguments)]
    fn attention_cells_rows(
        &self,
        _q: &Self::Buf,
        _k_cache: &Self::Buf,
        _v_cache: &Self::Buf,
        _cells: &[u32],
        _offsets: &[u32],
        _q_heads: usize,
        _kv_heads: usize,
        _head_dim: usize,
        _out: &mut Self::Buf,
    ) -> Result<(), KernelError> {
        Err(Self::unimplemented("attention_cells_rows"))
    }

    /// Makes sure the scratch an attention over `cells` cells of `q_heads` heads
    /// needs exists.
    ///
    /// An allocation made while a stream is recording becomes part of the
    /// recording, and a recording that allocates replays once and then fails:
    /// the second replay has nothing to allocate from. So a caller that is about
    /// to record an attention asks for the scratch first, and an attention that
    /// would have to allocate says so instead of quietly recording an allocation.
    fn reserve_attention_cells(&self, _cells: usize, _q_heads: usize) -> Result<(), KernelError> {
        Err(Self::unimplemented("reserve_attention_cells"))
    }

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

    /// How many times each kernel was launched since the counters were last
    /// forgotten, or `None` when this backend does not measure.
    ///
    /// A backend that does not measure reports nothing at all rather than an
    /// empty histogram, so a reader never reads "no kernel was launched" where
    /// no count was taken. The names are the names the kernels were launched
    /// under, and the counts add up to [`BackendStats::launches`].
    fn launch_histogram(&self) -> Option<Vec<(String, u64)>> {
        None
    }

    /// What the device-to-host copies cost, by the site that made them, or
    /// `None` when this backend does not measure.
    ///
    /// The names are the names of the [`DownloadScope`]s the copies were made
    /// in, plus [`UNLABELLED_SITE`] for the copies made outside every scope. A
    /// backend that does not measure reports nothing at all rather than an
    /// empty list, so a reader never reads "no download was made" where no
    /// count was taken. The bytes and the time of the sites add up to
    /// [`BackendStats::download_bytes`] and [`BackendStats::download_nanos`].
    fn download_sites(&self) -> Option<Vec<DownloadSite>> {
        None
    }

    /// What the host-to-device copies cost, by the site that made them, or
    /// `None` when this backend does not measure.
    ///
    /// The names are the names of the [`UploadScope`]s the copies were made in,
    /// plus [`UNLABELLED_SITE`] for the copies made outside every scope. A
    /// backend that does not measure reports nothing at all rather than an
    /// empty list, so a reader never reads "no upload was made" where no count
    /// was taken. The bytes and the time of the sites add up to
    /// [`BackendStats::upload_bytes`] and [`BackendStats::upload_nanos`].
    fn upload_sites(&self) -> Option<Vec<UploadSite>> {
        None
    }

    /// Forgets the counters, so a measurement starts from zero.
    fn reset_stats(&self) {}
}

/// The name the copies made outside every scope are counted under, in either
/// direction.
pub const UNLABELLED_SITE: &str = "(no site)";

thread_local! {
    /// The site the thread is inside, or `None` when it is inside none.
    static DOWNLOAD_SITE: Cell<Option<&'static str>> = const { Cell::new(None) };
}

/// The site the downloads of this thread are counted under right now, or `None`
/// when the thread is inside no scope.
pub fn download_site() -> Option<&'static str> {
    DOWNLOAD_SITE.try_with(|site| site.get()).unwrap_or(None)
}

/// Names the downloads a thread makes until the scope is dropped.
///
/// The counters of a backend add every device-to-host copy into one number, so
/// a run that spends 17 ms a token downloading says nothing about which copy
/// that was. A scope says which of them a measurement is looking at.
///
/// A scope nests: the innermost one names the downloads made inside it, and
/// dropping it restores the scope around it. A scope is released by a panic as
/// well, so one failing call site cannot mislabel the downloads that follow it.
///
/// The name is a `&'static str`, so naming a site costs no allocation on the
/// copies that follow it.
pub struct DownloadScope {
    /// The site that was named before this one, restored when this one ends.
    previous: Option<&'static str>,
}

impl DownloadScope {
    /// Names the downloads of this thread `name` until the returned scope is
    /// dropped.
    pub fn new(name: &'static str) -> Self {
        let previous = download_site();
        let _ = DOWNLOAD_SITE.try_with(|site| site.set(Some(name)));
        Self { previous }
    }
}

impl Drop for DownloadScope {
    fn drop(&mut self) {
        let _ = DOWNLOAD_SITE.try_with(|site| site.set(self.previous));
    }
}

/// What the downloads of one site cost.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DownloadSite {
    /// The name of the scope the downloads were made in.
    pub name: String,
    /// How many copies were made.
    pub calls: u64,
    /// The bytes those copies moved.
    pub bytes: u64,
    /// The nanoseconds those copies took, which includes the work the device
    /// had not finished when the host asked for the bytes.
    pub nanos: u64,
}

thread_local! {
    /// The site the thread is inside, or `None` when it is inside none.
    static UPLOAD_SITE: Cell<Option<&'static str>> = const { Cell::new(None) };
}

/// The site the uploads of this thread are counted under right now, or `None`
/// when the thread is inside no scope.
pub fn upload_site() -> Option<&'static str> {
    UPLOAD_SITE.try_with(|site| site.get()).unwrap_or(None)
}

/// Names the uploads a thread makes until the scope is dropped.
///
/// The counters of a backend add every host-to-device copy into one number, so
/// a prompt that moves three gigabytes onto the card says nothing about which
/// weights those were. A scope says which of them a measurement is looking at.
///
/// A scope nests: the innermost one names the uploads made inside it, and
/// dropping it restores the scope around it. A scope is released by a panic as
/// well, so one failing call site cannot mislabel the uploads that follow it.
/// A scope names uploads only: the downloads made inside it are counted under
/// the [`DownloadScope`] they are inside, or under no site at all.
///
/// The name is a `&'static str`, so naming a site costs no allocation on the
/// copies that follow it.
pub struct UploadScope {
    /// The site that was named before this one, restored when this one ends.
    previous: Option<&'static str>,
}

impl UploadScope {
    /// Names the uploads of this thread `name` until the returned scope is
    /// dropped.
    pub fn new(name: &'static str) -> Self {
        let previous = upload_site();
        let _ = UPLOAD_SITE.try_with(|site| site.set(Some(name)));
        Self { previous }
    }
}

impl Drop for UploadScope {
    fn drop(&mut self) {
        let _ = UPLOAD_SITE.try_with(|site| site.set(self.previous));
    }
}

/// What the uploads of one site cost.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct UploadSite {
    /// The name of the scope the uploads were made in.
    pub name: String,
    /// How many copies were made.
    pub calls: u64,
    /// The bytes those copies moved.
    pub bytes: u64,
    /// The nanoseconds those copies took, which includes allocating the device
    /// buffer a copy lands in.
    pub nanos: u64,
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

/// The most vectors one batched launch computes.
///
/// The batched kernels keep one accumulator per vector in a fixed array of this
/// size, so the host splits a longer batch into several launches. The number is
/// the `BARRACUDA_GEMM_MAX_BATCH` of `kernels/gemv.cu`.
pub const GEMM_MAX_BATCH: usize = 16;

/// The checks every `gemm` has to pass, shared by both backends so that the
/// device refuses exactly what the CPU reference refuses.
///
/// The returned layout describes the weight block that was asked for. A request
/// that does not fit in the buffers it names is an error, never a read past the
/// end of an allocation.
pub(crate) fn gemm_layout(
    ty: GgmlType,
    w_len: usize,
    rows: usize,
    cols: usize,
    batch: usize,
    x_len: usize,
    y_len: usize,
) -> Result<GemvLayout, KernelError> {
    // The kernels read whole ggml blocks, so a column count that is not a
    // multiple of the block size is refused rather than truncated.
    let row_bytes = quant::byte_len(ty.id(), cols as u64)?;
    let need = rows.checked_mul(row_bytes).ok_or_else(|| {
        KernelError::Backend("gemm: the weight block size does not fit in a usize".into())
    })?;
    if w_len < need {
        return Err(KernelError::BadSize {
            name: "gemm weight",
            got: w_len,
            want: need,
        });
    }
    let x_want = batch
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| {
            KernelError::Backend("gemm: the activation size does not fit in a usize".into())
        })?;
    if x_len < x_want {
        return Err(KernelError::BadSize {
            name: "gemm x",
            got: x_len,
            want: x_want,
        });
    }
    let y_want = batch
        .checked_mul(rows)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| {
            KernelError::Backend("gemm: the answer size does not fit in a usize".into())
        })?;
    if y_len < y_want {
        return Err(KernelError::BadSize {
            name: "gemm y",
            got: y_len,
            want: y_want,
        });
    }
    Ok(GemvLayout { row_bytes, need })
}

/// The checks every `weighted_sum_rows` has to pass, shared by both backends so
/// that the device refuses exactly what the CPU reference refuses.
///
/// A row that owns a list which reaches past the end of the inputs or of the
/// weights is an error, never a read past the end of an allocation: the lists
/// live on the device, so this is the one place that sees them.
pub(crate) fn weighted_sum_rows_layout(
    inputs_len: usize,
    weights_len: usize,
    first: &[u32],
    counts: &[u32],
    rows: usize,
    len: usize,
    out_len: usize,
) -> Result<(), KernelError> {
    for (name, list) in [
        ("weighted_sum_rows first", first),
        ("weighted_sum_rows counts", counts),
    ] {
        if list.len() < rows {
            return Err(KernelError::BadSize {
                name,
                got: list.len(),
                want: rows,
            });
        }
    }
    let out_want = rows
        .checked_mul(len)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| {
            KernelError::Backend(
                "weighted_sum_rows: the answer size does not fit in a usize".into(),
            )
        })?;
    if out_len < out_want {
        return Err(KernelError::BadSize {
            name: "weighted_sum_rows out",
            got: out_len,
            want: out_want,
        });
    }
    for t in 0..rows {
        let from = first[t] as usize;
        let n = counts[t] as usize;
        let end = from
            .checked_add(n)
            .ok_or_else(|| KernelError::Backend("weighted_sum_rows: the lists overflow".into()))?;
        let reach = end
            .checked_mul(len)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| {
                KernelError::Backend(
                    "weighted_sum_rows: the input size does not fit in a usize".into(),
                )
            })?;
        if inputs_len < reach {
            return Err(KernelError::BadSize {
                name: "weighted_sum_rows inputs",
                got: inputs_len,
                want: reach,
            });
        }
        let weight_want = end.checked_mul(4).ok_or_else(|| {
            KernelError::Backend(
                "weighted_sum_rows: the weight size does not fit in a usize".into(),
            )
        })?;
        if weights_len < weight_want {
            return Err(KernelError::BadSize {
                name: "weighted_sum_rows weights",
                got: weights_len,
                want: weight_want,
            });
        }
    }
    Ok(())
}

/// The checks every `gemm_gather` has to pass, shared by both backends so that
/// the device refuses exactly what the CPU reference refuses.
///
/// Returns the bytes one matrix occupies. A request that does not fit in the
/// buffers it names is an error, never a read past the end of an allocation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_gather_layout(
    ty: GgmlType,
    w_len: usize,
    offsets: &[u64],
    rows: usize,
    cols: usize,
    count: usize,
    starts: &[u32],
    x_rows: &[u32],
    y_rows: &[u32],
    x_len: usize,
    y_len: usize,
) -> Result<usize, KernelError> {
    // The kernels read whole ggml blocks, so a column count that is not a
    // multiple of the block size is refused rather than truncated.
    let row_bytes = quant::byte_len(ty.id(), cols as u64)?;
    let block_bytes = quant::type_size(ty.id())?;
    let matrix_bytes = rows.checked_mul(row_bytes).ok_or_else(|| {
        KernelError::Backend("gemm_gather: the matrix size does not fit in a usize".into())
    })?;
    if offsets.len() < count {
        return Err(KernelError::BadSize {
            name: "gemm_gather offsets",
            got: offsets.len(),
            want: count,
        });
    }
    for offset in offsets.iter().take(count) {
        let offset = *offset as usize;
        let end = offset
            .checked_add(matrix_bytes)
            .ok_or(KernelError::BadSize {
                name: "gemm_gather weights",
                got: w_len,
                want: usize::MAX,
            })?;
        if end > w_len {
            return Err(KernelError::BadSize {
                name: "gemm_gather weights",
                got: w_len,
                want: end,
            });
        }
        // A matrix has to start on a block boundary, or the kernel would
        // decode the wrong bytes.
        if offset % block_bytes != 0 {
            return Err(KernelError::Backend(format!(
                "gemm_gather: the offset {offset} is not a multiple of the {block_bytes} bytes of a {ty:?} block"
            )));
        }
    }

    let want_starts = count
        .checked_add(1)
        .ok_or_else(|| KernelError::Backend("gemm_gather: too many matrices".into()))?;
    if starts.len() < want_starts {
        return Err(KernelError::BadSize {
            name: "gemm_gather starts",
            got: starts.len(),
            want: want_starts,
        });
    }
    if starts[0] != 0 {
        return Err(KernelError::Backend(format!(
            "gemm_gather: the first matrix starts at token {}, not at 0",
            starts[0]
        )));
    }
    for pair in starts.windows(2).take(count) {
        if pair[1] < pair[0] {
            return Err(KernelError::Backend(format!(
                "gemm_gather: the token groups are not in order: {} comes after {}",
                pair[1], pair[0]
            )));
        }
    }
    let used = starts[count] as usize;
    for (name, list) in [("x rows", x_rows), ("y rows", y_rows)] {
        if used > list.len() {
            return Err(KernelError::BadSize {
                name: "gemm_gather tokens",
                got: list.len(),
                want: used,
            });
        }
        // The buffers have to reach the largest row the groups name, so a row
        // index that names a row of `x` or `y` that is not there is refused
        // here rather than read by a kernel.
        let largest = list[..used].iter().copied().max().unwrap_or(0) as usize;
        let reach = largest
            .checked_add(1)
            .ok_or_else(|| KernelError::Backend("gemm_gather: the token count overflows".into()))?;
        let want = if name == "x rows" {
            reach
                .checked_mul(cols)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| {
                    KernelError::Backend(
                        "gemm_gather: the activation size does not fit in a usize".into(),
                    )
                })?
        } else {
            reach
                .checked_mul(rows)
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| {
                    KernelError::Backend(
                        "gemm_gather: the answer size does not fit in a usize".into(),
                    )
                })?
        };
        let got = if name == "x rows" { x_len } else { y_len };
        if got < want {
            return Err(KernelError::BadSize {
                name: if name == "x rows" {
                    "gemm_gather x"
                } else {
                    "gemm_gather y"
                },
                got,
                want,
            });
        }
    }
    Ok(matrix_bytes)
}
