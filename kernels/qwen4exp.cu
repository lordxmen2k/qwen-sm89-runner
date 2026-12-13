// The operations a qwen4exp block needs and no other architecture asked for:
// the hyper-connection mixer, the gated delta net and the lightning indexer
// of a sparse attention.
//
// Every kernel here has a CPU twin in crates/kernels/src/cpu_ref.rs, and that
// twin is the oracle. Where the two could disagree on rounding, the device
// side follows the host: the CPU reference computes `1.0 / sqrt(x)` with a
// correctly rounded sqrt and a correctly rounded division, so the kernels use
// `1.0f / sqrtf(x)` rather than `rsqrtf(x)`, which is only accurate to about
// two ulp. The remaining differences are the order of the reductions, which
// move a result by a few ulp at most.
//
// A buffer that one launch reads and writes is taken as a plain `float*` and
// not as a `const float* __restrict__`: the read-only data cache that the
// `const` form enables is not coherent with the writes of the same launch.
//
// A buffer that two threads of one launch both touch is owned by one of them:
// the depthwise convolution gives a channel to a thread and the delta rule
// gives a row of a head to a thread, so no two threads write the same element
// and no barrier is needed.

#include <math_constants.h>

// ------------------------------------------------------------ rmsnorm_grouped

// One block per group, the same tree reduction over shared memory that the
// plain rmsnorm kernel does, but over the elements of one group instead of
// over the whole buffer. blockDim must be a power of two; the launcher fixes
// it at 256.
extern "C" __global__ void rmsnorm_grouped(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    unsigned int groups,
    unsigned int group_len,
    float eps)
{
    extern __shared__ float sdata[];
    const unsigned int g = blockIdx.x;
    if (g >= groups) {
        return;
    }
    const size_t off = (size_t)g * group_len;
    const unsigned int tid = threadIdx.x;

    float ss = 0.0f;
    for (unsigned int i = tid; i < group_len; i += blockDim.x) {
        const float v = x[off + i];
        ss += v * v;
    }
    sdata[tid] = ss;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    const float inv = 1.0f / sqrtf(sdata[0] / (float)group_len + eps);
    for (unsigned int i = tid; i < group_len; i += blockDim.x) {
        out[off + i] = x[off + i] * inv * w[off + i];
    }
}

// The same norm for every row of a window at once: one block per group of one
// row, the same tree reduction over the elements of that group. The weights are
// the weights of one row, so a block reads `w` at the offset of its group and
// not at the offset of its row.
extern "C" __global__ void rmsnorm_grouped_rows(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    unsigned int groups,
    unsigned int group_len,
    unsigned int rows,
    float eps)
{
    extern __shared__ float sdata[];
    const unsigned int g = blockIdx.x;
    const unsigned int t = blockIdx.y;
    if (g >= groups || t >= rows) {
        return;
    }
    const size_t row = (size_t)t * groups * group_len;
    const size_t off = row + (size_t)g * group_len;
    const size_t woff = (size_t)g * group_len;
    const unsigned int tid = threadIdx.x;

    float ss = 0.0f;
    for (unsigned int i = tid; i < group_len; i += blockDim.x) {
        const float v = x[off + i];
        ss += v * v;
    }
    sdata[tid] = ss;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    const float inv = 1.0f / sqrtf(sdata[0] / (float)group_len + eps);
    for (unsigned int i = tid; i < group_len; i += blockDim.x) {
        out[off + i] = x[off + i] * inv * w[woff + i];
    }
}

// -------------------------------------------------------------- elementwise

// The gate of a hyper-connection mixer and of a gated delta net is a sigmoid
// and not a silu: this is the one numerical difference between this gated
// delta net and the one before it.
extern "C" __global__ void sigmoid_mul(
    const float* __restrict__ x,
    const float* __restrict__ y,
    float* __restrict__ out,
    unsigned int len)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) {
        return;
    }
    out[i] = x[i] / (1.0f + expf(-y[i]));
}

extern "C" __global__ void silu(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned int len)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) {
        return;
    }
    const float v = x[i];
    out[i] = v / (1.0f + expf(-v));
}

extern "C" __global__ void sigmoid(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned int len)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) {
        return;
    }
    out[i] = 1.0f / (1.0f + expf(-x[i]));
}

// The two halves of the merged projection of a hyper-connection mixer, in one
// launch. This is what a scale, two copies and a silu do one after the other,
// in the same order; the scale is a plain multiplication, as the host does it.
extern "C" __global__ void mix_split_silu(
    const float* __restrict__ merged,
    float* __restrict__ low_activated,
    float* __restrict__ inject,
    unsigned int low_rank,
    unsigned int streams,
    float scale)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < low_rank) {
        const float v = merged[i] * scale;
        low_activated[i] = v / (1.0f + expf(-v));
    } else if (i < low_rank + streams) {
        inject[i - low_rank] = merged[i] * scale;
    }
}

// The gate of a hyper-connection mixer and the mean of its streams, in one
// launch: what sigmoid_mul and stream_mean do one after the other, with the
// same order of the additions and the same multiplication by the reciprocal of
// the stream count, so the two agree on the rounding of the division.
extern "C" __global__ void mix_gate_mean(
    const float* __restrict__ normed,
    const float* __restrict__ gate,
    float* __restrict__ out,
    unsigned int streams,
    unsigned int stream_len)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= stream_len) {
        return;
    }
    float acc = 0.0f;
    for (unsigned int s = 0; s < streams; ++s) {
        const size_t at = (size_t)s * stream_len + i;
        acc += normed[at] / (1.0f + expf(-gate[at]));
    }
    out[i] = acc * (1.0f / (float)streams);
}

// The same two halves for every row of a window at once: row `t` owns the
// `low_rank + streams` elements of `merged` that start at `t * (low_rank +
// streams)`, the `low_rank` elements of `low_activated` that start at
// `t * low_rank` and the `streams` elements of `inject` that start at
// `t * streams`.
extern "C" __global__ void mix_split_silu_rows(
    const float* __restrict__ merged,
    float* __restrict__ low_activated,
    float* __restrict__ inject,
    unsigned int low_rank,
    unsigned int streams,
    unsigned int rows,
    float scale)
{
    const unsigned int width = low_rank + streams;
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * width) {
        return;
    }
    const unsigned int t = idx / width;
    const unsigned int i = idx - t * width;
    if (i < low_rank) {
        const float v = merged[idx] * scale;
        low_activated[(size_t)t * low_rank + i] = v / (1.0f + expf(-v));
    } else {
        inject[(size_t)t * streams + (i - low_rank)] = merged[idx] * scale;
    }
}

// The gate of a hyper-connection mixer and the mean of its streams, for every
// row of a window at once: one thread per element of one row, which owns the
// `streams` elements it adds, so the arithmetic of an element is the arithmetic
// of `mix_gate_mean` on that row.
extern "C" __global__ void mix_gate_mean_rows(
    const float* __restrict__ normed,
    const float* __restrict__ gate,
    float* __restrict__ out,
    unsigned int streams,
    unsigned int stream_len,
    unsigned int rows)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int t = blockIdx.y;
    if (i >= stream_len || t >= rows) {
        return;
    }
    const size_t row = (size_t)t * streams * stream_len;
    float acc = 0.0f;
    for (unsigned int s = 0; s < streams; ++s) {
        const size_t at = row + (size_t)s * stream_len + i;
        acc += normed[at] / (1.0f + expf(-gate[at]));
    }
    out[(size_t)t * stream_len + i] = acc * (1.0f / (float)streams);
}

// ------------------------------------------------------------- hyper-connection

// The collapse of the parallel residual streams of a hyper-connection: the
// mean of the streams, element by element. The scale is a multiplication by
// the reciprocal of the stream count, as the host does it, so the two agree
// on the rounding of the division.
extern "C" __global__ void stream_mean(
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned int streams,
    unsigned int stream_len)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= stream_len) {
        return;
    }
    float acc = 0.0f;
    for (unsigned int s = 0; s < streams; ++s) {
        acc += x[(size_t)s * stream_len + i];
    }
    out[i] = acc * (1.0f / (float)streams);
}

// The scatter of a block output back into the parallel residual streams, each
// stream scaled by its own weight. `residual` is read and written by the same
// thread, so it is a plain pointer and not a read-only one.
extern "C" __global__ void stream_axpy(
    float* __restrict__ residual,
    const float* __restrict__ block,
    const float* __restrict__ w,
    unsigned int streams,
    unsigned int stream_len)
{
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= streams * stream_len) {
        return;
    }
    const unsigned int s = idx / stream_len;
    const unsigned int i = idx % stream_len;
    residual[(size_t)s * stream_len + i] += block[i] * w[s];
}

// The same scatter for every row of a window at once: row `t` owns the streams
// `t * streams .. (t + 1) * streams` of `residual`, the `stream_len` elements
// of `block` that start at `t * stream_len`, and the weights that start at
// `t * streams`.
//
// One thread owns one element of one stream of one row and reads it before it
// writes it, so the arithmetic of an element is the arithmetic of `stream_axpy`
// on that row and a window of rows and a row at a time agree to the last bit.
extern "C" __global__ void stream_axpy_rows(
    float* __restrict__ residual,
    const float* __restrict__ block,
    const float* __restrict__ w,
    unsigned int rows,
    unsigned int streams,
    unsigned int stream_len)
{
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * streams * stream_len) {
        return;
    }
    const unsigned int t = idx / (streams * stream_len);
    const unsigned int rest = idx - t * streams * stream_len;
    const unsigned int s = rest / stream_len;
    const unsigned int i = rest % stream_len;
    residual[(size_t)t * streams * stream_len + (size_t)s * stream_len + i] +=
        block[(size_t)t * stream_len + i] * w[(size_t)t * streams + s];
}

// ------------------------------------------------------------------ copy_range

// A copy of a range of one buffer into a range of another. The two buffers
// are never the same one: the caller copies the source range into a scratch
// buffer first and the scratch into the destination afterwards, which is how
// the host reference keeps the semantics of a range that overlaps itself.
// A copy that read and wrote one buffer at once would race with itself, so
// the kernel below always copies between two different buffers.
extern "C" __global__ void copy_range(
    const float* __restrict__ src,
    unsigned int src_start,
    float* __restrict__ dst,
    unsigned int dst_start,
    unsigned int len)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) {
        return;
    }
    dst[dst_start + i] = src[src_start + i];
}

// The silu of the convolution output of a gated delta net, split into the
// query, the key and the value, in one launch. `x` holds two runs of `key_dim`
// and one of `value_dim`: the first two runs are the query and the key, the
// last is the value. This is what a silu and three copies do one after the
// other, with the same arithmetic on every element.
extern "C" __global__ void gdn_split_silu(
    const float* __restrict__ x,
    float* __restrict__ q,
    float* __restrict__ k,
    float* __restrict__ v,
    unsigned int key_dim,
    unsigned int value_dim)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < key_dim) {
        const float a = x[i];
        q[i] = a / (1.0f + expf(-a));
        const float b = x[key_dim + i];
        k[i] = b / (1.0f + expf(-b));
    }
    if (i < value_dim) {
        const float c = x[2u * key_dim + i];
        v[i] = c / (1.0f + expf(-c));
    }
}

// The norm of every head and a scale of the result, in one launch: what
// rmsnorm_heads and a scale do one after the other, with the same order of the
// multiplications. `out` may be the buffer `x` is, because the reduction reads
// a head before the loop that writes it.
extern "C" __global__ void rmsnorm_heads_scaled(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    unsigned int heads,
    unsigned int head_dim,
    float eps,
    float scale)
{
    extern __shared__ float sdata[];
    const unsigned int h = blockIdx.x;
    if (h >= heads) {
        return;
    }
    const float* xh = x + (size_t)h * head_dim;
    float* oh = out + (size_t)h * head_dim;
    const unsigned int tid = threadIdx.x;

    float ss = 0.0f;
    for (unsigned int i = tid; i < head_dim; i += blockDim.x) {
        ss += xh[i] * xh[i];
    }
    sdata[tid] = ss;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    const float inv = 1.0f / sqrtf(sdata[0] / (float)head_dim + eps);
    for (unsigned int i = tid; i < head_dim; i += blockDim.x) {
        oh[i] = xh[i] * inv * w[i] * scale;
    }
}

// The sigmoid gate of a gated delta net, whose second operand starts at an
// offset of its buffer: what a copy of that range and a sigmoid_mul do one
// after the other.
extern "C" __global__ void sigmoid_mul_offset(
    const float* __restrict__ x,
    const float* __restrict__ y,
    float* __restrict__ out,
    unsigned int y_offset,
    unsigned int len)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) {
        return;
    }
    out[i] = x[i] / (1.0f + expf(-y[y_offset + i]));
}

// ------------------------------------------------------------------- conv1d

// The depthwise causal convolution of a gated delta net. One thread per
// channel: a thread reads the taps of its own channel, writes its own
// output and advances its own part of the rolling state, so no two threads
// touch the same element. Tap 0 belongs to the oldest sample of the window
// and tap `taps - 1` to the current one.
extern "C" __global__ void conv1d_depthwise(
    float* __restrict__ state,
    const float* __restrict__ x,
    const float* __restrict__ kernel,
    unsigned int channels,
    unsigned int taps,
    float* __restrict__ out)
{
    const unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) {
        return;
    }
    const unsigned int history = taps - 1;

    float acc = 0.0f;
    for (unsigned int t = 0; t < history; ++t) {
        acc += state[(size_t)t * channels + c] * kernel[(size_t)t * channels + c];
    }
    acc += x[c] * kernel[(size_t)history * channels + c];
    out[c] = acc;

    // The window advances: the oldest sample leaves and the current one
    // becomes the newest of the history.
    for (unsigned int t = 0; t + 1 < history; ++t) {
        state[(size_t)t * channels + c] = state[(size_t)(t + 1) * channels + c];
    }
    if (history > 0) {
        state[(size_t)(history - 1) * channels + c] = x[c];
    }
}

// ------------------------------------------------------------- gated delta net

// One step of the gated delta rule, one block per value head.
//
// The state of a head is a head_dim x head_dim matrix held transposed: the
// element `e` of the row for output `d` sits at
// h * head_dim * head_dim + d * head_dim + e. The rows of a head are
// independent of each other -- the prediction of a row reads that row and
// the correction writes that row -- so a thread may own a whole row and no
// barrier is needed.
//
// The threads that share one row of the state.
//
// A row is read four times and written three times by every token of a window,
// and a row of 128 floats owned by one thread leaves the card with 4096
// threads: 128 blocks of 32, about 4% of what it can hold. Splitting a row
// across `split` threads multiplies the threads without changing what the row
// computes, at the cost of one butterfly per sum.
//
// `split` is a power of two no larger than a warp, so the lanes of a group are
// consecutive and the butterfly stays inside one warp. Both kernels of the
// recurrence take the same `split` and use this partition and this reduction,
// in the same order, so a window and a token at a time still agree to the last
// bit.
__device__ __forceinline__ void barracuda_gdn_span(
    unsigned int head_dim,
    unsigned int split,
    unsigned int part,
    unsigned int* first,
    unsigned int* count)
{
    const unsigned int per = head_dim / split;
    const unsigned int rem = head_dim % split;
    *first = part * per + (part < rem ? part : rem);
    *count = per + (part < rem ? 1u : 0u);
}

// The sum of a value over the group that shares a row. Every lane of the group
// leaves with the whole sum. The mask names the lanes of the group and nothing
// else, so a warp whose other groups are not in this step is still correct.
//
// A group of a whole warp is named without a shift: `1u << 32` is not defined,
// and the card happens to leave a zero there, which the subtraction then turns
// into every lane. Nothing here may depend on that.
__device__ __forceinline__ float barracuda_gdn_group_sum(
    float value, unsigned int split, unsigned int part)
{
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int lanes = split >= 32u ? 0xffffffffu : (1u << split) - 1u;
    const unsigned int mask = lanes << (lane - part);
    for (unsigned int offset = split >> 1u; offset > 0u; offset >>= 1u) {
        value += __shfl_xor_sync(mask, value, offset);
    }
    return value;
}

// The key head of a value head is its own index modulo the key heads, so
// with 16 key heads and 32 value heads the heads 0 and 16 share key head 0.
// The output carries the scale of the reference op; the state does not.
extern "C" __global__ void gdn_delta_rule(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    float* __restrict__ state,
    unsigned int k_heads,
    unsigned int v_heads,
    unsigned int head_dim,
    unsigned int split,
    float* __restrict__ out)
{
    const unsigned int h = blockIdx.x;
    if (h >= v_heads) {
        return;
    }
    const unsigned int part = threadIdx.x % split;
    const unsigned int group = blockDim.x / split;
    const unsigned int kh = h % k_heads;
    const size_t base = (size_t)h * head_dim * head_dim;
    const float g = gate[h];
    const float b = beta[h];
    const float* krow = k + (size_t)kh * head_dim;
    const float* qrow = q + (size_t)kh * head_dim;
    const float scale = 1.0f / sqrtf((float)head_dim);
    unsigned int first = 0u;
    unsigned int count = 0u;
    barracuda_gdn_span(head_dim, split, part, &first, &count);

    // Every thread of a group owns the same row, so a group leaves the loop
    // together and the butterfly below always has all of its lanes.
    for (unsigned int d = threadIdx.x / split; d < head_dim; d += group) {
        float* row = state + base + (size_t)d * head_dim;

        // 1. the decay of the whole row.
        for (unsigned int e = first; e < first + count; ++e) {
            row[e] *= g;
        }
        // 2. the prediction the state makes.
        float prediction = 0.0f;
        for (unsigned int e = first; e < first + count; ++e) {
            prediction += row[e] * krow[e];
        }
        prediction = barracuda_gdn_group_sum(prediction, split, part);
        // 3. and 4. the error, scaled by beta, and the correction along the key.
        const float delta = b * (v[(size_t)h * head_dim + d] - prediction);
        for (unsigned int e = first; e < first + count; ++e) {
            row[e] += delta * krow[e];
        }
        // 5. the output, read with the query.
        float acc = 0.0f;
        for (unsigned int e = first; e < first + count; ++e) {
            acc += row[e] * qrow[e];
        }
        acc = barracuda_gdn_group_sum(acc, split, part);
        if (part == 0u) {
            out[(size_t)h * head_dim + d] = acc * scale;
        }
    }
}

// ----------------------------------------------------------------- rope_imrope

// The rotary embedding of a head with interleaved multi-modal positions, for
// a text token: the position of the sequence on the first three axes and zero
// on the fourth, so the pairs of the fourth axis are left alone. The pair of
// a rotated element is the one half the rotary width away, as in the NeoX
// convention.
//
// The four section widths are unsigned here. The host refuses a negative
// section and a section that does not fit in an unsigned int before it
// launches, so the kernel never sees one.
extern "C" __global__ void rope_imrope(
    float* __restrict__ x,
    unsigned int heads,
    unsigned int head_dim,
    unsigned int rope_dim,
    unsigned int pos,
    float base,
    float freq_scale,
    float mscale,
    unsigned int sect0,
    unsigned int sect1,
    unsigned int sect2,
    unsigned int sect3,
    unsigned int sect_dims)
{
    const unsigned int half = rope_dim / 2;
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= heads * half) {
        return;
    }
    const unsigned int h = idx / half;
    const unsigned int i = idx % half;

    // The sector of the pair and the axis the reference picks for it.
    const unsigned int sector = i % sect_dims;
    unsigned int axis;
    if (sector % 3u == 1u && (unsigned long long)sector < 3ULL * (unsigned long long)sect1) {
        axis = 1u;
    } else if (sector % 3u == 2u && (unsigned long long)sector < 3ULL * (unsigned long long)sect2) {
        axis = 2u;
    } else if (sector % 3u == 0u && (unsigned long long)sector < 3ULL * (unsigned long long)sect0) {
        axis = 0u;
    } else {
        axis = 3u;
    }

    // A text token carries the position of the sequence on the first three
    // axes and zero on the fourth.
    const float position = (axis == 3u) ? 0.0f : (float)pos;
    const float theta_scale = powf(base, -2.0f / (float)rope_dim);
    const float angle = position * powf(theta_scale, (float)i) * freq_scale;
    const float s = sinf(angle) * mscale;
    const float c = cosf(angle) * mscale;

    float* xh = x + (size_t)h * head_dim;
    const float a = xh[i];
    const float b = xh[i + half];
    xh[i] = a * c - b * s;
    xh[i + half] = a * s + b * c;
}

// The rotary embedding of a window of tokens: row `r` is rotated by the
// position `pos0 + r`, so one launch rotates the whole window and each token
// is rotated by its own position rather than by the position of the first
// token of the window. `blockIdx.y` is the row; the pairs of a row are spread
// over the blocks of `x` exactly as they are for one token.
extern "C" __global__ void rope_imrope_rows(
    float* __restrict__ x,
    unsigned int heads,
    unsigned int head_dim,
    unsigned int rope_dim,
    unsigned int pos0,
    unsigned int rows,
    float base,
    float freq_scale,
    float mscale,
    unsigned int sect0,
    unsigned int sect1,
    unsigned int sect2,
    unsigned int sect3,
    unsigned int sect_dims)
{
    const unsigned int row = blockIdx.y;
    if (row >= rows) {
        return;
    }
    const unsigned int half = rope_dim / 2;
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= heads * half) {
        return;
    }
    const unsigned int h = idx / half;
    const unsigned int i = idx % half;

    // The sector of the pair and the axis the reference picks for it.
    const unsigned int sector = i % sect_dims;
    unsigned int axis;
    if (sector % 3u == 1u && (unsigned long long)sector < 3ULL * (unsigned long long)sect1) {
        axis = 1u;
    } else if (sector % 3u == 2u && (unsigned long long)sector < 3ULL * (unsigned long long)sect2) {
        axis = 2u;
    } else if (sector % 3u == 0u && (unsigned long long)sector < 3ULL * (unsigned long long)sect0) {
        axis = 0u;
    } else {
        axis = 3u;
    }

    // A text token carries the position of the sequence on the first three
    // axes and zero on the fourth.
    const unsigned int pos = pos0 + row;
    const float position = (axis == 3u) ? 0.0f : (float)pos;
    const float theta_scale = powf(base, -2.0f / (float)rope_dim);
    const float angle = position * powf(theta_scale, (float)i) * freq_scale;
    const float s = sinf(angle) * mscale;
    const float c = cosf(angle) * mscale;

    float* xh = x + ((size_t)row * heads + h) * head_dim;
    const float a = xh[i];
    const float b = xh[i + half];
    xh[i] = a * c - b * s;
    xh[i + half] = a * s + b * c;
}

// ------------------------------------------------------------ lightning indexer

// The score the lightning indexer of a sparse attention gives a pool: the sum
// of the rectified dot product of every head, unweighted, scaled by the
// reciprocal of the square root of the head width.
//
// One block per pool. A thread owns a head and reduces the dot product of
// that head over the head width in order, as the host does; the heads are
// then summed in shared memory. The mask is one byte per pool: a pool that
// is not visible scores minus infinity, so no selection can pick it. The
// unmasked kernel passes a null mask and never reads it.
__device__ __forceinline__ void indexer_pool(
    const float* __restrict__ q,
    const float* __restrict__ pooled,
    const unsigned char* visible,
    unsigned int heads,
    unsigned int head_dim,
    unsigned int pools,
    float* sdata,
    float* __restrict__ out)
{
    const unsigned int p = blockIdx.x;
    if (p >= pools) {
        return;
    }
    if (visible != (const unsigned char*)0 && visible[p] == 0u) {
        // Every thread of the block takes this branch, so no thread waits at a
        // barrier the others do not reach.
        if (threadIdx.x == 0u) {
            out[p] = -CUDART_INF_F;
        }
        return;
    }

    const float* pool = pooled + (size_t)p * head_dim;
    float acc = 0.0f;
    for (unsigned int h = threadIdx.x; h < heads; h += blockDim.x) {
        const float* qh = q + (size_t)h * head_dim;
        float dot = 0.0f;
        for (unsigned int d = 0; d < head_dim; ++d) {
            dot += qh[d] * pool[d];
        }
        acc += fmaxf(dot, 0.0f);
    }
    sdata[threadIdx.x] = acc;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        out[p] = sdata[0] * (1.0f / sqrtf((float)head_dim));
    }
}

extern "C" __global__ void indexer_score(
    const float* __restrict__ q,
    const float* __restrict__ pooled,
    unsigned int heads,
    unsigned int head_dim,
    unsigned int pools,
    float* __restrict__ out)
{
    extern __shared__ float sdata[];
    indexer_pool(q, pooled, (const unsigned char*)0, heads, head_dim, pools, sdata, out);
}

extern "C" __global__ void indexer_score_masked(
    const float* __restrict__ q,
    const float* __restrict__ pooled,
    const unsigned char* __restrict__ visible,
    unsigned int heads,
    unsigned int head_dim,
    unsigned int pools,
    float* __restrict__ out)
{
    extern __shared__ float sdata[];
    indexer_pool(q, pooled, visible, heads, head_dim, pools, sdata, out);
}

// The score of every pool for every token of a window, in one launch: a block
// is one pool of one token, so `blockIdx.y` is the token and the scores of a
// token are written at `row * pools`. A token that cannot see a pool is
// masked by the host, which knows how many pools existed when the token was
// read, so no pool is hidden here.
__device__ __forceinline__ void indexer_pool_rows(
    const float* __restrict__ q,
    const float* __restrict__ pooled,
    unsigned int heads,
    unsigned int head_dim,
    unsigned int pools,
    unsigned int rows,
    float* sdata,
    float* __restrict__ out)
{
    const unsigned int p = blockIdx.x;
    const unsigned int row = blockIdx.y;
    if (p >= pools || row >= rows) {
        return;
    }
    const float* qrow = q + (size_t)row * heads * head_dim;
    float* outrow = out + (size_t)row * pools;

    const float* pool = pooled + (size_t)p * head_dim;
    float acc = 0.0f;
    for (unsigned int h = threadIdx.x; h < heads; h += blockDim.x) {
        const float* qh = qrow + (size_t)h * head_dim;
        float dot = 0.0f;
        for (unsigned int d = 0; d < head_dim; ++d) {
            dot += qh[d] * pool[d];
        }
        acc += fmaxf(dot, 0.0f);
    }
    sdata[threadIdx.x] = acc;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) {
        outrow[p] = sdata[0] * (1.0f / sqrtf((float)head_dim));
    }
}

extern "C" __global__ void indexer_score_rows(
    const float* __restrict__ q,
    const float* __restrict__ pooled,
    unsigned int heads,
    unsigned int head_dim,
    unsigned int pools,
    unsigned int rows,
    float* __restrict__ out)
{
    extern __shared__ float sdata[];
    indexer_pool_rows(q, pooled, heads, head_dim, pools, rows, sdata, out);
}

// ---------------------------------------------------------------- split_q_gate

// The query projection of an attention layer holds the query and the gate of a
// head one after the other: head 0 query, head 0 gate, head 1 query, and so
// on. The attention wants them apart, so this kernel writes the query of every
// head into `q` and the gate of every head into `gate`, both in head order.
//
// One thread owns one element of the output, so it reads exactly two elements
// of the source and writes exactly two elements, and no two threads write the
// same element. The three buffers are distinct allocations, which is what
// makes one launch enough: a thread never reads what another thread writes.
extern "C" __global__ void split_q_gate(
    const float* __restrict__ src,
    unsigned int heads,
    unsigned int head_dim,
    float* __restrict__ q,
    float* __restrict__ gate)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= heads * head_dim) {
        return;
    }
    const unsigned int head = i / head_dim;
    const unsigned int within = i - head * head_dim;
    const unsigned int at = head * 2u * head_dim + within;
    q[i] = src[at];
    gate[i] = src[at + head_dim];
}

// The same split for `rows` tokens: `src`, `q` and `gate` each hold one row a
// token, and the row of a token starts at `row * heads * head_dim` of `q` and
// of `gate` and at `row * 2 * heads * head_dim` of `src`. One thread still owns
// one element of each output, so no two threads write the same element.
extern "C" __global__ void split_q_gate_rows(
    const float* __restrict__ src,
    unsigned int heads,
    unsigned int head_dim,
    unsigned int rows,
    float* __restrict__ q,
    float* __restrict__ gate)
{
    const unsigned int total = heads * head_dim;
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total * rows) {
        return;
    }
    const unsigned int row = i / total;
    const unsigned int in_row = i - row * total;
    const unsigned int head = in_row / head_dim;
    const unsigned int within = in_row - head * head_dim;
    const unsigned int at = row * 2u * total + head * 2u * head_dim + within;
    q[i] = src[at];
    gate[i] = src[at + head_dim];
}

// ------------------------------------------------------------ gdn_gate_beta

// The gate of the recurrence and the beta of the correction of a gated delta
// net, from the projection the layer computes and the two small tensors the
// file carries. `ba` holds `v_heads` betas and then `v_heads` alphas, `dt` and
// `a` hold one value per value head, and `gate` and `beta` receive one value
// each per value head.
//
// One thread owns one value head, so it reads three elements and writes two
// and no two threads touch the same element.
//
// The host twin computes `exp(alpha).ln_1p()` and `expf`/`log1pf` here are the
// same functions to within an ulp rather than the same bits: unlike the square
// root of the norms, no correctly rounded exponential is available on either
// side, so the two agree to a few ulp and not exactly.
extern "C" __global__ void gdn_gate_beta(
    const float* __restrict__ ba,
    const float* __restrict__ dt,
    const float* __restrict__ a,
    unsigned int v_heads,
    float* __restrict__ gate,
    float* __restrict__ beta)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= v_heads) {
        return;
    }
    const float alpha = ba[v_heads + i] + dt[i];
    const float softplus = alpha > 20.0f ? alpha : log1pf(expf(alpha));
    gate[i] = expf(softplus * a[i]);
    beta[i] = 1.0f / (1.0f + expf(-ba[i]));
}

// ------------------------------------------------------------ sigmoid_scale

// A vector scaled by the sigmoid of a value that lives on the device. The gate
// of a shared expert is one value the device already holds, and reading it back
// to the host would wait for every kernel before it to finish.
//
// Every thread reads the one scalar and writes one element of its own, so no
// two threads write the same element and the scalar is read-only.
extern "C" __global__ void sigmoid_scale(
    const float* __restrict__ scalar,
    const float* __restrict__ x,
    unsigned int len,
    float* __restrict__ out)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) {
        return;
    }
    const float gate = 1.0f / (1.0f + expf(-scalar[0]));
    out[i] = x[i] * gate;
}

// ------------------------------------------------------ sigmoid_scale_rows

// A window of vectors, each of them scaled by the sigmoid of a value of its
// own: the gate of a shared expert, read once for the whole window instead of
// once for every token of it.
//
// The arithmetic of an element is the arithmetic of `sigmoid_scale` on its own
// row, so a window and a token at a time agree to the last bit.
//
// Every thread reads one scalar and one element of x and writes one element of
// out that no other thread touches, so no two threads write the same element.
extern "C" __global__ void sigmoid_scale_rows(
    const float* __restrict__ scalars,
    const float* __restrict__ x,
    unsigned int rows,
    unsigned int len,
    float* __restrict__ out)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * len) {
        return;
    }
    const unsigned int row = i / len;
    const float gate = 1.0f / (1.0f + expf(-scalars[row]));
    out[i] = x[i] * gate;
}

// ------------------------------------------------- the window of a delta net
//
// The seven launches below are the launches of a gated delta net with a row on
// every buffer, so a window of tokens runs them once instead of once a token.
// Each one is the launch it replaces with the row outside: the arithmetic of an
// element is the arithmetic of the single-row launch on that row, in the same
// order, so a window of rows and a row at a time agree to the last bit.
//
// The exception is the recurrence itself, which is a scan: a thread owns one
// row of the state of one head and walks the tokens of the window in order, so
// the row never leaves the block between two tokens of the window.

// The gate of the recurrence and the beta of the correction of every token of
// the window: `ba` holds `rows` rows of `2 * v_heads` floats, the betas first.
extern "C" __global__ void gdn_gate_beta_rows(
    const float* __restrict__ ba,
    const float* __restrict__ dt,
    const float* __restrict__ a,
    unsigned int v_heads,
    unsigned int rows,
    float* __restrict__ gate,
    float* __restrict__ beta)
{
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * v_heads) {
        return;
    }
    const unsigned int t = idx / v_heads;
    const unsigned int h = idx - t * v_heads;
    const float* row = ba + (size_t)t * 2u * v_heads;
    const float alpha = row[v_heads + h] + dt[h];
    const float softplus = alpha > 20.0f ? alpha : log1pf(expf(alpha));
    gate[idx] = expf(softplus * a[h]);
    beta[idx] = 1.0f / (1.0f + expf(-row[h]));
}

// The depthwise causal convolution of every token of the window. One thread
// per channel, which walks the tokens in order: the arithmetic of a token is
// the arithmetic of `conv1d_depthwise` on that token, and the rolling state is
// advanced by the same shift.
//
// The rows of `x` are `row_stride` floats apart and not `channels`: the
// convolution reads the first `channels` of them, and what follows them in the
// row belongs to another op.
extern "C" __global__ void conv1d_depthwise_rows(
    float* __restrict__ state,
    const float* __restrict__ x,
    const float* __restrict__ kernel,
    unsigned int channels,
    unsigned int taps,
    unsigned int rows,
    unsigned int row_stride,
    float* __restrict__ out)
{
    const unsigned int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) {
        return;
    }
    const unsigned int history = taps - 1;
    for (unsigned int r = 0; r < rows; ++r) {
        const float* xr = x + (size_t)r * row_stride;
        float acc = 0.0f;
        for (unsigned int t = 0; t < history; ++t) {
            acc += state[(size_t)t * channels + c] * kernel[(size_t)t * channels + c];
        }
        acc += xr[c] * kernel[(size_t)history * channels + c];
        out[(size_t)r * channels + c] = acc;

        for (unsigned int t = 0; t + 1 < history; ++t) {
            state[(size_t)t * channels + c] = state[(size_t)(t + 1) * channels + c];
        }
        if (history > 0) {
            state[(size_t)(history - 1) * channels + c] = xr[c];
        }
    }
}

// The silu of the convolution output of every token of the window, split into
// the query, the key and the value.
extern "C" __global__ void gdn_split_silu_rows(
    const float* __restrict__ x,
    float* __restrict__ q,
    float* __restrict__ k,
    float* __restrict__ v,
    unsigned int key_dim,
    unsigned int value_dim,
    unsigned int rows)
{
    const unsigned int width = 2u * key_dim + value_dim;
    const unsigned int most = key_dim > value_dim ? key_dim : value_dim;
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * most) {
        return;
    }
    const unsigned int t = idx / most;
    const unsigned int i = idx - t * most;
    const float* xr = x + (size_t)t * width;
    if (i < key_dim) {
        const float a = xr[i];
        q[(size_t)t * key_dim + i] = a / (1.0f + expf(-a));
        const float b = xr[key_dim + i];
        k[(size_t)t * key_dim + i] = b / (1.0f + expf(-b));
    }
    if (i < value_dim) {
        const float c = xr[2u * key_dim + i];
        v[(size_t)t * value_dim + i] = c / (1.0f + expf(-c));
    }
}

// The norm of every head of every token of the window, and a scale of the
// result. `w` is the weights of one head and is shared by every row.
extern "C" __global__ void rmsnorm_heads_scaled_rows(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    unsigned int heads,
    unsigned int head_dim,
    unsigned int rows,
    float eps,
    float scale)
{
    extern __shared__ float sdata[];
    const unsigned int h = blockIdx.x;
    const unsigned int t = blockIdx.y;
    if (h >= heads || t >= rows) {
        return;
    }
    const size_t row = (size_t)t * heads * head_dim + (size_t)h * head_dim;
    const float* xh = x + row;
    float* oh = out + row;
    const unsigned int tid = threadIdx.x;

    float ss = 0.0f;
    for (unsigned int i = tid; i < head_dim; i += blockDim.x) {
        ss += xh[i] * xh[i];
    }
    sdata[tid] = ss;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    const float inv = 1.0f / sqrtf(sdata[0] / (float)head_dim + eps);
    for (unsigned int i = tid; i < head_dim; i += blockDim.x) {
        oh[i] = xh[i] * inv * w[i] * scale;
    }
}

// The norm of every head of every token of the window, in place.
extern "C" __global__ void rmsnorm_heads_rows(
    float* __restrict__ x,
    const float* __restrict__ w,
    unsigned int heads,
    unsigned int head_dim,
    unsigned int rows,
    float eps)
{
    extern __shared__ float sdata[];
    const unsigned int h = blockIdx.x;
    const unsigned int t = blockIdx.y;
    if (h >= heads || t >= rows) {
        return;
    }
    float* xh = x + (size_t)t * heads * head_dim + (size_t)h * head_dim;
    const unsigned int tid = threadIdx.x;

    float ss = 0.0f;
    for (unsigned int i = tid; i < head_dim; i += blockDim.x) {
        ss += xh[i] * xh[i];
    }
    sdata[tid] = ss;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    const float inv = 1.0f / sqrtf(sdata[0] / (float)head_dim + eps);
    for (unsigned int i = tid; i < head_dim; i += blockDim.x) {
        xh[i] = xh[i] * inv * w[i];
    }
}

// The gated norm of every token of the window: the gate is the range of the
// projection of that token that starts at `y_offset` inside a row of
// `y_width` floats.
extern "C" __global__ void sigmoid_mul_offset_rows(
    const float* __restrict__ x,
    const float* __restrict__ y,
    float* __restrict__ out,
    unsigned int y_offset,
    unsigned int y_width,
    unsigned int len,
    unsigned int rows)
{
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * len) {
        return;
    }
    const unsigned int t = idx / len;
    const unsigned int i = idx - t * len;
    out[idx] = x[idx] / (1.0f + expf(-y[(size_t)t * y_width + y_offset + i]));
}

// The recurrence of a gated delta net over a window of tokens: a scan.
//
// One block owns `blockDim.x / split` rows of the state of one value head,
// `split` threads to a row, and a thread walks the tokens of the window in
// order. The rows of a head are independent of each other, so a group needs no
// barrier between two tokens, and the row it owns lives in shared memory for
// the whole window: the state is read once and written once however many
// tokens the window holds, where a token at a time reads and writes it for
// every token.
//
// The five steps of a token are the five steps of `gdn_delta_rule` on that
// token, in the same order, over the same spans and with the same butterflies,
// so a window and a token at a time agree to the last bit.
extern "C" __global__ void gdn_delta_rule_rows(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    float* __restrict__ state,
    unsigned int k_heads,
    unsigned int v_heads,
    unsigned int head_dim,
    unsigned int rows,
    unsigned int split,
    float* __restrict__ out)
{
    extern __shared__ float srow[];
    const unsigned int part = threadIdx.x % split;
    const unsigned int slot = threadIdx.x / split;
    const unsigned int group = blockDim.x / split;
    const unsigned int chunk = (head_dim + group - 1) / group;
    const unsigned int h = blockIdx.x / chunk;
    const unsigned int d = (blockIdx.x - h * chunk) * group + slot;
    if (h >= v_heads || d >= head_dim) {
        return;
    }
    const unsigned int kh = h % k_heads;
    const size_t base = (size_t)h * head_dim * head_dim + (size_t)d * head_dim;
    float* row = srow + (size_t)slot * head_dim;
    const float scale = 1.0f / sqrtf((float)head_dim);
    unsigned int first = 0u;
    unsigned int count = 0u;
    barracuda_gdn_span(head_dim, split, part, &first, &count);

    for (unsigned int e = first; e < first + count; ++e) {
        row[e] = state[base + e];
    }

    for (unsigned int t = 0; t < rows; ++t) {
        const float g = gate[(size_t)t * v_heads + h];
        const float b = beta[(size_t)t * v_heads + h];
        const float* krow = k + (size_t)t * k_heads * head_dim + (size_t)kh * head_dim;
        const float* qrow = q + (size_t)t * k_heads * head_dim + (size_t)kh * head_dim;

        // 1. the decay of the whole row.
        for (unsigned int e = first; e < first + count; ++e) {
            row[e] *= g;
        }
        // 2. the prediction the state makes.
        float prediction = 0.0f;
        for (unsigned int e = first; e < first + count; ++e) {
            prediction += row[e] * krow[e];
        }
        prediction = barracuda_gdn_group_sum(prediction, split, part);
        // 3. and 4. the error, scaled by beta, and the correction along the key.
        const float delta =
            b * (v[(size_t)t * v_heads * head_dim + (size_t)h * head_dim + d] - prediction);
        for (unsigned int e = first; e < first + count; ++e) {
            row[e] += delta * krow[e];
        }
        // 5. the output, read with the query.
        float acc = 0.0f;
        for (unsigned int e = first; e < first + count; ++e) {
            acc += row[e] * qrow[e];
        }
        acc = barracuda_gdn_group_sum(acc, split, part);
        if (part == 0u) {
            out[(size_t)t * v_heads * head_dim + (size_t)h * head_dim + d] = acc * scale;
        }
    }

    for (unsigned int e = first; e < first + count; ++e) {
        state[base + e] = row[e];
    }
}

