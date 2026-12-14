// Embedding gather, normalisation, RoPE, single-query GQA attention against an
// f16 KV cache, softmax, SwiGLU, residual add and the KV cache write.
//
// Every kernel here has a CPU twin in crates/kernels/src/cpu_ref.rs, and that
// twin is the oracle. Where the two could disagree on rounding, the device
// side follows the host: the CPU reference computes `1.0 / sqrt(x)` with a
// correctly rounded sqrt and a correctly rounded division, so the kernels use
// `1.0f / sqrtf(x)` rather than `rsqrtf(x)`, which is only accurate to about
// two ulp. The remaining differences are the order of the reductions, which
// move a result by a few ulp at most.

#include <math_constants.h>

#include "quant_device.cuh"

// ---------------------------------------------------------------- gather_row

extern "C" __global__ void gather_f32(
    const float* __restrict__ table,
    float* __restrict__ out,
    unsigned int cols,
    unsigned int row)
{
    const unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= cols) {
        return;
    }
    out[j] = table[(size_t)row * cols + j];
}

extern "C" __global__ void gather_f16(
    const unsigned short* __restrict__ table,
    float* __restrict__ out,
    unsigned int cols,
    unsigned int row)
{
    const unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= cols) {
        return;
    }
    out[j] = __half2float(__ushort_as_half(table[(size_t)row * cols + j]));
}

extern "C" __global__ void gather_q4_k(
    const unsigned char* __restrict__ table,
    float* __restrict__ out,
    unsigned int cols,
    unsigned int row)
{
    const unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= cols) {
        return;
    }
    const unsigned int nblocks = cols / QK_K;
    const unsigned char* blk = table + (size_t)row * nblocks * 144 + (size_t)(j / QK_K) * 144;
    out[j] = q4k_elem(blk, (int)(j % QK_K));
}

extern "C" __global__ void gather_q6_k(
    const unsigned char* __restrict__ table,
    float* __restrict__ out,
    unsigned int cols,
    unsigned int row)
{
    const unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= cols) {
        return;
    }
    const unsigned int nblocks = cols / QK_K;
    const unsigned char* blk = table + (size_t)row * nblocks * 210 + (size_t)(j / QK_K) * 210;
    out[j] = q6k_elem(blk, (int)(j % QK_K));
}

extern "C" __global__ void gather_iq4_xs(
    const unsigned char* __restrict__ table,
    float* __restrict__ out,
    unsigned int cols,
    unsigned int row)
{
    const unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= cols) {
        return;
    }
    const unsigned int nblocks = cols / QK_K;
    const unsigned char* blk = table + (size_t)row * nblocks * 136 + (size_t)(j / QK_K) * 136;
    out[j] = iq4xs_elem(blk, (int)(j % QK_K));
}

// One thread per column of the row, decoding the block that column lives in.
#define BARRACUDA_GATHER(NAME, ELEM, BLOCK, TYPESIZE)                      \
extern "C" __global__ void NAME(                                          \
    const unsigned char* __restrict__ table,                              \
    float* __restrict__ out,                                              \
    unsigned int cols,                                                    \
    unsigned int row)                                                     \
{                                                                         \
    const unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;         \
    if (j >= cols) {                                                      \
        return;                                                           \
    }                                                                     \
    const unsigned int nblocks = cols / BLOCK;                            \
    const unsigned char* blk = table + (size_t)row * nblocks * TYPESIZE   \
                              + (size_t)(j / BLOCK) * TYPESIZE;           \
    out[j] = ELEM(blk, (int)(j % BLOCK));                                 \
}

BARRACUDA_GATHER(gather_q4_0, q4_0_elem, 32, 18)
BARRACUDA_GATHER(gather_q4_1, q4_1_elem, 32, 20)
BARRACUDA_GATHER(gather_q5_0, q5_0_elem, 32, 22)
BARRACUDA_GATHER(gather_q5_1, q5_1_elem, 32, 24)
BARRACUDA_GATHER(gather_q8_0, q8_0_elem, 32, 34)
BARRACUDA_GATHER(gather_iq4_nl, iq4nl_elem, 32, 18)
BARRACUDA_GATHER(gather_q2_k, q2k_elem, QK_K, 84)
BARRACUDA_GATHER(gather_q3_k, q3k_elem, QK_K, 110)
BARRACUDA_GATHER(gather_q5_k, q5k_elem, QK_K, 176)
BARRACUDA_GATHER(gather_iq3_xxs, iq3xxs_elem, QK_K, 98)
BARRACUDA_GATHER(gather_iq3_s, iq3s_elem, QK_K, 110)

extern "C" __global__ void gather_bf16(
    const unsigned char* __restrict__ table,
    float* __restrict__ out,
    unsigned int cols,
    unsigned int row)
{
    const unsigned int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= cols) {
        return;
    }
    out[j] = bf16_elem(table + ((size_t)row * cols + j) * 2);
}

// ------------------------------------------------------------------ rmsnorm

// One block, 256 threads, tree reduction in shared memory. blockDim must be a
// power of two; the launcher fixes it at 256.
extern "C" __global__ void rmsnorm(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    unsigned int len,
    float eps)
{
    extern __shared__ float sdata[];
    const unsigned int tid = threadIdx.x;

    float ss = 0.0f;
    for (unsigned int i = tid; i < len; i += blockDim.x) {
        ss += x[i] * x[i];
    }
    sdata[tid] = ss;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    const float inv = 1.0f / sqrtf(sdata[0] / (float)len + eps);
    for (unsigned int i = tid; i < len; i += blockDim.x) {
        out[i] = x[i] * inv * w[i];
    }
}

// One block per head, same reduction over head_dim elements.
extern "C" __global__ void rmsnorm_heads(
    float* __restrict__ x,
    const float* __restrict__ w,
    unsigned int heads,
    unsigned int head_dim,
    float eps)
{
    extern __shared__ float sdata[];
    const unsigned int h = blockIdx.x;
    if (h >= heads) {
        return;
    }
    float* xh = x + (size_t)h * head_dim;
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

// --------------------------------------------------------------------- rope

// The two rotary conventions of ggml. Normal RoPE rotates the pairs
// (2i, 2i+1) of a head; NeoX rotates the pairs (i, i + n_rot/2). Both take
// the frequency scale, which multiplies the angle of every pair, and the
// magnitude scale, which multiplies the sine and cosine of every pair: those
// are the two arguments ggml passes through rope_yarn when no yarn extension
// is asked for. The base is a parameter: a real Qwen3 model uses 1e6, not
// 10000.
extern "C" __global__ void rope_norm(
    float* __restrict__ x,
    unsigned int heads,
    unsigned int head_dim,
    unsigned int rope_dim,
    unsigned int pos,
    float base,
    float freq_scale,
    float mscale)
{
    const unsigned int half = rope_dim / 2;
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= heads * half) {
        return;
    }
    const unsigned int h = idx / half;
    const unsigned int i = idx % half;

    const float freq = 1.0f / powf(base, 2.0f * (float)i / (float)rope_dim);
    const float angle = (float)pos * freq * freq_scale;
    const float s = sinf(angle) * mscale;
    const float c = cosf(angle) * mscale;

    float* xh = x + (size_t)h * head_dim;
    const float a = xh[2 * i];
    const float b = xh[2 * i + 1];
    xh[2 * i] = a * c - b * s;
    xh[2 * i + 1] = a * s + b * c;
}

// NeoX half-split RoPE. One thread per (head, i) pair with i < rope_dim / 2.
extern "C" __global__ void rope_neox(
    float* __restrict__ x,
    unsigned int heads,
    unsigned int head_dim,
    unsigned int rope_dim,
    unsigned int pos,
    float base,
    float freq_scale,
    float mscale)
{
    const unsigned int half = rope_dim / 2;
    const unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= heads * half) {
        return;
    }
    const unsigned int h = idx / half;
    const unsigned int i = idx % half;

    const float freq = 1.0f / powf(base, 2.0f * (float)i / (float)rope_dim);
    const float angle = (float)pos * freq * freq_scale;
    const float s = sinf(angle) * mscale;
    const float c = cosf(angle) * mscale;

    float* xh = x + (size_t)h * head_dim;
    const float a = xh[i];
    const float b = xh[i + half];
    xh[i] = a * c - b * s;
    xh[i + half] = a * s + b * c;
}

// ---------------------------------------------------------------- attention

// One block per query head. Scores for positions 0..=pos live in dynamic
// shared memory, so the launcher must pass (pos + 1) * 4 shared bytes.
extern "C" __global__ void attention_decode_f16(
    const float* __restrict__ q,
    const unsigned short* __restrict__ k_cache,
    const unsigned short* __restrict__ v_cache,
    float* __restrict__ out,
    unsigned int q_heads,
    unsigned int kv_heads,
    unsigned int head_dim,
    unsigned int pos)
{
    extern __shared__ float scores[];
    const unsigned int h = blockIdx.x;
    if (h >= q_heads) {
        return;
    }
    const unsigned int group = q_heads / kv_heads;
    const unsigned int kv_h = h / (group == 0u ? 1u : group);
    const unsigned int kv_stride = kv_heads * head_dim;
    const unsigned int n = pos + 1;
    const float scale = 1.0f / sqrtf((float)head_dim);
    const float* qh = q + (size_t)h * head_dim;

    for (unsigned int t = threadIdx.x; t < n; t += blockDim.x) {
        const unsigned short* krow = k_cache + (size_t)t * kv_stride + (size_t)kv_h * head_dim;
        float dot = 0.0f;
        for (unsigned int d = 0; d < head_dim; ++d) {
            dot += qh[d] * __half2float(__ushort_as_half(krow[d]));
        }
        scores[t] = dot * scale;
    }
    __syncthreads();

    float mx = -CUDART_INF_F;
    for (unsigned int t = 0; t < n; ++t) {
        mx = fmaxf(mx, scores[t]);
    }
    // Every thread reads every score above and writes its own below. Without a
    // barrier between the two a thread that has finished reading writes a score
    // another thread has not read yet, and that thread takes the largest of a
    // list that already holds exponentials: the answer of a head then depends on
    // which thread ran first, and two runs of the same cells disagree.
    __syncthreads();
    for (unsigned int t = threadIdx.x; t < n; t += blockDim.x) {
        scores[t] = expf(scores[t] - mx);
    }
    __syncthreads();

    float sum = 0.0f;
    for (unsigned int t = 0; t < n; ++t) {
        sum += scores[t];
    }
    const float inv = 1.0f / sum;

    for (unsigned int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (unsigned int t = 0; t < n; ++t) {
            const unsigned short* vrow = v_cache + (size_t)t * kv_stride + (size_t)kv_h * head_dim;
            acc += scores[t] * __half2float(__ushort_as_half(vrow[d]));
        }
        out[(size_t)h * head_dim + d] = acc * inv;
    }
}

// One block per query head, over the cells a list names. The scores of the
// kept cells live in the scratch the caller passes, one run of n_cells floats
// per head, so a list longer than a block can hold in shared memory is still
// answered and no context length is refused for want of a buffer.
extern "C" __global__ void attention_cells_f32(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    const unsigned int* __restrict__ cells,
    float* __restrict__ scores,
    float* __restrict__ out,
    unsigned int n_cells,
    unsigned int q_heads,
    unsigned int kv_heads,
    unsigned int head_dim)
{
    const unsigned int h = blockIdx.x;
    if (h >= q_heads) {
        return;
    }
    const unsigned int group = q_heads / kv_heads;
    const unsigned int kv_h = h / (group == 0u ? 1u : group);
    const unsigned int kv_stride = kv_heads * head_dim;
    const float* qh = q + (size_t)h * head_dim;
    float* sc = scores + (size_t)h * n_cells;

    // A list that keeps no cell has no weights to divide by, and the answer of
    // a head that reads nothing is nothing.
    if (n_cells == 0u) {
        for (unsigned int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            out[(size_t)h * head_dim + d] = 0.0f;
        }
        return;
    }

    const float scale = 1.0f / sqrtf((float)head_dim);
    for (unsigned int t = threadIdx.x; t < n_cells; t += blockDim.x) {
        const float* krow = k_cache + (size_t)cells[t] * kv_stride + (size_t)kv_h * head_dim;
        float dot = 0.0f;
        for (unsigned int d = 0; d < head_dim; ++d) {
            dot += qh[d] * krow[d];
        }
        sc[t] = dot * scale;
    }
    __syncthreads();

    // The largest score is taken out first so the exponentials cannot overflow.
    float mx = -CUDART_INF_F;
    for (unsigned int t = 0; t < n_cells; ++t) {
        mx = fmaxf(mx, sc[t]);
    }
    // Every thread reads every score above and writes its own below. Without a
    // barrier between the two a thread that has finished reading writes a score
    // another thread has not read yet, and that thread takes the largest of a
    // list that already holds exponentials: the answer of a head then depends on
    // which thread ran first, and two runs of the same cells disagree. That was
    // measured: a list of 128 cells answers the same thing every time and a list
    // of 129 answered differently on 39 runs out of 39.
    __syncthreads();
    for (unsigned int t = threadIdx.x; t < n_cells; t += blockDim.x) {
        sc[t] = expf(sc[t] - mx);
    }
    __syncthreads();

    float sum = 0.0f;
    for (unsigned int t = 0; t < n_cells; ++t) {
        sum += sc[t];
    }
    const float inv = 1.0f / sum;

    for (unsigned int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (unsigned int t = 0; t < n_cells; ++t) {
            const float* vrow = v_cache + (size_t)cells[t] * kv_stride + (size_t)kv_h * head_dim;
            acc += sc[t] * vrow[d];
        }
        out[(size_t)h * head_dim + d] = acc * inv;
    }
}

// The attention of a window of tokens, over the cells each token keeps: one
// block per head of one token, so a window costs one launch where a token at a
// time costs a launch and two copies a token. The cells of the window are one
// list, and `offsets` says where the list of each token starts and where the
// last one ends, so a token keeps the cells it kept and no two tokens share a
// block.
//
// The scores of the cells of one token live in the shared memory of its block,
// so the host refuses a list that would not fit rather than reading memory
// that is not there; a token whose list is too long is answered by the token at
// a time kernel instead.
//
// The arithmetic is the arithmetic of `attention_cells_f32` over one token, in
// the same order and with the same barriers, so the answer of a token of the
// window is the answer of that token on its own, to the last bit.
extern "C" __global__ void attention_cells_f32_rows(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    const unsigned int* __restrict__ cells,
    const unsigned int* __restrict__ offsets,
    float* __restrict__ out,
    unsigned int q_heads,
    unsigned int kv_heads,
    unsigned int head_dim)
{
    extern __shared__ float sc[];
    const unsigned int h = blockIdx.x;
    const unsigned int r = blockIdx.y;
    if (h >= q_heads) {
        return;
    }
    const unsigned int first = offsets[r];
    const unsigned int n = offsets[r + 1] - first;
    const unsigned int* list = cells + first;
    const unsigned int group = q_heads / kv_heads;
    const unsigned int kv_h = h / (group == 0u ? 1u : group);
    const unsigned int kv_stride = kv_heads * head_dim;
    const float* qh = q + ((size_t)r * q_heads + h) * head_dim;
    float* oh = out + ((size_t)r * q_heads + h) * head_dim;

    // A token that keeps no cell has no weights to divide by, and the answer of
    // a head that reads nothing is nothing.
    if (n == 0u) {
        for (unsigned int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            oh[d] = 0.0f;
        }
        return;
    }

    const float scale = 1.0f / sqrtf((float)head_dim);
    for (unsigned int t = threadIdx.x; t < n; t += blockDim.x) {
        const float* krow = k_cache + (size_t)list[t] * kv_stride + (size_t)kv_h * head_dim;
        float dot = 0.0f;
        for (unsigned int d = 0; d < head_dim; ++d) {
            dot += qh[d] * krow[d];
        }
        sc[t] = dot * scale;
    }
    __syncthreads();

    // The largest score is taken out first so the exponentials cannot overflow.
    float mx = -CUDART_INF_F;
    for (unsigned int t = 0; t < n; ++t) {
        mx = fmaxf(mx, sc[t]);
    }
    // The barrier between reading every score and writing one of them is the
    // barrier of `attention_cells_f32`, and it is needed for the same reason.
    __syncthreads();
    for (unsigned int t = threadIdx.x; t < n; t += blockDim.x) {
        sc[t] = expf(sc[t] - mx);
    }
    __syncthreads();

    float sum = 0.0f;
    for (unsigned int t = 0; t < n; ++t) {
        sum += sc[t];
    }
    const float inv = 1.0f / sum;

    for (unsigned int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (unsigned int t = 0; t < n; ++t) {
            const float* vrow = v_cache + (size_t)list[t] * kv_stride + (size_t)kv_h * head_dim;
            acc += sc[t] * vrow[d];
        }
        oh[d] = acc * inv;
    }
}

// ------------------------------------------------------------------ softmax

extern "C" __global__ void softmax_inplace(float* __restrict__ x, unsigned int len) {
    extern __shared__ float sdata[];
    const unsigned int tid = threadIdx.x;

    float mx = -CUDART_INF_F;
    for (unsigned int i = tid; i < len; i += blockDim.x) {
        mx = fmaxf(mx, x[i]);
    }
    sdata[tid] = mx;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] = fmaxf(sdata[tid], sdata[tid + s]);
        }
        __syncthreads();
    }
    const float m = sdata[0];
    __syncthreads();

    float sum = 0.0f;
    for (unsigned int i = tid; i < len; i += blockDim.x) {
        const float e = expf(x[i] - m);
        x[i] = e;
        sum += e;
    }
    sdata[tid] = sum;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    const float inv = 1.0f / sdata[0];

    for (unsigned int i = tid; i < len; i += blockDim.x) {
        x[i] = x[i] * inv;
    }
}

// -------------------------------------------------------------- elementwise

extern "C" __global__ void silu_mul(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    unsigned int len)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) {
        return;
    }
    const float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
}

extern "C" __global__ void add(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    unsigned int len)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) {
        return;
    }
    out[i] = a[i] + b[i];
}

// y[i] += alpha * x[i], in one launch. `y` is read and written by the same
// thread, so it is a plain pointer and not a read-only one: the `add` kernel
// above reads its inputs through the read-only cache, which is not coherent
// with the writes of the same kernel, and an accumulation cannot use it.
extern "C" __global__ void axpy(
    const float* __restrict__ x,
    float* __restrict__ y,
    unsigned int len,
    float alpha)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) {
        return;
    }
    y[i] += alpha * x[i];
}

// out[i] = sum over the experts of weights[e] * in[e * len + i]: the routed
// experts of a layer, each with the weight the router gave it, in one launch.
extern "C" __global__ void weighted_sum(
    const float* __restrict__ in,
    const float* __restrict__ weights,
    float* __restrict__ out,
    unsigned int len,
    unsigned int count)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) {
        return;
    }
    float acc = 0.0f;
    for (unsigned int e = 0; e < count; ++e) {
        acc += weights[e] * in[(size_t)e * len + i];
    }
    out[i] = acc;
}

// The same sum for every token of a window at once: token `t` owns the lists
// `first[t] .. first[t] + count[t]` of `in` and of `weights`, and its answer
// lands in row `t` of `out`. A token that owns no list gets zeros, which is
// what the caller of the plain kernel writes for it.
//
// The additions of a token happen in the order of the plain kernel, from a
// zero, so a row here is the row of a weighted_sum of the lists of that token
// to the last bit.
extern "C" __global__ void weighted_sum_rows(
    const float* __restrict__ in,
    const float* __restrict__ weights,
    const unsigned int* __restrict__ first,
    const unsigned int* __restrict__ count,
    float* __restrict__ out,
    unsigned int rows,
    unsigned int len)
{
    const unsigned int at = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int t = at / len;
    if (t >= rows) {
        return;
    }
    const unsigned int i = at - t * len;
    const unsigned int f = first[t];
    const unsigned int n = count[t];
    float acc = 0.0f;
    for (unsigned int e = 0; e < n; ++e) {
        acc += weights[f + e] * in[(size_t)(f + e) * len + i];
    }
    out[(size_t)t * len + i] = acc;
}

// ----------------------------------------------------------------- kv_write

extern "C" __global__ void kv_write_f16(
    unsigned short* __restrict__ k_cache,
    unsigned short* __restrict__ v_cache,
    const float* __restrict__ k,
    const float* __restrict__ v,
    unsigned int kv_heads,
    unsigned int key_length,
    unsigned int value_length,
    unsigned int pos)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int kdim = kv_heads * key_length;
    const unsigned int vdim = kv_heads * value_length;
    if (i < kdim) {
        k_cache[(size_t)pos * kdim + i] = __half_as_ushort(__float2half(k[i]));
    }
    if (i < vdim) {
        v_cache[(size_t)pos * vdim + i] = __half_as_ushort(__float2half(v[i]));
    }
}
