// GEMV for the weight types this build supports. One warp per output row.
// y[r] = sum_c W[r][c] * x[c], with W stored as ggml blocks.
//
// A warp of 32 lanes shares a row: each lane decodes the elements of a block
// that belong to it, and the warp adds its partial sums together. The bytes of
// a row are therefore read by consecutive lanes, which is what the memory
// system of a GPU is built for. One thread per row -- the shape this kernel
// had before -- makes 32 neighbouring threads read 32 rows that are a whole
// row apart, so almost every byte fetched was thrown away.
//
// The weights are row-major: row r of an F32 matrix starts at r * cols * 4
// bytes, row r of a Q4_K matrix at r * (cols / 256) * 144 bytes, and so on.
// That is the layout the CPU reference dequantizes, so both backends read the
// same bytes in the same order.
//
// The summation order of a row is the order of the lanes, so a result differs
// from the CPU reference in its last bits and not in its value: a one-hot
// activation still returns exactly one weight, which is what the bit-for-bit
// element test relies on.

#include "quant_device.cuh"

/// Adds the 32 partial sums of a warp. Every lane must take part, so a warp
/// that has nothing to do returns before it gets here.
__device__ __forceinline__ float barracuda_warp_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

extern "C" __global__ void gemv_f32(
    const float* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    unsigned int rows,
    unsigned int cols)
{
    const unsigned int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    if (row >= rows) {
        return;
    }
    const float* weights = w + (size_t)row * cols;
    float acc = 0.0f;
    for (unsigned int c = lane; c < cols; c += 32u) {
        acc += weights[c] * x[c];
    }
    acc = barracuda_warp_sum(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}

extern "C" __global__ void gemv_f16(
    const unsigned short* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    unsigned int rows,
    unsigned int cols)
{
    const unsigned int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    if (row >= rows) {
        return;
    }
    const unsigned short* weights = w + (size_t)row * cols;
    float acc = 0.0f;
    for (unsigned int c = lane; c < cols; c += 32u) {
        acc += __half2float(__ushort_as_half(weights[c])) * x[c];
    }
    acc = barracuda_warp_sum(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}

// One warp per output row, one block of the weight's type at a time, and the
// lanes of the warp share the elements of that block. The block size and the
// block byte size are the ones of ggml-common.h, and the host refuses a column
// count that is not a whole number of blocks before it launches anything.
//
// BLOCK must be a multiple of the 32 lanes of a warp, which every type here is:
// the 32-element blocks of the legacy quants and the 256-element blocks of the
// K-quants.
#define BARRACUDA_GEMV(NAME, ELEM, BLOCK, TYPESIZE)                          \
extern "C" __global__ void NAME(                                            \
    const unsigned char* __restrict__ w,                                    \
    const float* __restrict__ x,                                            \
    float* __restrict__ y,                                                  \
    unsigned int rows,                                                      \
    unsigned int cols)                                                      \
{                                                                           \
    const unsigned int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;  \
    const unsigned int lane = threadIdx.x & 31u;                            \
    if (row >= rows) {                                                      \
        return;                                                             \
    }                                                                       \
    const unsigned int nblocks = cols / BLOCK;                              \
    const unsigned char* weights = w + (size_t)row * nblocks * TYPESIZE;    \
    const unsigned int per_lane = BLOCK / 32u;                              \
    const unsigned int first = lane * per_lane;                             \
    float acc = 0.0f;                                                       \
    for (unsigned int b = 0; b < nblocks; ++b) {                            \
        const unsigned char* blk = weights + (size_t)b * TYPESIZE;          \
        const unsigned int base = b * BLOCK + first;                        \
        float part = 0.0f;                                                  \
        for (unsigned int k = 0; k < per_lane; ++k) {                       \
            part += ELEM(blk, (int)(first + k)) * x[base + k];              \
        }                                                                   \
        acc += part;                                                        \
    }                                                                       \
    acc = barracuda_warp_sum(acc);                                          \
    if (lane == 0) {                                                        \
        y[row] = acc;                                                       \
    }                                                                       \
}

BARRACUDA_GEMV(gemv_q4_0, q4_0_elem, 32, 18)
BARRACUDA_GEMV(gemv_q4_1, q4_1_elem, 32, 20)
BARRACUDA_GEMV(gemv_q5_0, q5_0_elem, 32, 22)
BARRACUDA_GEMV(gemv_q5_1, q5_1_elem, 32, 24)
BARRACUDA_GEMV(gemv_q8_0, q8_0_elem, 32, 34)
BARRACUDA_GEMV(gemv_iq4_nl, iq4nl_elem, 32, 18)
BARRACUDA_GEMV(gemv_q4_k, q4k_elem, QK_K, 144)
BARRACUDA_GEMV(gemv_q6_k, q6k_elem, QK_K, 210)
BARRACUDA_GEMV(gemv_iq4_xs, iq4xs_elem, QK_K, 136)
BARRACUDA_GEMV(gemv_q2_k, q2k_elem, QK_K, 84)
BARRACUDA_GEMV(gemv_q3_k, q3k_elem, QK_K, 110)
BARRACUDA_GEMV(gemv_q5_k, q5k_elem, QK_K, 176)
BARRACUDA_GEMV(gemv_iq3_xxs, iq3xxs_elem, QK_K, 98)
BARRACUDA_GEMV(gemv_iq3_s, iq3s_elem, QK_K, 110)

// The gathered form: `count` matrices of `rows x cols` weights that live in
// one buffer, each at a byte offset of its own, and each multiplied by a vector
// of its own. y[e * rows + r] = W[offsets[e] + r] . x[e * x_stride ..].
//
// The stride is what makes the down projection of a mixture-of-experts layer
// one launch: its input is the SwiGLU output of every routed expert, one after
// the other, so matrix `e` reads from element `e * cols`. A stride of zero
// gives every matrix the same vector, which is what the gate and the up
// projections need. The summation order inside a row is the order of the lanes,
// exactly as in the plain kernel, so a row of a gather and the same row of a
// plain gemv agree to the last bit.
#define BARRACUDA_GEMV_GATHER(NAME, ELEM, BLOCK, TYPESIZE)                        \
extern "C" __global__ void NAME(                                                 \
    const unsigned char* __restrict__ w,                                         \
    const unsigned long long* __restrict__ offsets,                               \
    const float* __restrict__ x,                                                 \
    float* __restrict__ y,                                                       \
    unsigned int rows,                                                           \
    unsigned int cols,                                                           \
    unsigned int count,                                                          \
    unsigned int x_stride)                                                       \
{                                                                                \
    const unsigned int global_row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;\
    const unsigned int lane = threadIdx.x & 31u;                                 \
    if (global_row >= rows * count) {                                            \
        return;                                                                  \
    }                                                                            \
    const unsigned int expert = global_row / rows;                               \
    const unsigned int row = global_row - expert * rows;                         \
    const unsigned int nblocks = cols / BLOCK;                                   \
    const unsigned char* weights = w + offsets[expert]                           \
                                 + (size_t)row * nblocks * TYPESIZE;             \
    const float* vec = x + (size_t)expert * x_stride;                            \
    const unsigned int per_lane = BLOCK / 32u;                                   \
    const unsigned int first = lane * per_lane;                                  \
    float acc = 0.0f;                                                            \
    for (unsigned int b = 0; b < nblocks; ++b) {                                 \
        const unsigned char* blk = weights + (size_t)b * TYPESIZE;               \
        const unsigned int base = b * BLOCK + first;                             \
        float part = 0.0f;                                                       \
        for (unsigned int k = 0; k < per_lane; ++k) {                            \
            part += ELEM(blk, (int)(first + k)) * vec[base + k];                 \
        }                                                                        \
        acc += part;                                                             \
    }                                                                            \
    acc = barracuda_warp_sum(acc);                                               \
    if (lane == 0) {                                                             \
        y[global_row] = acc;                                                     \
    }                                                                            \
}

BARRACUDA_GEMV_GATHER(gemv_gather_q4_0, q4_0_elem, 32, 18)
BARRACUDA_GEMV_GATHER(gemv_gather_q4_1, q4_1_elem, 32, 20)
BARRACUDA_GEMV_GATHER(gemv_gather_q5_0, q5_0_elem, 32, 22)
BARRACUDA_GEMV_GATHER(gemv_gather_q5_1, q5_1_elem, 32, 24)
BARRACUDA_GEMV_GATHER(gemv_gather_q8_0, q8_0_elem, 32, 34)
BARRACUDA_GEMV_GATHER(gemv_gather_iq4_nl, iq4nl_elem, 32, 18)
BARRACUDA_GEMV_GATHER(gemv_gather_q4_k, q4k_elem, QK_K, 144)
BARRACUDA_GEMV_GATHER(gemv_gather_q6_k, q6k_elem, QK_K, 210)
BARRACUDA_GEMV_GATHER(gemv_gather_iq4_xs, iq4xs_elem, QK_K, 136)
BARRACUDA_GEMV_GATHER(gemv_gather_q2_k, q2k_elem, QK_K, 84)
BARRACUDA_GEMV_GATHER(gemv_gather_q3_k, q3k_elem, QK_K, 110)
BARRACUDA_GEMV_GATHER(gemv_gather_q5_k, q5k_elem, QK_K, 176)
BARRACUDA_GEMV_GATHER(gemv_gather_iq3_xxs, iq3xxs_elem, QK_K, 98)
BARRACUDA_GEMV_GATHER(gemv_gather_iq3_s, iq3s_elem, QK_K, 110)

extern "C" __global__ void gemv_gather_f32(
    const unsigned char* __restrict__ w,
    const unsigned long long* __restrict__ offsets,
    const float* __restrict__ x,
    float* __restrict__ y,
    unsigned int rows,
    unsigned int cols,
    unsigned int count,
    unsigned int x_stride)
{
    const unsigned int global_row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    if (global_row >= rows * count) {
        return;
    }
    const unsigned int expert = global_row / rows;
    const unsigned int row = global_row - expert * rows;
    // The offset is in bytes, so it is added to the byte pointer and only then
    // read as floats.
    const float* weights =
        (const float*)(w + offsets[expert]) + (size_t)row * cols;
    const float* vec = x + (size_t)expert * x_stride;
    float acc = 0.0f;
    for (unsigned int c = lane; c < cols; c += 32u) {
        acc += weights[c] * vec[c];
    }
    acc = barracuda_warp_sum(acc);
    if (lane == 0) {
        y[global_row] = acc;
    }
}

extern "C" __global__ void gemv_gather_f16(
    const unsigned char* __restrict__ w,
    const unsigned long long* __restrict__ offsets,
    const float* __restrict__ x,
    float* __restrict__ y,
    unsigned int rows,
    unsigned int cols,
    unsigned int count,
    unsigned int x_stride)
{
    const unsigned int global_row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    if (global_row >= rows * count) {
        return;
    }
    const unsigned int expert = global_row / rows;
    const unsigned int row = global_row - expert * rows;
    const unsigned short* weights =
        (const unsigned short*)(w + offsets[expert]) + (size_t)row * cols;
    const float* vec = x + (size_t)expert * x_stride;
    float acc = 0.0f;
    for (unsigned int c = lane; c < cols; c += 32u) {
        acc += __half2float(__ushort_as_half(weights[c])) * vec[c];
    }
    acc = barracuda_warp_sum(acc);
    if (lane == 0) {
        y[global_row] = acc;
    }
}

extern "C" __global__ void gemv_gather_bf16(
    const unsigned char* __restrict__ w,
    const unsigned long long* __restrict__ offsets,
    const float* __restrict__ x,
    float* __restrict__ y,
    unsigned int rows,
    unsigned int cols,
    unsigned int count,
    unsigned int x_stride)
{
    const unsigned int global_row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    if (global_row >= rows * count) {
        return;
    }
    const unsigned int expert = global_row / rows;
    const unsigned int row = global_row - expert * rows;
    const unsigned char* weights = w + offsets[expert] + (size_t)row * cols * 2;
    const float* vec = x + (size_t)expert * x_stride;
    float acc = 0.0f;
    for (unsigned int c = lane; c < cols; c += 32u) {
        acc += bf16_elem(weights + (size_t)c * 2) * vec[c];
    }
    acc = barracuda_warp_sum(acc);
    if (lane == 0) {
        y[global_row] = acc;
    }
}

// The batched form: `batch` vectors against the same `rows x cols` weights,
// y[b * rows + r] = W[r] . x[b * cols ..].
//
// This is the shape a prompt has. A gemv reads every weight byte to multiply
// it by one activation, so a prompt of `batch` tokens reads the weights `batch`
// times; here a warp still owns one row and still walks it one block at a time,
// but each weight it decodes is multiplied by all `batch` activations before
// the lane moves on, so the bytes of the row are read once.
//
// The accumulation keeps the grouping of the plain kernel -- a partial sum per
// block, added to the running sum in block order -- so a row of this kernel
// and the same row of a gemv agree to the last bit.
//
// `batch` is a runtime argument but the accumulators are a fixed array, so the
// loop over the batch is unrolled at compile time and predicated: that is what
// keeps the accumulators in registers instead of in local memory. The host
// never asks for more than BARRACUDA_GEMM_MAX_BATCH vectors in one launch; it
// splits a longer batch into several launches, and the clamp below is only a
// second line of defence.
#define BARRACUDA_GEMM_MAX_BATCH 16

/// The number of vectors one launch computes: the batch, clamped.
__device__ __forceinline__ unsigned int barracuda_gemm_batch(unsigned int batch) {
    return batch < (unsigned int)BARRACUDA_GEMM_MAX_BATCH
        ? batch
        : (unsigned int)BARRACUDA_GEMM_MAX_BATCH;
}

// `n` is the same in every lane of the warp -- it is a kernel argument -- so
// the guard `b < n` is taken by the whole warp or by none of it, and the warp
// reduction below always has all 32 lanes.
#define BARRACUDA_GEMM(NAME, ELEM, BLOCK, TYPESIZE)                          \
extern "C" __global__ void NAME(                                            \
    const unsigned char* __restrict__ w,                                    \
    const float* __restrict__ x,                                            \
    float* __restrict__ y,                                                  \
    unsigned int rows,                                                      \
    unsigned int cols,                                                      \
    unsigned int batch)                                                     \
{                                                                           \
    const unsigned int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;  \
    const unsigned int lane = threadIdx.x & 31u;                            \
    if (row >= rows) {                                                      \
        return;                                                             \
    }                                                                       \
    const unsigned int n = barracuda_gemm_batch(batch);                     \
    const unsigned int nblocks = cols / BLOCK;                              \
    const unsigned char* weights = w + (size_t)row * nblocks * TYPESIZE;    \
    const unsigned int per_lane = BLOCK / 32u;                              \
    const unsigned int first = lane * per_lane;                             \
    float acc[BARRACUDA_GEMM_MAX_BATCH];                                    \
    float part[BARRACUDA_GEMM_MAX_BATCH];                                   \
    for (unsigned int b = 0; b < BARRACUDA_GEMM_MAX_BATCH; ++b) {           \
        acc[b] = 0.0f;                                                      \
    }                                                                       \
    for (unsigned int i = 0; i < nblocks; ++i) {                            \
        const unsigned char* blk = weights + (size_t)i * TYPESIZE;          \
        const unsigned int base = i * BLOCK + first;                        \
        for (unsigned int b = 0; b < BARRACUDA_GEMM_MAX_BATCH; ++b) {       \
            part[b] = 0.0f;                                                 \
        }                                                                   \
        if (per_lane >= 4u) {                                               \
            /* Four activations at a time. A lane owns `per_lane`           \
               consecutive elements of the block, and the batch is what     \
               multiplies the number of loads: one float at a time is one   \
               load per vector per weight, which is what the card runs out  \
               of long before it runs out of arithmetic. `base + k` is a    \
               multiple of four elements here, and `cols` is a multiple of  \
               the block size, so the four floats are 16-byte aligned. */   \
            for (unsigned int k = 0; k < per_lane; k += 4u) {                \
                const float w0 = ELEM(blk, (int)(first + k));               \
                const float w1 = ELEM(blk, (int)(first + k + 1u));          \
                const float w2 = ELEM(blk, (int)(first + k + 2u));          \
                const float w3 = ELEM(blk, (int)(first + k + 3u));          \
                for (unsigned int b = 0; b < BARRACUDA_GEMM_MAX_BATCH; ++b) {\
                    if (b < n) {                                            \
                        const float4 v = *(const float4*)(                  \
                            x + (size_t)b * cols + base + k);               \
                        part[b] += w0 * v.x;                                \
                        part[b] += w1 * v.y;                                \
                        part[b] += w2 * v.z;                                \
                        part[b] += w3 * v.w;                                \
                    }                                                       \
                }                                                           \
            }                                                               \
        } else {                                                            \
            /* One element per lane per block: the legacy 32-element        \
               blocks. There is nothing to gather four of. */               \
            for (unsigned int k = 0; k < per_lane; ++k) {                   \
                const float weight = ELEM(blk, (int)(first + k));           \
                for (unsigned int b = 0; b < BARRACUDA_GEMM_MAX_BATCH; ++b) {\
                    if (b < n) {                                            \
                        part[b] += weight * x[(size_t)b * cols + base + k]; \
                    }                                                       \
                }                                                           \
            }                                                               \
        }                                                                   \
        for (unsigned int b = 0; b < BARRACUDA_GEMM_MAX_BATCH; ++b) {       \
            if (b < n) {                                                    \
                acc[b] += part[b];                                          \
            }                                                               \
        }                                                                   \
    }                                                                       \
    for (unsigned int b = 0; b < BARRACUDA_GEMM_MAX_BATCH; ++b) {           \
        if (b < n) {                                                        \
            const float sum = barracuda_warp_sum(acc[b]);                   \
            if (lane == 0) {                                                \
                y[(size_t)b * rows + row] = sum;                            \
            }                                                               \
        }                                                                   \
    }                                                                       \
}

BARRACUDA_GEMM(gemm_q4_0, q4_0_elem, 32, 18)
BARRACUDA_GEMM(gemm_q4_1, q4_1_elem, 32, 20)
BARRACUDA_GEMM(gemm_q5_0, q5_0_elem, 32, 22)
BARRACUDA_GEMM(gemm_q5_1, q5_1_elem, 32, 24)
BARRACUDA_GEMM(gemm_q8_0, q8_0_elem, 32, 34)
BARRACUDA_GEMM(gemm_iq4_nl, iq4nl_elem, 32, 18)
BARRACUDA_GEMM(gemm_q4_k, q4k_elem, QK_K, 144)
BARRACUDA_GEMM(gemm_q6_k, q6k_elem, QK_K, 210)
BARRACUDA_GEMM(gemm_iq4_xs, iq4xs_elem, QK_K, 136)
BARRACUDA_GEMM(gemm_q2_k, q2k_elem, QK_K, 84)
BARRACUDA_GEMM(gemm_q3_k, q3k_elem, QK_K, 110)
BARRACUDA_GEMM(gemm_q5_k, q5k_elem, QK_K, 176)
BARRACUDA_GEMM(gemm_iq3_xxs, iq3xxs_elem, QK_K, 98)
BARRACUDA_GEMM(gemm_iq3_s, iq3s_elem, QK_K, 110)

// A bfloat16 row is `cols` two-byte values, so it is read element by element
// rather than block by block.
extern "C" __global__ void gemv_bf16(
    const unsigned char* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    unsigned int rows,
    unsigned int cols)
{
    const unsigned int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    if (row >= rows) {
        return;
    }
    const unsigned char* weights = w + (size_t)row * cols * 2;
    float acc = 0.0f;
    for (unsigned int c = lane; c < cols; c += 32u) {
        acc += bf16_elem(weights + (size_t)c * 2) * x[c];
    }
    acc = barracuda_warp_sum(acc);
    if (lane == 0) {
        y[row] = acc;
    }
}

// The batched forms of the unquantized types. A row is `cols` elements read one
// at a time, so the running sum is the whole accumulation and there is no
// partial sum per block.
extern "C" __global__ void gemm_f32(
    const float* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    unsigned int rows,
    unsigned int cols,
    unsigned int batch)
{
    const unsigned int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    if (row >= rows) {
        return;
    }
    const unsigned int n = barracuda_gemm_batch(batch);
    const float* weights = w + (size_t)row * cols;
    float acc[BARRACUDA_GEMM_MAX_BATCH];
    for (unsigned int b = 0; b < BARRACUDA_GEMM_MAX_BATCH; ++b) {
        acc[b] = 0.0f;
    }
    for (unsigned int c = lane; c < cols; c += 32u) {
        const float weight = weights[c];
        for (unsigned int b = 0; b < BARRACUDA_GEMM_MAX_BATCH; ++b) {
            if (b < n) {
                acc[b] += weight * x[(size_t)b * cols + c];
            }
        }
    }
    for (unsigned int b = 0; b < BARRACUDA_GEMM_MAX_BATCH; ++b) {
        if (b < n) {
            const float sum = barracuda_warp_sum(acc[b]);
            if (lane == 0) {
                y[(size_t)b * rows + row] = sum;
            }
        }
    }
}

extern "C" __global__ void gemm_f16(
    const unsigned short* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    unsigned int rows,
    unsigned int cols,
    unsigned int batch)
{
    const unsigned int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    if (row >= rows) {
        return;
    }
    const unsigned int n = barracuda_gemm_batch(batch);
    const unsigned short* weights = w + (size_t)row * cols;
    float acc[BARRACUDA_GEMM_MAX_BATCH];
    for (unsigned int b = 0; b < BARRACUDA_GEMM_MAX_BATCH; ++b) {
        acc[b] = 0.0f;
    }
    for (unsigned int c = lane; c < cols; c += 32u) {
        const float weight = __half2float(__ushort_as_half(weights[c]));
        for (unsigned int b = 0; b < BARRACUDA_GEMM_MAX_BATCH; ++b) {
            if (b < n) {
                acc[b] += weight * x[(size_t)b * cols + c];
            }
        }
    }
    for (unsigned int b = 0; b < BARRACUDA_GEMM_MAX_BATCH; ++b) {
        if (b < n) {
            const float sum = barracuda_warp_sum(acc[b]);
            if (lane == 0) {
                y[(size_t)b * rows + row] = sum;
            }
        }
    }
}

extern "C" __global__ void gemm_bf16(
    const unsigned char* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    unsigned int rows,
    unsigned int cols,
    unsigned int batch)
{
    const unsigned int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    if (row >= rows) {
        return;
    }
    const unsigned int n = barracuda_gemm_batch(batch);
    const unsigned char* weights = w + (size_t)row * cols * 2;
    float acc[BARRACUDA_GEMM_MAX_BATCH];
    for (unsigned int b = 0; b < BARRACUDA_GEMM_MAX_BATCH; ++b) {
        acc[b] = 0.0f;
    }
    for (unsigned int c = lane; c < cols; c += 32u) {
        const float weight = bf16_elem(weights + (size_t)c * 2);
        for (unsigned int b = 0; b < BARRACUDA_GEMM_MAX_BATCH; ++b) {
            if (b < n) {
                acc[b] += weight * x[(size_t)b * cols + c];
            }
        }
    }
    for (unsigned int b = 0; b < BARRACUDA_GEMM_MAX_BATCH; ++b) {
        if (b < n) {
            const float sum = barracuda_warp_sum(acc[b]);
            if (lane == 0) {
                y[(size_t)b * rows + row] = sum;
            }
        }
    }
}

// The gathered batched form: y[t * rows + r] = W_e[r] . x[t * cols ..] for
// every token `t` that is routed to matrix `e`.
//
// This is the shape a prompt has inside a mixture-of-experts layer. A gathered
// GEMV multiplies one matrix by one vector, so a prompt of N tokens reads the
// routed experts N times; here one warp owns one row of one matrix and
// multiplies it by every token of that matrix's group, so the row is read once
// for the whole group. The group is walked in slices of at most
// BARRACUDA_GEMM_MAX_BATCH tokens, so a matrix with more tokens than that is
// read once per slice.
//
// The grid is two-dimensional: blockIdx.y names the matrix and blockIdx.x
// walks the rows, so a matrix with no tokens costs one block that returns at
// once and nothing else.
//
// `FLAT` selects the shape of the weight: zero reads whole ggml blocks, one
// reads one element at a time, which is what the unquantized types do. The two
// branches accumulate in the order of their own gathered GEMV, so a row here
// and the same row of a gemv_gather agree to the last bit.
__device__ __forceinline__ float f32_at(const unsigned char* p, int j) {
    return ((const float*)p)[j];
}

__device__ __forceinline__ float f16_at(const unsigned char* p, int j) {
    return __half2float(__ushort_as_half(((const unsigned short*)p)[j]));
}

__device__ __forceinline__ float bf16_at(const unsigned char* p, int j) {
    return bf16_elem(p + (size_t)j * 2);
}

#define BARRACUDA_GEMM_GATHER(NAME, ELEM, BLOCK, TYPESIZE, FLAT)               \
extern "C" __global__ void NAME(                                               \
    const unsigned char* __restrict__ w,                                       \
    const unsigned long long* __restrict__ offsets,                            \
    const unsigned int* __restrict__ starts,                                   \
    const unsigned int* __restrict__ tokens,                                   \
    const float* __restrict__ x,                                               \
    float* __restrict__ y,                                                     \
    unsigned int rows,                                                         \
    unsigned int cols,                                                         \
    unsigned int count)                                                        \
{                                                                              \
    const unsigned int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;     \
    const unsigned int lane = threadIdx.x & 31u;                               \
    const unsigned int matrix = blockIdx.y;                                    \
    if (row >= rows || matrix >= count) {                                      \
        return;                                                                \
    }                                                                          \
    const unsigned int first_token = starts[matrix];                           \
    const unsigned int end_token = starts[matrix + 1u];                        \
    if (first_token >= end_token) {                                            \
        return;                                                                \
    }                                                                          \
    for (unsigned int chunk = first_token; chunk < end_token;                  \
         chunk += (unsigned int)BARRACUDA_GEMM_MAX_BATCH) {                    \
        const unsigned int n = barracuda_gemm_batch(end_token - chunk);        \
        unsigned int tok[BARRACUDA_GEMM_MAX_BATCH];                            \
        float acc[BARRACUDA_GEMM_MAX_BATCH];                                   \
        float part[BARRACUDA_GEMM_MAX_BATCH];                                  \
        for (unsigned int b = 0; b < BARRACUDA_GEMM_MAX_BATCH; ++b) {          \
            acc[b] = 0.0f;                                                     \
            part[b] = 0.0f;                                                    \
            tok[b] = (b < n) ? tokens[chunk + b] : 0u;                         \
        }                                                                      \
        if (FLAT) {                                                            \
            const unsigned char* row_weights =                                 \
                w + offsets[matrix] + (size_t)row * cols * TYPESIZE;           \
            for (unsigned int c = lane; c < cols; c += 32u) {                  \
                const float weight = ELEM(row_weights, (int)c);                \
                for (unsigned int b = 0; b < BARRACUDA_GEMM_MAX_BATCH; ++b) {  \
                    if (b < n) {                                               \
                        acc[b] += weight * x[(size_t)tok[b] * cols + c];       \
                    }                                                          \
                }                                                              \
            }                                                                  \
        } else {                                                               \
            const unsigned int nblocks = cols / BLOCK;                         \
            const unsigned char* weights = w + offsets[matrix]                 \
                                 + (size_t)row * nblocks * TYPESIZE;           \
            const unsigned int per_lane = BLOCK / 32u;                         \
            const unsigned int first = lane * per_lane;                        \
            for (unsigned int i = 0; i < nblocks; ++i) {                       \
                const unsigned char* blk = weights + (size_t)i * TYPESIZE;     \
                const unsigned int base = i * BLOCK + first;                   \
                for (unsigned int b = 0; b < BARRACUDA_GEMM_MAX_BATCH; ++b) {  \
                    part[b] = 0.0f;                                            \
                }                                                              \
                if (per_lane >= 4u) {                                          \
                    for (unsigned int k = 0; k < per_lane; k += 4u) {          \
                        const float w0 = ELEM(blk, (int)(first + k));          \
                        const float w1 = ELEM(blk, (int)(first + k + 1u));     \
                        const float w2 = ELEM(blk, (int)(first + k + 2u));     \
                        const float w3 = ELEM(blk, (int)(first + k + 3u));     \
                        for (unsigned int b = 0; b < BARRACUDA_GEMM_MAX_BATCH; \
                             ++b) {                                            \
                            if (b < n) {                                       \
                                const float4 v = *(const float4*)(            \
                                    x + (size_t)tok[b] * cols + base + k);     \
                                part[b] += w0 * v.x;                           \
                                part[b] += w1 * v.y;                           \
                                part[b] += w2 * v.z;                           \
                                part[b] += w3 * v.w;                           \
                            }                                                  \
                        }                                                      \
                    }                                                          \
                } else {                                                       \
                    for (unsigned int k = 0; k < per_lane; ++k) {              \
                        const float weight = ELEM(blk, (int)(first + k));      \
                        for (unsigned int b = 0; b < BARRACUDA_GEMM_MAX_BATCH; \
                             ++b) {                                            \
                            if (b < n) {                                       \
                                part[b] += weight                             \
                                    * x[(size_t)tok[b] * cols + base + k];     \
                            }                                                  \
                        }                                                      \
                    }                                                          \
                }                                                              \
                for (unsigned int b = 0; b < BARRACUDA_GEMM_MAX_BATCH; ++b) {  \
                    if (b < n) {                                               \
                        acc[b] += part[b];                                     \
                    }                                                          \
                }                                                              \
            }                                                                  \
        }                                                                      \
        for (unsigned int b = 0; b < BARRACUDA_GEMM_MAX_BATCH; ++b) {          \
            if (b < n) {                                                       \
                const float sum = barracuda_warp_sum(acc[b]);                  \
                if (lane == 0) {                                               \
                    y[(size_t)tok[b] * rows + row] = sum;                      \
                }                                                              \
            }                                                                  \
        }                                                                      \
    }                                                                          \
}

BARRACUDA_GEMM_GATHER(gemm_gather_q4_0, q4_0_elem, 32, 18, 0)
BARRACUDA_GEMM_GATHER(gemm_gather_q4_1, q4_1_elem, 32, 20, 0)
BARRACUDA_GEMM_GATHER(gemm_gather_q5_0, q5_0_elem, 32, 22, 0)
BARRACUDA_GEMM_GATHER(gemm_gather_q5_1, q5_1_elem, 32, 24, 0)
BARRACUDA_GEMM_GATHER(gemm_gather_q8_0, q8_0_elem, 32, 34, 0)
BARRACUDA_GEMM_GATHER(gemm_gather_iq4_nl, iq4nl_elem, 32, 18, 0)
BARRACUDA_GEMM_GATHER(gemm_gather_q4_k, q4k_elem, QK_K, 144, 0)
BARRACUDA_GEMM_GATHER(gemm_gather_q6_k, q6k_elem, QK_K, 210, 0)
BARRACUDA_GEMM_GATHER(gemm_gather_iq4_xs, iq4xs_elem, QK_K, 136, 0)
BARRACUDA_GEMM_GATHER(gemm_gather_q2_k, q2k_elem, QK_K, 84, 0)
BARRACUDA_GEMM_GATHER(gemm_gather_q3_k, q3k_elem, QK_K, 110, 0)
BARRACUDA_GEMM_GATHER(gemm_gather_q5_k, q5k_elem, QK_K, 176, 0)
BARRACUDA_GEMM_GATHER(gemm_gather_iq3_xxs, iq3xxs_elem, QK_K, 98, 0)
BARRACUDA_GEMM_GATHER(gemm_gather_iq3_s, iq3s_elem, QK_K, 110, 0)
BARRACUDA_GEMM_GATHER(gemm_gather_f32, f32_at, 32, 4, 1)
BARRACUDA_GEMM_GATHER(gemm_gather_f16, f16_at, 32, 2, 1)
BARRACUDA_GEMM_GATHER(gemm_gather_bf16, bf16_at, 32, 2, 1)
