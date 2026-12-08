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
