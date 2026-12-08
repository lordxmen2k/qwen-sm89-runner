// GEMV for the weight types slice 1 supports. One thread per output row.
// y[r] = sum_c W[r][c] * x[c], with W stored as ggml blocks.
//
// The weights are row-major: row r of an F32 matrix starts at
// r * cols * 4 bytes, row r of a Q4_K matrix at r * (cols / 256) * 144
// bytes, and so on. That is the layout the CPU reference dequantizes, so
// both backends read the same bytes in the same order.

#include "quant_device.cuh"

extern "C" __global__ void gemv_f32(
    const float* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    unsigned int rows,
    unsigned int cols)
{
    const unsigned int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) {
        return;
    }
    const float* row = w + (size_t)r * cols;
    float acc = 0.0f;
    for (unsigned int c = 0; c < cols; ++c) {
        acc += row[c] * x[c];
    }
    y[r] = acc;
}

extern "C" __global__ void gemv_f16(
    const unsigned short* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    unsigned int rows,
    unsigned int cols)
{
    const unsigned int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) {
        return;
    }
    const unsigned short* row = w + (size_t)r * cols;
    float acc = 0.0f;
    for (unsigned int c = 0; c < cols; ++c) {
        acc += __half2float(__ushort_as_half(row[c])) * x[c];
    }
    y[r] = acc;
}

extern "C" __global__ void gemv_q4_k(
    const unsigned char* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    unsigned int rows,
    unsigned int cols)
{
    const unsigned int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) {
        return;
    }
    const unsigned int nblocks = cols / QK_K;
    const unsigned char* row = w + (size_t)r * nblocks * 144;
    float acc = 0.0f;
    for (unsigned int b = 0; b < nblocks; ++b) {
        const unsigned char* blk = row + (size_t)b * 144;
        const unsigned int base = b * QK_K;
        for (int j = 0; j < QK_K; ++j) {
            acc += q4k_elem(blk, j) * x[base + j];
        }
    }
    y[r] = acc;
}

extern "C" __global__ void gemv_q6_k(
    const unsigned char* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    unsigned int rows,
    unsigned int cols)
{
    const unsigned int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) {
        return;
    }
    const unsigned int nblocks = cols / QK_K;
    const unsigned char* row = w + (size_t)r * nblocks * 210;
    float acc = 0.0f;
    for (unsigned int b = 0; b < nblocks; ++b) {
        const unsigned char* blk = row + (size_t)b * 210;
        const unsigned int base = b * QK_K;
        for (int j = 0; j < QK_K; ++j) {
            acc += q6k_elem(blk, j) * x[base + j];
        }
    }
    y[r] = acc;
}

extern "C" __global__ void gemv_iq4_xs(
    const unsigned char* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    unsigned int rows,
    unsigned int cols)
{
    const unsigned int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) {
        return;
    }
    const unsigned int nblocks = cols / QK_K;
    const unsigned char* row = w + (size_t)r * nblocks * 136;
    float acc = 0.0f;
    for (unsigned int b = 0; b < nblocks; ++b) {
        const unsigned char* blk = row + (size_t)b * 136;
        const unsigned int base = b * QK_K;
        for (int j = 0; j < QK_K; ++j) {
            acc += iq4xs_elem(blk, j) * x[base + j];
        }
    }
    y[r] = acc;
}

// One thread per output row, one block of the weight's type at a time. The
// block size and the block byte size are the ones of ggml-common.h, and the
// host refuses a column count that is not a whole number of blocks before it
// launches anything.
#define BARRACUDA_GEMV(NAME, ELEM, BLOCK, TYPESIZE)                        \
extern "C" __global__ void NAME(                                          \
    const unsigned char* __restrict__ w,                                  \
    const float* __restrict__ x,                                          \
    float* __restrict__ y,                                                \
    unsigned int rows,                                                    \
    unsigned int cols)                                                    \
{                                                                         \
    const unsigned int r = blockIdx.x * blockDim.x + threadIdx.x;         \
    if (r >= rows) {                                                      \
        return;                                                           \
    }                                                                     \
    const unsigned int nblocks = cols / BLOCK;                            \
    const unsigned char* row = w + (size_t)r * nblocks * TYPESIZE;        \
    float acc = 0.0f;                                                     \
    for (unsigned int b = 0; b < nblocks; ++b) {                          \
        const unsigned char* blk = row + (size_t)b * TYPESIZE;            \
        const unsigned int base = b * BLOCK;                              \
        for (int j = 0; j < BLOCK; ++j) {                                 \
            acc += ELEM(blk, j) * x[base + j];                            \
        }                                                                 \
    }                                                                     \
    y[r] = acc;                                                           \
}

BARRACUDA_GEMV(gemv_q4_0, q4_0_elem, 32, 18)
BARRACUDA_GEMV(gemv_q4_1, q4_1_elem, 32, 20)
BARRACUDA_GEMV(gemv_q5_0, q5_0_elem, 32, 22)
BARRACUDA_GEMV(gemv_q5_1, q5_1_elem, 32, 24)
BARRACUDA_GEMV(gemv_q8_0, q8_0_elem, 32, 34)
BARRACUDA_GEMV(gemv_iq4_nl, iq4nl_elem, 32, 18)
BARRACUDA_GEMV(gemv_q2_k, q2k_elem, QK_K, 84)
BARRACUDA_GEMV(gemv_q3_k, q3k_elem, QK_K, 110)
BARRACUDA_GEMV(gemv_q5_k, q5k_elem, QK_K, 176)
BARRACUDA_GEMV(gemv_iq3_xxs, iq3xxs_elem, QK_K, 98)
BARRACUDA_GEMV(gemv_iq3_s, iq3s_elem, QK_K, 110)

// A bfloat16 row is `cols` two-byte values, so it is read element by element
// rather than block by block.
extern "C" __global__ void gemv_bf16(
    const unsigned char* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    unsigned int rows,
    unsigned int cols)
{
    const unsigned int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) {
        return;
    }
    const unsigned char* row = w + (size_t)r * cols * 2;
    float acc = 0.0f;
    for (unsigned int c = 0; c < cols; ++c) {
        acc += bf16_elem(row + (size_t)c * 2) * x[c];
    }
    y[r] = acc;
}
