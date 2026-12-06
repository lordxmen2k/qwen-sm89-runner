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
