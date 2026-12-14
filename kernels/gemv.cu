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

/// The same for the gather, which carries fewer vectors a pass: see the note
/// above BARRACUDA_GEMM_GATHER for why eight and not sixteen.
#define BARRACUDA_GATHER_MAX_BATCH 8

__device__ __forceinline__ unsigned int barracuda_gather_batch(unsigned int batch) {
    return batch < (unsigned int)BARRACUDA_GATHER_MAX_BATCH
        ? batch
        : (unsigned int)BARRACUDA_GATHER_MAX_BATCH;
}

// The rows one warp owns in a batched product: one.
//
// A warp that owns one row reads the activation of the whole batch once for
// every row of the weights, so the bytes it asks for are the rows of the weights
// times the size of the activation: a [12288, 2048] weight against 16 tokens
// reads 1.6 GB of activation for the 17 MB of its own weights. A warp that owns
// several rows reads the activation once for all of them, and that traffic falls
// by the number of rows it owns. That was the reason this kernel used to hold
// the paths of one, two and four rows behind a switch on an argument.
//
// Measured, the switch cost more than the traffic it saved. ptxas gives a
// function the registers its widest path needs, and the host has always asked
// for one row, so the four-row path charged the one-row path for accumulators
// it never used. With the committed kernel as the reference, one row a warp
// against the same body with the paths taken out, 16 vectors a launch, fastest
// of seven interleaved rounds, and the answer identical to the last bit in
// every case:
//
// | type   | shape       | committed | paths 2/1 | path 1 | path 1, unroll 2 |
// |--------|-------------|-----------|-----------|--------|------------------|
// | q8_0   | 12288x2048  |  0.573 ms |  1.79x    | 0.55x  | 1.73x            |
// | q8_0   | 2048x4096   |  0.189 ms |  1.43x    | 0.44x  | 1.52x            |
// | q5_k   | 12288x2048  |  0.562 ms |  1.03x    | 1.28x  | 1.52x            |
// | q5_k   | 2048x4096   |  0.192 ms |  1.03x    | 1.29x  | 1.49x            |
// | q6_k   | 12288x2048  |  0.614 ms |  0.99x    | 0.89x  | 1.00x            |
// | q6_k   | 2048x4096   |  0.201 ms |  0.99x    | 0.85x  | 0.95x            |
// | iq4_xs | 12288x2048  |  0.467 ms |  1.00x    | 1.28x  | 1.59x            |
// | iq4_xs | 2048x4096   |  0.158 ms |  1.01x    | 1.24x  | 1.58x            |
//
// The registers are what moved: q8_0 goes from 220 to 80 and iq4_xs from 255
// with 320 bytes of spill to 182 with none.
//
// Two things in that table are worth saying plainly. A kernel holding the
// one-row path alone is slower than the one holding all three, which is the
// opposite of what the registers predict; the cause is that ptxas does not
// unroll its loop over the blocks of a row at all, so every iteration waits on
// the load of its weight block, and `_Pragma("unroll 2")` below is what puts
// the unrolling back. And q6_k gains nothing either way, so nothing here is
// claimed for it.
//
// The accumulation of a row does not change: a row is still the sum of its
// blocks, a block is still the sum of the elements its lane owns, in the same
// order, and the warp reduction is still over the 32 lanes. A row computed here
// and the same row computed by a gemv agree to the last bit, which is what
// keeps a window and a token at a time on the same numbers.
#define BARRACUDA_GEMM_BODY(ROWS, ELEM, BLOCK, TYPESIZE)                        \
{                                                                              \
    const unsigned int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;    \
    const unsigned int lane = threadIdx.x & 31u;                               \
    const unsigned int row0 = warp * (unsigned int)(ROWS);                     \
    if (row0 < rows) {                                                         \
        const unsigned int n = barracuda_gemm_batch(batch);                    \
        const unsigned int nblocks = cols / (BLOCK);                           \
        const unsigned int per_lane = (BLOCK) / 32u;                           \
        const unsigned int first = lane * per_lane;                            \
        const unsigned int mine =                                              \
            (rows - row0) < (unsigned int)(ROWS) ? (rows - row0)               \
                                                 : (unsigned int)(ROWS);       \
        const unsigned char* weights =                                         \
            w + (size_t)row0 * nblocks * (TYPESIZE);                           \
        float acc[ROWS][BARRACUDA_GEMM_MAX_BATCH];                             \
        float part[ROWS][BARRACUDA_GEMM_MAX_BATCH];                            \
        for (unsigned int r = 0; r < (ROWS); ++r) {                            \
            for (unsigned int b = 0; b < BARRACUDA_GEMM_MAX_BATCH; ++b) {       \
                acc[r][b] = 0.0f;                                              \
            }                                                                  \
        }                                                                      \
        /* Two blocks of a row a time. Left to itself ptxas does not unroll    \
           this loop when the function holds one path, and then every          \
           iteration waits on the load of its own weight block; two blocks a   \
           time gives it two loads in flight. Four is too many: q8_0 loses     \
           what two gains. */                                                  \
        _Pragma("unroll 2")                                                    \
        for (unsigned int i = 0; i < nblocks; ++i) {                           \
            const unsigned int base = i * (BLOCK) + first;                     \
            for (unsigned int r = 0; r < (ROWS); ++r) {                        \
                for (unsigned int b = 0; b < BARRACUDA_GEMM_MAX_BATCH; ++b) {   \
                    part[r][b] = 0.0f;                                         \
                }                                                              \
            }                                                                  \
            if (per_lane >= 4u) {                                              \
                /* Four activations at a time. A lane owns `per_lane`          \
                   consecutive elements of the block, and the batch is what    \
                   multiplies the number of loads: one float at a time is one  \
                   load per vector per weight, which is what the card runs out \
                   of long before it runs out of arithmetic. `base + k` is a    \
                   multiple of four elements here, and `cols` is a multiple of \
                   the block size, so the four floats are 16-byte aligned. The \
                   four activations of a vector are read once here and used    \
                   for every row the warp owns, which is the whole point of    \
                   owning more than one. */                                    \
                for (unsigned int k = 0; k < per_lane; k += 4u) {              \
                    float ax[BARRACUDA_GEMM_MAX_BATCH][4];                     \
                    for (unsigned int b = 0; b < BARRACUDA_GEMM_MAX_BATCH; ++b) { \
                        if (b < n) {                                           \
                            const float4 v = *(const float4*)(                \
                                x + (size_t)b * cols + base + k);              \
                            ax[b][0] = v.x;                                    \
                            ax[b][1] = v.y;                                    \
                            ax[b][2] = v.z;                                    \
                            ax[b][3] = v.w;                                    \
                        }                                                      \
                    }                                                          \
                    for (unsigned int r = 0; r < (ROWS); ++r) {                \
                        if (r < mine) {                                        \
                            const unsigned char* blk =                         \
                                weights + (size_t)r * nblocks * (TYPESIZE)     \
                                + (size_t)i * (TYPESIZE);                      \
                            const float w0 = ELEM(blk, (int)(first + k));      \
                            const float w1 = ELEM(blk, (int)(first + k + 1u)); \
                            const float w2 = ELEM(blk, (int)(first + k + 2u)); \
                            const float w3 = ELEM(blk, (int)(first + k + 3u)); \
                            for (unsigned int b = 0; b < BARRACUDA_GEMM_MAX_BATCH; ++b) { \
                                if (b < n) {                                   \
                                    part[r][b] += w0 * ax[b][0];               \
                                    part[r][b] += w1 * ax[b][1];               \
                                    part[r][b] += w2 * ax[b][2];               \
                                    part[r][b] += w3 * ax[b][3];               \
                                }                                              \
                            }                                                  \
                        }                                                      \
                    }                                                          \
                }                                                              \
            } else {                                                           \
                /* One element per lane per block: the legacy 32-element       \
                   blocks. There is nothing to gather four of. */              \
                for (unsigned int k = 0; k < per_lane; ++k) {                  \
                    float ax[BARRACUDA_GEMM_MAX_BATCH];                        \
                    for (unsigned int b = 0; b < BARRACUDA_GEMM_MAX_BATCH; ++b) { \
                        if (b < n) {                                           \
                            ax[b] = x[(size_t)b * cols + base + k];            \
                        }                                                      \
                    }                                                          \
                    for (unsigned int r = 0; r < (ROWS); ++r) {                \
                        if (r < mine) {                                        \
                            const unsigned char* blk =                         \
                                weights + (size_t)r * nblocks * (TYPESIZE)     \
                                + (size_t)i * (TYPESIZE);                      \
                            const float weight = ELEM(blk, (int)(first + k));  \
                            for (unsigned int b = 0; b < BARRACUDA_GEMM_MAX_BATCH; ++b) { \
                                if (b < n) {                                   \
                                    part[r][b] += weight * ax[b];              \
                                }                                              \
                            }                                                  \
                        }                                                      \
                    }                                                          \
                }                                                              \
            }                                                                  \
            for (unsigned int r = 0; r < (ROWS); ++r) {                        \
                if (r < mine) {                                                \
                    for (unsigned int b = 0; b < BARRACUDA_GEMM_MAX_BATCH; ++b) { \
                        if (b < n) {                                           \
                            acc[r][b] += part[r][b];                           \
                        }                                                      \
                    }                                                          \
                }                                                              \
            }                                                                  \
        }                                                                      \
        for (unsigned int r = 0; r < (ROWS); ++r) {                            \
            if (r < mine) {                                                    \
                for (unsigned int b = 0; b < BARRACUDA_GEMM_MAX_BATCH; ++b) {   \
                    if (b < n) {                                               \
                        const float sum = barracuda_warp_sum(acc[r][b]);       \
                        if (lane == 0) {                                       \
                            y[(size_t)b * rows + row0 + r] = sum;              \
                        }                                                      \
                    }                                                          \
                }                                                              \
            }                                                                  \
        }                                                                      \
    }                                                                          \
}

// `n` is the same in every lane of the warp -- it is a kernel argument -- so
// the guard `b < n` is taken by the whole warp or by none of it, and the warp
// reduction below always has all 32 lanes.
//
// There is no argument saying how many rows a warp owns, because there is only
// one answer and the switch that used to offer three cost the one it chose
// 1.5x to 1.8x on the types this model launches most. The note above the body
// has the measurements.
#define BARRACUDA_GEMM(NAME, ELEM, BLOCK, TYPESIZE)                            \
extern "C" __global__ void NAME(                                              \
    const unsigned char* __restrict__ w,                                      \
    const float* __restrict__ x,                                              \
    float* __restrict__ y,                                                    \
    unsigned int rows,                                                        \
    unsigned int cols,                                                        \
    unsigned int batch)                                                       \
{                                                                             \
    BARRACUDA_GEMM_BODY(1, ELEM, BLOCK, TYPESIZE)                             \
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
//
// `LOAD(POINTER, C)` reads element `C` of the row that starts at `POINTER`, and
// the rows a warp owns are read for the same activations, exactly as in the
// quantized form: the accumulation of a row is unchanged, so a row here and the
// same row of a warp that owns one row agree to the last bit.
//
// A warp owns one row, for the reason given above the quantized body. The
// measured gain here is the largest of any type, because the flat body has no
// `part` array and the four-row path was almost all of its registers: f32 goes
// from 161 to 48 and bf16 from 164 to 48, and against the committed kernel the
// same two shapes run 3.03x and 2.09x for f32 and 2.44x and 1.96x for bf16.
// The loop below is left to the compiler: unrolling it by two costs f32 30% of
// that, because a row of a flat type is read in one stride and there is no
// weight block to wait on.
#define BARRACUDA_GEMM_FLAT_BODY(ROWS, TYPESIZE, LOAD)                          \
{                                                                              \
    const unsigned int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;    \
    const unsigned int lane = threadIdx.x & 31u;                               \
    const unsigned int row0 = warp * (unsigned int)(ROWS);                     \
    if (row0 < rows) {                                                         \
        const unsigned int n = barracuda_gemm_batch(batch);                    \
        const unsigned int mine =                                              \
            (rows - row0) < (unsigned int)(ROWS) ? (rows - row0)               \
                                                 : (unsigned int)(ROWS);       \
        float acc[ROWS][BARRACUDA_GEMM_MAX_BATCH];                             \
        for (unsigned int r = 0; r < (ROWS); ++r) {                            \
            for (unsigned int b = 0; b < BARRACUDA_GEMM_MAX_BATCH; ++b) {       \
                acc[r][b] = 0.0f;                                              \
            }                                                                  \
        }                                                                      \
        for (unsigned int c = lane; c < cols; c += 32u) {                      \
            float ax[BARRACUDA_GEMM_MAX_BATCH];                                \
            for (unsigned int b = 0; b < BARRACUDA_GEMM_MAX_BATCH; ++b) {       \
                if (b < n) {                                                   \
                    ax[b] = x[(size_t)b * cols + c];                           \
                }                                                              \
            }                                                                  \
            for (unsigned int r = 0; r < (ROWS); ++r) {                        \
                if (r < mine) {                                                \
                    const unsigned char* row_weights =                         \
                        w + (size_t)(row0 + r) * cols * (TYPESIZE);            \
                    const float weight = LOAD(row_weights, c);                 \
                    for (unsigned int b = 0; b < BARRACUDA_GEMM_MAX_BATCH; ++b) { \
                        if (b < n) {                                           \
                            acc[r][b] += weight * ax[b];                       \
                        }                                                      \
                    }                                                          \
                }                                                              \
            }                                                                  \
        }                                                                      \
        for (unsigned int r = 0; r < (ROWS); ++r) {                            \
            if (r < mine) {                                                    \
                for (unsigned int b = 0; b < BARRACUDA_GEMM_MAX_BATCH; ++b) {   \
                    if (b < n) {                                               \
                        const float sum = barracuda_warp_sum(acc[r][b]);       \
                        if (lane == 0) {                                       \
                            y[(size_t)b * rows + row0 + r] = sum;              \
                        }                                                      \
                    }                                                          \
                }                                                              \
            }                                                                  \
        }                                                                      \
    }                                                                          \
}

#define BARRACUDA_GEMM_FLAT(NAME, TYPESIZE, LOAD)                              \
extern "C" __global__ void NAME(                                              \
    const unsigned char* __restrict__ w,                                      \
    const float* __restrict__ x,                                              \
    float* __restrict__ y,                                                    \
    unsigned int rows,                                                        \
    unsigned int cols,                                                        \
    unsigned int batch)                                                       \
{                                                                             \
    BARRACUDA_GEMM_FLAT_BODY(1, TYPESIZE, LOAD)                               \
}

__device__ __forceinline__ float barracuda_f32_load(const unsigned char* p, unsigned int c) {
    return ((const float*)p)[c];
}

__device__ __forceinline__ float barracuda_f16_load(const unsigned char* p, unsigned int c) {
    return __half2float(__ushort_as_half(((const unsigned short*)p)[c]));
}

__device__ __forceinline__ float barracuda_bf16_load(const unsigned char* p, unsigned int c) {
    return bf16_elem(p + (size_t)c * 2u);
}

BARRACUDA_GEMM_FLAT(gemm_f32, 4, barracuda_f32_load)
BARRACUDA_GEMM_FLAT(gemm_f16, 2, barracuda_f16_load)
BARRACUDA_GEMM_FLAT(gemm_bf16, 2, barracuda_bf16_load)

// The gathered batched form: y[yt * rows + r] = W_e[r] . x[xt * cols ..] for
// every pair of a matrix `e` and a token routed to it, where `xt` and `yt` are
// the two lists of the pair: the row of the activation it reads and the row of
// the answer it writes.
//
// This is the shape a prompt has inside a mixture-of-experts layer. A gathered
// GEMV multiplies one matrix by one vector, so a prompt of N tokens reads the
// routed experts N times; here one warp owns one row of one matrix and
// multiplies it by every token of that matrix's group, so the row is read once
// for the whole group. The group is walked in slices of at most
// BARRACUDA_GEMM_MAX_BATCH tokens, so a matrix with more tokens than that is
// read once per slice.
//
// The two lists are the same list when a pair reads the row it writes, which
// is what a caller that keeps one row per pair asks for, and they are different
// lists when a pair reads the activation of its token and writes a row of its
// own: a token that uses two experts is then one row of `x` and two rows of
// `y`, and no copy of the activation is needed to say so.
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

// The gather: eight vectors a pass, two blocks a resident slot.
//
// ptxas spends registers by what a launch might ask for. With no block size
// declared it gave this kernel 209 registers on iq4_xs, which is one block of
// 256 threads a multiprocessor, and the weights it streams were read at about
// 12 GB/s of the 504 GB/s the card has. Asking for two blocks forces 128
// registers, and sixteen accumulators do not fit there: 36 bytes of spill, and
// the prompt took 4.2 times as long. Eight accumulators do fit, with no spill
// and no stack frame, and that is the fastest this kernel has measured.
//
// Measured on the 35B, a prompt of 256 tokens in windows of 512, two rounds of
// each, the answer identical to the last bit in every case:
//
//   vectors  blocks  registers  spill  tokens/s
//       16      -       209       0      149.1   the kernel as it was
//        8      2       128       0      176.9   this one
//       10      2       128       0      171.8
//       12      2       128      36      143.5
//
// The last two rows are the whole of it: at the same 128 registers and the
// same two blocks, the one that spills is 4% slower than the kernel as it was
// and the one that does not is 19% faster. What costs this kernel its time is
// local memory traffic, not how many blocks a multiprocessor holds.
//
// An earlier sweep of the same session, same prompt: 16 vectors with the block
// size declared and one block a slot gave 252 registers and 160.1; 16 vectors
// at two blocks spilled 36 bytes and gave 35.3; at three blocks, 108 bytes and
// 13.2; four vectors at four blocks spilled 8 bytes and gave 137.3.
//
// Declaring the block size on the plain GEMM beside this one was measured too
// and is not done here: it gave gemm_q8_0 88 registers against 80 and gemm_q5_k
// 206 against 178, and took the prompt from 176.9 to 168.0 tokens a second.
#define BARRACUDA_GEMM_GATHER(NAME, ELEM, BLOCK, TYPESIZE, FLAT)               \
extern "C" __global__ __launch_bounds__(256, 2) void NAME(                     \
    const unsigned char* __restrict__ w,                                       \
    const unsigned long long* __restrict__ offsets,                            \
    const unsigned int* __restrict__ starts,                                   \
    const unsigned int* __restrict__ xtokens,                                  \
    const unsigned int* __restrict__ ytokens,                                  \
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
         chunk += (unsigned int)BARRACUDA_GATHER_MAX_BATCH) {                  \
        const unsigned int n = barracuda_gather_batch(end_token - chunk);      \
        unsigned int tok[BARRACUDA_GATHER_MAX_BATCH];                          \
        unsigned int ytok[BARRACUDA_GATHER_MAX_BATCH];                         \
        float acc[BARRACUDA_GATHER_MAX_BATCH];                                 \
        float part[BARRACUDA_GATHER_MAX_BATCH];                                \
        for (unsigned int b = 0; b < BARRACUDA_GATHER_MAX_BATCH; ++b) {        \
            acc[b] = 0.0f;                                                     \
            part[b] = 0.0f;                                                    \
            tok[b] = (b < n) ? xtokens[chunk + b] : 0u;                        \
            ytok[b] = (b < n) ? ytokens[chunk + b] : 0u;                       \
        }                                                                      \
        if (FLAT) {                                                            \
            const unsigned char* row_weights =                                 \
                w + offsets[matrix] + (size_t)row * cols * TYPESIZE;           \
            for (unsigned int c = lane; c < cols; c += 32u) {                  \
                const float weight = ELEM(row_weights, (int)c);                \
                for (unsigned int b = 0; b < BARRACUDA_GATHER_MAX_BATCH; ++b) {\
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
                for (unsigned int b = 0; b < BARRACUDA_GATHER_MAX_BATCH; ++b) {\
                    part[b] = 0.0f;                                            \
                }                                                              \
                if (per_lane >= 4u) {                                          \
                    for (unsigned int k = 0; k < per_lane; k += 4u) {          \
                        const float w0 = ELEM(blk, (int)(first + k));          \
                        const float w1 = ELEM(blk, (int)(first + k + 1u));     \
                        const float w2 = ELEM(blk, (int)(first + k + 2u));     \
                        const float w3 = ELEM(blk, (int)(first + k + 3u));     \
                        for (unsigned int b = 0; b < BARRACUDA_GATHER_MAX_BATCH;\
                             ++b) {                                            \
                            if (b < n) {                                       \
                                const float4 v = *(const float4*)(             \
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
                        for (unsigned int b = 0; b < BARRACUDA_GATHER_MAX_BATCH;\
                             ++b) {                                            \
                            if (b < n) {                                       \
                                part[b] += weight                              \
                                    * x[(size_t)tok[b] * cols + base + k];     \
                            }                                                  \
                        }                                                      \
                    }                                                          \
                }                                                              \
                for (unsigned int b = 0; b < BARRACUDA_GATHER_MAX_BATCH; ++b) {\
                    if (b < n) {                                               \
                        acc[b] += part[b];                                     \
                    }                                                          \
                }                                                              \
            }                                                                  \
        }                                                                      \
        for (unsigned int b = 0; b < BARRACUDA_GATHER_MAX_BATCH; ++b) {        \
            if (b < n) {                                                       \
                const float sum = barracuda_warp_sum(acc[b]);                  \
                if (lane == 0) {                                               \
                    y[(size_t)ytok[b] * rows + row] = sum;                     \
                }                                                              \
            }                                                                  \
        }                                                                      \
    }                                                                          \
}

// The gather of the types a mixture-of-experts layer is made of: a decoder that
// reads the eight elements of a lane at once, several rows a warp, and more
// vectors a pass.
//
// Measured at the shape of one expert of the 35B, 512 x 2048 of IQ4_XS, with
// the routing the model produces for a window of 256 tokens: 117 experts, 17.5
// tokens an expert, 2.6 passes over the weights. `gemm_gather_speed` prints it.
//
//   rows a warp  vectors  registers  spill  ms a launch
//        1          8        128       0       1.907   the kernel above
//        1          8        128       0       1.697   + the decoder below
//        2          8         80       0       1.603
//        2         16        124       0       1.399
//        2         24        118       0       1.228   this one
//        4         16        128      40       1.335
//        4         20        128      48       1.049
//        4         24        128     128       1.118
//
// The table is the kernel read back to back on the same 62 MB of weights, which
// is not what a prompt does: a prompt streams 7.9 GB of experts, and the last
// two rows are the fastest in the table and the slowest in the product. Four
// rows a warp with twenty vectors took the experts of a 256-token prompt from
// 267 ms to 1631 ms, because a kernel that spills 48 bytes and touches twenty
// token rows for every row it owns cannot keep the cold weights in flight. Two
// rows a warp with twenty-four vectors is the fastest point that does not spill,
// and it takes the prompt from 170.0 to 183.6 tokens a second, measured with
// the two builds interleaved six times so that both saw the same machine.
//
// The weights are read once for every slice of vectors, so a wider slice reads
// them less often and decodes them less often; rows a warp share the activation
// between the rows, which is what a wider slice has to pay for in registers.
// Three rows a warp measured 1.123 with 24 vectors, but on 510 of the 512 rows,
// which is not a shape this model has.
//
// Two ablations say what this kernel is not bound by. With the decoding of the
// weights replaced by a read of the same bytes, it takes 1.323 ms: decoding is
// 31% of it, which is what the decoder below is for. With every activation read
// made a broadcast of one address, it takes 1.723 ms against 1.697 for the
// addresses it really reads: the spread of the activation is not the cost.
//
// The host launches this only when the row count divides by RPW. A warp that
// owned a part of the last rows would need a count of its own in the inner loop,
// and that measured 1.647 ms against 1.049 ms at four rows a warp: the guard
// costs more than the rows it saves. A row count that does not divide is read by
// the kernel above, which the same file instantiates for these two types under a
// `_rows` name.
#define BARRACUDA_GEMM_GATHER_WIDE(NAME, LANE8, BLOCK, TYPESIZE, RPW, BATCH)     \
extern "C" __global__ __launch_bounds__(256, 2) void NAME(                     \
    const unsigned char* __restrict__ w,                                       \
    const unsigned long long* __restrict__ offsets,                            \
    const unsigned int* __restrict__ starts,                                   \
    const unsigned int* __restrict__ xtokens,                                  \
    const unsigned int* __restrict__ ytokens,                                  \
    const float* __restrict__ x,                                               \
    float* __restrict__ y,                                                     \
    unsigned int rows,                                                         \
    unsigned int cols,                                                         \
    unsigned int count)                                                        \
{                                                                              \
    const unsigned int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;    \
    const unsigned int lane = threadIdx.x & 31u;                               \
    const unsigned int matrix = blockIdx.y;                                    \
    const unsigned int row = warp * (RPW);                                     \
    if (row + (RPW) > rows || matrix >= count) {                               \
        return;                                                                \
    }                                                                          \
    const unsigned int first_token = starts[matrix];                           \
    const unsigned int end_token = starts[matrix + 1u];                        \
    if (first_token >= end_token) {                                            \
        return;                                                                \
    }                                                                          \
    const unsigned int nblocks = cols / BLOCK;                                 \
    const unsigned int per_lane = BLOCK / 32u;                                 \
    const unsigned int first = lane * per_lane;                                \
    const unsigned char* weights =                                             \
        w + offsets[matrix] + (size_t)row * nblocks * TYPESIZE;                \
    const size_t row_stride = (size_t)nblocks * TYPESIZE;                      \
    for (unsigned int chunk = first_token; chunk < end_token;                  \
         chunk += (unsigned int)(BATCH)) {                                     \
        const unsigned int rest = end_token - chunk;                           \
        const unsigned int n = rest < (BATCH) ? rest : (BATCH);                \
        unsigned int tok[BATCH];                                               \
        float acc[RPW][BATCH];                                                 \
        for (unsigned int b = 0; b < (BATCH); ++b) {                           \
            tok[b] = (b < n) ? xtokens[chunk + b] : 0u;                        \
        }                                                                      \
        for (unsigned int r = 0; r < (RPW); ++r) {                             \
            for (unsigned int b = 0; b < (BATCH); ++b) {                       \
                acc[r][b] = 0.0f;                                              \
            }                                                                  \
        }                                                                      \
        for (unsigned int i = 0; i < nblocks; ++i) {                           \
            const unsigned int base = i * BLOCK + first;                       \
            float lw[RPW][8];                                                  \
            for (unsigned int r = 0; r < (RPW); ++r) {                         \
                LANE8(weights + (size_t)r * row_stride                         \
                      + (size_t)i * TYPESIZE, first, lw[r]);                   \
            }                                                                  \
            for (unsigned int b = 0; b < (BATCH); ++b) {                       \
                if (b < n) {                                                   \
                    const float4 v0 = *(const float4*)(                        \
                        x + (size_t)tok[b] * cols + base);                     \
                    const float4 v1 = *(const float4*)(                        \
                        x + (size_t)tok[b] * cols + base + 4u);                \
                    for (unsigned int r = 0; r < (RPW); ++r) {                 \
                        /* The order of the accessor: eight products into a    \
                           part of the block, then the block into the row. */  \
                        float p = 0.0f;                                        \
                        p += lw[r][0] * v0.x;                                  \
                        p += lw[r][1] * v0.y;                                  \
                        p += lw[r][2] * v0.z;                                  \
                        p += lw[r][3] * v0.w;                                  \
                        p += lw[r][4] * v1.x;                                  \
                        p += lw[r][5] * v1.y;                                  \
                        p += lw[r][6] * v1.z;                                  \
                        p += lw[r][7] * v1.w;                                  \
                        acc[r][b] += p;                                        \
                    }                                                          \
                }                                                              \
            }                                                                  \
        }                                                                      \
        for (unsigned int b = 0; b < (BATCH); ++b) {                           \
            if (b < n) {                                                       \
                const unsigned int ytok = ytokens[chunk + b];                  \
                for (unsigned int r = 0; r < (RPW); ++r) {                     \
                    const float sum = barracuda_warp_sum(acc[r][b]);           \
                    if (lane == 0) {                                           \
                        y[(size_t)ytok * rows + row + r] = sum;                \
                    }                                                          \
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
BARRACUDA_GEMM_GATHER_WIDE(gemm_gather_q4_k, q4k_lane8, QK_K, 144, 2, 24)
BARRACUDA_GEMM_GATHER(gemm_gather_q6_k, q6k_elem, QK_K, 210, 0)
BARRACUDA_GEMM_GATHER_WIDE(gemm_gather_iq4_xs, iq4xs_lane8, QK_K, 136, 2, 24)
// The same two types for a row count the wide kernels cannot read, which is
// what the host launches when the rows do not divide by four.
BARRACUDA_GEMM_GATHER(gemm_gather_q4_k_rows, q4k_elem, QK_K, 144, 0)
BARRACUDA_GEMM_GATHER(gemm_gather_iq4_xs_rows, iq4xs_elem, QK_K, 136, 0)
BARRACUDA_GEMM_GATHER(gemm_gather_q2_k, q2k_elem, QK_K, 84, 0)
BARRACUDA_GEMM_GATHER(gemm_gather_q3_k, q3k_elem, QK_K, 110, 0)
BARRACUDA_GEMM_GATHER(gemm_gather_q5_k, q5k_elem, QK_K, 176, 0)
BARRACUDA_GEMM_GATHER(gemm_gather_iq3_xxs, iq3xxs_elem, QK_K, 98, 0)
BARRACUDA_GEMM_GATHER(gemm_gather_iq3_s, iq3s_elem, QK_K, 110, 0)
BARRACUDA_GEMM_GATHER(gemm_gather_f32, f32_at, 32, 4, 1)
BARRACUDA_GEMM_GATHER(gemm_gather_f16, f16_at, 32, 2, 1)
BARRACUDA_GEMM_GATHER(gemm_gather_bf16, bf16_at, 32, 2, 1)

// The wide kernels: eight elements of a block per lane, read as one word.
//
// The kernels above decode one element at a time, so a lane that owns eight
// elements of a K-quant issues about thirty loads for them: eight quants, eight
// high bits, eight scales, eight block scales and eight activations, most of
// them the same byte read again. A card issues far fewer loads per second than
// that, which is why the head of this model runs at 122 GiB/s while the same
// kernel reaches 375 GiB/s on a shape whose decode is one load per element.
//
// A wide kernel reads the eight quant bytes of a lane with one 64-bit load, the
// eight high bits with another, the scale of the lane once and the block scale
// once, and takes its eight activations from shared memory in two 128-bit
// loads. The additions happen in the order of the generic kernel -- the eight
// elements of a lane in order, then the lanes of a warp -- so a row is the same
// number.
//
// The activation is staged in shared memory, so the host takes this path only
// for a column count that fits there and is a whole number of 256-element
// blocks.

/// Eight bytes at any address. The quants of a block start two bytes into a
/// 210-byte or a 176-byte block, so the eight bytes of a lane are not aligned to
/// a word: the load reads three aligned words and shifts them together.
///
/// The two words overlap in the four bytes they share, and the bytes the answer
/// takes from them are the same bytes in both, so the or is exact.
__device__ __forceinline__ unsigned long long barracuda_load_u64(const unsigned char* p) {
    const unsigned int* words = (const unsigned int*)((unsigned long long)p & ~3ull);
    const unsigned int shift = (unsigned int)((((unsigned long long)p) & 3ull) * 8ull);
    const unsigned long long low =
        ((unsigned long long)words[1] << 32) | (unsigned long long)words[0];
    const unsigned long long high =
        ((unsigned long long)words[2] << 32) | (unsigned long long)words[1];
    return (low >> shift) | (high << (32u - shift));
}

/// The same eight bytes read one at a time, for the last block of a tensor,
/// where the three words of the load would reach past the end of the weights.
__device__ __forceinline__ unsigned long long barracuda_load_u64_tail(const unsigned char* p) {
    unsigned long long value = 0ull;
    for (int i = 7; i >= 0; --i) {
        value = (value << 8) | (unsigned long long)p[i];
    }
    return value;
}

/// One quant of a block_q6_K, from the two words that hold the eight quants and
/// the eight high-bit pairs of a lane. `quad` says which nibble of the low byte
/// and which two bits of the high byte the quant is, as in q6k_elem.
__device__ __forceinline__ unsigned int barracuda_q6k_quant(
    unsigned long long ql,
    unsigned long long qh,
    unsigned int k,
    unsigned int nib_shift,
    unsigned int qh_shift)
{
    const unsigned int low = (unsigned int)((ql >> (8u * k)) & 0xFFull);
    const unsigned int high = (unsigned int)((qh >> (8u * k)) & 0xFFull);
    return ((low >> nib_shift) & 0xFu) | (((high >> qh_shift) & 3u) << 4);
}

/// The eight elements of one block_q6_K that a lane owns, times the eight
/// activations it owns, added in order.
///
/// Lane `lane` owns elements `8 * lane .. 8 * lane + 7`. In the layout of
/// q6k_elem that is one `n`, one `quad` and one run of eight positions inside
/// the 32 of a quad, so the eight quants are eight consecutive bytes, the eight
/// high-bit pairs are eight consecutive bytes, and the scale is one byte the
/// lane reads once instead of eight times.
__device__ __forceinline__ float barracuda_q6k_eight(
    const unsigned char* blk,
    unsigned int lane,
    bool wide,
    float x0,
    float x1,
    float x2,
    float x3,
    float x4,
    float x5,
    float x6,
    float x7)
{
    const unsigned int n = lane >> 4;
    const unsigned int quad = (lane >> 2) & 3u;
    const unsigned int pos = (lane & 3u) * 8u;
    const unsigned char* ql_at = blk + n * 64u + (quad & 1u) * 32u + pos;
    const unsigned char* qh_at = blk + 128u + n * 32u + pos;
    const unsigned long long ql =
        wide ? barracuda_load_u64(ql_at) : barracuda_load_u64_tail(ql_at);
    const unsigned long long qh =
        wide ? barracuda_load_u64(qh_at) : barracuda_load_u64_tail(qh_at);
    // `pos >> 4` is the half of the quad the lane is in, which is what the
    // accessor adds to the scale index of the quad.
    const int sc = (int)(signed char)blk[192u + n * 8u + (pos >> 4) + quad * 2u];
    const float d = fp16_to_f32(blk + 208);
    const float ds = d * (float)sc;
    const unsigned int nib_shift = (quad & 2u) ? 4u : 0u;
    const unsigned int qh_shift = quad * 2u;

    float part = 0.0f;
    part += ds * (float)((int)barracuda_q6k_quant(ql, qh, 0u, nib_shift, qh_shift) - 32) * x0;
    part += ds * (float)((int)barracuda_q6k_quant(ql, qh, 1u, nib_shift, qh_shift) - 32) * x1;
    part += ds * (float)((int)barracuda_q6k_quant(ql, qh, 2u, nib_shift, qh_shift) - 32) * x2;
    part += ds * (float)((int)barracuda_q6k_quant(ql, qh, 3u, nib_shift, qh_shift) - 32) * x3;
    part += ds * (float)((int)barracuda_q6k_quant(ql, qh, 4u, nib_shift, qh_shift) - 32) * x4;
    part += ds * (float)((int)barracuda_q6k_quant(ql, qh, 5u, nib_shift, qh_shift) - 32) * x5;
    part += ds * (float)((int)barracuda_q6k_quant(ql, qh, 6u, nib_shift, qh_shift) - 32) * x6;
    part += ds * (float)((int)barracuda_q6k_quant(ql, qh, 7u, nib_shift, qh_shift) - 32) * x7;
    return part;
}

/// One element of a block_q5_K, from the two words that hold the eight quants
/// and the eight high bits of a lane. `sub` says which nibble of the quant byte
/// the element is, and `mask` which bit of the high byte is its fifth bit, as in
/// q5k_elem.
__device__ __forceinline__ float barracuda_q5k_one(
    unsigned long long qs,
    unsigned long long qh,
    unsigned int k,
    unsigned int nib_shift,
    unsigned int mask,
    float ds,
    float dm)
{
    const unsigned int low = (unsigned int)((qs >> (8u * k)) & 0xFFull);
    const unsigned int high = (unsigned int)((qh >> (8u * k)) & 0xFFull);
    const unsigned int nib = (low >> nib_shift) & 0xFu;
    const unsigned int fifth = (high & mask) ? 16u : 0u;
    return ds * (float)(nib + fifth) - dm;
}

/// The eight elements of one block_q5_K that a lane owns, times the eight
/// activations it owns, added in order. The lane owns one group of 64, one
/// half of that group and one run of eight positions inside it, so its quants
/// and its high bits are eight consecutive bytes each and its scale and its
/// minimum are read once.
__device__ __forceinline__ float barracuda_q5k_eight(
    const unsigned char* blk,
    unsigned int lane,
    bool wide,
    float x0,
    float x1,
    float x2,
    float x3,
    float x4,
    float x5,
    float x6,
    float x7)
{
    const unsigned int group = lane >> 3;
    const unsigned int sub = (lane >> 2) & 1u;
    const unsigned int pos = (lane & 3u) * 8u;
    const unsigned char* qs_at = blk + 48u + group * 32u + pos;
    const unsigned char* qh_at = blk + 16u + pos;
    const unsigned long long qs =
        wide ? barracuda_load_u64(qs_at) : barracuda_load_u64_tail(qs_at);
    const unsigned long long qh =
        wide ? barracuda_load_u64(qh_at) : barracuda_load_u64_tail(qh_at);

    int sc;
    int m;
    q4k_scale_min(blk + 4, (int)(group * 2u + sub), &sc, &m);
    const float d = fp16_to_f32(blk);
    const float dmin = fp16_to_f32(blk + 2);
    const float ds = d * (float)sc;
    const float dm = dmin * (float)m;
    const unsigned int nib_shift = sub ? 4u : 0u;
    const unsigned int mask = 1u << (2u * group + sub);

    float part = 0.0f;
    part += barracuda_q5k_one(qs, qh, 0u, nib_shift, mask, ds, dm) * x0;
    part += barracuda_q5k_one(qs, qh, 1u, nib_shift, mask, ds, dm) * x1;
    part += barracuda_q5k_one(qs, qh, 2u, nib_shift, mask, ds, dm) * x2;
    part += barracuda_q5k_one(qs, qh, 3u, nib_shift, mask, ds, dm) * x3;
    part += barracuda_q5k_one(qs, qh, 4u, nib_shift, mask, ds, dm) * x4;
    part += barracuda_q5k_one(qs, qh, 5u, nib_shift, mask, ds, dm) * x5;
    part += barracuda_q5k_one(qs, qh, 6u, nib_shift, mask, ds, dm) * x6;
    part += barracuda_q5k_one(qs, qh, 7u, nib_shift, mask, ds, dm) * x7;
    return part;
}

// One warp per row, as in the generic kernels, so a block covers the same eight
// rows and the host launches the same grid. What differs is the read: the
// activation is staged once for the block and each lane takes its eight floats
// of a block with two 128-bit shared loads.
#define BARRACUDA_GEMV_WIDE(NAME, TYPESIZE, EIGHT)                            \
extern "C" __global__ void NAME(                                              \
    const unsigned char* __restrict__ w,                                      \
    const float* __restrict__ x,                                              \
    float* __restrict__ y,                                                    \
    unsigned int rows,                                                        \
    unsigned int cols)                                                        \
{                                                                             \
    extern __shared__ float staged[];                                         \
    for (unsigned int i = threadIdx.x; i < cols; i += blockDim.x) {           \
        staged[i] = x[i];                                                     \
    }                                                                         \
    __syncthreads();                                                          \
    const unsigned int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;    \
    const unsigned int lane = threadIdx.x & 31u;                              \
    if (row >= rows) {                                                        \
        return;                                                               \
    }                                                                         \
    const unsigned int nblocks = cols / QK_K;                                 \
    const unsigned char* weights = w + (size_t)row * nblocks * TYPESIZE;      \
    const unsigned char* end = w + (size_t)rows * nblocks * TYPESIZE;         \
    float acc = 0.0f;                                                         \
    for (unsigned int b = 0; b < nblocks; ++b) {                              \
        const unsigned char* blk = weights + (size_t)b * TYPESIZE;            \
        const bool wide = (blk + TYPESIZE + 4u) <= end;                       \
        const float4* xv = (const float4*)(staged + b * QK_K + lane * 8u);    \
        const float4 xa = xv[0];                                              \
        const float4 xb = xv[1];                                              \
        acc += EIGHT(blk, lane, wide, xa.x, xa.y, xa.z, xa.w,                 \
                     xb.x, xb.y, xb.z, xb.w);                                 \
    }                                                                         \
    acc = barracuda_warp_sum(acc);                                            \
    if (lane == 0) {                                                          \
        y[row] = acc;                                                         \
    }                                                                         \
}

BARRACUDA_GEMV_WIDE(gemv_q6_k_wide, 210, barracuda_q6k_eight)
BARRACUDA_GEMV_WIDE(gemv_q5_k_wide, 176, barracuda_q5k_eight)
