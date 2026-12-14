// Per-element accessors for the quantized block layouts, transcribed from
// ggml/src/ggml-quants.c (dequantize_row_q4_K, dequantize_row_q6_K,
// dequantize_row_iq4_xs) and ggml/src/ggml-common.h (block layouts,
// kvalues_iq4nl). One accessor per type, so a GEMV thread and a gather thread
// decode the same bytes the same way.
//
// The upstream source is the authority. Each accessor below was diffed
// against it, function by function:
//
//   get_scale_min_k4      ggml-quants.c   (ggml/src/ggml-quants.c)
//   dequantize_row_q4_K   ggml-quants.c
//   dequantize_row_q6_K   ggml-quants.c
//   dequantize_row_iq4_xs ggml-quants.c
//   kvalues_iq4nl         ggml-common.h
//   block_q4_K/q6_K/iq4_xs layouts and sizes: ggml-common.h

#ifndef QUANT_DEVICE_CUH
#define QUANT_DEVICE_CUH

#include <cuda_fp16.h>

#include "iq3_grids.cuh"

#define QK_K 256

static __device__ const signed char kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __forceinline__ float fp16_to_f32(const unsigned char* p) {
    const unsigned short h = (unsigned short)p[0] | ((unsigned short)p[1] << 8);
    return __half2float(__ushort_as_half(h));
}

// get_scale_min_k4 from ggml-quants.c. Note that the second branch reads q[j-0],
// which is q[j].
__device__ __forceinline__ void q4k_scale_min(const unsigned char* sc, int j, int* d, int* m) {
    if (j < 4) {
        *d = sc[j] & 63;
        *m = sc[j + 4] & 63;
    } else {
        *d = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
        *m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
    }
}

// block_q4_K: { fp16 d; fp16 dmin; u8 scales[12]; u8 qs[128] } = 144 bytes.
__device__ __forceinline__ float q4k_elem(const unsigned char* blk, int j) {
    const float d = fp16_to_f32(blk);
    const float dmin = fp16_to_f32(blk + 2);
    const unsigned char* scales = blk + 4;
    const unsigned char* qs = blk + 16;

    const int group = j >> 6;        // 0..3, one per 64 weights
    const int sub = (j >> 5) & 1;    // 0 or 1, one per 32 weights
    const int l = j & 31;

    int sc, m;
    q4k_scale_min(scales, group * 2 + sub, &sc, &m);

    const unsigned char q = qs[group * 32 + l];
    const int nib = (sub == 0) ? (q & 0xF) : (q >> 4);
    return d * (float)sc * (float)nib - dmin * (float)m;
}

// The codebook as floats in constant memory, for the decoders below that read a
// whole run of elements at once. The accessor converts a signed char to a float
// for every element it decodes; these do not, and the values are the same
// integers, which are exact in an f32.
static __constant__ float kvalues_iq4nl_f[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
    1.0f, 13.0f, 25.0f, 38.0f, 53.0f, 69.0f, 89.0f, 113.0f
};

// The eight elements a lane owns of a block, decoded at once.
//
// A lane of a 256-wide block owns eight consecutive elements, and eight
// consecutive elements never straddle a group of 32, so the scale, the fp16
// exponents and the nibble half are the same for all eight. The accessor above
// reads them eight times for the same answer; these read them once and read the
// codes as the eight consecutive bytes they are. The arithmetic is the
// arithmetic of the accessor, in the same order, so a value here and a value
// there are the same bits.
__device__ __forceinline__ void iq4xs_lane8(const unsigned char* blk, unsigned int first, float* out) {
    const unsigned int ib = first >> 5;           // one scale per 32 weights
    const float d = fp16_to_f32(blk);
    const unsigned int scales_h = (unsigned int)blk[2] | ((unsigned int)blk[3] << 8);
    const unsigned int sl = blk[4u + (ib >> 1)];
    const int ls = (int)((sl >> (4u * (ib & 1u))) & 0xFu)
                 | (int)(((scales_h >> (2u * ib)) & 3u) << 4);
    const float dl = d * (float)(ls - 32);
    // The eight codes are eight consecutive bytes of the sixteen a scale group
    // owns, and whether they are the low or the high nibble depends only on the
    // lane: bit 3 of the first element says which half of the sixteen, bit 4
    // says which nibble.
    const unsigned int byte_at = ((first & 8u) >> 3) * 8u;
    const unsigned int shift = ((first & 16u) >> 4) * 4u;
    const unsigned char* qs = blk + 8u + ib * 16u + byte_at;
#pragma unroll
    for (unsigned int k = 0; k < 8u; ++k) {
        const unsigned int code = ((unsigned int)qs[k] >> shift) & 0xFu;
        out[k] = dl * kvalues_iq4nl_f[code];
    }
}

__device__ __forceinline__ void q4k_lane8(const unsigned char* blk, unsigned int first, float* out) {
    const float d = fp16_to_f32(blk);
    const float dmin = fp16_to_f32(blk + 2);
    const unsigned int group = first >> 6;        // one per 64 weights
    const unsigned int sub = (first >> 5) & 1u;   // one per 32 weights
    int sc, m;
    q4k_scale_min(blk + 4, (int)(group * 2u + sub), &sc, &m);
    const float dsc = d * (float)sc;
    const float dmm = dmin * (float)m;
    const unsigned char* q = blk + 16u + group * 32u + (first & 31u);
    const unsigned int shift = sub ? 4u : 0u;
#pragma unroll
    for (unsigned int k = 0; k < 8u; ++k) {
        const float nib = (float)(((unsigned int)q[k] >> shift) & 0xFu);
        out[k] = dsc * nib - dmm;
    }
}

// block_q6_K: { u8 ql[128]; u8 qh[64]; i8 scales[16]; fp16 d } = 210 bytes.
__device__ __forceinline__ float q6k_elem(const unsigned char* blk, int j) {
    const unsigned char* ql = blk;
    const unsigned char* qh = blk + 128;
    const signed char* scales = (const signed char*)(blk + 192);
    const float d = fp16_to_f32(blk + 208);

    const int n = j >> 7;            // 0 or 1, one per 128 weights
    const int quad = (j >> 5) & 3;   // 0..3, one per 32 weights
    const int l = j & 31;

    const int ql_base = n * 64;
    const int qh_base = n * 32;
    const int sc_base = n * 8;

    int q;
    int sc;
    switch (quad) {
        case 0:
            q = (ql[ql_base + l] & 0xF) | (((qh[qh_base + l] >> 0) & 3) << 4);
            sc = scales[sc_base + (l >> 4) + 0];
            break;
        case 1:
            q = (ql[ql_base + 32 + l] & 0xF) | (((qh[qh_base + l] >> 2) & 3) << 4);
            sc = scales[sc_base + (l >> 4) + 2];
            break;
        case 2:
            q = (ql[ql_base + l] >> 4) | (((qh[qh_base + l] >> 4) & 3) << 4);
            sc = scales[sc_base + (l >> 4) + 4];
            break;
        default:
            q = (ql[ql_base + 32 + l] >> 4) | (((qh[qh_base + l] >> 6) & 3) << 4);
            sc = scales[sc_base + (l >> 4) + 6];
            break;
    }
    return d * (float)sc * (float)(q - 32);
}

// block_iq4_xs: { fp16 d; u16 scales_h; u8 scales_l[4]; u8 qs[128] } = 136 bytes.
__device__ __forceinline__ float iq4xs_elem(const unsigned char* blk, int j) {
    const float d = fp16_to_f32(blk);
    const unsigned short scales_h = (unsigned short)blk[2] | ((unsigned short)blk[3] << 8);
    const unsigned char* scales_l = blk + 4;
    const unsigned char* qs = blk + 8;

    const int ib = j >> 5;           // 0..7, one per 32 weights
    const int t = j & 31;

    const int ls = ((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xF)
                 | (((scales_h >> (2 * ib)) & 3) << 4);
    const float dl = d * (float)(ls - 32);

    const unsigned char q = qs[ib * 16 + (t & 15)];
    const int code = (t < 16) ? (q & 0xF) : (q >> 4);
    return dl * (float)kvalues_iq4nl[code];
}

// block_q8_0: { fp16 d; i8 qs[32] } = 34 bytes.
__device__ __forceinline__ float q8_0_elem(const unsigned char* blk, int j) {
    const float d = fp16_to_f32(blk);
    return d * (float)(signed char)blk[2 + j];
}

// block_q4_0: { fp16 d; u8 qs[16] } = 18 bytes.
__device__ __forceinline__ float q4_0_elem(const unsigned char* blk, int j) {
    const float d = fp16_to_f32(blk);
    const unsigned char q = blk[2 + (j & 15)];
    const int nib = (j < 16) ? (q & 0xF) : (q >> 4);
    return d * (float)(nib - 8);
}

// block_q4_1: { fp16 d; fp16 m; u8 qs[16] } = 20 bytes.
__device__ __forceinline__ float q4_1_elem(const unsigned char* blk, int j) {
    const float d = fp16_to_f32(blk);
    const float m = fp16_to_f32(blk + 2);
    const unsigned char q = blk[4 + (j & 15)];
    const int nib = (j < 16) ? (q & 0xF) : (q >> 4);
    return (float)nib * d + m;
}

// The fifth bit of a q5_0 / q5_1 quant. The low half of the block takes bit
// `l` of qh, and the high half bit `l + 16`: `dequantize_row_q5_0` masks the
// shifted word with 0x10, which selects bit 4 of `qh >> (l + 12)`, and that is
// bit `l + 16` of qh.
__device__ __forceinline__ int q5_high_bit(unsigned int qh, int j) {
    const int l = j & 15;
    const int bit = (j < 16) ? l : (l + 16);
    return (int)((qh >> bit) & 1u);
}

// block_q5_0: { fp16 d; u8 qh[4]; u8 qs[16] } = 22 bytes.
__device__ __forceinline__ float q5_0_elem(const unsigned char* blk, int j) {
    const float d = fp16_to_f32(blk);
    const unsigned int qh = (unsigned int)blk[2] | ((unsigned int)blk[3] << 8)
                          | ((unsigned int)blk[4] << 16) | ((unsigned int)blk[5] << 24);
    const unsigned char q = blk[6 + (j & 15)];
    const int nib = (j < 16) ? (q & 0xF) : (q >> 4);
    const int value = (nib | (q5_high_bit(qh, j) << 4)) - 16;
    return d * (float)value;
}

// block_q5_1: { fp16 d; fp16 m; u8 qh[4]; u8 qs[16] } = 24 bytes.
__device__ __forceinline__ float q5_1_elem(const unsigned char* blk, int j) {
    const float d = fp16_to_f32(blk);
    const float m = fp16_to_f32(blk + 2);
    const unsigned int qh = (unsigned int)blk[4] | ((unsigned int)blk[5] << 8)
                          | ((unsigned int)blk[6] << 16) | ((unsigned int)blk[7] << 24);
    const unsigned char q = blk[8 + (j & 15)];
    const int nib = (j < 16) ? (q & 0xF) : (q >> 4);
    const int value = nib | (q5_high_bit(qh, j) << 4);
    return (float)value * d + m;
}

// block_q2_K: { u8 scales[16]; u8 qs[64]; fp16 d; fp16 dmin } = 84 bytes.
// One block is eight runs of 32 values; a run takes its own scale byte, and
// the two halves of a run take the two halves of the 32-byte quant window.
__device__ __forceinline__ float q2k_elem(const unsigned char* blk, int j) {
    const unsigned char* scales = blk;
    const unsigned char* qs = blk + 16;
    const float d = fp16_to_f32(blk + 80);
    const float min = fp16_to_f32(blk + 82);

    const int run = j >> 5;          // 0..7
    const int l = j & 31;
    const int shift = 2 * (run & 3);
    const unsigned char sc = scales[run * 2 + ((l >= 16) ? 1 : 0)];
    const float dl = d * (float)(sc & 0xF);
    const float ml = min * (float)(sc >> 4);
    const int q = (qs[(j >> 7) * 32 + l] >> shift) & 3;
    return dl * (float)q - ml;
}

// The sixteen 6-bit scales of a block_q3_K, in the order its quants use them.
// Mirrors the `aux` shuffle of dequantize_row_q3_K.
__device__ __forceinline__ void q3k_scales(const unsigned char* sc, signed char* out) {
    const unsigned int kmask1 = 0x03030303u;
    const unsigned int kmask2 = 0x0f0f0f0fu;
    unsigned int aux[4];
    aux[0] = (unsigned int)sc[0] | ((unsigned int)sc[1] << 8) | ((unsigned int)sc[2] << 16) | ((unsigned int)sc[3] << 24);
    aux[1] = (unsigned int)sc[4] | ((unsigned int)sc[5] << 8) | ((unsigned int)sc[6] << 16) | ((unsigned int)sc[7] << 24);
    aux[2] = (unsigned int)sc[8] | ((unsigned int)sc[9] << 8) | ((unsigned int)sc[10] << 16) | ((unsigned int)sc[11] << 24);
    aux[3] = 0u;
    const unsigned int tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    for (int i = 0; i < 4; ++i) {
        out[i * 4 + 0] = (signed char)(aux[i] & 0xFF);
        out[i * 4 + 1] = (signed char)((aux[i] >> 8) & 0xFF);
        out[i * 4 + 2] = (signed char)((aux[i] >> 16) & 0xFF);
        out[i * 4 + 3] = (signed char)((aux[i] >> 24) & 0xFF);
    }
}

// block_q3_K: { u8 hmask[32]; u8 qs[64]; u8 scales[12]; fp16 d } = 110 bytes.
__device__ __forceinline__ float q3k_elem(const unsigned char* blk, int j) {
    const unsigned char* hmask = blk;
    const unsigned char* qs = blk + 32;
    const float d_all = fp16_to_f32(blk + 108);

    signed char scales[16];
    q3k_scales(blk + 96, scales);

    const int run = j >> 5;          // 0..7
    const int l = j & 31;
    const int shift = 2 * (run & 3);
    const unsigned char m = (unsigned char)(1u << run);
    const float dl = d_all * (float)((int)scales[run * 2 + ((l >= 16) ? 1 : 0)] - 32);
    const int q = (qs[(j >> 7) * 32 + l] >> shift) & 3;
    const int high = (hmask[l] & m) ? 0 : 4;
    return dl * (float)(q - high);
}

// block_q5_K: { fp16 d; fp16 dmin; u8 scales[12]; u8 qh[32]; u8 qs[128] } = 176 bytes.
__device__ __forceinline__ float q5k_elem(const unsigned char* blk, int j) {
    const float d = fp16_to_f32(blk);
    const float dmin = fp16_to_f32(blk + 2);
    const unsigned char* scales = blk + 4;
    const unsigned char* qh = blk + 16;
    const unsigned char* qs = blk + 48;

    const int group = j >> 6;        // 0..3, one per 64 weights
    const int sub = (j >> 5) & 1;    // 0 or 1, one per 32 weights
    const int l = j & 31;

    int sc, m;
    q4k_scale_min(scales, group * 2 + sub, &sc, &m);

    const unsigned char q = qs[group * 32 + l];
    const int nib = (sub == 0) ? (q & 0xF) : (q >> 4);
    const unsigned int mask = 1u << (2 * group + sub);
    const int high = (qh[l] & mask) ? 16 : 0;
    return d * (float)sc * (float)(nib + high) - dmin * (float)m;
}

// block_iq4_nl: { fp16 d; u8 qs[16] } = 18 bytes.
__device__ __forceinline__ float iq4nl_elem(const unsigned char* blk, int j) {
    const float d = fp16_to_f32(blk);
    const unsigned char q = blk[2 + (j & 15)];
    const int code = (j < 16) ? (q & 0xF) : (q >> 4);
    return d * (float)kvalues_iq4nl[code];
}

// A bfloat16 is the top half of an f32. Mirrors ggml_bf16_to_fp32.
__device__ __forceinline__ float bf16_elem(const unsigned char* p) {
    const unsigned int bits = ((unsigned int)p[0] | ((unsigned int)p[1] << 8)) << 16;
    return __int_as_float((int)bits);
}

// block_iq3_xxs: { fp16 d; u8 qs[3*QK_K/8] } = 98 bytes. Mirrors
// dequantize_row_iq3_xxs: the first 64 bytes of qs are grid indices, two per
// group of eight values, and the last 32 bytes hold per group of 32 values a
// word whose top four bits are the scale and whose seven-bit fields are sign
// indices into ksigns_iq2xs.
__device__ __forceinline__ float iq3xxs_elem(const unsigned char* blk, int j) {
    const float d = fp16_to_f32(blk);
    const unsigned char* qs = blk + 2;
    const unsigned char* scales_and_signs = blk + 66;

    const int ib32 = j >> 5;          // 0..7, one per 32 weights
    const int t = j & 31;
    const int l = t >> 3;             // 0..3, one per 8 weights
    const int within = t & 7;         // 0..7, the place inside the group of 8

    const unsigned char* w = scales_and_signs + 4 * ib32;
    const unsigned int aux32 = (unsigned int)w[0] | ((unsigned int)w[1] << 8)
                             | ((unsigned int)w[2] << 16) | ((unsigned int)w[3] << 24);
    const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
    const unsigned char signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];

    const int which = within >> 2;    // 0 takes the first grid, 1 the second
    const unsigned int entry = iq3xxs_grid[qs[ib32 * 8 + 2 * l + which]];
    const unsigned char g = (unsigned char)((entry >> (8 * (within & 3))) & 0xFF);
    const float sign = (signs & kmask_iq2xs[within]) ? -1.0f : 1.0f;
    return db * (float)g * sign;
}

// block_iq3_s: { fp16 d; u8 qs[QK_K/4]; u8 qh[QK_K/32]; u8 signs[QK_K/8];
// u8 scales[QK_K/64] } = 110 bytes. Mirrors dequantize_row_iq3_s: two groups of
// 32 values share one scale byte, one nibble each, and the ninth bit of every
// grid index comes from qh.
__device__ __forceinline__ float iq3s_elem(const unsigned char* blk, int j) {
    const float d = fp16_to_f32(blk);
    const unsigned char* qs = blk + 2;
    const unsigned char* qh = blk + 66;
    const unsigned char* signs = blk + 74;
    const unsigned char* scales = blk + 106;

    const int ib32 = j >> 5;          // 0..7
    const int t = j & 31;
    const int l = t >> 3;
    const int within = t & 7;
    const int pair = ib32 >> 1;       // 0..3, the scale byte
    const int half = ib32 & 1;        // which group of the pair

    const unsigned char sc = scales[pair];
    const int nib = half ? (sc >> 4) : (sc & 0xf);
    const float db = d * (float)(1 + 2 * nib);

    const unsigned int high = qh[2 * pair + half];
    const int which = within >> 2;
    const int shift = which ? (7 - 2 * l) : (8 - 2 * l);
    const unsigned int index = (unsigned int)qs[ib32 * 8 + 2 * l + which] | ((high << shift) & 256u);
    const unsigned int entry = iq3s_grid[index];
    const unsigned char g = (unsigned char)((entry >> (8 * (within & 3))) & 0xFF);
    const unsigned char sign_bits = signs[ib32 * 4 + l];
    const float sign = (sign_bits & kmask_iq2xs[within]) ? -1.0f : 1.0f;
    return db * (float)g * sign;
}

#endif
