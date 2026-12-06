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

#endif
