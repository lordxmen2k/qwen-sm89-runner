use half::f16;

use crate::iq3_grids::{IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS};
use crate::types::{GgmlType, QuantError};

pub fn dequantize(ty: GgmlType, src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
    check(ty, src, dst)?;
    match ty {
        GgmlType::F32 => dequant_f32(src, dst),
        GgmlType::F16 => dequant_f16(src, dst),
        GgmlType::Bf16 => dequant_bf16(src, dst),
        GgmlType::Q4_0 => dequant_q4_0(src, dst),
        GgmlType::Q4_1 => dequant_q4_1(src, dst),
        GgmlType::Q5_0 => dequant_q5_0(src, dst),
        GgmlType::Q5_1 => dequant_q5_1(src, dst),
        GgmlType::Q8_0 => dequant_q8_0(src, dst),
        GgmlType::Q2K => dequant_q2k(src, dst),
        GgmlType::Q3K => dequant_q3k(src, dst),
        GgmlType::Q4K => dequant_q4k(src, dst),
        GgmlType::Q5K => dequant_q5k(src, dst),
        GgmlType::Q6K => dequant_q6k(src, dst),
        GgmlType::Iq3Xxs => dequant_iq3_xxs(src, dst),
        GgmlType::Iq4Nl => dequant_iq4nl(src, dst),
        GgmlType::Iq3S => dequant_iq3_s(src, dst),
        GgmlType::Iq4Xs => dequant_iq4xs(src, dst),
    }
}

fn check(ty: GgmlType, src: &[u8], dst: &[f32]) -> Result<usize, QuantError> {
    let block = ty.block_size();
    if dst.len() % block != 0 {
        return Err(QuantError::NotBlockAligned(dst.len() as u64));
    }
    let blocks = dst.len() / block;
    let want = blocks * ty.type_size();
    if src.len() != want {
        return Err(QuantError::BadLength {
            got: src.len(),
            want,
        });
    }
    Ok(blocks)
}

/// A little-endian half at `at`.
pub(crate) fn half_at(src: &[u8], at: usize) -> f32 {
    f16::from_le_bytes([src[at], src[at + 1]]).to_f32()
}

fn dequant_f32(src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
    for (i, chunk) in src.chunks_exact(4).enumerate() {
        dst[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    Ok(())
}

fn dequant_f16(src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
    for (i, chunk) in src.chunks_exact(2).enumerate() {
        dst[i] = f16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
    }
    Ok(())
}

/// A bfloat16 is the top half of an f32: the value is its bits moved up by
/// sixteen. Mirrors `ggml_bf16_to_fp32`.
fn dequant_bf16(src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
    for (i, chunk) in src.chunks_exact(2).enumerate() {
        let bits = u16::from_le_bytes([chunk[0], chunk[1]]) as u32;
        dst[i] = f32::from_bits(bits << 16);
    }
    Ok(())
}

// Mirrors dequantize_row_q4_0 in ggml/src/ggml-quants.c.
fn dequant_q4_0(src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
    for (b, out) in dst.chunks_exact_mut(32).enumerate() {
        let blk = &src[b * 18..(b + 1) * 18];
        let d = half_at(blk, 0);
        let qs = &blk[2..18];
        for j in 0..16 {
            let x0 = (qs[j] & 0x0F) as i32 - 8;
            let x1 = (qs[j] >> 4) as i32 - 8;
            out[j] = x0 as f32 * d;
            out[j + 16] = x1 as f32 * d;
        }
    }
    Ok(())
}

// Mirrors dequantize_row_q4_1 in ggml/src/ggml-quants.c.
fn dequant_q4_1(src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
    for (b, out) in dst.chunks_exact_mut(32).enumerate() {
        let blk = &src[b * 20..(b + 1) * 20];
        let d = half_at(blk, 0);
        let m = half_at(blk, 2);
        let qs = &blk[4..20];
        for j in 0..16 {
            let x0 = (qs[j] & 0x0F) as f32;
            let x1 = (qs[j] >> 4) as f32;
            out[j] = x0 * d + m;
            out[j + 16] = x1 * d + m;
        }
    }
    Ok(())
}

// Mirrors dequantize_row_q5_0 in ggml/src/ggml-quants.c.
fn dequant_q5_0(src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
    for (b, out) in dst.chunks_exact_mut(32).enumerate() {
        let blk = &src[b * 22..(b + 1) * 22];
        let d = half_at(blk, 0);
        let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
        let qs = &blk[6..22];
        for j in 0..16 {
            let xh_0 = ((qh >> j) << 4) & 0x10;
            let xh_1 = (qh >> (j + 12)) & 0x10;
            let x0 = ((qs[j] & 0x0F) as u32 | xh_0) as i32 - 16;
            let x1 = ((qs[j] >> 4) as u32 | xh_1) as i32 - 16;
            out[j] = x0 as f32 * d;
            out[j + 16] = x1 as f32 * d;
        }
    }
    Ok(())
}

// Mirrors dequantize_row_q5_1 in ggml/src/ggml-quants.c.
fn dequant_q5_1(src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
    for (b, out) in dst.chunks_exact_mut(32).enumerate() {
        let blk = &src[b * 24..(b + 1) * 24];
        let d = half_at(blk, 0);
        let m = half_at(blk, 2);
        let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
        let qs = &blk[8..24];
        for j in 0..16 {
            let xh_0 = ((qh >> j) << 4) & 0x10;
            let xh_1 = (qh >> (j + 12)) & 0x10;
            let x0 = ((qs[j] & 0x0F) as u32 | xh_0) as f32;
            let x1 = ((qs[j] >> 4) as u32 | xh_1) as f32;
            out[j] = x0 * d + m;
            out[j + 16] = x1 * d + m;
        }
    }
    Ok(())
}

// Mirrors dequantize_row_q8_0 in ggml/src/ggml-quants.c.
fn dequant_q8_0(src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
    for (b, out) in dst.chunks_exact_mut(32).enumerate() {
        let blk = &src[b * 34..(b + 1) * 34];
        let d = half_at(blk, 0);
        let qs = &blk[2..34];
        for j in 0..32 {
            out[j] = qs[j] as i8 as f32 * d;
        }
    }
    Ok(())
}

// Mirrors get_scale_min_k4 in ggml/src/ggml-quants.c.
pub(crate) fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

// Mirrors dequantize_row_q2_K in ggml/src/ggml-quants.c.
fn dequant_q2k(src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
    for (b, out) in dst.chunks_exact_mut(256).enumerate() {
        let blk = &src[b * 84..(b + 1) * 84];
        let scales = &blk[0..16];
        let qs = &blk[16..80];
        let d = half_at(blk, 80);
        let min = half_at(blk, 82);

        let mut y = 0usize;
        let mut is = 0usize;
        for n in 0..2 {
            let q = &qs[n * 32..(n + 1) * 32];
            let mut shift = 0u32;
            for _ in 0..4 {
                let sc = scales[is];
                is += 1;
                let dl = d * (sc & 0x0F) as f32;
                let ml = min * (sc >> 4) as f32;
                for byte in q.iter().take(16) {
                    out[y] = dl * ((byte >> shift) & 3) as f32 - ml;
                    y += 1;
                }

                let sc = scales[is];
                is += 1;
                let dl = d * (sc & 0x0F) as f32;
                let ml = min * (sc >> 4) as f32;
                for byte in q.iter().skip(16) {
                    out[y] = dl * ((byte >> shift) & 3) as f32 - ml;
                    y += 1;
                }

                shift += 2;
            }
        }
    }
    Ok(())
}

/// The sixteen 6-bit scales of a `block_q3_K`, in the order the block's
/// quants use them. Mirrors the `aux` shuffle of `dequantize_row_q3_K`.
fn q3k_scales(scales: &[u8]) -> [i8; 16] {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;

    let mut aux = [0u32; 4];
    for (i, word) in aux.iter_mut().enumerate().take(3) {
        let at = i * 4;
        *word = u32::from_le_bytes([scales[at], scales[at + 1], scales[at + 2], scales[at + 3]]);
    }
    let tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
    aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
    aux[0] = (aux[0] & KMASK2) | (((tmp) & KMASK1) << 4);
    aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);

    let mut out = [0i8; 16];
    for (i, word) in aux.iter().enumerate() {
        for (k, byte) in word.to_le_bytes().iter().enumerate() {
            out[i * 4 + k] = *byte as i8;
        }
    }
    out
}

// Mirrors dequantize_row_q3_K in ggml/src/ggml-quants.c.
fn dequant_q3k(src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
    for (b, out) in dst.chunks_exact_mut(256).enumerate() {
        let blk = &src[b * 110..(b + 1) * 110];
        let hmask = &blk[0..32];
        let qs = &blk[32..96];
        let scales = q3k_scales(&blk[96..108]);
        let d_all = half_at(blk, 108);

        let mut y = 0usize;
        let mut is = 0usize;
        let mut m = 1u8;
        for n in 0..2 {
            let q = &qs[n * 32..(n + 1) * 32];
            let mut shift = 0u32;
            for _ in 0..4 {
                let dl = d_all * (scales[is] as i32 - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let high = if hmask[l] & m != 0 { 0 } else { 4 };
                    out[y] = dl * (((q[l] >> shift) & 3) as i32 - high) as f32;
                    y += 1;
                }

                let dl = d_all * (scales[is] as i32 - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let high = if hmask[l + 16] & m != 0 { 0 } else { 4 };
                    out[y] = dl * (((q[l + 16] >> shift) & 3) as i32 - high) as f32;
                    y += 1;
                }

                shift += 2;
                m <<= 1;
            }
        }
    }
    Ok(())
}

// Mirrors dequantize_row_q4_K in ggml/src/ggml-quants.c.
fn dequant_q4k(src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
    let blocks = dst.len() / 256;
    for b in 0..blocks {
        let blk = &src[b * 144..(b + 1) * 144];
        let d = half_at(blk, 0);
        let dmin = half_at(blk, 2);
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let out = &mut dst[b * 256..(b + 1) * 256];

        let mut q = 0usize;
        let mut is = 0usize;
        for j in (0..256).step_by(64) {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * sc1 as f32;
            let min1 = dmin * m1 as f32;
            let d2 = d * sc2 as f32;
            let min2 = dmin * m2 as f32;
            for l in 0..32 {
                out[j + l] = d1 * (qs[q + l] & 0x0F) as f32 - min1;
            }
            for l in 0..32 {
                out[j + 32 + l] = d2 * (qs[q + l] >> 4) as f32 - min2;
            }
            q += 32;
            is += 2;
        }
    }
    Ok(())
}

// Mirrors dequantize_row_q5_K in ggml/src/ggml-quants.c.
fn dequant_q5k(src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
    for (b, out) in dst.chunks_exact_mut(256).enumerate() {
        let blk = &src[b * 176..(b + 1) * 176];
        let d = half_at(blk, 0);
        let min = half_at(blk, 2);
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];

        let mut y = 0usize;
        let mut is = 0usize;
        let mut u1 = 1u8;
        let mut u2 = 2u8;
        for _ in 0..4 {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);
            let d1 = d * sc1 as f32;
            let m1 = min * m1 as f32;
            let d2 = d * sc2 as f32;
            let m2 = min * m2 as f32;
            let ql = &qs[(y / 2)..(y / 2) + 32];
            for l in 0..32 {
                let q = (ql[l] & 0x0F) as f32 + if qh[l] & u1 != 0 { 16.0 } else { 0.0 };
                out[y + l] = d1 * q - m1;
            }
            for l in 0..32 {
                let q = (ql[l] >> 4) as f32 + if qh[l] & u2 != 0 { 16.0 } else { 0.0 };
                out[y + 32 + l] = d2 * q - m2;
            }
            y += 64;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
    Ok(())
}

// Mirrors dequantize_row_q6_K in ggml/src/ggml-quants.c.
fn dequant_q6k(src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
    let blocks = dst.len() / 256;
    for b in 0..blocks {
        let blk = &src[b * 210..(b + 1) * 210];
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let sc = &blk[192..208];
        let d = half_at(blk, 208);
        let out = &mut dst[b * 256..(b + 1) * 256];

        for n in (0..256).step_by(128) {
            let ql_off = n / 2;
            let qh_off = n / 4;
            let sc_off = n / 16;
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[ql_off + l] & 0x0F) | (((qh[qh_off + l] >> 0) & 3) << 4)) as i32 - 32;
                let q2 =
                    ((ql[ql_off + l + 32] & 0x0F) | (((qh[qh_off + l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 =
                    ((ql[ql_off + l + 32] >> 4) | (((qh[qh_off + l] >> 6) & 3) << 4)) as i32 - 32;
                let scale = |i: usize| sc[sc_off + i] as i8 as f32;
                out[n + l] = d * scale(is) * q1 as f32;
                out[n + l + 32] = d * scale(is + 2) * q2 as f32;
                out[n + l + 64] = d * scale(is + 4) * q3 as f32;
                out[n + l + 96] = d * scale(is + 6) * q4 as f32;
            }
        }
    }
    Ok(())
}

// Verbatim from ggml/src/ggml-common.h.
const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

// Mirrors dequantize_row_iq4_nl in ggml/src/ggml-quants.c.
fn dequant_iq4nl(src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
    for (b, out) in dst.chunks_exact_mut(32).enumerate() {
        let blk = &src[b * 18..(b + 1) * 18];
        let d = half_at(blk, 0);
        let qs = &blk[2..18];
        for j in 0..16 {
            out[j] = d * KVALUES_IQ4NL[(qs[j] & 0x0F) as usize] as f32;
            out[j + 16] = d * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
        }
    }
    Ok(())
}

// Mirrors dequantize_row_iq4_xs in ggml/src/ggml-quants.c.
fn dequant_iq4xs(src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
    let blocks = dst.len() / 256;
    for b in 0..blocks {
        let blk = &src[b * 136..(b + 1) * 136];
        let d = half_at(blk, 0);
        let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
        let scales_l = &blk[4..8];
        let qs = &blk[8..136];
        let out = &mut dst[b * 256..(b + 1) * 256];

        for ib in 0..8 {
            let low = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) as u32;
            let high = (((scales_h >> (2 * ib)) & 3) as u32) << 4;
            let ls = low | high;
            let dl = d * (ls as i32 - 32) as f32;
            let base = ib * 32;
            for j in 0..16 {
                let byte = qs[ib * 16 + j];
                out[base + j] = dl * KVALUES_IQ4NL[(byte & 0x0F) as usize] as f32;
                out[base + 16 + j] = dl * KVALUES_IQ4NL[(byte >> 4) as usize] as f32;
            }
        }
    }
    Ok(())
}

/// The sign a grid byte takes: the reference decoder reads a sign mask of eight
/// bits and flips the value when the bit of its place in the group of eight is
/// set. Mirrors `signs & kmask_iq2xs[j] ? -1.f : 1.f`.
fn signed(signs: u8, place: usize) -> f32 {
    if signs & KMASK_IQ2XS[place] != 0 {
        -1.0
    } else {
        1.0
    }
}

// Mirrors dequantize_row_iq3_xxs in ggml/src/ggml-quants.c.
//
// block_iq3_xxs is { fp16 d; u8 qs[3*QK_K/8] } = 98 bytes. The first 64 bytes of
// `qs` are the grid indices, two per group of eight values; the last 32 bytes
// hold, per group of 32 values, four sign bytes of seven bits and a four-bit
// scale in the top of the word.
fn dequant_iq3_xxs(src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
    for (b, out) in dst.chunks_exact_mut(256).enumerate() {
        let blk = &src[b * 98..(b + 1) * 98];
        let d = half_at(blk, 0);
        let qs = &blk[2..66];
        let scales_and_signs = &blk[66..98];

        for ib32 in 0..8 {
            let at = 4 * ib32;
            let aux32 = u32::from_le_bytes([
                scales_and_signs[at],
                scales_and_signs[at + 1],
                scales_and_signs[at + 2],
                scales_and_signs[at + 3],
            ]);
            let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;
            let base = ib32 * 32;

            for l in 0..4 {
                let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                let grid1 = IQ3XXS_GRID[qs[ib32 * 8 + 2 * l] as usize].to_le_bytes();
                let grid2 = IQ3XXS_GRID[qs[ib32 * 8 + 2 * l + 1] as usize].to_le_bytes();
                for j in 0..4 {
                    out[base + 8 * l + j] = db * grid1[j] as f32 * signed(signs, j);
                    out[base + 8 * l + 4 + j] = db * grid2[j] as f32 * signed(signs, j + 4);
                }
            }
        }
    }
    Ok(())
}

// Mirrors dequantize_row_iq3_s in ggml/src/ggml-quants.c.
//
// block_iq3_s is { fp16 d; u8 qs[QK_K/4]; u8 qh[QK_K/32]; u8 signs[QK_K/8];
// u8 scales[QK_K/64] } = 110 bytes. Two groups of 32 values share one scale
// byte, one low nibble each, and the ninth bit of every grid index comes from
// `qh`.
fn dequant_iq3_s(src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
    for (b, out) in dst.chunks_exact_mut(256).enumerate() {
        let blk = &src[b * 110..(b + 1) * 110];
        let d = half_at(blk, 0);
        let qs = &blk[2..66];
        let qh = &blk[66..74];
        let signs = &blk[74..106];
        let scales = &blk[106..110];

        for pair in 0..4 {
            let ib32 = 2 * pair;
            let db = [
                d * ((1 + 2 * (scales[pair] & 0xf) as u32) as f32),
                d * ((1 + 2 * (scales[pair] >> 4) as u32) as f32),
            ];

            for half in 0..2 {
                let high = qh[2 * pair + half] as u32;
                let qs_base = ib32 * 8 + half * 8;
                let signs_base = ib32 * 4 + half * 4;
                let base = ib32 * 32 + half * 32;

                for l in 0..4 {
                    let first = qs[qs_base + 2 * l] as u32 | ((high << (8 - 2 * l)) & 256);
                    let second = qs[qs_base + 2 * l + 1] as u32 | ((high << (7 - 2 * l)) & 256);
                    let grid1 = IQ3S_GRID[first as usize].to_le_bytes();
                    let grid2 = IQ3S_GRID[second as usize].to_le_bytes();
                    let sign = signs[signs_base + l];
                    for j in 0..4 {
                        out[base + 8 * l + j] = db[half] * grid1[j] as f32 * signed(sign, j);
                        out[base + 8 * l + 4 + j] =
                            db[half] * grid2[j] as f32 * signed(sign, j + 4);
                    }
                }
            }
        }
    }
    Ok(())
}
