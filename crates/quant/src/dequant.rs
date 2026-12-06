use half::f16;

use crate::types::{GgmlType, QuantError};

pub fn dequantize(ty: GgmlType, src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
    check(ty, src, dst)?;
    match ty {
        GgmlType::F32 => dequant_f32(src, dst),
        GgmlType::F16 => dequant_f16(src, dst),
        GgmlType::Q4K => dequant_q4k(src, dst),
        GgmlType::Q6K => dequant_q6k(src, dst),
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
        return Err(QuantError::BadLength { got: src.len(), want });
    }
    Ok(blocks)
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

// Mirrors get_scale_min_k4 in ggml/src/ggml-quants.c.
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

// Mirrors dequantize_row_q4_K in ggml/src/ggml-quants.c.
fn dequant_q4k(src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
    let blocks = dst.len() / 256;
    for b in 0..blocks {
        let blk = &src[b * 144..(b + 1) * 144];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
        let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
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

// Mirrors dequantize_row_q6_K in ggml/src/ggml-quants.c.
fn dequant_q6k(src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
    let blocks = dst.len() / 256;
    for b in 0..blocks {
        let blk = &src[b * 210..(b + 1) * 210];
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let sc = &blk[192..208];
        let d = f16::from_le_bytes([blk[208], blk[209]]).to_f32();
        let out = &mut dst[b * 256..(b + 1) * 256];

        for n in (0..256).step_by(128) {
            let ql_off = n / 2;
            let qh_off = n / 4;
            let sc_off = n / 16;
            for l in 0..32 {
                let is = l / 16;
                let q1 = ((ql[ql_off + l] & 0x0F) | (((qh[qh_off + l] >> 0) & 3) << 4)) as i32 - 32;
                let q2 = ((ql[ql_off + l + 32] & 0x0F) | (((qh[qh_off + l] >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((ql[ql_off + l] >> 4) | (((qh[qh_off + l] >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((ql[ql_off + l + 32] >> 4) | (((qh[qh_off + l] >> 6) & 3) << 4)) as i32 - 32;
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

// Mirrors dequantize_row_iq4_xs in ggml/src/ggml-quants.c.
fn dequant_iq4xs(src: &[u8], dst: &mut [f32]) -> Result<(), QuantError> {
    let blocks = dst.len() / 256;
    for b in 0..blocks {
        let blk = &src[b * 136..(b + 1) * 136];
        let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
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
