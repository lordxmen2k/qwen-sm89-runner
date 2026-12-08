//! The dot of a quantized matrix with a vector, computed where the weights are.
//!
//! A weight that stays in system memory is read in place: the rows are dotted
//! with the vector straight from the quantized bytes, and no row is ever
//! written out as floats. That matters for a mixture-of-experts model whose
//! experts do not fit on the card, because a token reads about a gigabyte of
//! them and every byte that is written twice is a byte that is not read.
//!
//! The two types that carry the experts of the models this product runs —
//! Q4_K and Q6_K — have a kernel of their own that folds the scale and the
//! minimum of a sub-block into the sum instead of decoding the weights first.
//! Every other type falls back to the decode the crate already owns, so the
//! answer of this module is always the answer of [`crate::dequantize`].

use crate::dequant::{dequantize, get_scale_min_k4, half_at};
use crate::types::{byte_len, GgmlType, QuantError};

/// `out[r] = W[r] · x` for the `rows × cols` matrix `w` of type `ty`.
///
/// `w` is `rows` rows of `cols` weights, each row a whole number of blocks.
/// A shape that does not match the bytes is refused and nothing is written.
pub fn dot_rows(
    ty: GgmlType,
    w: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<(), QuantError> {
    let block = ty.block_size();
    if cols % block != 0 {
        return Err(QuantError::NotBlockAligned(cols as u64));
    }
    let row_bytes = byte_len(ty.id(), cols as u64)?;
    let want = rows.saturating_mul(row_bytes);
    if w.len() != want {
        return Err(QuantError::BadLength { got: w.len(), want });
    }
    if x.len() != cols {
        return Err(QuantError::BadLength {
            got: x.len(),
            want: cols,
        });
    }
    if out.len() != rows {
        return Err(QuantError::BadLength {
            got: out.len(),
            want: rows,
        });
    }
    if rows == 0 {
        return Ok(());
    }

    match ty {
        GgmlType::Q4K => {
            // The sum of the vector over each sub-block of 32 is the same for
            // every row, so it is taken once and reused: it is what the
            // minimum of a sub-block multiplies.
            let sums: Vec<f32> = x.chunks_exact(32).map(|c| c.iter().sum()).collect();
            for (r, row) in w.chunks_exact(row_bytes).enumerate() {
                out[r] = dot_q4k(row, x, &sums);
            }
        }
        GgmlType::Q6K => {
            for (r, row) in w.chunks_exact(row_bytes).enumerate() {
                out[r] = dot_q6k(row, x);
            }
        }
        _ => {
            let mut row = vec![0.0f32; cols];
            for (r, bytes) in w.chunks_exact(row_bytes).enumerate() {
                dequantize(ty, bytes, &mut row)?;
                out[r] = dot_plain(&row, x);
            }
        }
    }
    Ok(())
}

/// The dot of a row of floats with a vector.
fn dot_plain(row: &[f32], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (a, b) in row.iter().zip(x.iter()) {
        acc += a * b;
    }
    acc
}

/// The dot of one row of Q4_K weights.
///
/// A block holds 256 weights in eight sub-blocks of 32. The weights of a
/// sub-block are `d * scale * q - dmin * min`, so the dot of a sub-block is
/// `d * scale * (q · x) - dmin * min * (1 · x)`: two sums of the same 32
/// values, and the second is already in `sums`.
fn dot_q4k(row: &[u8], x: &[f32], sums: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (b, blk) in row.chunks_exact(144).enumerate() {
        let d = half_at(blk, 0);
        let dmin = half_at(blk, 2);
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let xs = &x[b * 256..(b + 1) * 256];

        let mut q = 0usize;
        let mut is = 0usize;
        for j in (0..256).step_by(64) {
            let (sc1, m1) = get_scale_min_k4(is, scales);
            let (sc2, m2) = get_scale_min_k4(is + 1, scales);

            let mut low = 0.0f32;
            let mut high = 0.0f32;
            for l in 0..32 {
                let byte = qs[q + l];
                low += (byte & 0x0F) as f32 * xs[j + l];
                high += (byte >> 4) as f32 * xs[j + 32 + l];
            }

            acc += d * sc1 as f32 * low - dmin * m1 as f32 * sums[(b * 256 + j) / 32];
            acc += d * sc2 as f32 * high - dmin * m2 as f32 * sums[(b * 256 + j + 32) / 32];
            q += 32;
            is += 2;
        }
    }
    acc
}

/// The dot of one row of Q6_K weights.
///
/// A block holds 256 weights in two halves of 128, and each half holds four
/// runs of 32 weights that share a scale. The weights of a run are
/// `d * scale * (q - 32)` with a six-bit `q`, so the dot of a run is
/// `d * scale * (q · x)` and the four runs of a half are summed with their own
/// scale.
fn dot_q6k(row: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (b, blk) in row.chunks_exact(210).enumerate() {
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let sc = &blk[192..208];
        let d = half_at(blk, 208);
        let xs = &x[b * 256..(b + 1) * 256];

        for n in (0..256).step_by(128) {
            let ql_off = n / 2;
            let qh_off = n / 4;
            let sc_off = n / 16;

            // The four runs of a half, for the two groups of sixteen weights.
            let mut sums = [[0.0f32; 4]; 2];
            for l in 0..32 {
                let q = qh[qh_off + l];
                let low = ql[ql_off + l];
                let high = ql[ql_off + l + 32];
                let q1 = ((low & 0x0F) | ((q & 3) << 4)) as i32 - 32;
                let q2 = ((high & 0x0F) | (((q >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((low >> 4) | (((q >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((high >> 4) | (((q >> 6) & 3) << 4)) as i32 - 32;
                let group = l / 16;
                sums[group][0] += q1 as f32 * xs[n + l];
                sums[group][1] += q2 as f32 * xs[n + l + 32];
                sums[group][2] += q3 as f32 * xs[n + l + 64];
                sums[group][3] += q4 as f32 * xs[n + l + 96];
            }

            let mut half_sum = 0.0f32;
            for group in 0..2 {
                for run in 0..4 {
                    let scale = sc[sc_off + group + run * 2] as i8 as f32;
                    half_sum += scale * sums[group][run];
                }
            }
            acc += d * half_sum;
        }
    }
    acc
}
