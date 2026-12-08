//! The dot of a quantized matrix with a vector, computed where the weights are.
//!
//! The reference is the decode the crate already owns: dequantize one row and
//! multiply it out. The fused kernel must agree with it, because the engine
//! computes the experts of a layer on the host with it while the same weights
//! would decode to the same numbers on the card.

use quant::{dequantize, dot_rows, GgmlType};

const MIB: usize = 1024 * 1024;

fn next(state: &mut u64) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 32) as u32
}

/// The bytes of a matrix of `rows` rows of `cols` weights, with the half
/// fields of every block set to a value a real quantisation carries.
fn weights(ty: GgmlType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let row_bytes = quant::byte_len(ty.id(), cols as u64).expect("a row of this type");
    let mut state = seed | 1;
    let mut out = vec![0u8; rows * row_bytes];
    for byte in out.iter_mut() {
        *byte = next(&mut state) as u8;
    }
    let half = |v: f32| half::f16::from_f32(v).to_le_bytes();
    let block = ty.type_size();
    for b in 0..(out.len() / block) {
        let at = b * block;
        match ty {
            // d and dmin are halves at the front of the block.
            GgmlType::Q4K | GgmlType::Q5K => {
                out[at..at + 2].copy_from_slice(&half(0.03125));
                out[at + 2..at + 4].copy_from_slice(&half(0.015625));
            }
            // d and min are halves at the end of the block.
            GgmlType::Q2K => {
                out[at + 80..at + 82].copy_from_slice(&half(0.03125));
                out[at + 82..at + 84].copy_from_slice(&half(0.015625));
            }
            // d is a half at the end of the block.
            GgmlType::Q6K => out[at + 208..at + 210].copy_from_slice(&half(0.03125)),
            GgmlType::Q3K => out[at + 108..at + 110].copy_from_slice(&half(0.03125)),
            // d is a half at the front of the block.
            GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Q8_0 => {
                out[at..at + 2].copy_from_slice(&half(0.03125))
            }
            GgmlType::Q4_1 | GgmlType::Q5_1 => {
                out[at..at + 2].copy_from_slice(&half(0.03125));
                out[at + 2..at + 4].copy_from_slice(&half(0.015625));
            }
            GgmlType::F32 => {
                for c in 0..(block / 4) {
                    let v = next(&mut state) as f32 / u32::MAX as f32 - 0.5;
                    out[at + c * 4..at + c * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            GgmlType::F16 | GgmlType::Bf16 => {
                for c in 0..(block / 2) {
                    let v = next(&mut state) as f32 / u32::MAX as f32 - 0.5;
                    out[at + c * 2..at + c * 2 + 2].copy_from_slice(&half(v));
                }
            }
            // The grids of the importance quantisations are looked up by
            // index, so every byte is a legal one already.
            _ => {}
        }
    }
    out
}

fn vector(cols: usize, seed: u64) -> Vec<f32> {
    let mut state = seed | 1;
    (0..cols)
        .map(|_| next(&mut state) as f32 / u32::MAX as f32 - 0.5)
        .collect()
}

/// The answer of the decode the crate already owns.
fn reference(ty: GgmlType, w: &[u8], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    let row_bytes = quant::byte_len(ty.id(), cols as u64).expect("a row of this type");
    let mut out = vec![0.0f32; rows];
    let mut row = vec![0.0f32; cols];
    for r in 0..rows {
        dequantize(ty, &w[r * row_bytes..(r + 1) * row_bytes], &mut row).expect("the row decodes");
        out[r] = row.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
    }
    out
}

fn close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: the length");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        let scale = w.abs().max(1.0);
        assert!(
            (g - w).abs() <= 1e-4 * scale,
            "{what}: row {i} is {g} and the decode says {w}"
        );
    }
}

#[test]
fn the_dot_of_a_q4_k_matrix_is_the_dot_of_its_decoded_rows() {
    let (rows, cols) = (7usize, 2048usize);
    let w = weights(GgmlType::Q4K, rows, cols, 11);
    let x = vector(cols, 12);
    let mut out = vec![0.0f32; rows];
    dot_rows(GgmlType::Q4K, &w, rows, cols, &x, &mut out).expect("the dot");
    close(&out, &reference(GgmlType::Q4K, &w, rows, cols, &x), "q4_k");
}

#[test]
fn the_dot_of_a_q6_k_matrix_is_the_dot_of_its_decoded_rows() {
    let (rows, cols) = (5usize, 768usize);
    let w = weights(GgmlType::Q6K, rows, cols, 21);
    let x = vector(cols, 22);
    let mut out = vec![0.0f32; rows];
    dot_rows(GgmlType::Q6K, &w, rows, cols, &x, &mut out).expect("the dot");
    close(&out, &reference(GgmlType::Q6K, &w, rows, cols, &x), "q6_k");
}

/// The fused kernels are the fast path; every other type still has to give
/// the answer of its decode.
#[test]
fn the_dot_of_every_other_type_is_the_dot_of_its_decoded_rows() {
    for (ty, cols) in [
        (GgmlType::F32, 64usize),
        (GgmlType::F16, 64),
        (GgmlType::Q4_0, 64),
        (GgmlType::Q4_1, 64),
        (GgmlType::Q5_0, 64),
        (GgmlType::Q5_1, 64),
        (GgmlType::Q8_0, 64),
        (GgmlType::Q2K, 256),
        (GgmlType::Q3K, 256),
        (GgmlType::Q5K, 256),
    ] {
        let rows = 3usize;
        let w = weights(ty, rows, cols, 31);
        let x = vector(cols, 32);
        let mut out = vec![0.0f32; rows];
        dot_rows(ty, &w, rows, cols, &x, &mut out).expect("the dot");
        close(&out, &reference(ty, &w, rows, cols, &x), &format!("{ty:?}"));
    }
}

/// The rows of a real expert tensor are the width of the model, and a matrix
/// of one row is what a caller with a single row asks for.
#[test]
fn a_matrix_of_one_row_and_a_matrix_of_many_rows_agree() {
    let cols = 2048usize;
    let w = weights(GgmlType::Q4K, 4, cols, 41);
    let x = vector(cols, 42);
    let row_bytes = quant::byte_len(GgmlType::Q4K.id(), cols as u64).expect("a row");
    let mut one = vec![0.0f32; 1];
    let mut all = vec![0.0f32; 4];
    dot_rows(GgmlType::Q4K, &w, 4, cols, &x, &mut all).expect("the dot");
    for r in 0..4 {
        dot_rows(
            GgmlType::Q4K,
            &w[r * row_bytes..(r + 1) * row_bytes],
            1,
            cols,
            &x,
            &mut one,
        )
        .expect("the dot of one row");
        assert_eq!(one[0], all[r], "row {r}");
    }
}

/// A request that does not match the bytes is refused, and nothing is written.
#[test]
fn a_matrix_whose_bytes_do_not_match_its_shape_is_refused() {
    let cols = 256usize;
    let x = vector(cols, 51);
    let mut out = vec![7.0f32; 2];

    let short = weights(GgmlType::Q4K, 1, cols, 52);
    assert!(
        dot_rows(GgmlType::Q4K, &short, 2, cols, &x, &mut out).is_err(),
        "two rows are asked for and one row is there"
    );
    assert_eq!(out, vec![7.0f32; 2], "a refused dot writes nothing");

    let w = weights(GgmlType::Q4K, 2, cols, 53);
    assert!(
        dot_rows(GgmlType::Q4K, &w, 2, cols, &x[..cols - 1], &mut out).is_err(),
        "the vector is shorter than the row"
    );
    let mut wrong = vec![0.0f32; 3];
    assert!(
        dot_rows(GgmlType::Q4K, &w, 2, cols, &x, &mut wrong).is_err(),
        "the answer has the wrong length"
    );
    assert!(
        dot_rows(GgmlType::Q4K, &w, 2, cols - 1, &x[..cols - 1], &mut out).is_err(),
        "a row that is not a whole number of blocks is refused"
    );
}

/// A matrix of no rows is a question with no answer, and it is not an error.
#[test]
fn a_matrix_of_no_rows_writes_nothing() {
    let x = vector(256, 61);
    let mut out: Vec<f32> = Vec::new();
    dot_rows(GgmlType::Q4K, &[], 0, 256, &x, &mut out).expect("no row is not an error");
    assert!(out.is_empty());
}

/// The rate of the fused kernel, in the bytes of weights it reads per second.
/// It asserts nothing about the rate: a number that blocks a good change is a
/// number that was not measured.
#[test]
#[ignore = "a measurement, not a check"]
fn the_rate_of_the_dot_is_measured_in_bytes_per_second() {
    for (ty, label, rows, cols) in [
        (GgmlType::Q4K, "Q4_K", 768usize, 2048usize),
        (GgmlType::Q6K, "Q6_K", 2048, 768),
    ] {
        let w = weights(ty, rows, cols, 71);
        let x = vector(cols, 72);
        let mut out = vec![0.0f32; rows];
        dot_rows(ty, &w, rows, cols, &x, &mut out).expect("the dot");
        let rounds = 20u32;
        let started = std::time::Instant::now();
        for _ in 0..rounds {
            dot_rows(ty, &w, rows, cols, &x, &mut out).expect("the dot");
        }
        let seconds = started.elapsed().as_secs_f64() / rounds as f64;
        let bytes = w.len();
        println!(
            "{label} {rows}x{cols}: {:.1} MiB in {:.3} ms, {:.2} GiB/s on one thread",
            bytes as f64 / MIB as f64,
            seconds * 1e3,
            bytes as f64 / (1024.0 * 1024.0 * 1024.0) / seconds
        );
    }
}
