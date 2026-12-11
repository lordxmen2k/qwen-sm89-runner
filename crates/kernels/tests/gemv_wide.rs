//! The GEMV that reads a row eight elements at a time.
//!
//! The generic kernels give a lane one element of a block at a time, so a lane
//! that owns eight elements of a K-quant issues about thirty loads for them.
//! A card issues far fewer loads than that per second, so those kernels run at
//! a quarter of the bandwidth the card has on the shapes this model reads: the
//! head at 122 GiB/s and the delta net projection at 133 GiB/s, against 375
//! GiB/s for the same kernel on a plain q8_0 shape.
//!
//! The wide kernels read the eight quant bytes of a lane with one 64-bit load
//! and the activation from shared memory. This file holds the policy that
//! decides when a launch takes one, and the tests that the answers do not
//! change when it does.

use kernels::cuda::gemv_wide_kernel;
use kernels::Backend;
use quant::GgmlType;

#[test]
fn a_q6_k_row_that_fits_shared_memory_takes_the_wide_kernel() {
    // The head: 2048 columns of q6_K, one of the three regions of a token.
    assert_eq!(
        gemv_wide_kernel(GgmlType::Q6K, 2048),
        Some("gemv_q6_k_wide")
    );
    // The up projection of a hyper-connection mixer: one block per row.
    assert_eq!(gemv_wide_kernel(GgmlType::Q6K, 256), Some("gemv_q6_k_wide"));
}

#[test]
fn a_q5_k_row_that_fits_shared_memory_takes_the_wide_kernel() {
    // The qkv projection of a gated delta net.
    assert_eq!(
        gemv_wide_kernel(GgmlType::Q5K, 2048),
        Some("gemv_q5_k_wide")
    );
}

#[test]
fn a_row_too_long_for_shared_memory_takes_the_generic_kernel() {
    // The activation is staged in shared memory, so a row that does not fit
    // has to stay on the kernel that reads it from global memory.
    assert_eq!(gemv_wide_kernel(GgmlType::Q6K, 8192), None);
    assert_eq!(gemv_wide_kernel(GgmlType::Q5K, 16384), None);
}

#[test]
fn a_type_without_a_wide_kernel_takes_the_generic_kernel() {
    for ty in [
        GgmlType::F32,
        GgmlType::F16,
        GgmlType::Bf16,
        GgmlType::Q4_0,
        GgmlType::Q4_1,
        GgmlType::Q5_0,
        GgmlType::Q5_1,
        GgmlType::Q8_0,
        GgmlType::Q2K,
        GgmlType::Q3K,
        GgmlType::Q4K,
        GgmlType::Iq4Nl,
        GgmlType::Iq4Xs,
        GgmlType::Iq3Xxs,
        GgmlType::Iq3S,
    ] {
        assert_eq!(
            gemv_wide_kernel(ty, 2048),
            None,
            "{ty:?} has no wide kernel, so it must not be named"
        );
    }
}

#[test]
fn a_column_count_that_is_not_a_whole_block_takes_the_generic_kernel() {
    // The wide kernels read eight elements of a 256-element block per lane, so
    // a column count that is not a multiple of the block size is not theirs.
    assert_eq!(gemv_wide_kernel(GgmlType::Q6K, 512 + 32), None);
    assert_eq!(gemv_wide_kernel(GgmlType::Q5K, 0), None);
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn read_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn xorshift(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

/// Random block bytes with the fp16 scale fields overwritten by sane values, so
/// the dot products are finite and comparable.
fn random_blocks(bytes_per_block: usize, nblocks: usize, fp16_at: &[usize], seed: u64) -> Vec<u8> {
    let mut state = seed | 1;
    let mut out = vec![0u8; bytes_per_block * nblocks];
    for b in 0..nblocks {
        let at = b * bytes_per_block;
        for byte in out[at..at + bytes_per_block].iter_mut() {
            *byte = xorshift(&mut state) as u8;
        }
        for off in fp16_at {
            out[at + off..at + off + 2].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes());
        }
    }
    out
}

fn random_f32(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed | 1;
    (0..n)
        .map(|_| {
            let u = (xorshift(&mut state) >> 40) as f32 / ((1u64 << 24) as f32);
            u - 0.5
        })
        .collect()
}

fn gemv_on<B: kernels::Backend>(
    backend: &B,
    ty: GgmlType,
    w: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
) -> Vec<f32> {
    let mut wb = backend.alloc(w.len()).expect("the weights");
    backend.upload(&mut wb, w).expect("the upload");
    let mut xb = backend.alloc(x.len() * 4).expect("the vector");
    backend.upload(&mut xb, &f32_bytes(x)).expect("the upload");
    let mut yb = backend.alloc(rows * 4).expect("the answer");
    backend
        .gemv(ty, &wb, rows, cols, &xb, &mut yb)
        .expect("the kernel");
    backend.sync().expect("the wait");
    let mut raw = vec![0u8; rows * 4];
    backend.download(&yb, &mut raw).expect("the download");
    read_f32(&raw)
}

/// The wide kernels at the shapes the model reads, and on both sides of the
/// column count where the host stops taking them.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn the_wide_kernels_answer_what_the_cpu_reference_answers() {
    let gpu = kernels::CudaBackend::new().expect("the card is needed for this test");
    let cpu = kernels::CpuRefBackend::new();

    for (label, ty, block_bytes, fp16_at, rows, cols, seed) in [
        // The up projection of a hyper-connection mixer: one block per row.
        (
            "q6_k 8192x256",
            GgmlType::Q6K,
            210usize,
            &[208usize][..],
            8192usize,
            256usize,
            11u64,
        ),
        // The head: eight blocks a row, and a row count that is not a multiple
        // of the eight rows a block covers.
        (
            "q6_k 2051x2048",
            GgmlType::Q6K,
            210,
            &[208][..],
            2051,
            2048,
            12,
        ),
        // The widest row the wide path takes.
        ("q6_k 33x4096", GgmlType::Q6K, 210, &[208][..], 33, 4096, 13),
        // One row wider than that, which takes the generic kernel.
        ("q6_k 33x4352", GgmlType::Q6K, 210, &[208][..], 33, 4352, 14),
        // The qkv projection of a gated delta net.
        (
            "q5_k 4096x2048",
            GgmlType::Q5K,
            176,
            &[0, 2][..],
            4096,
            2048,
            15,
        ),
        // One block per row, so the last block of the tensor is every block.
        ("q5_k 33x256", GgmlType::Q5K, 176, &[0, 2][..], 33, 256, 16),
    ] {
        let w = random_blocks(block_bytes, rows * cols / 256, fp16_at, seed);
        let x = random_f32(cols, seed + 1);
        let want = gemv_on(&cpu, ty, &w, rows, cols, &x);
        let got = gemv_on(&gpu, ty, &w, rows, cols, &x);

        assert_eq!(got.len(), want.len(), "{label}: length mismatch");
        // The two sums are taken in different orders, and a sum of 2048 terms
        // of either sign cancels: what a row may differ by is the rounding of
        // the terms it adds, not a share of the answer it happened to land on.
        let scale = row_magnitude(&w, ty, rows, cols, &x);
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            let tol = 1e-4 * scale[i].max(w.abs()).max(1.0);
            assert!(
                (g - w).abs() <= tol,
                "{label} row {i}: got {g}, want {w}, tol {tol}"
            );
        }
    }
}

/// The sum of the absolute values of the terms of every row: what the rounding
/// of a differently ordered sum is measured against.
fn row_magnitude(w: &[u8], ty: GgmlType, rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    let mut decoded = vec![0.0f32; cols];
    let row_bytes = quant::byte_len(ty.id(), cols as u64).expect("a row has a length");
    (0..rows)
        .map(|row| {
            quant::dequantize(ty, &w[row * row_bytes..(row + 1) * row_bytes], &mut decoded)
                .expect("the row decodes");
            decoded
                .iter()
                .zip(x.iter())
                .map(|(weight, activation)| (weight * activation).abs())
                .sum::<f32>()
        })
        .collect()
}

/// A row of the wide kernel is a row of the generic kernel, to the last bit.
///
/// `gemv_gather` of one matrix is the generic kernel: the same warp owns the
/// same row, the same lane owns the same elements in the same order, and the
/// warp adds its partial sums the same way. So the two answers must be the same
/// number, and a wide kernel that decoded a quant differently would show here
/// and nowhere else.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn a_wide_row_is_bit_identical_to_the_generic_row() {
    let gpu = kernels::CudaBackend::new().expect("the card is needed for this test");

    for (label, ty, block_bytes, fp16_at, rows, cols, seed) in [
        (
            "q6_k 8192x256",
            GgmlType::Q6K,
            210usize,
            &[208usize][..],
            8192usize,
            256usize,
            21u64,
        ),
        (
            "q6_k 2051x2048",
            GgmlType::Q6K,
            210,
            &[208][..],
            2051,
            2048,
            22,
        ),
        ("q6_k 33x4096", GgmlType::Q6K, 210, &[208][..], 33, 4096, 23),
        (
            "q5_k 4096x2048",
            GgmlType::Q5K,
            176,
            &[0, 2][..],
            4096,
            2048,
            24,
        ),
        ("q5_k 33x256", GgmlType::Q5K, 176, &[0, 2][..], 33, 256, 25),
    ] {
        let w = random_blocks(block_bytes, rows * cols / 256, fp16_at, seed);
        let x = random_f32(cols, seed + 1);

        let wide = gemv_on(&gpu, ty, &w, rows, cols, &x);

        let mut wb = gpu.alloc(w.len()).expect("the weights");
        gpu.upload(&mut wb, &w).expect("the upload");
        let mut xb = gpu.alloc(cols * 4).expect("the vector");
        gpu.upload(&mut xb, &f32_bytes(&x)).expect("the upload");
        let mut yb = gpu.alloc(rows * 4).expect("the answer");
        gpu.gemv_gather(ty, &wb, &[0u64], rows, cols, 1, 0, &xb, &mut yb)
            .expect("the generic kernel");
        gpu.sync().expect("the wait");
        let mut raw = vec![0u8; rows * 4];
        gpu.download(&yb, &mut raw).expect("the download");
        let generic = read_f32(&raw);

        assert_eq!(wide.len(), generic.len(), "{label}: length mismatch");
        for (i, (a, b)) in wide.iter().zip(generic.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{label} row {i}: the wide kernel gave {a}, the generic kernel gave {b}"
            );
        }
    }
}
