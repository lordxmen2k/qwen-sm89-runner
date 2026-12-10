//! The batched matrix product: `y[b * rows + r] = W[r] · x[b * cols ..]`.
//!
//! A prompt is many vectors against the same weights, so the batched kernel
//! decodes every weight once and multiplies it by all `batch` activations. The
//! summation order inside a row is the order of the lanes, exactly as in the
//! plain GEMV, so a row of a batched product and the same row of a GEMV have to
//! agree to the last bit: a batched prompt path must not change the logits.
//!
//! Every test here is ignored because it needs an NVIDIA GPU and the NVIDIA
//! driver:
//!
//! ```powershell
//! cargo test --release -p kernels --test cuda_gemm -- --ignored --nocapture
//! ```

use kernels::{Backend, CpuBuf, CpuRefBackend, CudaBackend, KernelError};
use quant::GgmlType;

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

/// Random block bytes with the fp16 scale fields overwritten by sane values,
/// so the dot products are finite and comparable.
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

/// `n` random bfloat16 values that are all finite. A bfloat16 whose exponent
/// is all ones is an infinity or a NaN, and a NaN would compare unequal to
/// itself in the tolerance test.
fn random_bf16(n: usize, seed: u64) -> Vec<u8> {
    let mut state = seed | 1;
    let mut out = Vec::with_capacity(n * 2);
    for _ in 0..n {
        let mut bits = xorshift(&mut state) as u16;
        if bits & 0x7F80 == 0x7F80 {
            bits &= 0xBFFF;
        }
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

/// One GEMV per vector of the batch, which is what the batched kernel has to
/// reproduce bit for bit.
fn gemv_of_every_vector(
    g: &CudaBackend,
    ty: GgmlType,
    w: &[u8],
    rows: usize,
    cols: usize,
    batch: usize,
    x: &[f32],
) -> Vec<f32> {
    let wb = g.upload_bytes(w).unwrap();
    let mut yb = g.alloc_bytes(rows * 4).unwrap();
    let mut out = Vec::with_capacity(batch * rows);
    for b in 0..batch {
        let xb = g
            .upload_bytes(&f32_bytes(&x[b * cols..(b + 1) * cols]))
            .unwrap();
        g.gemv(ty, &wb, rows, cols, &xb, &mut yb).unwrap();
        g.sync_stream().unwrap();
        let mut raw = vec![0u8; rows * 4];
        g.download_bytes(&yb, &mut raw).unwrap();
        out.extend(read_f32(&raw));
    }
    out
}

/// One batched launch over the whole batch.
fn cuda_gemm(
    g: &CudaBackend,
    ty: GgmlType,
    w: &[u8],
    rows: usize,
    cols: usize,
    batch: usize,
    x: &[f32],
) -> Vec<f32> {
    let wb = g.upload_bytes(w).unwrap();
    let xb = g.upload_bytes(&f32_bytes(x)).unwrap();
    let mut yb = g.alloc_bytes(batch * rows * 4).unwrap();
    g.gemm(ty, &wb, rows, cols, batch, &xb, &mut yb).unwrap();
    g.sync_stream().unwrap();
    let mut raw = vec![0u8; batch * rows * 4];
    g.download_bytes(&yb, &mut raw).unwrap();
    read_f32(&raw)
}

/// The CPU reference, which is the oracle the device is measured against.
fn cpu_gemm(ty: GgmlType, w: &[u8], rows: usize, cols: usize, batch: usize, x: &[f32]) -> Vec<f32> {
    let b = CpuRefBackend::new();
    let mut wb: CpuBuf = b.alloc(w.len()).unwrap();
    b.upload(&mut wb, w).unwrap();
    let mut xb: CpuBuf = b.alloc(x.len() * 4).unwrap();
    b.upload(&mut xb, &f32_bytes(x)).unwrap();
    let mut yb: CpuBuf = b.alloc(batch * rows * 4).unwrap();
    b.gemm(ty, &wb, rows, cols, batch, &xb, &mut yb).unwrap();
    let mut out = vec![0u8; batch * rows * 4];
    b.download(&yb, &mut out).unwrap();
    read_f32(&out)
}

fn assert_close(label: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        let tol = 1e-3 * w.abs().max(1.0);
        assert!(
            (g - w).abs() <= tol,
            "{label} element {i}: got {g}, want {w}, tol {tol}"
        );
    }
}

/// The point of the kernel: a batched row is the GEMV of the same vector, to
/// the last bit, so a prompt processed in batches gives the logits a token at a
/// time would have given.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn a_batched_row_is_bit_identical_to_the_gemv_of_the_same_vector() {
    let g = CudaBackend::new().unwrap();
    let (rows, cols, batch) = (37usize, 96usize, 3usize);
    let w = f32_bytes(&random_f32(rows * cols, 11));
    let x = random_f32(batch * cols, 12);

    let want = gemv_of_every_vector(&g, GgmlType::F32, &w, rows, cols, batch, &x);
    let got = cuda_gemm(&g, GgmlType::F32, &w, rows, cols, batch, &x);

    assert_eq!(got.len(), batch * rows, "y holds batch * rows floats");
    for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "element {i}: the batched kernel gave {a}, the gemv of the same vector gave {b}"
        );
    }
}

/// Every block type the product decodes, on a matrix whose row count is not a
/// multiple of the launch width, so a kernel that walks off the end of a row is
/// caught.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn every_block_type_gives_the_gemv_of_every_vector_bit_for_bit() {
    let g = CudaBackend::new().unwrap();
    let (rows, cols, batch) = (33usize, 512usize, 3usize);
    let x = random_f32(batch * cols, 12);

    for (label, ty, w) in [
        (
            "f32",
            GgmlType::F32,
            f32_bytes(&random_f32(rows * cols, 21)),
        ),
        (
            "f16",
            GgmlType::F16,
            random_f32(rows * cols, 22)
                .iter()
                .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
                .collect::<Vec<u8>>(),
        ),
        ("bf16", GgmlType::Bf16, random_bf16(rows * cols, 23)),
        (
            "q4_0",
            GgmlType::Q4_0,
            random_blocks(18, rows * cols / 32, &[0], 71),
        ),
        (
            "q4_1",
            GgmlType::Q4_1,
            random_blocks(20, rows * cols / 32, &[0, 2], 72),
        ),
        (
            "q5_0",
            GgmlType::Q5_0,
            random_blocks(22, rows * cols / 32, &[0], 73),
        ),
        (
            "q5_1",
            GgmlType::Q5_1,
            random_blocks(24, rows * cols / 32, &[0, 2], 74),
        ),
        (
            "q8_0",
            GgmlType::Q8_0,
            random_blocks(34, rows * cols / 32, &[0], 75),
        ),
        (
            "iq4_nl",
            GgmlType::Iq4Nl,
            random_blocks(18, rows * cols / 32, &[0], 76),
        ),
        (
            "q2_k",
            GgmlType::Q2K,
            random_blocks(84, rows * cols / 256, &[80, 82], 77),
        ),
        (
            "q3_k",
            GgmlType::Q3K,
            random_blocks(110, rows * cols / 256, &[108], 78),
        ),
        (
            "q4_k",
            GgmlType::Q4K,
            random_blocks(144, rows * cols / 256, &[0, 2], 79),
        ),
        (
            "q5_k",
            GgmlType::Q5K,
            random_blocks(176, rows * cols / 256, &[0, 2], 80),
        ),
        (
            "q6_k",
            GgmlType::Q6K,
            random_blocks(210, rows * cols / 256, &[208], 81),
        ),
        (
            "iq4_xs",
            GgmlType::Iq4Xs,
            random_blocks(136, rows * cols / 256, &[0], 82),
        ),
        (
            "iq3_xxs",
            GgmlType::Iq3Xxs,
            random_blocks(98, rows * cols / 256, &[0], 83),
        ),
        (
            "iq3_s",
            GgmlType::Iq3S,
            random_blocks(110, rows * cols / 256, &[0], 84),
        ),
    ] {
        let want = gemv_of_every_vector(&g, ty, &w, rows, cols, batch, &x);
        let got = cuda_gemm(&g, ty, &w, rows, cols, batch, &x);
        assert_eq!(
            got.len(),
            batch * rows,
            "{label}: y holds batch * rows floats"
        );
        for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{label} element {i}: the batched kernel gave {a}, the gemv gave {b}"
            );
        }
    }
}

/// A batch longer than one launch is split by the host into windows of the
/// activations and of the answer, and the answer is still the GEMV of every
/// vector. A host that dropped the tail, or that handed the kernel a window of
/// the wrong size, fails here.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn a_batch_longer_than_one_launch_is_split_and_still_bit_identical() {
    let g = CudaBackend::new().unwrap();
    let (rows, cols) = (33usize, 512usize);
    let w = random_blocks(144, rows * cols / 256, &[0, 2], 91);

    for batch in [16usize, 17, 40] {
        let x = random_f32(batch * cols, 92 + batch as u64);
        let want = gemv_of_every_vector(&g, GgmlType::Q4K, &w, rows, cols, batch, &x);
        let got = cuda_gemm(&g, GgmlType::Q4K, &w, rows, cols, batch, &x);
        assert_eq!(
            got.len(),
            batch * rows,
            "batch {batch}: y holds batch * rows floats"
        );
        for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "batch {batch} element {i}: the batched kernel gave {a}, the gemv gave {b}"
            );
        }
    }
}

/// The device answer is the CPU reference to within the tolerance the plain
/// GEMV already needs: the two sum in different orders, so the last bits
/// differ and the values do not.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn a_batched_product_matches_the_cpu_reference() {
    let g = CudaBackend::new().unwrap();
    let (rows, cols, batch) = (33usize, 512usize, 5usize);
    let x = random_f32(batch * cols, 101);

    for (label, ty, w) in [
        (
            "f32",
            GgmlType::F32,
            f32_bytes(&random_f32(rows * cols, 102)),
        ),
        (
            "q4_k",
            GgmlType::Q4K,
            random_blocks(144, rows * cols / 256, &[0, 2], 103),
        ),
        (
            "iq4_xs",
            GgmlType::Iq4Xs,
            random_blocks(136, rows * cols / 256, &[0], 104),
        ),
    ] {
        let want = cpu_gemm(ty, &w, rows, cols, batch, &x);
        let got = cuda_gemm(&g, ty, &w, rows, cols, batch, &x);
        assert_close(label, &got, &want);
    }
}

/// A buffer that is too small has to be refused before anything is launched,
/// exactly as the CPU reference refuses it.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn a_gemm_refuses_buffers_that_are_too_small() {
    let g = CudaBackend::new().unwrap();
    let (rows, cols, batch) = (4usize, 256usize, 2usize);

    let w = g
        .upload_bytes(&random_blocks(144, rows * cols / 256, &[0, 2], 111))
        .unwrap();
    let short_w = g
        .upload_bytes(&random_blocks(144, rows * cols / 256 - 1, &[0, 2], 111))
        .unwrap();
    let x = g
        .upload_bytes(&f32_bytes(&random_f32(batch * cols, 112)))
        .unwrap();
    let mut y = g.alloc_bytes(batch * rows * 4).unwrap();

    match g.gemm(GgmlType::Q4K, &short_w, rows, cols, batch, &x, &mut y) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a short weight buffer, got {other:?}"),
    }

    let short_x = g
        .upload_bytes(&f32_bytes(&random_f32(batch * cols - 1, 112)))
        .unwrap();
    match g.gemm(GgmlType::Q4K, &w, rows, cols, batch, &short_x, &mut y) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a short activation buffer, got {other:?}"),
    }

    let mut short_y = g.alloc_bytes(batch * rows * 4 - 4).unwrap();
    match g.gemm(GgmlType::Q4K, &w, rows, cols, batch, &x, &mut short_y) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a short answer buffer, got {other:?}"),
    }

    // A column count that is not a whole number of blocks is refused as well.
    match g.gemm(GgmlType::Q4K, &w, rows, 100, batch, &x, &mut y) {
        Err(KernelError::Quant(_)) => {}
        other => panic!("expected a quant error for 100 columns of Q4_K, got {other:?}"),
    }
}

/// Nothing to compute is not an error, and it costs no launch.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn an_empty_batch_or_an_empty_matrix_launches_nothing() {
    let g = CudaBackend::new().unwrap();
    let (rows, cols, batch) = (4usize, 256usize, 2usize);
    let w = g
        .upload_bytes(&random_blocks(144, rows * cols / 256, &[0, 2], 121))
        .unwrap();
    let x = g
        .upload_bytes(&f32_bytes(&random_f32(batch * cols, 122)))
        .unwrap();
    let mut y = g.alloc_bytes(batch * rows * 4).unwrap();

    let before = g.stats().map(|s| s.launches).unwrap_or(0);
    g.gemm(GgmlType::Q4K, &w, rows, cols, 0, &x, &mut y)
        .unwrap();
    g.gemm(GgmlType::Q4K, &w, 0, cols, batch, &x, &mut y)
        .unwrap();
    g.gemm(GgmlType::Q4K, &w, rows, 0, batch, &x, &mut y)
        .unwrap();
    g.sync_stream().unwrap();
    let after = g.stats().map(|s| s.launches).unwrap_or(0);

    assert_eq!(after, before, "an empty batch launched a kernel");
    let mut raw = vec![0u8; batch * rows * 4];
    g.download_bytes(&y, &mut raw).unwrap();
    assert!(
        read_f32(&raw).iter().all(|v| *v == 0.0),
        "an empty batch wrote into the answer"
    );
}
