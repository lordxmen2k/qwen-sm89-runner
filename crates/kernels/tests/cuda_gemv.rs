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

fn cpu_gemv(ty: GgmlType, w: &[u8], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    let b = CpuRefBackend::new();
    let mut wb: CpuBuf = b.alloc(w.len()).unwrap();
    b.upload(&mut wb, w).unwrap();
    let mut xb: CpuBuf = b.alloc(x.len() * 4).unwrap();
    b.upload(&mut xb, &f32_bytes(x)).unwrap();
    let mut yb: CpuBuf = b.alloc(rows * 4).unwrap();
    b.gemv(ty, &wb, rows, cols, &xb, &mut yb).unwrap();
    let mut out = vec![0u8; rows * 4];
    b.download(&yb, &mut out).unwrap();
    read_f32(&out)
}

fn cuda_gemv(
    g: &CudaBackend,
    ty: GgmlType,
    w: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
) -> Vec<f32> {
    let wb = g.upload_bytes(w).unwrap();
    let xb = g.upload_bytes(&f32_bytes(x)).unwrap();
    let mut yb = g.alloc_bytes(rows * 4).unwrap();
    g.gemv(ty, &wb, rows, cols, &xb, &mut yb).unwrap();
    g.sync_stream().unwrap();
    let mut out = vec![0u8; rows * 4];
    g.download_bytes(&yb, &mut out).unwrap();
    read_f32(&out)
}

fn assert_close(label: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        let tol = 1e-3 * w.abs().max(1.0);
        assert!(
            (g - w).abs() <= tol,
            "{label} row {i}: got {g}, want {w}, tol {tol}"
        );
    }
}

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn gemv_f32_matches_the_cpu_reference() {
    let g = CudaBackend::new().unwrap();
    let (rows, cols) = (37usize, 96usize);
    let w = random_f32(rows * cols, 11);
    let x = random_f32(cols, 12);
    let want = cpu_gemv(GgmlType::F32, &f32_bytes(&w), rows, cols, &x);
    let got = cuda_gemv(&g, GgmlType::F32, &f32_bytes(&w), rows, cols, &x);
    assert_close("gemv_f32", &got, &want);
}

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn gemv_f16_matches_the_cpu_reference() {
    let g = CudaBackend::new().unwrap();
    let (rows, cols) = (19usize, 64usize);
    let w: Vec<u8> = random_f32(rows * cols, 21)
        .iter()
        .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
        .collect();
    let x = random_f32(cols, 22);
    let want = cpu_gemv(GgmlType::F16, &w, rows, cols, &x);
    let got = cuda_gemv(&g, GgmlType::F16, &w, rows, cols, &x);
    assert_close("gemv_f16", &got, &want);
}

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn gemv_q4_k_matches_the_cpu_reference() {
    let g = CudaBackend::new().unwrap();
    let (rows, cols) = (33usize, 512usize);
    let w = random_blocks(144, rows * cols / 256, &[0, 2], 31);
    let x = random_f32(cols, 32);
    let want = cpu_gemv(GgmlType::Q4K, &w, rows, cols, &x);
    let got = cuda_gemv(&g, GgmlType::Q4K, &w, rows, cols, &x);
    assert_close("gemv_q4_k", &got, &want);
}

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn gemv_q6_k_matches_the_cpu_reference() {
    let g = CudaBackend::new().unwrap();
    let (rows, cols) = (33usize, 512usize);
    let w = random_blocks(210, rows * cols / 256, &[208], 41);
    let x = random_f32(cols, 42);
    let want = cpu_gemv(GgmlType::Q6K, &w, rows, cols, &x);
    let got = cuda_gemv(&g, GgmlType::Q6K, &w, rows, cols, &x);
    assert_close("gemv_q6_k", &got, &want);
}

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn gemv_iq4_xs_matches_the_cpu_reference() {
    let g = CudaBackend::new().unwrap();
    let (rows, cols) = (33usize, 512usize);
    let w = random_blocks(136, rows * cols / 256, &[0], 51);
    let x = random_f32(cols, 52);
    let want = cpu_gemv(GgmlType::Iq4Xs, &w, rows, cols, &x);
    let got = cuda_gemv(&g, GgmlType::Iq4Xs, &w, rows, cols, &x);
    assert_close("gemv_iq4_xs", &got, &want);
}

/// Every block type the product decodes, on a matrix that is not a multiple of
/// the launch width, so a kernel that walks off the end of a row is caught.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn gemv_of_every_block_type_matches_the_cpu_reference() {
    let g = CudaBackend::new().unwrap();
    let (rows, cols) = (33usize, 512usize);

    for (label, ty, block, bytes, fp16_at, seed) in [
        ("q4_0", GgmlType::Q4_0, 32usize, 18usize, &[0usize][..], 71u64),
        ("q4_1", GgmlType::Q4_1, 32, 20, &[0, 2][..], 72),
        ("q5_0", GgmlType::Q5_0, 32, 22, &[0][..], 73),
        ("q5_1", GgmlType::Q5_1, 32, 24, &[0, 2][..], 74),
        ("q8_0", GgmlType::Q8_0, 32, 34, &[0][..], 75),
        ("iq4_nl", GgmlType::Iq4Nl, 32, 18, &[0][..], 76),
        ("q2_k", GgmlType::Q2K, 256, 84, &[80, 82][..], 77),
        ("q3_k", GgmlType::Q3K, 256, 110, &[108][..], 78),
        ("q5_k", GgmlType::Q5K, 256, 176, &[0, 2][..], 79),
        ("iq3_xxs", GgmlType::Iq3Xxs, 256, 98, &[0][..], 80),
        ("iq3_s", GgmlType::Iq3S, 256, 110, &[0][..], 81),
    ] {
        let w = random_blocks(bytes, rows * cols / block, fp16_at, seed);
        let x = random_f32(cols, seed + 1);
        let want = cpu_gemv(ty, &w, rows, cols, &x);
        let got = cuda_gemv(&g, ty, &w, rows, cols, &x);
        assert_close(label, &got, &want);
    }
}

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn gemv_bf16_matches_the_cpu_reference() {
    let g = CudaBackend::new().unwrap();
    let (rows, cols) = (19usize, 64usize);
    let w = random_bf16(rows * cols, 81);
    let x = random_f32(cols, 82);
    let want = cpu_gemv(GgmlType::Bf16, &w, rows, cols, &x);
    let got = cuda_gemv(&g, GgmlType::Bf16, &w, rows, cols, &x);
    assert_close("gemv_bf16", &got, &want);
}

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn argmax_matches_the_cpu_reference() {
    let g = CudaBackend::new().unwrap();
    let v = vec![0.5f32, -1.0, 7.25, 7.0];
    let dev = g.upload_bytes(&f32_bytes(&v)).unwrap();
    assert_eq!(g.argmax(&dev, v.len()).unwrap(), 2);
}

/// A weight buffer that is too small must be refused, not read out of bounds
/// on the device. The CPU reference already refuses it; the CUDA path has to
/// as well, or a short buffer silently produces garbage logits.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn gemv_refuses_buffers_that_are_too_small() {
    let g = CudaBackend::new().unwrap();
    let (rows, cols) = (4usize, 256usize);

    // Q4_K weights: one 144-byte block per 256 weights, one row per block.
    let w = g
        .upload_bytes(&random_blocks(144, rows, &[0, 2], 61))
        .unwrap();
    let short_w = g
        .upload_bytes(&random_blocks(144, rows - 1, &[0, 2], 61))
        .unwrap();
    let x = g.upload_bytes(&f32_bytes(&random_f32(cols, 62))).unwrap();
    let mut y = g.alloc_bytes(rows * 4).unwrap();

    match g.gemv(GgmlType::Q4K, &short_w, rows, cols, &x, &mut y) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a short weight buffer, got {other:?}"),
    }

    let short_x = g
        .upload_bytes(&f32_bytes(&random_f32(cols - 1, 62)))
        .unwrap();
    match g.gemv(GgmlType::Q4K, &w, rows, cols, &short_x, &mut y) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a short x buffer, got {other:?}"),
    }

    let mut short_y = g.alloc_bytes((rows - 1) * 4).unwrap();
    match g.gemv(GgmlType::Q4K, &w, rows, cols, &x, &mut short_y) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a short y buffer, got {other:?}"),
    }
}

/// The dot product above would also hide a permutation of the decoded
/// elements, so every element of a random block is compared on its own: a
/// one-hot activation makes the GEMV return one weight per call. The device
/// accessors in quant_device.cuh and the CPU dequantizer in crates/quant
/// must agree bit for bit, not merely to within a tolerance.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn quantized_elements_match_the_cpu_reference_bit_for_bit() {
    let g = CudaBackend::new().unwrap();
    let b = CpuRefBackend::new();
    let cols = 256usize;

    for (label, ty, block_bytes, nblocks, fp16_at, seed) in [
        ("q4_k", GgmlType::Q4K, 144usize, 1usize, &[0usize, 2][..], 31u64),
        ("q6_k", GgmlType::Q6K, 210, 1, &[208][..], 41),
        ("iq4_xs", GgmlType::Iq4Xs, 136, 1, &[0][..], 51),
        ("q4_0", GgmlType::Q4_0, 18, 8, &[0][..], 91),
        ("q4_1", GgmlType::Q4_1, 20, 8, &[0, 2][..], 92),
        ("q5_0", GgmlType::Q5_0, 22, 8, &[0][..], 93),
        ("q5_1", GgmlType::Q5_1, 24, 8, &[0, 2][..], 94),
        ("q8_0", GgmlType::Q8_0, 34, 8, &[0][..], 95),
        ("iq4_nl", GgmlType::Iq4Nl, 18, 8, &[0][..], 96),
        ("q2_k", GgmlType::Q2K, 84, 1, &[80, 82][..], 97),
        ("q3_k", GgmlType::Q3K, 110, 1, &[108][..], 98),
        ("q5_k", GgmlType::Q5K, 176, 1, &[0, 2][..], 99),
        ("iq3_xxs", GgmlType::Iq3Xxs, 98, 1, &[0][..], 100),
        ("iq3_s", GgmlType::Iq3S, 110, 1, &[0][..], 101),
    ] {
        let block = random_blocks(block_bytes, nblocks, fp16_at, seed);

        let mut wb: CpuBuf = b.alloc(block.len()).unwrap();
        b.upload(&mut wb, &block).unwrap();
        let gw = g.upload_bytes(&block).unwrap();

        for j in 0..cols {
            let mut x = vec![0f32; cols];
            x[j] = 1.0;
            let xb = f32_bytes(&x);

            let mut cpu_x: CpuBuf = b.alloc(cols * 4).unwrap();
            b.upload(&mut cpu_x, &xb).unwrap();
            let mut cpu_y: CpuBuf = b.alloc(4).unwrap();
            b.gemv(ty, &wb, 1, cols, &cpu_x, &mut cpu_y).unwrap();
            let mut cpu_raw = vec![0u8; 4];
            b.download(&cpu_y, &mut cpu_raw).unwrap();
            let cpu = f32::from_le_bytes([cpu_raw[0], cpu_raw[1], cpu_raw[2], cpu_raw[3]]);

            let gx = g.upload_bytes(&xb).unwrap();
            let mut gpu_y = g.alloc_bytes(4).unwrap();
            g.gemv(ty, &gw, 1, cols, &gx, &mut gpu_y).unwrap();
            g.sync_stream().unwrap();
            let mut gpu_raw = vec![0u8; 4];
            g.download_bytes(&gpu_y, &mut gpu_raw).unwrap();
            let gpu = f32::from_le_bytes([gpu_raw[0], gpu_raw[1], gpu_raw[2], gpu_raw[3]]);

            assert_eq!(
                gpu.to_bits(),
                cpu.to_bits(),
                "{label} element {j}: gpu {gpu}, cpu {cpu}"
            );
        }
    }
}
