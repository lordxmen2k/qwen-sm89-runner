//! The device side of the mixture-of-experts operations: one expert read out
//! of a contiguous weight slab at a byte offset, and the weighted
//! accumulation of the expert outputs. The CPU reference is the oracle.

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

/// A Q4_K block with a finite scale and a fixed pattern in the quants, so a
/// dot product over it is a finite number on both sides.
fn q4k_block(d: f32, fill: u8) -> Vec<u8> {
    let mut blk = vec![0u8; 144];
    blk[0..2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
    blk[4] = 3;
    for byte in blk[16..144].iter_mut() {
        *byte = fill;
    }
    blk
}

/// Four Q4_K blocks in one buffer: two experts of two rows each.
fn two_experts() -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&q4k_block(1.0, 0x5A));
    bytes.extend_from_slice(&q4k_block(2.0, 0x33));
    bytes.extend_from_slice(&q4k_block(4.0, 0x77));
    bytes.extend_from_slice(&q4k_block(8.0, 0x11));
    bytes
}

fn cpu_gemv_at(
    ty: GgmlType,
    w: &[u8],
    offset: usize,
    rows: usize,
    cols: usize,
    x: &[f32],
) -> Vec<f32> {
    let b = CpuRefBackend::new();
    let mut wb: CpuBuf = b.alloc(w.len()).unwrap();
    b.upload(&mut wb, w).unwrap();
    let mut xb: CpuBuf = b.alloc(x.len() * 4).unwrap();
    b.upload(&mut xb, &f32_bytes(x)).unwrap();
    let mut yb: CpuBuf = b.alloc(rows * 4).unwrap();
    b.gemv_at(ty, &wb, offset, rows, cols, &xb, &mut yb).unwrap();
    let mut out = vec![0u8; rows * 4];
    b.download(&yb, &mut out).unwrap();
    read_f32(&out)
}

fn cuda_gemv_at(
    g: &CudaBackend,
    ty: GgmlType,
    w: &[u8],
    offset: usize,
    rows: usize,
    cols: usize,
    x: &[f32],
) -> Vec<f32> {
    let wb = g.upload_bytes(w).unwrap();
    let xb = g.upload_bytes(&f32_bytes(x)).unwrap();
    let mut yb = g.alloc_bytes(rows * 4).unwrap();
    g.gemv_at(ty, &wb, offset, rows, cols, &xb, &mut yb).unwrap();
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
            "{label}[{i}]: got {g}, want {w}, tol {tol}"
        );
    }
}

/// The device reads the same bytes the CPU reference reads: the block that
/// starts at the byte offset, and nothing else.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn gemv_at_on_the_device_matches_the_cpu_reference() {
    let g = CudaBackend::new().unwrap();
    let cols = 256usize;
    let bytes = two_experts();
    let x = vec![1.0f32; cols];

    for (expert, offset) in [(0usize, 0usize), (1, 2 * 144)] {
        let want = cpu_gemv_at(GgmlType::Q4K, &bytes, offset, 2, cols, &x);
        let got = cuda_gemv_at(&g, GgmlType::Q4K, &bytes, offset, 2, cols, &x);
        assert_close(&format!("gemv_at expert {expert}"), &got, &want);
    }
}

/// A block that starts past the end of the weight buffer must be refused on
/// the device too, or the kernel would read past the end of the allocation.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn gemv_at_on_the_device_refuses_an_offset_past_the_end() {
    let g = CudaBackend::new().unwrap();
    let bytes = two_experts();
    let wb = g.upload_bytes(&bytes).unwrap();
    let xb = g.upload_bytes(&f32_bytes(&vec![1.0f32; 256])).unwrap();
    let mut yb = g.alloc_bytes(2 * 4).unwrap();

    match g.gemv_at(GgmlType::Q4K, &wb, 3 * 144, 2, 256, &xb, &mut yb) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for an offset past the end, got {other:?}"),
    }
}

/// An f32 expert slab is read the same way, at a four-byte offset.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn gemv_at_on_the_device_matches_the_cpu_reference_for_f32() {
    let g = CudaBackend::new().unwrap();
    let (rows, cols) = (2usize, 4usize);
    let w: Vec<u8> = (0..rows * cols)
        .map(|i| i as f32 * 0.25 - 1.0)
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let x = vec![0.5f32, -1.0, 2.0, 0.25];

    let want = cpu_gemv_at(GgmlType::F32, &w, 0, rows, cols, &x);
    let got = cuda_gemv_at(&g, GgmlType::F32, &w, 0, rows, cols, &x);
    assert_close("gemv_at f32", &got, &want);
}

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn axpy_on_the_device_matches_the_cpu_reference() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let len = 777usize;
    let x: Vec<f32> = (0..len).map(|i| (i as f32) * 0.01 - 3.0).collect();
    let y: Vec<f32> = (0..len).map(|i| (i as f32) * 0.05).collect();

    let mut cpu_x: CpuBuf = c.alloc(len * 4).unwrap();
    c.upload(&mut cpu_x, &f32_bytes(&x)).unwrap();
    let mut cpu_y: CpuBuf = c.alloc(len * 4).unwrap();
    c.upload(&mut cpu_y, &f32_bytes(&y)).unwrap();
    c.axpy(0.25, &cpu_x, &mut cpu_y, len).unwrap();
    let mut want = vec![0u8; len * 4];
    c.download(&cpu_y, &mut want).unwrap();

    let dev_x = g.upload_bytes(&f32_bytes(&x)).unwrap();
    let mut dev_y = g.upload_bytes(&f32_bytes(&y)).unwrap();
    g.axpy(0.25, &dev_x, &mut dev_y, len).unwrap();
    g.sync_stream().unwrap();
    let mut got = vec![0u8; len * 4];
    g.download_bytes(&dev_y, &mut got).unwrap();

    assert_close("axpy", &read_f32(&got), &read_f32(&want));
}

/// The accumulation runs over several experts, one call each, so the
/// accumulator has to survive between calls.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn axpy_on_the_device_accumulates_over_several_experts() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let len = 64usize;
    let experts: Vec<(f32, Vec<f32>)> = (0..3)
        .map(|e| {
            (
                0.1 * (e as f32 + 1.0),
                (0..len).map(|i| (i + e) as f32 * 0.5).collect(),
            )
        })
        .collect();

    let mut cpu_y: CpuBuf = c.alloc(len * 4).unwrap();
    c.upload(&mut cpu_y, &f32_bytes(&vec![0.0f32; len])).unwrap();
    let mut dev_y = g.upload_bytes(&f32_bytes(&vec![0.0f32; len])).unwrap();
    for (alpha, x) in &experts {
        let mut cpu_x: CpuBuf = c.alloc(len * 4).unwrap();
        c.upload(&mut cpu_x, &f32_bytes(x)).unwrap();
        c.axpy(*alpha, &cpu_x, &mut cpu_y, len).unwrap();

        let dev_x = g.upload_bytes(&f32_bytes(x)).unwrap();
        g.axpy(*alpha, &dev_x, &mut dev_y, len).unwrap();
    }
    g.sync_stream().unwrap();

    let mut want = vec![0u8; len * 4];
    c.download(&cpu_y, &mut want).unwrap();
    let mut got = vec![0u8; len * 4];
    g.download_bytes(&dev_y, &mut got).unwrap();

    assert_close("axpy over experts", &read_f32(&got), &read_f32(&want));
}

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn scale_on_the_device_matches_the_cpu_reference() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let len = 333usize;
    let x: Vec<f32> = (0..len).map(|i| (i as f32) * 0.03 - 1.0).collect();

    let mut cpu_x: CpuBuf = c.alloc(len * 4).unwrap();
    c.upload(&mut cpu_x, &f32_bytes(&x)).unwrap();
    let mut cpu_out: CpuBuf = c.alloc(len * 4).unwrap();
    c.scale(-0.75, &cpu_x, len, &mut cpu_out).unwrap();
    let mut want = vec![0u8; len * 4];
    c.download(&cpu_out, &mut want).unwrap();

    let dev_x = g.upload_bytes(&f32_bytes(&x)).unwrap();
    let mut dev_out = g.alloc_bytes(len * 4).unwrap();
    g.scale(-0.75, &dev_x, len, &mut dev_out).unwrap();
    g.sync_stream().unwrap();
    let mut got = vec![0u8; len * 4];
    g.download_bytes(&dev_out, &mut got).unwrap();

    assert_close("scale", &read_f32(&got), &read_f32(&want));
}
