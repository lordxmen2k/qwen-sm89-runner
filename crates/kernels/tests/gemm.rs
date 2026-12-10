//! The batched matrix product on the CPU reference: `y[b * rows + r] =
//! W[r]·x[b * cols ..]`.
//!
//! The reference dequantizes a row once and dots it with every vector of the
//! batch, in the order the plain reference dots it, so a row of a batched
//! answer is the same sum as the GEMV of the same vector -- bit for bit, not to
//! a tolerance. The CUDA backend is measured against that same property.

use kernels::{Backend, CpuBuf, CpuRefBackend, KernelError};
use quant::GgmlType;

fn f32_buf(b: &CpuRefBackend, v: &[f32]) -> CpuBuf {
    let mut buf = b.alloc(v.len() * 4).unwrap();
    b.upload(
        &mut buf,
        &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(),
    )
    .unwrap();
    buf
}

fn read_f32(b: &CpuRefBackend, buf: &CpuBuf) -> Vec<f32> {
    let mut out = vec![0u8; buf.len()];
    b.download(buf, &mut out).unwrap();
    out.chunks_exact(4)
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

fn random_f32(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed | 1;
    (0..n)
        .map(|_| {
            let u = (xorshift(&mut state) >> 40) as f32 / ((1u64 << 24) as f32);
            u - 0.5
        })
        .collect()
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

/// One GEMV per vector of the batch, which is what the batched answer has to
/// reproduce bit for bit.
fn gemv_of_every_vector(
    b: &CpuRefBackend,
    ty: GgmlType,
    w: &[u8],
    rows: usize,
    cols: usize,
    batch: usize,
    x: &[f32],
) -> Vec<f32> {
    let mut wb = b.alloc(w.len()).unwrap();
    b.upload(&mut wb, w).unwrap();
    let mut yb = b.alloc(rows * 4).unwrap();
    let mut out = Vec::with_capacity(batch * rows);
    for i in 0..batch {
        let xb = f32_buf(b, &x[i * cols..(i + 1) * cols]);
        b.gemv(ty, &wb, rows, cols, &xb, &mut yb).unwrap();
        out.extend(read_f32(b, &yb));
    }
    out
}

#[test]
fn the_reference_gemm_is_the_gemv_of_every_vector_bit_for_bit() {
    let b = CpuRefBackend::new();
    let (rows, cols, batch) = (5usize, 256usize, 3usize);

    for (label, ty, w) in [
        (
            "f32",
            GgmlType::F32,
            random_f32(rows * cols, 11)
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        ),
        (
            "q4_k",
            GgmlType::Q4K,
            random_blocks(144, rows * cols / 256, &[0, 2], 21),
        ),
    ] {
        let x = random_f32(batch * cols, 12);
        let mut wb = b.alloc(w.len()).unwrap();
        b.upload(&mut wb, &w).unwrap();
        let xb = f32_buf(&b, &x);
        let mut yb = b.alloc(batch * rows * 4).unwrap();

        b.gemm(ty, &wb, rows, cols, batch, &xb, &mut yb).unwrap();

        let got = read_f32(&b, &yb);
        let want = gemv_of_every_vector(&b, ty, &w, rows, cols, batch, &x);
        assert_eq!(
            got.len(),
            want.len(),
            "{label}: y holds batch * rows floats"
        );
        for (i, (a, c)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                c.to_bits(),
                "{label} element {i}: the batched answer gave {a}, the gemv gave {c}"
            );
        }
    }
}

/// A buffer that is too small has to be refused, not read past its end.
#[test]
fn the_reference_gemm_refuses_buffers_that_are_too_small() {
    let b = CpuRefBackend::new();
    let (rows, cols, batch) = (4usize, 256usize, 2usize);
    let w = random_blocks(144, rows * cols / 256, &[0, 2], 31);
    let mut wb = b.alloc(w.len()).unwrap();
    b.upload(&mut wb, &w).unwrap();
    let xb = f32_buf(&b, &random_f32(batch * cols, 32));
    let mut yb = b.alloc(batch * rows * 4).unwrap();

    let mut short_w = b.alloc(w.len() - 144).unwrap();
    b.upload(&mut short_w, &w[..w.len() - 144]).unwrap();
    match b.gemm(GgmlType::Q4K, &short_w, rows, cols, batch, &xb, &mut yb) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a short weight buffer, got {other:?}"),
    }

    let short_x = f32_buf(&b, &random_f32(batch * cols - 1, 32));
    match b.gemm(GgmlType::Q4K, &wb, rows, cols, batch, &short_x, &mut yb) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a short activation buffer, got {other:?}"),
    }

    let mut short_y = b.alloc(batch * rows * 4 - 4).unwrap();
    match b.gemm(GgmlType::Q4K, &wb, rows, cols, batch, &xb, &mut short_y) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a short answer buffer, got {other:?}"),
    }

    // A column count that is not a whole number of blocks is refused as well:
    // the kernels decode whole blocks.
    match b.gemm(GgmlType::Q4K, &wb, rows, 100, batch, &xb, &mut yb) {
        Err(KernelError::Quant(_)) => {}
        other => panic!("expected a quant error for 100 columns of Q4_K, got {other:?}"),
    }
}

/// Nothing to compute is not an error, and nothing is written.
#[test]
fn an_empty_batch_or_an_empty_matrix_writes_nothing() {
    let b = CpuRefBackend::new();
    let (rows, cols, batch) = (4usize, 256usize, 2usize);
    let w = random_blocks(144, rows * cols / 256, &[0, 2], 41);
    let mut wb = b.alloc(w.len()).unwrap();
    b.upload(&mut wb, &w).unwrap();
    let xb = f32_buf(&b, &random_f32(batch * cols, 42));
    let mut yb = b.alloc(batch * rows * 4).unwrap();

    b.gemm(GgmlType::Q4K, &wb, rows, cols, 0, &xb, &mut yb)
        .unwrap();
    b.gemm(GgmlType::Q4K, &wb, 0, cols, batch, &xb, &mut yb)
        .unwrap();
    b.gemm(GgmlType::Q4K, &wb, rows, 0, batch, &xb, &mut yb)
        .unwrap();

    assert!(
        read_f32(&b, &yb).iter().all(|v| *v == 0.0),
        "an empty batch wrote into the answer"
    );
}
