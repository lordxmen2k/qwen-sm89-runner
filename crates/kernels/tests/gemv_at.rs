//! `gemv_at` reads one block of a weight tensor that starts at a byte
//! offset, which is how a mixture-of-experts layer addresses one expert of a
//! contiguous slab. The offset semantics have to be the same on both
//! backends, so the CPU reference is checked against a dequantize-and-dot
//! over exactly the bytes the block covers.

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

/// A Q4_K block with a finite scale and a fixed pattern in the quants, so a
/// dot product over it is a finite number that can be compared exactly.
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

/// The dot product of one decoded row with an all-ones vector.
fn row_sum(ty: GgmlType, block: &[u8], cols: usize) -> f32 {
    let mut row = vec![0.0f32; cols];
    quant::dequantize(ty, block, &mut row).unwrap();
    row.iter().sum()
}

#[test]
fn gemv_at_offset_zero_matches_gemv() {
    let b = CpuRefBackend::new();

    // f32: w = [[1, 2], [3, 4]], x = [1, 1] -> y = [3, 7].
    let w = f32_buf(&b, &[1.0, 2.0, 3.0, 4.0]);
    let x = f32_buf(&b, &[1.0, 1.0]);
    let mut want = b.alloc(2 * 4).unwrap();
    let mut got = b.alloc(2 * 4).unwrap();
    b.gemv(GgmlType::F32, &w, 2, 2, &x, &mut want).unwrap();
    b.gemv_at(GgmlType::F32, &w, 0, 2, 2, &x, &mut got).unwrap();
    assert_eq!(read_f32(&b, &want), read_f32(&b, &got));

    // The same for a quantized type, where the block bytes are the ones the
    // device kernels read.
    let bytes = two_experts();
    let mut qw = b.alloc(bytes.len()).unwrap();
    b.upload(&mut qw, &bytes).unwrap();
    let qx = f32_buf(&b, &vec![1.0f32; 256]);
    let mut want = b.alloc(2 * 4).unwrap();
    let mut got = b.alloc(2 * 4).unwrap();
    b.gemv(GgmlType::Q4K, &qw, 2, 256, &qx, &mut want).unwrap();
    b.gemv_at(GgmlType::Q4K, &qw, 0, 2, 256, &qx, &mut got).unwrap();
    assert_eq!(read_f32(&b, &want), read_f32(&b, &got));
}

#[test]
fn gemv_at_on_a_middle_block_matches_dequantize_then_dot() {
    let b = CpuRefBackend::new();
    let cols = 256usize;
    let bytes = two_experts();
    let mut w = b.alloc(bytes.len()).unwrap();
    b.upload(&mut w, &bytes).unwrap();
    let x = f32_buf(&b, &vec![1.0f32; cols]);

    // The second expert starts at byte 2 * 144 and holds two rows.
    for (expert, offset) in [(0usize, 0usize), (1, 2 * 144)] {
        let mut y = b.alloc(2 * 4).unwrap();
        b.gemv_at(GgmlType::Q4K, &w, offset, 2, cols, &x, &mut y).unwrap();
        let got = read_f32(&b, &y);
        for r in 0..2usize {
            let block = &bytes[offset + r * 144..offset + (r + 1) * 144];
            let expected = row_sum(GgmlType::Q4K, block, cols);
            assert!(
                (got[r] - expected).abs() < 1e-3,
                "expert {expert} row {r}: got {}, want {expected}",
                got[r]
            );
        }
    }
}

#[test]
fn gemv_at_reads_only_the_block_it_was_asked_for() {
    let b = CpuRefBackend::new();
    let cols = 256usize;
    let bytes = two_experts();
    let mut w = b.alloc(bytes.len()).unwrap();
    b.upload(&mut w, &bytes).unwrap();
    let x = f32_buf(&b, &vec![1.0f32; cols]);

    // One row of the second expert must not see the first expert's bytes.
    let mut y = b.alloc(4).unwrap();
    b.gemv_at(GgmlType::Q4K, &w, 2 * 144, 1, cols, &x, &mut y).unwrap();
    let got = read_f32(&b, &y)[0];
    let expected = row_sum(GgmlType::Q4K, &bytes[2 * 144..3 * 144], cols);
    assert!((got - expected).abs() < 1e-3, "got {got}, want {expected}");
}

#[test]
fn gemv_at_refuses_an_offset_past_the_end() {
    let b = CpuRefBackend::new();
    let bytes = two_experts();
    let mut w = b.alloc(bytes.len()).unwrap();
    b.upload(&mut w, &bytes).unwrap();
    let x = f32_buf(&b, &vec![1.0f32; 256]);
    let mut y = b.alloc(2 * 4).unwrap();

    // The buffer holds four blocks. Two rows from the fifth block are past
    // the end and must be refused, not read.
    match b.gemv_at(GgmlType::Q4K, &w, 3 * 144, 2, 256, &x, &mut y) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for an offset past the end, got {other:?}"),
    }
}

#[test]
fn gemv_at_refuses_a_column_count_that_is_not_a_block_multiple() {
    let b = CpuRefBackend::new();
    let bytes = two_experts();
    let mut w = b.alloc(bytes.len()).unwrap();
    b.upload(&mut w, &bytes).unwrap();
    let x = f32_buf(&b, &vec![1.0f32; 256]);
    let mut y = b.alloc(2 * 4).unwrap();

    // 100 is not a multiple of the 256 weights in a Q4_K block.
    match b.gemv_at(GgmlType::Q4K, &w, 0, 1, 100, &x, &mut y) {
        Err(KernelError::Quant(_)) => {}
        other => panic!("expected a quant error for a ragged column count, got {other:?}"),
    }
}

#[test]
fn gemv_at_refuses_an_offset_that_is_not_on_a_block_boundary() {
    let b = CpuRefBackend::new();
    let bytes = two_experts();
    let mut w = b.alloc(bytes.len()).unwrap();
    b.upload(&mut w, &bytes).unwrap();
    let x = f32_buf(&b, &vec![1.0f32; 256]);
    let mut y = b.alloc(2 * 4).unwrap();

    // One byte into a block: the rows would not start on a block boundary, so
    // the weights would decode to the wrong bytes.
    match b.gemv_at(GgmlType::Q4K, &w, 1, 1, 256, &x, &mut y) {
        Err(KernelError::Backend(_)) => {}
        other => panic!("expected a backend error for a ragged offset, got {other:?}"),
    }
}

#[test]
fn gemv_at_refuses_buffers_that_are_too_small() {
    let b = CpuRefBackend::new();
    let bytes = two_experts();
    let mut w = b.alloc(bytes.len()).unwrap();
    b.upload(&mut w, &bytes).unwrap();
    let x = f32_buf(&b, &vec![1.0f32; 256]);
    let mut y = b.alloc(2 * 4).unwrap();

    let short_x = f32_buf(&b, &vec![1.0f32; 255]);
    match b.gemv_at(GgmlType::Q4K, &w, 0, 1, 256, &short_x, &mut y) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a short x buffer, got {other:?}"),
    }

    let mut short_y = b.alloc(4).unwrap();
    match b.gemv_at(GgmlType::Q4K, &w, 0, 2, 256, &x, &mut short_y) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a short y buffer, got {other:?}"),
    }
}
