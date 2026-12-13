//! The batched form of a matrix-vector product: the experts a token routes to
//! are computed in one launch each instead of one launch per expert.
//!
//! `gemv_gather` reads `count` matrices of `rows × cols` out of one buffer at
//! byte offsets the caller names, and writes `y[e * rows + r]`. The offsets are
//! byte offsets because an expert slice of a quantized tensor does not start on
//! an element boundary, exactly as in `gemv_at`.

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

/// A Q4_K block with a finite scale and a fixed pattern in the quants.
fn q4k_block(d: f32, fill: u8) -> Vec<u8> {
    let mut blk = vec![0u8; 144];
    blk[0..2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
    blk[4] = 3;
    for byte in blk[16..144].iter_mut() {
        *byte = fill;
    }
    blk
}

/// Six Q4_K blocks: three experts of two rows each.
fn three_experts() -> Vec<u8> {
    let mut bytes = Vec::new();
    for (d, fill) in [
        (1.0f32, 0x5Au8),
        (2.0, 0x33),
        (4.0, 0x77),
        (8.0, 0x11),
        (16.0, 0x0F),
        (32.0, 0xF0),
    ] {
        bytes.extend_from_slice(&q4k_block(d, fill));
    }
    bytes
}

/// The dot of one decoded row with an all-ones vector.
fn row_sum(ty: GgmlType, block: &[u8], cols: usize) -> f32 {
    let mut row = vec![0.0f32; cols];
    quant::dequantize(ty, block, &mut row).unwrap();
    row.iter().sum()
}

#[test]
fn a_gather_of_two_experts_is_the_two_gemvs() {
    let b = CpuRefBackend::new();
    let cols = 256usize;
    let bytes = three_experts();
    let mut w = b.alloc(bytes.len()).unwrap();
    b.upload(&mut w, &bytes).unwrap();
    let x = f32_buf(&b, &vec![1.0f32; cols]);

    // The second and the third expert, each of two rows.
    let offsets = [2 * 144u64, 4 * 144];
    let mut y = b.alloc(2 * 2 * 4).unwrap();
    b.gemv_gather(GgmlType::Q4K, &w, &offsets, 2, cols, 2, 0, &x, &mut y)
        .unwrap();
    let got = read_f32(&b, &y);

    for (e, offset) in offsets.iter().enumerate() {
        for r in 0..2usize {
            let at = *offset as usize + r * 144;
            let expected = row_sum(GgmlType::Q4K, &bytes[at..at + 144], cols);
            assert!(
                (got[e * 2 + r] - expected).abs() < 1e-3,
                "expert {e} row {r}: got {}, want {expected}",
                got[e * 2 + r]
            );
        }
    }
}

/// Each expert is multiplied by its own vector when the input has a stride.
///
/// This is the shape the down projection of a mixture-of-experts layer has: the
/// input is the SwiGLU output of every routed expert, one after the other. A
/// gather that read the first vector for all of them would answer with the
/// weights of one expert times the activation of another, and the model would
/// be fast and wrong.
#[test]
fn a_gather_multiplies_each_expert_by_its_own_vector() {
    let b = CpuRefBackend::new();
    let cols = 256usize;
    let bytes = three_experts();
    let mut w = b.alloc(bytes.len()).unwrap();
    b.upload(&mut w, &bytes).unwrap();

    // Two vectors that differ in every element, so a mix-up cannot cancel out.
    let mut xs = vec![1.0f32; cols];
    xs.extend(std::iter::repeat_n(-2.0f32, cols));
    let x = f32_buf(&b, &xs);

    let offsets = [2 * 144u64, 4 * 144];
    let mut y = b.alloc(2 * 2 * 4).unwrap();
    b.gemv_gather(GgmlType::Q4K, &w, &offsets, 2, cols, 2, cols, &x, &mut y)
        .unwrap();
    let got = read_f32(&b, &y);

    for (e, offset) in offsets.iter().enumerate() {
        for r in 0..2usize {
            let at = *offset as usize + r * 144;
            let mut row = vec![0.0f32; cols];
            quant::dequantize(GgmlType::Q4K, &bytes[at..at + 144], &mut row).unwrap();
            let expected: f32 = row
                .iter()
                .zip(xs[e * cols..(e + 1) * cols].iter())
                .map(|(w, v)| w * v)
                .sum();
            assert!(
                (got[e * 2 + r] - expected).abs() < 1e-3,
                "expert {e} row {r}: got {}, want {expected}",
                got[e * 2 + r]
            );
        }
    }

    // A stride of zero reads the first vector for both, and the second expert
    // then answers with something else entirely.
    let mut shared = b.alloc(2 * 2 * 4).unwrap();
    b.gemv_gather(GgmlType::Q4K, &w, &offsets, 2, cols, 2, 0, &x, &mut shared)
        .unwrap();
    let shared = read_f32(&b, &shared);
    assert!(
        (shared[2] - got[2]).abs() > 1e-3,
        "the second expert read the first vector: {} against {}",
        shared[2],
        got[2]
    );
}

/// A stride makes the input longer, and an input that is one float short of
/// what the stride asks for is refused rather than read past its end.
#[test]
fn a_gather_with_a_stride_refuses_an_input_that_is_too_short() {
    let b = CpuRefBackend::new();
    let cols = 256usize;
    let bytes = three_experts();
    let mut w = b.alloc(bytes.len()).unwrap();
    b.upload(&mut w, &bytes).unwrap();
    let offsets = [0u64, 2 * 144];

    // Two experts at a stride of `cols` need 2 * cols floats, and this holds
    // one float fewer.
    let short = f32_buf(&b, &vec![1.0f32; 2 * cols - 1]);
    let mut y = b.alloc(2 * 2 * 4).unwrap();
    match b.gemv_gather(
        GgmlType::Q4K,
        &w,
        &offsets,
        2,
        cols,
        2,
        cols,
        &short,
        &mut y,
    ) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a short input, got {other:?}"),
    }

    // One float more and it fits.
    let long = f32_buf(&b, &vec![1.0f32; 2 * cols]);
    b.gemv_gather(GgmlType::Q4K, &w, &offsets, 2, cols, 2, cols, &long, &mut y)
        .expect("an input of exactly the length the stride needs is enough");
}

/// The order of the experts is the order of the offsets: a gather that mixed
/// two experts up would answer with the weights of the wrong one.
#[test]
fn a_gather_keeps_the_order_of_the_offsets() {
    let b = CpuRefBackend::new();
    let cols = 256usize;
    let bytes = three_experts();
    let mut w = b.alloc(bytes.len()).unwrap();
    b.upload(&mut w, &bytes).unwrap();
    let x = f32_buf(&b, &vec![1.0f32; cols]);

    let mut first = b.alloc(2 * 4).unwrap();
    let mut second = b.alloc(2 * 4).unwrap();
    b.gemv_at(GgmlType::Q4K, &w, 0, 2, cols, &x, &mut first)
        .unwrap();
    b.gemv_at(GgmlType::Q4K, &w, 4 * 144, 2, cols, &x, &mut second)
        .unwrap();

    let offsets = [4 * 144u64, 0];
    let mut y = b.alloc(2 * 2 * 4).unwrap();
    b.gemv_gather(GgmlType::Q4K, &w, &offsets, 2, cols, 2, 0, &x, &mut y)
        .unwrap();
    let got = read_f32(&b, &y);
    let want_second = read_f32(&b, &second);
    let want_first = read_f32(&b, &first);
    assert_eq!(&got[0..2], &want_second[..], "the first offset comes first");
    assert_eq!(
        &got[2..4],
        &want_first[..],
        "the second offset comes second"
    );
}

#[test]
fn a_gather_of_no_expert_writes_nothing() {
    let b = CpuRefBackend::new();
    let cols = 256usize;
    let bytes = three_experts();
    let mut w = b.alloc(bytes.len()).unwrap();
    b.upload(&mut w, &bytes).unwrap();
    let x = f32_buf(&b, &vec![1.0f32; cols]);
    let offsets: [u64; 0] = [];
    let mut y = b.alloc(4).unwrap();
    b.gemv_gather(GgmlType::Q4K, &w, &offsets, 2, cols, 0, 0, &x, &mut y)
        .expect("no expert is not an error");
}

#[test]
fn a_gather_refuses_buffers_that_are_too_small() {
    let b = CpuRefBackend::new();
    let cols = 256usize;
    let bytes = three_experts();
    let mut w = b.alloc(bytes.len()).unwrap();
    b.upload(&mut w, &bytes).unwrap();
    let x = f32_buf(&b, &vec![1.0f32; cols]);
    let offsets = [0u64, 2 * 144];

    // Two experts of two rows need four answers, and one is not enough.
    let mut short_y = b.alloc(2 * 4).unwrap();
    match b.gemv_gather(GgmlType::Q4K, &w, &offsets, 2, cols, 2, 0, &x, &mut short_y) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a short answer, got {other:?}"),
    }

    // Two offsets are named and one is there.
    let mut y = b.alloc(2 * 2 * 4).unwrap();
    let short_off = [0];
    match b.gemv_gather(GgmlType::Q4K, &w, &short_off, 2, cols, 2, 0, &x, &mut y) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a short offset list, got {other:?}"),
    }

    // An offset past the end of the weights is refused, never read: the last
    // expert starts at 4 * 144 and the buffer ends there, so 5 * 144 with two
    // rows asks for bytes that are not there.
    let far = [0, 5 * 144];
    match b.gemv_gather(GgmlType::Q4K, &w, &far, 2, cols, 2, 0, &x, &mut y) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for an offset past the end, got {other:?}"),
    }
}

/// The sum of the routed experts, each with its routing weight, in one launch.
#[test]
fn a_weighted_sum_is_the_sum_of_the_scaled_experts() {
    let b = CpuRefBackend::new();
    // Three experts of four values each.
    let inputs: Vec<f32> = vec![
        1.0, 2.0, 3.0, 4.0, //
        10.0, 20.0, 30.0, 40.0, //
        100.0, 200.0, 300.0, 400.0,
    ];
    let weights = [0.5f32, -2.0, 0.25];
    let x = f32_buf(&b, &inputs);
    let w = f32_buf(&b, &weights);
    let mut out = b.alloc(4 * 4).unwrap();
    b.weighted_sum(&x, &w, 4, 3, &mut out).unwrap();
    let got = read_f32(&b, &out);
    let want: Vec<f32> = (0..4)
        .map(|i| (0..3).map(|e| weights[e] * inputs[e * 4 + i]).sum::<f32>())
        .collect();
    for i in 0..4 {
        assert!(
            (got[i] - want[i]).abs() < 1e-4,
            "element {i}: got {}, want {}",
            got[i],
            want[i]
        );
    }
}

#[test]
fn a_weighted_sum_refuses_buffers_that_are_too_small() {
    let b = CpuRefBackend::new();
    let x = f32_buf(&b, &vec![1.0f32; 8]);
    let w = f32_buf(&b, &[1.0, 1.0]);
    let mut short = b.alloc(2 * 4).unwrap();
    match b.weighted_sum(&x, &w, 4, 2, &mut short) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a short answer, got {other:?}"),
    }
    let mut out = b.alloc(4 * 4).unwrap();
    let one_weight = f32_buf(&b, &[1.0]);
    match b.weighted_sum(&x, &one_weight, 4, 2, &mut out) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a short weight list, got {other:?}"),
    }
}

/// Every row of a window is summed on its own, so a row here is the plain
/// weighted sum of the lists that row owns, to the last bit, and a row that
/// owns no list is zero.
#[test]
fn every_row_of_a_window_is_the_weighted_sum_of_its_own_lists() {
    let b = CpuRefBackend::new();
    // Four lists of three values. Row 0 owns lists 0 and 1, row 1 owns none
    // and row 2 owns lists 2 and 3.
    let inputs: Vec<f32> = vec![
        1.0, 2.0, 3.0, //
        10.0, 20.0, 30.0, //
        100.0, 200.0, 300.0, //
        1000.0, 2000.0, 3000.0,
    ];
    let weights = [0.5f32, -2.0, 0.25, 4.0];
    let first = [0u32, 2, 2];
    let counts = [2u32, 0, 2];
    let x = f32_buf(&b, &inputs);
    let w = f32_buf(&b, &weights);
    let mut first_of = b.alloc(3 * 4).unwrap();
    let mut count_of = b.alloc(3 * 4).unwrap();
    let mut out = b.alloc(3 * 3 * 4).unwrap();
    b.weighted_sum_rows(
        &x,
        &w,
        &first,
        &counts,
        &mut first_of,
        &mut count_of,
        3,
        3,
        &mut out,
    )
    .unwrap();
    let got = read_f32(&b, &out);

    let mut want = Vec::new();
    for t in 0..3 {
        let f = first[t] as usize;
        let n = counts[t] as usize;
        if n == 0 {
            want.extend([0.0f32; 3]);
            continue;
        }
        let row_x = f32_buf(&b, &inputs[f * 3..(f + n) * 3]);
        let row_w = f32_buf(&b, &weights[f..f + n]);
        let mut row_out = b.alloc(3 * 4).unwrap();
        b.weighted_sum(&row_x, &row_w, 3, n, &mut row_out).unwrap();
        want.extend(read_f32(&b, &row_out));
    }

    assert_eq!(got.len(), want.len(), "the answer holds rows * len floats");
    for (i, (a, c)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            c.to_bits(),
            "element {i}: the window gave {a}, the row on its own gave {c}"
        );
    }
}

/// A row that owns a list reaching past the end of the inputs is refused rather
/// than read past the end of an allocation.
#[test]
fn a_row_that_reaches_past_the_lists_is_refused() {
    let b = CpuRefBackend::new();
    let x = f32_buf(&b, &[1.0, 2.0, 3.0]);
    let w = f32_buf(&b, &[1.0]);
    let mut first_of = b.alloc(4).unwrap();
    let mut count_of = b.alloc(4).unwrap();
    let mut out = b.alloc(3 * 4).unwrap();
    match b.weighted_sum_rows(
        &x,
        &w,
        &[0u32],
        &[2u32],
        &mut first_of,
        &mut count_of,
        1,
        3,
        &mut out,
    ) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a list past the end, got {other:?}"),
    }
}

/// The fused `axpy` still adds: the card computes it in one launch now, and
/// the CPU reference is the oracle of what it must equal.
#[test]
fn an_axpy_adds_the_scaled_input() {
    let b = CpuRefBackend::new();
    let x = f32_buf(&b, &[1.0, 2.0, 3.0]);
    let mut y = f32_buf(&b, &[10.0, 20.0, 30.0]);
    b.axpy(2.0, &x, &mut y, 3).unwrap();
    assert_eq!(read_f32(&b, &y), vec![12.0, 24.0, 36.0]);
}
