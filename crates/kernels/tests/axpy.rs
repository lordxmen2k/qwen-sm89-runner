//! `axpy` accumulates a weighted expert output into the running sum, and
//! `scale` multiplies a vector by a routing weight. Both are checked against
//! a hand-computed result, because a routing weight that is applied in the
//! wrong order or dropped shows up as a wrong model, not as a crash.

use kernels::{Backend, CpuBuf, CpuRefBackend, KernelError};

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

#[test]
fn axpy_matches_a_hand_computed_result() {
    let b = CpuRefBackend::new();
    let x = f32_buf(&b, &[4.0, 5.0, 6.0]);
    let mut y = f32_buf(&b, &[1.0, 2.0, 3.0]);
    b.axpy(2.0, &x, &mut y, 3).unwrap();
    assert_eq!(read_f32(&b, &y), vec![9.0, 12.0, 15.0]);
}

#[test]
fn axpy_with_a_zero_weight_leaves_the_accumulator_alone() {
    let b = CpuRefBackend::new();
    let x = f32_buf(&b, &[4.0, 5.0, 6.0]);
    let mut y = f32_buf(&b, &[1.0, 2.0, 3.0]);
    b.axpy(0.0, &x, &mut y, 3).unwrap();
    assert_eq!(read_f32(&b, &y), vec![1.0, 2.0, 3.0]);
}

#[test]
fn axpy_with_a_negative_weight_subtracts() {
    let b = CpuRefBackend::new();
    let x = f32_buf(&b, &[4.0, 5.0, 6.0]);
    let mut y = f32_buf(&b, &[1.0, 2.0, 3.0]);
    b.axpy(-0.5, &x, &mut y, 3).unwrap();
    assert_eq!(read_f32(&b, &y), vec![-1.0, -0.5, 0.0]);
}

#[test]
fn axpy_accumulates_over_several_experts() {
    let b = CpuRefBackend::new();
    let mut y = f32_buf(&b, &[0.0, 0.0]);
    for (alpha, x) in [(0.25f32, [4.0f32, 8.0]), (0.75, [4.0, 8.0])] {
        let xb = f32_buf(&b, &x);
        b.axpy(alpha, &xb, &mut y, 2).unwrap();
    }
    assert_eq!(read_f32(&b, &y), vec![4.0, 8.0]);
}

#[test]
fn axpy_with_a_zero_length_does_nothing() {
    let b = CpuRefBackend::new();
    let x = f32_buf(&b, &[4.0, 5.0]);
    let mut y = f32_buf(&b, &[1.0, 2.0]);
    b.axpy(3.0, &x, &mut y, 0).unwrap();
    assert_eq!(read_f32(&b, &y), vec![1.0, 2.0]);
}

#[test]
fn axpy_touches_only_the_length_it_was_given() {
    let b = CpuRefBackend::new();
    let x = f32_buf(&b, &[4.0, 5.0, 6.0]);
    let mut y = f32_buf(&b, &[1.0, 2.0, 3.0]);
    b.axpy(2.0, &x, &mut y, 2).unwrap();
    assert_eq!(read_f32(&b, &y), vec![9.0, 12.0, 3.0]);
}

#[test]
fn axpy_refuses_buffers_that_are_too_small() {
    let b = CpuRefBackend::new();
    let x = f32_buf(&b, &[4.0, 5.0]);
    let mut y = f32_buf(&b, &[1.0, 2.0, 3.0]);

    match b.axpy(1.0, &x, &mut y, 3) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a short x buffer, got {other:?}"),
    }

    let short_x = f32_buf(&b, &[4.0]);
    match b.axpy(1.0, &short_x, &mut y, 2) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a short x buffer, got {other:?}"),
    }
}

#[test]
fn scale_matches_a_hand_computed_result() {
    let b = CpuRefBackend::new();
    let x = f32_buf(&b, &[1.0, -2.0, 3.5]);
    let mut out = b.alloc(3 * 4).unwrap();
    b.scale(2.0, &x, 3, &mut out).unwrap();
    assert_eq!(read_f32(&b, &out), vec![2.0, -4.0, 7.0]);
}

#[test]
fn scale_with_a_zero_weight_zeroes_the_output() {
    let b = CpuRefBackend::new();
    let x = f32_buf(&b, &[1.0, -2.0, 3.5]);
    let mut out = b.alloc(3 * 4).unwrap();
    b.scale(0.0, &x, 3, &mut out).unwrap();
    assert_eq!(read_f32(&b, &out), vec![0.0, 0.0, 0.0]);
}

#[test]
fn scale_with_a_negative_weight_flips_the_sign() {
    let b = CpuRefBackend::new();
    let x = f32_buf(&b, &[1.0, -2.0, 3.5]);
    let mut out = b.alloc(3 * 4).unwrap();
    b.scale(-1.0, &x, 3, &mut out).unwrap();
    assert_eq!(read_f32(&b, &out), vec![-1.0, 2.0, -3.5]);
}

#[test]
fn scale_with_a_zero_length_does_nothing() {
    let b = CpuRefBackend::new();
    let x = f32_buf(&b, &[1.0, 2.0]);
    let mut out = b.alloc(8).unwrap();
    b.scale(3.0, &x, 0, &mut out).unwrap();
    assert_eq!(read_f32(&b, &out), vec![0.0, 0.0]);
}

#[test]
fn scale_touches_only_the_length_it_was_given() {
    let b = CpuRefBackend::new();
    let x = f32_buf(&b, &[1.0, 2.0, 3.0]);
    let mut out = f32_buf(&b, &[9.0, 9.0, 9.0]);
    b.scale(2.0, &x, 2, &mut out).unwrap();
    assert_eq!(read_f32(&b, &out), vec![2.0, 4.0, 9.0]);
}

#[test]
fn scale_refuses_buffers_that_are_too_small() {
    let b = CpuRefBackend::new();
    let x = f32_buf(&b, &[1.0, 2.0]);
    let mut out = b.alloc(3 * 4).unwrap();

    match b.scale(1.0, &x, 3, &mut out) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a short x buffer, got {other:?}"),
    }

    let mut short_out = b.alloc(4).unwrap();
    match b.scale(1.0, &x, 2, &mut short_out) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a short out buffer, got {other:?}"),
    }
}
