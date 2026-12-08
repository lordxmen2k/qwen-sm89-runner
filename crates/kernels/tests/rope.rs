//! The two rotary conventions, checked against a reference written from the
//! arithmetic of ggml's `rotate_pairs`.
//!
//! Normal RoPE rotates the pairs (2i, 2i+1) of a head; NeoX rotates the pairs
//! (i, i + n_rot/2). Both multiply the angle of a pair by the frequency scale
//! and both scale the sine and cosine by the magnitude scale.

use kernels::{Backend, CpuBuf, CpuRefBackend, KernelError, RopeParams};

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

/// A deterministic vector that is not symmetric, so that a pair swapped with
/// another pair cannot pass.
fn sample(len: usize) -> Vec<f32> {
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 11) as f32 / (1u64 << 53) as f32) - 0.5
        })
        .collect()
}

/// The rotation of ggml, written out again: pair `j` of a head is rotated by
/// `pos * base^(-2j/rope_dim) * freq_scale`, and the sine and cosine are
/// multiplied by `mscale`. The normal convention pairs element `2j` with
/// `2j+1`; the NeoX convention pairs element `j` with `j + rope_dim/2`.
fn reference(x: &[f32], p: RopeParams, normal: bool) -> Vec<f32> {
    let mut out = x.to_vec();
    let pairs = p.rope_dim / 2;
    for h in 0..p.heads {
        let head = h * p.head_dim;
        for j in 0..pairs {
            let (first, second) = if normal {
                (head + 2 * j, head + 2 * j + 1)
            } else {
                (head + j, head + j + pairs)
            };
            let theta = p.pos as f32
                * p.base.powf(-((2 * j) as f32) / p.rope_dim as f32)
                * p.freq_scale;
            let (s, c) = (theta.sin() * p.mscale, theta.cos() * p.mscale);
            let a = out[first];
            let b = out[second];
            out[first] = a * c - b * s;
            out[second] = a * s + b * c;
        }
    }
    out
}

fn params(heads: usize, head_dim: usize, rope_dim: usize, pos: usize, base: f32) -> RopeParams {
    RopeParams {
        heads,
        head_dim,
        rope_dim,
        pos,
        base,
        freq_scale: 1.0,
        mscale: 1.0,
    }
}

fn close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(
            (g - w).abs() < 1e-5,
            "{what}: element {i} is {g}, the reference says {w}"
        );
    }
}

#[test]
fn normal_rope_matches_the_reference() {
    let b = CpuRefBackend::new();
    for (heads, head_dim, rope_dim) in [(4usize, 16usize, 16usize), (2, 8, 4), (1, 6, 6)] {
        for pos in [0usize, 1, 7, 513] {
            for base in [10_000.0f32, 1_000_000.0] {
                let x = sample(heads * head_dim);
                let p = params(heads, head_dim, rope_dim, pos, base);
                let mut buf = f32_buf(&b, &x);
                b.rope_norm(&mut buf, p).unwrap();
                close(
                    &read_f32(&b, &buf),
                    &reference(&x, p, true),
                    &format!("normal heads={heads} dim={head_dim} rope={rope_dim} pos={pos} base={base}"),
                );
            }
        }
    }
}

#[test]
fn neox_rope_matches_the_reference() {
    let b = CpuRefBackend::new();
    for (heads, head_dim, rope_dim) in [(4usize, 16usize, 16usize), (2, 8, 4), (1, 6, 6)] {
        for pos in [0usize, 1, 7, 513] {
            for base in [10_000.0f32, 1_000_000.0] {
                let x = sample(heads * head_dim);
                let p = params(heads, head_dim, rope_dim, pos, base);
                let mut buf = f32_buf(&b, &x);
                b.rope_neox(&mut buf, p).unwrap();
                close(
                    &read_f32(&b, &buf),
                    &reference(&x, p, false),
                    &format!("neox heads={heads} dim={head_dim} rope={rope_dim} pos={pos} base={base}"),
                );
            }
        }
    }
}

/// Position zero leaves the vector alone in both conventions.
#[test]
fn position_zero_is_the_identity_in_both_conventions() {
    let b = CpuRefBackend::new();
    let x = sample(2 * 8);
    let p = params(2, 8, 8, 0, 10_000.0);
    let mut a = f32_buf(&b, &x);
    b.rope_norm(&mut a, p).unwrap();
    close(&read_f32(&b, &a), &x, "normal at position zero");
    let mut c = f32_buf(&b, &x);
    b.rope_neox(&mut c, p).unwrap();
    close(&read_f32(&b, &c), &x, "neox at position zero");
}

/// The two conventions are not the same rotation, so a build that runs one for
/// a model that needs the other is wrong and this test would not notice it by
/// accident.
#[test]
fn the_two_conventions_rotate_differently() {
    let b = CpuRefBackend::new();
    let x = sample(16);
    let p = params(1, 16, 16, 3, 10_000.0);
    let mut a = f32_buf(&b, &x);
    b.rope_norm(&mut a, p).unwrap();
    let mut c = f32_buf(&b, &x);
    b.rope_neox(&mut c, p).unwrap();
    assert_ne!(read_f32(&b, &a), read_f32(&b, &c));
}

/// A head wider than the rotary width keeps the tail it does not rotate.
#[test]
fn the_part_of_a_head_past_the_rotary_width_is_left_alone() {
    let b = CpuRefBackend::new();
    let x = sample(2 * 8);
    let p = params(2, 8, 4, 5, 10_000.0);
    for convention in ["normal", "neox"] {
        let mut buf = f32_buf(&b, &x);
        if convention == "normal" {
            b.rope_norm(&mut buf, p).unwrap();
        } else {
            b.rope_neox(&mut buf, p).unwrap();
        }
        let got = read_f32(&b, &buf);
        for h in 0..2 {
            for d in 4..8 {
                assert_eq!(
                    got[h * 8 + d],
                    x[h * 8 + d],
                    "{convention}: head {h} element {d} is past the rotary width"
                );
            }
        }
    }
}

/// Linear scaling multiplies the angle of every pair, and the magnitude scale
/// multiplies the sine and cosine of every pair.
#[test]
fn the_scales_are_applied() {
    let b = CpuRefBackend::new();
    let x = sample(16);
    for (freq_scale, mscale) in [(0.5f32, 1.0f32), (0.25, 1.0), (1.0, 1.5), (0.5, 0.75)] {
        let p = RopeParams {
            heads: 1,
            head_dim: 16,
            rope_dim: 16,
            pos: 9,
            base: 10_000.0,
            freq_scale,
            mscale,
        };
        let mut a = f32_buf(&b, &x);
        b.rope_norm(&mut a, p).unwrap();
        close(
            &read_f32(&b, &a),
            &reference(&x, p, true),
            &format!("normal freq_scale={freq_scale} mscale={mscale}"),
        );
        let mut c = f32_buf(&b, &x);
        b.rope_neox(&mut c, p).unwrap();
        close(
            &read_f32(&b, &c),
            &reference(&x, p, false),
            &format!("neox freq_scale={freq_scale} mscale={mscale}"),
        );
    }
}

/// A rotary width wider than the head has nowhere to go, in either convention.
#[test]
fn a_rotary_width_wider_than_the_head_is_refused() {
    let b = CpuRefBackend::new();
    let mut buf = f32_buf(&b, &sample(8));
    let p = params(1, 8, 16, 1, 10_000.0);
    assert!(matches!(
        b.rope_norm(&mut buf, p),
        Err(KernelError::Backend(_))
    ));
    assert!(matches!(
        b.rope_neox(&mut buf, p),
        Err(KernelError::Backend(_))
    ));
}

/// An odd rotary width cannot be split into pairs.
#[test]
fn an_odd_rotary_width_is_refused() {
    let b = CpuRefBackend::new();
    let mut buf = f32_buf(&b, &sample(8));
    let p = params(1, 8, 7, 1, 10_000.0);
    assert!(matches!(
        b.rope_norm(&mut buf, p),
        Err(KernelError::Backend(_))
    ));
    assert!(matches!(
        b.rope_neox(&mut buf, p),
        Err(KernelError::Backend(_))
    ));
}

/// A buffer shorter than the heads it is asked to rotate is refused, never read
/// past its end.
#[test]
fn a_short_buffer_is_refused() {
    let b = CpuRefBackend::new();
    let mut buf = f32_buf(&b, &sample(7));
    let p = params(2, 4, 4, 1, 10_000.0);
    assert!(matches!(
        b.rope_norm(&mut buf, p),
        Err(KernelError::BadSize { .. })
    ));
    assert!(matches!(
        b.rope_neox(&mut buf, p),
        Err(KernelError::BadSize { .. })
    ));
}

/// A scale that is not a number would rotate every pair into a value that is
/// not a number, so it is refused before it does.
#[test]
fn a_scale_that_is_not_a_number_is_refused() {
    let b = CpuRefBackend::new();
    let mut buf = f32_buf(&b, &sample(8));
    for (freq_scale, mscale) in [
        (f32::NAN, 1.0f32),
        (1.0, f32::NAN),
        (f32::INFINITY, 1.0),
        (1.0, f32::NEG_INFINITY),
    ] {
        let p = RopeParams {
            freq_scale,
            mscale,
            ..params(1, 8, 8, 1, 10_000.0)
        };
        assert!(
            matches!(b.rope_norm(&mut buf, p), Err(KernelError::Backend(_))),
            "normal with freq_scale {freq_scale} mscale {mscale}"
        );
        assert!(
            matches!(b.rope_neox(&mut buf, p), Err(KernelError::Backend(_))),
            "neox with freq_scale {freq_scale} mscale {mscale}"
        );
    }
}

/// The scale and the base must be usable numbers.
#[test]
fn a_base_that_is_not_a_positive_number_is_refused() {
    let b = CpuRefBackend::new();
    let mut buf = f32_buf(&b, &sample(8));
    for base in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
        let p = RopeParams {
            base,
            ..params(1, 8, 8, 1, 10_000.0)
        };
        assert!(
            matches!(b.rope_norm(&mut buf, p), Err(KernelError::Backend(_))),
            "normal with base {base}"
        );
        assert!(
            matches!(b.rope_neox(&mut buf, p), Err(KernelError::Backend(_))),
            "neox with base {base}"
        );
    }
}
