//! The device side of both rotary conventions. The CPU reference is the
//! oracle: the device has to rotate the same pairs by the same angles, with
//! the same frequency and magnitude scale.

use kernels::{Backend, CpuBuf, CpuRefBackend, CudaBackend, KernelError, RopeParams};

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn read_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn random_f32(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed | 1;
    (0..n)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / ((1u64 << 24) as f32)) - 0.5
        })
        .collect()
}

fn cpu_f32(b: &CpuRefBackend, v: &[f32]) -> CpuBuf {
    let mut buf = b.alloc(v.len() * 4).unwrap();
    b.upload(&mut buf, &f32_bytes(v)).unwrap();
    buf
}

fn cpu_read(b: &CpuRefBackend, buf: &CpuBuf) -> Vec<f32> {
    let mut out = vec![0u8; buf.len()];
    b.download(buf, &mut out).unwrap();
    read_f32(&out)
}

fn cuda_read(g: &CudaBackend, buf: &kernels::CudaBuf) -> Vec<f32> {
    g.sync_stream().unwrap();
    let mut out = vec![0u8; buf.len()];
    g.download_bytes(buf, &mut out).unwrap();
    read_f32(&out)
}

fn assert_close(label: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        let tol = 1e-4 * w.abs().max(1.0);
        assert!(
            (g - w).abs() <= tol,
            "{label}[{i}]: got {g}, want {w}, tol {tol}"
        );
    }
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

/// Both conventions, several positions, several bases, and a head wider than
/// the rotary width: the device follows the CPU reference.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn both_conventions_match_the_cpu_reference() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();

    for (heads, head_dim, rope_dim) in [(4usize, 128usize, 128usize), (2, 64, 32)] {
        let x = random_f32(heads * head_dim, 811 + heads as u64);
        for pos in [0usize, 1, 37, 1024] {
            for base in [10_000.0f32, 1_000_000.0] {
                let p = params(heads, head_dim, rope_dim, pos, base);

                let mut want_norm = cpu_f32(&c, &x);
                c.rope_norm(&mut want_norm, p).unwrap();
                let mut dev = g.upload_bytes(&f32_bytes(&x)).unwrap();
                g.rope_norm(&mut dev, p).unwrap();
                assert_close(
                    &format!("normal pos={pos} base={base}"),
                    &cuda_read(&g, &dev),
                    &cpu_read(&c, &want_norm),
                );

                let mut want_neox = cpu_f32(&c, &x);
                c.rope_neox(&mut want_neox, p).unwrap();
                let mut dev = g.upload_bytes(&f32_bytes(&x)).unwrap();
                g.rope_neox(&mut dev, p).unwrap();
                assert_close(
                    &format!("neox pos={pos} base={base}"),
                    &cuda_read(&g, &dev),
                    &cpu_read(&c, &want_neox),
                );
            }
        }
    }
}

/// The frequency and magnitude scales reach the device.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn the_scales_reach_the_device() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let (heads, head_dim, rope_dim) = (2usize, 64usize, 64usize);
    let x = random_f32(heads * head_dim, 823);

    for (freq_scale, mscale) in [(0.5f32, 1.0f32), (0.25, 1.0), (1.0, 1.5), (0.5, 0.75)] {
        let p = RopeParams {
            freq_scale,
            mscale,
            ..params(heads, head_dim, rope_dim, 11, 10_000.0)
        };
        for normal in [true, false] {
            let mut want = cpu_f32(&c, &x);
            let mut dev = g.upload_bytes(&f32_bytes(&x)).unwrap();
            if normal {
                c.rope_norm(&mut want, p).unwrap();
                g.rope_norm(&mut dev, p).unwrap();
            } else {
                c.rope_neox(&mut want, p).unwrap();
                g.rope_neox(&mut dev, p).unwrap();
            }
            assert_close(
                &format!("freq_scale={freq_scale} mscale={mscale} normal={normal}"),
                &cuda_read(&g, &dev),
                &cpu_read(&c, &want),
            );
        }
    }
}

/// The device refuses what the CPU reference refuses: a rotary width wider
/// than the head, an odd rotary width, a short buffer and a base that is not a
/// positive number.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn the_device_refuses_what_the_reference_refuses() {
    let g = CudaBackend::new().unwrap();
    let x = random_f32(8, 831);
    let fresh = |g: &CudaBackend| g.upload_bytes(&f32_bytes(&x)).unwrap();

    let wide = params(1, 8, 16, 1, 10_000.0);
    assert!(matches!(
        g.rope_norm(&mut fresh(&g), wide),
        Err(KernelError::Backend(_))
    ));
    assert!(matches!(
        g.rope_neox(&mut fresh(&g), wide),
        Err(KernelError::Backend(_))
    ));

    let odd = params(1, 8, 7, 1, 10_000.0);
    assert!(matches!(
        g.rope_norm(&mut fresh(&g), odd),
        Err(KernelError::Backend(_))
    ));
    assert!(matches!(
        g.rope_neox(&mut fresh(&g), odd),
        Err(KernelError::Backend(_))
    ));

    let p = params(2, 4, 4, 1, 10_000.0);
    let mut short = g.upload_bytes(&f32_bytes(&random_f32(7, 832))).unwrap();
    assert!(matches!(
        g.rope_norm(&mut short, p),
        Err(KernelError::BadSize { .. })
    ));
    let mut short = g.upload_bytes(&f32_bytes(&random_f32(7, 833))).unwrap();
    assert!(matches!(
        g.rope_neox(&mut short, p),
        Err(KernelError::BadSize { .. })
    ));

    for base in [0.0f32, -1.0, f32::NAN] {
        let bad = RopeParams {
            base,
            ..params(1, 8, 8, 1, 10_000.0)
        };
        assert!(matches!(
            g.rope_norm(&mut fresh(&g), bad),
            Err(KernelError::Backend(_))
        ));
        assert!(matches!(
            g.rope_neox(&mut fresh(&g), bad),
            Err(KernelError::Backend(_))
        ));
    }
}
