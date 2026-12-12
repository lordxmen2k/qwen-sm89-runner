//! The fused launches of a gated delta net.
//!
//! A delta net layer used to spend most of its launches on copies: the
//! convolution input, the query, the key, the value and the gate of the output
//! norm were each copied out of a larger projection before the kernel that
//! reads them. The three launches here read those ranges where they are, and
//! the tests hold that they answer exactly what the copies and the kernels
//! behind them answered.
//!
//! The GPU tests are ignored because they need an NVIDIA GPU and the NVIDIA
//! driver:
//!
//! ```powershell
//! cargo test -p kernels --test gdn_fused -- --ignored
//! ```

use kernels::{Backend, CpuBuf, CpuRefBackend, CudaBackend};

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

fn random_f32(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed | 1;
    (0..n)
        .map(|_| {
            let u = (xorshift(&mut state) >> 40) as f32 / ((1u64 << 24) as f32);
            u - 0.5
        })
        .collect()
}

fn f32_buf<B: Backend>(b: &B, v: &[f32]) -> B::Buf {
    let mut buf = b.alloc(v.len() * 4).expect("the buffer");
    b.upload(&mut buf, &f32_bytes(v)).expect("the upload");
    buf
}

fn read<B: Backend>(b: &B, buf: &B::Buf, len: usize) -> Vec<f32> {
    let mut raw = vec![0u8; len * 4];
    b.download(buf, &mut raw).expect("the download");
    read_f32(&raw)
}

/// The silu and the three copies a delta net used to run, on the CPU reference.
fn unfused_split<B: Backend>(
    b: &B,
    x: &B::Buf,
    key_dim: usize,
    value_dim: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let total = 2 * key_dim + value_dim;
    let mut silu = b.alloc(total * 4).expect("the buffer");
    b.silu(x, total, &mut silu).expect("the silu");
    let mut q = b.alloc(key_dim.max(1) * 4).expect("the buffer");
    b.copy_range(&silu, 0, &mut q, 0, key_dim)
        .expect("the copy");
    let mut k = b.alloc(key_dim.max(1) * 4).expect("the buffer");
    b.copy_range(&silu, key_dim, &mut k, 0, key_dim)
        .expect("the copy");
    let mut v = b.alloc(value_dim.max(1) * 4).expect("the buffer");
    b.copy_range(&silu, 2 * key_dim, &mut v, 0, value_dim)
        .expect("the copy");
    (
        read(b, &q, key_dim),
        read(b, &k, key_dim),
        read(b, &v, value_dim),
    )
}

/// The norm and the scale a delta net used to run, on the CPU reference.
fn unfused_norm<B: Backend>(
    b: &B,
    x: &B::Buf,
    weight: &B::Buf,
    heads: usize,
    head_dim: usize,
    eps: f32,
    scale: f32,
) -> Vec<f32> {
    let mut normed = b.alloc(heads * head_dim * 4).expect("the buffer");
    b.copy_range(x, 0, &mut normed, 0, heads * head_dim)
        .expect("the copy");
    b.rmsnorm_heads(&mut normed, weight, heads, head_dim, eps)
        .expect("the norm");
    let mut scaled = b.alloc(heads * head_dim * 4).expect("the buffer");
    b.scale(scale, &normed, heads * head_dim, &mut scaled)
        .expect("the scale");
    read(b, &scaled, heads * head_dim)
}

/// The copy and the gate a delta net used to run, on the CPU reference.
fn unfused_gate<B: Backend>(
    b: &B,
    x: &B::Buf,
    y: &B::Buf,
    y_offset: usize,
    len: usize,
) -> Vec<f32> {
    let mut range = b.alloc(len * 4).expect("the buffer");
    b.copy_range(y, y_offset, &mut range, 0, len)
        .expect("the copy");
    let mut out = b.alloc(len * 4).expect("the buffer");
    b.sigmoid_mul(x, &range, len, &mut out).expect("the gate");
    read(b, &out, len)
}

#[test]
fn the_fused_split_is_the_silu_and_the_three_copies() {
    let b = CpuRefBackend::new();
    for (key_dim, value_dim, seed) in [(2048usize, 4096usize, 11u64), (3, 5, 12), (1, 1, 13)] {
        let x = random_f32(2 * key_dim + value_dim, seed);
        let x_buf: CpuBuf = f32_buf(&b, &x);
        let (want_q, want_k, want_v) = unfused_split(&b, &x_buf, key_dim, value_dim);

        let mut q = b.alloc(key_dim.max(1) * 4).expect("the buffer");
        let mut k = b.alloc(key_dim.max(1) * 4).expect("the buffer");
        let mut v = b.alloc(value_dim.max(1) * 4).expect("the buffer");
        b.gdn_split_silu(&x_buf, key_dim, value_dim, &mut q, &mut k, &mut v)
            .expect("the fused split");

        assert_eq!(
            read(&b, &q, key_dim),
            want_q,
            "query of {key_dim}/{value_dim}"
        );
        assert_eq!(
            read(&b, &k, key_dim),
            want_k,
            "key of {key_dim}/{value_dim}"
        );
        assert_eq!(
            read(&b, &v, value_dim),
            want_v,
            "value of {key_dim}/{value_dim}"
        );
    }
}

#[test]
fn the_fused_norm_is_the_norm_and_the_scale() {
    let b = CpuRefBackend::new();
    for (heads, head_dim, seed) in [(16usize, 128usize, 21u64), (2, 3, 22), (1, 1, 23)] {
        let x = random_f32(heads * head_dim, seed);
        let weight = random_f32(head_dim, seed + 1);
        let x_buf: CpuBuf = f32_buf(&b, &x);
        let weight_buf: CpuBuf = f32_buf(&b, &weight);
        let eps = 1e-6;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let want = unfused_norm(&b, &x_buf, &weight_buf, heads, head_dim, eps, scale);

        let mut out = b.alloc(heads * head_dim * 4).expect("the buffer");
        b.rmsnorm_heads_scaled(&x_buf, &weight_buf, heads, head_dim, eps, scale, &mut out)
            .expect("the fused norm");
        assert_eq!(read(&b, &out, heads * head_dim), want, "{heads}/{head_dim}");

        // The same launch may write over what it reads.
        let mut in_place = f32_buf(&b, &x);
        b.rmsnorm_heads_scaled(
            &in_place.clone(),
            &weight_buf,
            heads,
            head_dim,
            eps,
            scale,
            &mut in_place,
        )
        .expect("the fused norm in place");
        assert_eq!(read(&b, &in_place, heads * head_dim), want, "in place");
    }
}

#[test]
fn the_fused_gate_is_the_copy_and_the_gate() {
    let b = CpuRefBackend::new();
    for (len, offset, seed) in [(4096usize, 6144usize, 31u64), (4, 2, 32), (1, 0, 33)] {
        let x = random_f32(len, seed);
        let y = random_f32(offset + len, seed + 1);
        let x_buf: CpuBuf = f32_buf(&b, &x);
        let y_buf: CpuBuf = f32_buf(&b, &y);

        let want = unfused_gate(&b, &x_buf, &y_buf, offset, len);

        let mut out = b.alloc(len * 4).expect("the buffer");
        b.sigmoid_mul_offset(&x_buf, &y_buf, offset, len, &mut out)
            .expect("the fused gate");
        assert_eq!(read(&b, &out, len), want, "{len} at {offset}");
    }
}

#[test]
fn a_short_buffer_is_refused() {
    let b = CpuRefBackend::new();
    let x = f32_buf(&b, &random_f32(6, 41));
    let mut q = b.alloc(2 * 4).expect("the buffer");
    let mut k = b.alloc(2 * 4).expect("the buffer");
    let mut v = b.alloc(2 * 4).expect("the buffer");
    assert!(
        b.gdn_split_silu(&x, 3, 2, &mut q, &mut k, &mut v).is_err(),
        "three query rows do not fit in two floats"
    );

    let y = f32_buf(&b, &random_f32(4, 42));
    let x = f32_buf(&b, &random_f32(4, 43));
    let mut out = b.alloc(4 * 4).expect("the buffer");
    assert!(
        b.sigmoid_mul_offset(&x, &y, 2, 4, &mut out).is_err(),
        "a range that starts at two and is four long does not fit in four floats"
    );
}

/// The device answers what the CPU reference answers, and the fused launches
/// answer what the launches they replace answered.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn the_card_answers_what_the_reference_answers() {
    let gpu = CudaBackend::new().expect("the card is needed for this test");
    let cpu = CpuRefBackend::new();

    for (key_dim, value_dim, heads, head_dim, len, offset, seed) in [
        (
            2048usize, 4096usize, 16usize, 128usize, 4096usize, 6144usize, 51u64,
        ),
        (3, 5, 2, 3, 4, 2, 52),
    ] {
        // The split.
        let x = random_f32(2 * key_dim + value_dim, seed);
        let cpu_x: CpuBuf = f32_buf(&cpu, &x);
        let (want_q, want_k, want_v) = unfused_split(&cpu, &cpu_x, key_dim, value_dim);
        let gpu_x = f32_buf(&gpu, &x);
        let mut q = gpu.alloc(key_dim.max(1) * 4).expect("the buffer");
        let mut k = gpu.alloc(key_dim.max(1) * 4).expect("the buffer");
        let mut v = gpu.alloc(value_dim.max(1) * 4).expect("the buffer");
        gpu.gdn_split_silu(&gpu_x, key_dim, value_dim, &mut q, &mut k, &mut v)
            .expect("the fused split");
        gpu.sync().expect("the wait");
        for (label, got, want) in [
            ("query", read(&gpu, &q, key_dim), want_q),
            ("key", read(&gpu, &k, key_dim), want_k),
            ("value", read(&gpu, &v, value_dim), want_v),
        ] {
            assert_close(label, &got, &want);
        }

        // The norm and the scale.
        let n = random_f32(heads * head_dim, seed + 1);
        let weight = random_f32(head_dim, seed + 2);
        let eps = 1e-6;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let cpu_n: CpuBuf = f32_buf(&cpu, &n);
        let cpu_weight: CpuBuf = f32_buf(&cpu, &weight);
        let want_norm = unfused_norm(&cpu, &cpu_n, &cpu_weight, heads, head_dim, eps, scale);
        let gpu_n = f32_buf(&gpu, &n);
        let gpu_weight = f32_buf(&gpu, &weight);
        let mut normed = gpu.alloc(heads * head_dim * 4).expect("the buffer");
        gpu.rmsnorm_heads_scaled(
            &gpu_n,
            &gpu_weight,
            heads,
            head_dim,
            eps,
            scale,
            &mut normed,
        )
        .expect("the fused norm");
        gpu.sync().expect("the wait");
        assert_close("norm", &read(&gpu, &normed, heads * head_dim), &want_norm);

        // The gate.
        let gx = random_f32(len, seed + 3);
        let gy = random_f32(offset + len, seed + 4);
        let cpu_gx: CpuBuf = f32_buf(&cpu, &gx);
        let cpu_gy: CpuBuf = f32_buf(&cpu, &gy);
        let want_gate = unfused_gate(&cpu, &cpu_gx, &cpu_gy, offset, len);
        let gpu_gx = f32_buf(&gpu, &gx);
        let gpu_gy = f32_buf(&gpu, &gy);
        let mut gated = gpu.alloc(len * 4).expect("the buffer");
        gpu.sigmoid_mul_offset(&gpu_gx, &gpu_gy, offset, len, &mut gated)
            .expect("the fused gate");
        gpu.sync().expect("the wait");
        assert_close("gate", &read(&gpu, &gated, len), &want_gate);
    }
}

/// The fused launches on the card are the launches they replace on the card,
/// to the last bit.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn the_fused_launches_are_the_launches_they_replace_on_the_card() {
    let gpu = CudaBackend::new().expect("the card is needed for this test");
    let (key_dim, value_dim, heads, head_dim, len, offset) = (
        2048usize, 4096usize, 16usize, 128usize, 4096usize, 6144usize,
    );
    let eps = 1e-6;
    let scale = 1.0 / (head_dim as f32).sqrt();

    // The split.
    let x = f32_buf(&gpu, &random_f32(2 * key_dim + value_dim, 61));
    let mut silu = gpu
        .alloc((2 * key_dim + value_dim) * 4)
        .expect("the buffer");
    gpu.silu(&x, 2 * key_dim + value_dim, &mut silu)
        .expect("the silu");
    let mut want_q = gpu.alloc(key_dim * 4).expect("the buffer");
    gpu.copy_range(&silu, 0, &mut want_q, 0, key_dim)
        .expect("the copy");
    let mut want_k = gpu.alloc(key_dim * 4).expect("the buffer");
    gpu.copy_range(&silu, key_dim, &mut want_k, 0, key_dim)
        .expect("the copy");
    let mut want_v = gpu.alloc(value_dim * 4).expect("the buffer");
    gpu.copy_range(&silu, 2 * key_dim, &mut want_v, 0, value_dim)
        .expect("the copy");
    gpu.sync().expect("the wait");

    let mut q = gpu.alloc(key_dim * 4).expect("the buffer");
    let mut k = gpu.alloc(key_dim * 4).expect("the buffer");
    let mut v = gpu.alloc(value_dim * 4).expect("the buffer");
    gpu.gdn_split_silu(&x, key_dim, value_dim, &mut q, &mut k, &mut v)
        .expect("the fused split");
    gpu.sync().expect("the wait");
    assert_eq!(
        read(&gpu, &q, key_dim),
        read(&gpu, &want_q, key_dim),
        "query"
    );
    assert_eq!(read(&gpu, &k, key_dim), read(&gpu, &want_k, key_dim), "key");
    assert_eq!(
        read(&gpu, &v, value_dim),
        read(&gpu, &want_v, value_dim),
        "value"
    );

    // The norm and the scale.
    let n = f32_buf(&gpu, &random_f32(heads * head_dim, 62));
    let weight = f32_buf(&gpu, &random_f32(head_dim, 63));
    let mut want_norm = gpu.alloc(heads * head_dim * 4).expect("the buffer");
    gpu.copy_range(&n, 0, &mut want_norm, 0, heads * head_dim)
        .expect("the copy");
    gpu.rmsnorm_heads(&mut want_norm, &weight, heads, head_dim, eps)
        .expect("the norm");
    let mut want_scaled = gpu.alloc(heads * head_dim * 4).expect("the buffer");
    gpu.scale(scale, &want_norm, heads * head_dim, &mut want_scaled)
        .expect("the scale");
    gpu.sync().expect("the wait");

    let mut normed = gpu.alloc(heads * head_dim * 4).expect("the buffer");
    gpu.rmsnorm_heads_scaled(&n, &weight, heads, head_dim, eps, scale, &mut normed)
        .expect("the fused norm");
    gpu.sync().expect("the wait");
    assert_eq!(
        read(&gpu, &normed, heads * head_dim),
        read(&gpu, &want_scaled, heads * head_dim),
        "norm"
    );

    // The gate.
    let gx = f32_buf(&gpu, &random_f32(len, 64));
    let gy = f32_buf(&gpu, &random_f32(offset + len, 65));
    let mut range = gpu.alloc(len * 4).expect("the buffer");
    gpu.copy_range(&gy, offset, &mut range, 0, len)
        .expect("the copy");
    let mut want_gate = gpu.alloc(len * 4).expect("the buffer");
    gpu.sigmoid_mul(&gx, &range, len, &mut want_gate)
        .expect("the gate");
    gpu.sync().expect("the wait");

    let mut gated = gpu.alloc(len * 4).expect("the buffer");
    gpu.sigmoid_mul_offset(&gx, &gy, offset, len, &mut gated)
        .expect("the fused gate");
    gpu.sync().expect("the wait");
    assert_eq!(read(&gpu, &gated, len), read(&gpu, &want_gate, len), "gate");
}

fn assert_close(label: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        // The device exponential and the host one may differ in the last bits.
        let tol = 1e-5 * w.abs().max(1.0);
        assert!(
            (g - w).abs() <= tol,
            "{label}[{i}]: got {g}, want {w}, tol {tol}"
        );
    }
}
