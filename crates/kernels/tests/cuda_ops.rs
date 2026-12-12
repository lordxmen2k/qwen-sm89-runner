use kernels::{Backend, CpuBuf, CpuRefBackend, CudaBackend, KernelError, KvDType, RopeParams};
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

fn random_f32(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed | 1;
    (0..n)
        .map(|_| {
            let u = (xorshift(&mut state) >> 40) as f32 / ((1u64 << 24) as f32);
            u - 0.5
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

fn cpu_bytes(b: &CpuRefBackend, buf: &CpuBuf) -> Vec<u8> {
    let mut out = vec![0u8; buf.len()];
    b.download(buf, &mut out).unwrap();
    out
}

fn cuda_read(g: &CudaBackend, buf: &kernels::CudaBuf) -> Vec<f32> {
    g.sync_stream().unwrap();
    let mut out = vec![0u8; buf.len()];
    g.download_bytes(buf, &mut out).unwrap();
    read_f32(&out)
}

fn cuda_bytes(g: &CudaBackend, buf: &kernels::CudaBuf) -> Vec<u8> {
    g.sync_stream().unwrap();
    let mut out = vec![0u8; buf.len()];
    g.download_bytes(buf, &mut out).unwrap();
    out
}

fn assert_close(label: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        let tol = 1e-3 * w.abs().max(1.0);
        assert!((g - w).abs() <= tol, "{label}[{i}]: got {g}, want {w}, tol {tol}");
    }
}

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn rmsnorm_matches_the_cpu_reference() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let len = 1000usize;
    let x = random_f32(len, 61);
    let w = random_f32(len, 62);

    let mut want_buf = c.alloc(len * 4).unwrap();
    c.rmsnorm(&cpu_f32(&c, &x), &cpu_f32(&c, &w), len, 1e-6, &mut want_buf).unwrap();
    let want = cpu_read(&c, &want_buf);

    let dev_x = g.upload_bytes(&f32_bytes(&x)).unwrap();
    let dev_w = g.upload_bytes(&f32_bytes(&w)).unwrap();
    let mut dev_out = g.alloc_bytes(len * 4).unwrap();
    g.rmsnorm(&dev_x, &dev_w, len, 1e-6, &mut dev_out).unwrap();
    assert_close("rmsnorm", &cuda_read(&g, &dev_out), &want);
}

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn rmsnorm_heads_matches_the_cpu_reference() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let (heads, head_dim) = (4usize, 128usize);
    let x = random_f32(heads * head_dim, 71);
    let w = random_f32(head_dim, 72);

    let mut want_buf = cpu_f32(&c, &x);
    c.rmsnorm_heads(&mut want_buf, &cpu_f32(&c, &w), heads, head_dim, 1e-6).unwrap();
    let want = cpu_read(&c, &want_buf);

    let mut dev_x = g.upload_bytes(&f32_bytes(&x)).unwrap();
    let dev_w = g.upload_bytes(&f32_bytes(&w)).unwrap();
    g.rmsnorm_heads(&mut dev_x, &dev_w, heads, head_dim, 1e-6).unwrap();
    assert_close("rmsnorm_heads", &cuda_read(&g, &dev_x), &want);
}

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn rope_matches_the_cpu_reference_at_a_nonzero_position() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let (heads, head_dim, rope_dim) = (4usize, 128usize, 128usize);
    let x = random_f32(heads * head_dim, 81);
    let p = RopeParams {
        heads,
        head_dim,
        rope_dim,
        pos: 37,
        base: 10000.0,
        freq_scale: 1.0,
        mscale: 1.0,
    };

    let mut want_buf = cpu_f32(&c, &x);
    c.rope_neox(&mut want_buf, p).unwrap();
    let want = cpu_read(&c, &want_buf);

    let mut dev_x = g.upload_bytes(&f32_bytes(&x)).unwrap();
    g.rope_neox(&mut dev_x, p).unwrap();
    assert_close("rope_neox", &cuda_read(&g, &dev_x), &want);
}

/// The RoPE base is a parameter, not a constant. A real Qwen3 GGUF sets
/// `qwen3.rope.freq_base = 1e6`, so the kernel has to honour whatever base it
/// is handed. This compares two bases against the CPU reference.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn rope_honours_the_base_it_is_given() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let (heads, head_dim, rope_dim) = (2usize, 64usize, 64usize);
    let x = random_f32(heads * head_dim, 82);

    for base in [10000.0f32, 1_000_000.0f32] {
        let p = RopeParams {
            heads,
            head_dim,
            rope_dim,
            pos: 5,
            base,
            freq_scale: 1.0,
            mscale: 1.0,
        };
        let mut want_buf = cpu_f32(&c, &x);
        c.rope_neox(&mut want_buf, p).unwrap();
        let want = cpu_read(&c, &want_buf);

        let mut dev_x = g.upload_bytes(&f32_bytes(&x)).unwrap();
        g.rope_neox(&mut dev_x, p).unwrap();
        assert_close(&format!("rope base {base}"), &cuda_read(&g, &dev_x), &want);
    }
}

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn elementwise_ops_match_the_cpu_reference() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let len = 777usize;
    let a = random_f32(len, 91);
    let b = random_f32(len, 92);

    let mut want_add = c.alloc(len * 4).unwrap();
    c.add(&cpu_f32(&c, &a), &cpu_f32(&c, &b), len, &mut want_add).unwrap();
    let mut want_silu = c.alloc(len * 4).unwrap();
    c.silu_mul(&cpu_f32(&c, &a), &cpu_f32(&c, &b), len, &mut want_silu).unwrap();
    let mut want_soft = cpu_f32(&c, &a);
    c.softmax_inplace(&mut want_soft, len).unwrap();

    let dev_a = g.upload_bytes(&f32_bytes(&a)).unwrap();
    let dev_b = g.upload_bytes(&f32_bytes(&b)).unwrap();
    let mut dev_add = g.alloc_bytes(len * 4).unwrap();
    g.add(&dev_a, &dev_b, len, &mut dev_add).unwrap();
    let mut dev_silu = g.alloc_bytes(len * 4).unwrap();
    g.silu_mul(&dev_a, &dev_b, len, &mut dev_silu).unwrap();
    let mut dev_soft = g.upload_bytes(&f32_bytes(&a)).unwrap();
    g.softmax_inplace(&mut dev_soft, len).unwrap();

    assert_close("add", &cuda_read(&g, &dev_add), &cpu_read(&c, &want_add));
    assert_close("silu_mul", &cuda_read(&g, &dev_silu), &cpu_read(&c, &want_silu));
    assert_close("softmax", &cuda_read(&g, &dev_soft), &cpu_read(&c, &want_soft));
}

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn attention_over_three_written_positions_matches_the_cpu_reference() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let (q_heads, kv_heads, head_dim, ctx) = (4usize, 2usize, 16usize, 8usize);
    let kv_dim = kv_heads * head_dim;
    let q_dim = q_heads * head_dim;

    let mut cpu_k = c.alloc(ctx * kv_dim * 2).unwrap();
    let mut cpu_v = c.alloc(ctx * kv_dim * 2).unwrap();
    let mut dev_k = g.alloc_bytes(ctx * kv_dim * 2).unwrap();
    let mut dev_v = g.alloc_bytes(ctx * kv_dim * 2).unwrap();

    for pos in 0..3usize {
        let k = random_f32(kv_dim, 100 + pos as u64);
        let v = random_f32(kv_dim, 200 + pos as u64);
        c.kv_write(
            &mut cpu_k,
            &mut cpu_v,
            &cpu_f32(&c, &k),
            &cpu_f32(&c, &v),
            kv_heads,
            head_dim,
            head_dim,
            pos,
        )
        .unwrap();
        g.kv_write(
            &mut dev_k,
            &mut dev_v,
            &g.upload_bytes(&f32_bytes(&k)).unwrap(),
            &g.upload_bytes(&f32_bytes(&v)).unwrap(),
            kv_heads,
            head_dim,
            head_dim,
            pos,
        )
        .unwrap();
    }

    let q = random_f32(q_dim, 300);
    let mut want = c.alloc(q_dim * 4).unwrap();
    c.attention_decode(
        &cpu_f32(&c, &q),
        &cpu_k,
        &cpu_v,
        KvDType::F16,
        q_heads,
        kv_heads,
        head_dim,
        2,
        &mut want,
    )
    .unwrap();

    let mut got = g.alloc_bytes(q_dim * 4).unwrap();
    g.attention_decode(
        &g.upload_bytes(&f32_bytes(&q)).unwrap(),
        &dev_k,
        &dev_v,
        KvDType::F16,
        q_heads,
        kv_heads,
        head_dim,
        2,
        &mut got,
    )
    .unwrap();

    assert_close("attention_decode", &cuda_read(&g, &got), &cpu_read(&c, &want));
}

/// The same attention over a history longer than one block of threads, so the
/// strided score loop and the shared-memory max and sum reductions run over
/// more positions than the block has threads.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn attention_over_a_long_history_matches_the_cpu_reference() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let (q_heads, kv_heads, head_dim, ctx) = (16usize, 8usize, 128usize, 300usize);
    let kv_dim = kv_heads * head_dim;
    let q_dim = q_heads * head_dim;

    let mut cpu_k = c.alloc(ctx * kv_dim * 2).unwrap();
    let mut cpu_v = c.alloc(ctx * kv_dim * 2).unwrap();
    let mut dev_k = g.alloc_bytes(ctx * kv_dim * 2).unwrap();
    let mut dev_v = g.alloc_bytes(ctx * kv_dim * 2).unwrap();

    for pos in 0..ctx {
        let k = random_f32(kv_dim, 1000 + pos as u64);
        let v = random_f32(kv_dim, 2000 + pos as u64);
        c.kv_write(
            &mut cpu_k,
            &mut cpu_v,
            &cpu_f32(&c, &k),
            &cpu_f32(&c, &v),
            kv_heads,
            head_dim,
            head_dim,
            pos,
        )
        .unwrap();
        g.kv_write(
            &mut dev_k,
            &mut dev_v,
            &g.upload_bytes(&f32_bytes(&k)).unwrap(),
            &g.upload_bytes(&f32_bytes(&v)).unwrap(),
            kv_heads,
            head_dim,
            head_dim,
            pos,
        )
        .unwrap();
    }

    let q = random_f32(q_dim, 3000);
    let mut want = c.alloc(q_dim * 4).unwrap();
    c.attention_decode(
        &cpu_f32(&c, &q),
        &cpu_k,
        &cpu_v,
        KvDType::F16,
        q_heads,
        kv_heads,
        head_dim,
        ctx - 1,
        &mut want,
    )
    .unwrap();

    let mut got = g.alloc_bytes(q_dim * 4).unwrap();
    g.attention_decode(
        &g.upload_bytes(&f32_bytes(&q)).unwrap(),
        &dev_k,
        &dev_v,
        KvDType::F16,
        q_heads,
        kv_heads,
        head_dim,
        ctx - 1,
        &mut got,
    )
    .unwrap();

    assert_close(
        "attention_decode long history",
        &cuda_read(&g, &got),
        &cpu_read(&c, &want),
    );
}

/// The same history answers the same thing every time.
///
/// The kernel takes the largest score over every position and then writes the
/// exponential of a score in place, so a thread that has finished reading can
/// write a score another thread has not read yet, and that thread takes the
/// largest of a list that already holds exponentials. A barrier between the two
/// is what makes the answer of a head independent of the order the threads ran
/// in, and without it a history of more than 128 positions was answered
/// differently from one run to the next.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn the_same_history_answers_the_same_thing_every_time() {
    let g = CudaBackend::new().unwrap();
    let (q_heads, kv_heads, head_dim, ctx) = (16usize, 8usize, 128usize, 320usize);
    let kv_dim = kv_heads * head_dim;
    let q_dim = q_heads * head_dim;

    let mut dev_k = g.alloc_bytes(ctx * kv_dim * 2).unwrap();
    let mut dev_v = g.alloc_bytes(ctx * kv_dim * 2).unwrap();
    for pos in 0..ctx {
        let k = random_f32(kv_dim, 4000 + pos as u64);
        let v = random_f32(kv_dim, 5000 + pos as u64);
        g.kv_write(
            &mut dev_k,
            &mut dev_v,
            &g.upload_bytes(&f32_bytes(&k)).unwrap(),
            &g.upload_bytes(&f32_bytes(&v)).unwrap(),
            kv_heads,
            head_dim,
            head_dim,
            pos,
        )
        .unwrap();
    }

    let q = g
        .upload_bytes(&f32_bytes(&random_f32(q_dim, 6000)))
        .unwrap();
    let mut got = g.alloc_bytes(q_dim * 4).unwrap();
    for pos in [0usize, 63, 127, 128, 129, 200, 255, 256, 300] {
        g.attention_decode(
            &q,
            &dev_k,
            &dev_v,
            KvDType::F16,
            q_heads,
            kv_heads,
            head_dim,
            pos,
            &mut got,
        )
        .unwrap();
        let first = cuda_read(&g, &got);
        for run in 1..40 {
            g.attention_decode(
                &q,
                &dev_k,
                &dev_v,
                KvDType::F16,
                q_heads,
                kv_heads,
                head_dim,
                pos,
                &mut got,
            )
            .unwrap();
            let again = cuda_read(&g, &got);
            assert_eq!(
                again,
                first,
                "a history of {} positions: run {run} answered differently from the first",
                pos + 1
            );
        }
    }
}

/// The KV cache is f16, so both backends round the key and value vectors the
/// same way before the attention sees them. The cache bytes themselves must be
/// identical, not merely close.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn kv_cache_write_is_byte_identical_to_the_cpu_reference() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let (kv_heads, head_dim, ctx) = (2usize, 8usize, 4usize);
    let kv_dim = kv_heads * head_dim;

    let mut cpu_k = c.alloc(ctx * kv_dim * 2).unwrap();
    let mut cpu_v = c.alloc(ctx * kv_dim * 2).unwrap();
    let mut dev_k = g.alloc_bytes(ctx * kv_dim * 2).unwrap();
    let mut dev_v = g.alloc_bytes(ctx * kv_dim * 2).unwrap();

    for pos in 0..ctx {
        let k = random_f32(kv_dim, 500 + pos as u64);
        let v = random_f32(kv_dim, 600 + pos as u64);
        c.kv_write(
            &mut cpu_k,
            &mut cpu_v,
            &cpu_f32(&c, &k),
            &cpu_f32(&c, &v),
            kv_heads,
            head_dim,
            head_dim,
            pos,
        )
        .unwrap();
        g.kv_write(
            &mut dev_k,
            &mut dev_v,
            &g.upload_bytes(&f32_bytes(&k)).unwrap(),
            &g.upload_bytes(&f32_bytes(&v)).unwrap(),
            kv_heads,
            head_dim,
            head_dim,
            pos,
        )
        .unwrap();
    }

    assert_eq!(cuda_bytes(&g, &dev_k), cpu_bytes(&c, &cpu_k), "k cache");
    assert_eq!(cuda_bytes(&g, &dev_v), cpu_bytes(&c, &cpu_v), "v cache");
}

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn gather_row_matches_the_cpu_reference_for_every_type() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let (rows, cols) = (9usize, 512usize);
    let row = 5usize;

    let cases: Vec<(GgmlType, Vec<u8>)> = vec![
        (
            GgmlType::F32,
            random_f32(rows * cols, 401)
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        ),
        (
            GgmlType::F16,
            random_f32(rows * cols, 402)
                .iter()
                .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
                .collect(),
        ),
        (GgmlType::Q4K, random_blocks(144, rows * cols / 256, &[0, 2], 403)),
        (GgmlType::Q6K, random_blocks(210, rows * cols / 256, &[208], 404)),
        (GgmlType::Iq4Xs, random_blocks(136, rows * cols / 256, &[0], 405)),
        (GgmlType::Q4_0, random_blocks(18, rows * cols / 32, &[0], 421)),
        (GgmlType::Q4_1, random_blocks(20, rows * cols / 32, &[0, 2], 422)),
        (GgmlType::Q5_0, random_blocks(22, rows * cols / 32, &[0], 423)),
        (GgmlType::Q5_1, random_blocks(24, rows * cols / 32, &[0, 2], 424)),
        (GgmlType::Q8_0, random_blocks(34, rows * cols / 32, &[0], 425)),
        (GgmlType::Iq4Nl, random_blocks(18, rows * cols / 32, &[0], 426)),
        (GgmlType::Q2K, random_blocks(84, rows * cols / 256, &[80, 82], 427)),
        (GgmlType::Q3K, random_blocks(110, rows * cols / 256, &[108], 428)),
        (GgmlType::Q5K, random_blocks(176, rows * cols / 256, &[0, 2], 429)),
        (GgmlType::Iq3Xxs, random_blocks(98, rows * cols / 256, &[0], 431)),
        (GgmlType::Iq3S, random_blocks(110, rows * cols / 256, &[0], 432)),
        (GgmlType::Bf16, random_bf16(rows * cols, 430)),
    ];

    for (ty, bytes) in cases {
        let mut cpu_table = c.alloc(bytes.len()).unwrap();
        c.upload(&mut cpu_table, &bytes).unwrap();
        let mut want = c.alloc(cols * 4).unwrap();
        c.gather_row(ty, &cpu_table, rows, cols, row, &mut want).unwrap();

        let dev_table = g.upload_bytes(&bytes).unwrap();
        let mut got = g.alloc_bytes(cols * 4).unwrap();
        g.gather_row(ty, &dev_table, rows, cols, row, &mut got).unwrap();

        assert_close(
            &format!("gather_row {ty:?}"),
            &cuda_read(&g, &got),
            &cpu_read(&c, &want),
        );
    }
}

/// A gather is a copy or a decode, never an arithmetic expression, so the
/// device and the host must agree bit for bit. The quantized cases are the
/// interesting ones: they prove that the shared device accessors in
/// quant_device.cuh still decode exactly like the CPU dequantizer.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn gather_row_is_bit_identical_to_the_cpu_reference() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let (rows, cols) = (4usize, 256usize);
    let row = 2usize;

    let cases: Vec<(GgmlType, Vec<u8>)> = vec![
        (
            GgmlType::F32,
            random_f32(rows * cols, 411)
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        ),
        (
            GgmlType::F16,
            random_f32(rows * cols, 412)
                .iter()
                .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
                .collect(),
        ),
        (GgmlType::Q4K, random_blocks(144, rows, &[0, 2], 413)),
        (GgmlType::Q6K, random_blocks(210, rows, &[208], 414)),
        (GgmlType::Iq4Xs, random_blocks(136, rows, &[0], 415)),
        (GgmlType::Q4_0, random_blocks(18, rows * cols / 32, &[0], 441)),
        (GgmlType::Q4_1, random_blocks(20, rows * cols / 32, &[0, 2], 442)),
        (GgmlType::Q5_0, random_blocks(22, rows * cols / 32, &[0], 443)),
        (GgmlType::Q5_1, random_blocks(24, rows * cols / 32, &[0, 2], 444)),
        (GgmlType::Q8_0, random_blocks(34, rows * cols / 32, &[0], 445)),
        (GgmlType::Iq4Nl, random_blocks(18, rows * cols / 32, &[0], 446)),
        (GgmlType::Q2K, random_blocks(84, rows, &[80, 82], 447)),
        (GgmlType::Q3K, random_blocks(110, rows, &[108], 448)),
        (GgmlType::Q5K, random_blocks(176, rows, &[0, 2], 449)),
        (GgmlType::Iq3Xxs, random_blocks(98, rows, &[0], 451)),
        (GgmlType::Iq3S, random_blocks(110, rows, &[0], 452)),
        (GgmlType::Bf16, random_bf16(rows * cols, 450)),
    ];

    for (ty, bytes) in cases {
        let mut cpu_table = c.alloc(bytes.len()).unwrap();
        c.upload(&mut cpu_table, &bytes).unwrap();
        let mut want = c.alloc(cols * 4).unwrap();
        c.gather_row(ty, &cpu_table, rows, cols, row, &mut want).unwrap();

        let dev_table = g.upload_bytes(&bytes).unwrap();
        let mut got = g.alloc_bytes(cols * 4).unwrap();
        g.gather_row(ty, &dev_table, rows, cols, row, &mut got).unwrap();

        let want = cpu_read(&c, &want);
        let got = cuda_read(&g, &got);
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "gather_row {ty:?} element {i}: got {g}, want {w}"
            );
        }
    }
}

/// An f32 add is exactly rounded on both sides, so it must be bit identical.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn add_is_bit_identical_to_the_cpu_reference() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let len = 1024usize;
    let a = random_f32(len, 421);
    let b = random_f32(len, 422);

    let mut want = c.alloc(len * 4).unwrap();
    c.add(&cpu_f32(&c, &a), &cpu_f32(&c, &b), len, &mut want).unwrap();

    let dev_a = g.upload_bytes(&f32_bytes(&a)).unwrap();
    let dev_b = g.upload_bytes(&f32_bytes(&b)).unwrap();
    let mut got = g.alloc_bytes(len * 4).unwrap();
    g.add(&dev_a, &dev_b, len, &mut got).unwrap();

    let want = cpu_read(&c, &want);
    let got = cuda_read(&g, &got);
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "add element {i}: got {g}, want {w}");
    }
}

/// Every kernel has to refuse a short buffer instead of reading past the end
/// of the allocation on the device. The CPU reference already returns
/// `KernelError::BadSize` for these; the CUDA path has to agree.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn ops_refuse_buffers_that_are_too_small() {
    let g = CudaBackend::new().unwrap();
    let len = 64usize;

    let short = g.upload_bytes(&f32_bytes(&random_f32(len - 1, 501))).unwrap();
    let full = g.upload_bytes(&f32_bytes(&random_f32(len, 502))).unwrap();
    let mut out = g.alloc_bytes(len * 4).unwrap();
    let mut short_out = g.alloc_bytes((len - 1) * 4).unwrap();

    // rmsnorm
    match g.rmsnorm(&short, &full, len, 1e-6, &mut out) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a short rmsnorm x, got {other:?}"),
    }
    match g.rmsnorm(&full, &short, len, 1e-6, &mut out) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a short rmsnorm weight, got {other:?}"),
    }
    match g.rmsnorm(&full, &full, len, 1e-6, &mut short_out) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a short rmsnorm out, got {other:?}"),
    }

    // rmsnorm_heads
    let mut heads_x = g.upload_bytes(&f32_bytes(&random_f32(4 * 16 - 1, 503))).unwrap();
    match g.rmsnorm_heads(&mut heads_x, &full, 4, 16, 1e-6) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a short rmsnorm_heads x, got {other:?}"),
    }

    // rope_neox and rope_norm
    let short_rope = RopeParams {
        heads: 4,
        head_dim: 16,
        rope_dim: 16,
        pos: 3,
        base: 10000.0,
        freq_scale: 1.0,
        mscale: 1.0,
    };
    let mut rope_x = g.upload_bytes(&f32_bytes(&random_f32(4 * 16 - 1, 504))).unwrap();
    match g.rope_neox(&mut rope_x, short_rope) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a short rope x, got {other:?}"),
    }
    let mut rope_x = g.upload_bytes(&f32_bytes(&random_f32(4 * 16 - 1, 506))).unwrap();
    match g.rope_norm(&mut rope_x, short_rope) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a short rope x, got {other:?}"),
    }

    // softmax_inplace
    let mut soft = g.upload_bytes(&f32_bytes(&random_f32(len - 1, 505))).unwrap();
    match g.softmax_inplace(&mut soft, len) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a short softmax x, got {other:?}"),
    }

    // silu_mul
    match g.silu_mul(&full, &short, len, &mut out) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a short silu up, got {other:?}"),
    }

    // add
    match g.add(&full, &short, len, &mut out) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a short add b, got {other:?}"),
    }

    // gather_row
    let table = g.upload_bytes(&f32_bytes(&random_f32(4 * 16, 506))).unwrap();
    let mut short_gather_out = g.alloc_bytes(16 * 4 - 4).unwrap();
    match g.gather_row(GgmlType::F32, &table, 4, 16, 1, &mut short_gather_out) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a short gather out, got {other:?}"),
    }
    let short_table = g.upload_bytes(&f32_bytes(&random_f32(4 * 16 - 1, 507))).unwrap();
    match g.gather_row(GgmlType::F32, &short_table, 4, 16, 1, &mut out) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a short gather table, got {other:?}"),
    }

    // kv_write
    let mut k_cache = g.alloc_bytes(16 * 4).unwrap();
    let mut v_cache = g.alloc_bytes(16 * 4).unwrap();
    match g.kv_write(
        &mut k_cache,
        &mut v_cache,
        &full,
        &full,
        2,
        16,
        16,
        3,
    ) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a short kv cache, got {other:?}"),
    }
}

/// The attention kernel keeps one score per context position in shared memory.
/// A context that does not fit must be refused with a clear message, not
/// launched and left to fail inside the driver.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn attention_refuses_a_context_larger_than_the_shared_memory_cap() {
    let g = CudaBackend::new().unwrap();
    let q = g.upload_bytes(&f32_bytes(&[1.0f32, 2.0])).unwrap();
    let k = g.alloc_bytes(4096).unwrap();
    let v = g.alloc_bytes(4096).unwrap();
    let mut out = g.alloc_bytes(8).unwrap();

    let err = g
        .attention_decode(&q, &k, &v, KvDType::F16, 1, 1, 2, 20_000, &mut out)
        .unwrap_err();
    match err {
        KernelError::Backend(msg) => assert!(
            msg.contains("12288"),
            "the error should name the context cap, got {msg}"
        ),
        other => panic!("expected a Backend error for an oversized context, got {other:?}"),
    }
}

/// The attention kernel needs the whole KV history it is told to read. A short
/// cache must be refused; the CPU reference still panics on this, the CUDA
/// path does not.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn attention_refuses_a_short_kv_cache() {
    let g = CudaBackend::new().unwrap();
    let q = g.upload_bytes(&f32_bytes(&[1.0f32, 2.0])).unwrap();
    // Three positions of one head of two values need 3 * 1 * 2 * 2 = 12 bytes.
    let k = g.alloc_bytes(8).unwrap();
    let v = g.alloc_bytes(12).unwrap();
    let mut out = g.alloc_bytes(8).unwrap();

    match g.attention_decode(&q, &k, &v, KvDType::F16, 1, 1, 2, 2, &mut out) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a short KV cache, got {other:?}"),
    }
}

/// Slice 1 keeps the KV cache in f16 only.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn attention_refuses_an_f32_kv_cache() {
    let g = CudaBackend::new().unwrap();
    let q = g.upload_bytes(&f32_bytes(&[1.0f32, 2.0])).unwrap();
    let k = g.alloc_bytes(64).unwrap();
    let v = g.alloc_bytes(64).unwrap();
    let mut out = g.alloc_bytes(8).unwrap();

    match g.attention_decode(&q, &k, &v, KvDType::F32, 1, 1, 2, 2, &mut out) {
        Err(KernelError::Backend(_)) => {}
        other => panic!("expected a Backend error for an f32 KV cache, got {other:?}"),
    }
}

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
