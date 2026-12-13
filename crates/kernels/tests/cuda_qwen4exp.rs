//! The qwen4exp operations on the CUDA backend.
//!
//! Every test here runs the same inputs through the device and through the
//! CPU reference, and compares the two, so a test that passes says the
//! device does what the host does. The CPU reference is the oracle: it is the
//! implementation the trait documents.
//!
//! The tests need an NVIDIA GPU and the NVIDIA driver, so they are ignored
//! by default and run with `cargo test -p kernels -- --ignored`.

use kernels::{Backend, CpuBuf, CpuRefBackend, CudaBackend, KernelError, RopeParams};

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

fn cuda_read(g: &CudaBackend, buf: &kernels::CudaBuf) -> Vec<f32> {
    g.sync_stream().unwrap();
    let mut out = vec![0u8; buf.len()];
    g.download_bytes(buf, &mut out).unwrap();
    read_f32(&out)
}

fn assert_close(label: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        let tol = 1e-3 * w.abs().max(1.0);
        assert!((g - w).abs() <= tol, "{label}[{i}]: got {g}, want {w}, tol {tol}");
    }
}

/// A refusal is a refusal: the device must not read past the end of an
/// allocation, and it must refuse the shapes the host reference refuses.
fn refuses(label: &str, result: Result<(), KernelError>) {
    match result {
        Err(KernelError::BadSize { .. }) | Err(KernelError::Backend(_)) => {}
        other => panic!("{label}: expected a refusal, got {other:?}"),
    }
}

/// The norm of a window on the card: every row of it is the row on its own, to
/// the last bit, in one launch.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn rmsnorm_grouped_rows_matches_the_rows_on_their_own() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let (rows, groups, len) = (4usize, 3usize, 200usize);
    let one = groups * len;
    let x = random_f32(rows * one, 2101);
    let w = random_f32(one, 2102);

    let mut want = c.alloc(rows * one * 4).unwrap();
    c.rmsnorm_grouped_rows(
        &cpu_f32(&c, &x),
        &cpu_f32(&c, &w),
        groups,
        len,
        rows,
        1e-6,
        &mut want,
    )
    .unwrap();

    let mut got = g.alloc_bytes(rows * one * 4).unwrap();
    g.reset_stats();
    g.rmsnorm_grouped_rows(
        &g.upload_bytes(&f32_bytes(&x)).unwrap(),
        &g.upload_bytes(&f32_bytes(&w)).unwrap(),
        groups,
        len,
        rows,
        1e-6,
        &mut got,
    )
    .unwrap();
    g.sync_stream().unwrap();
    assert_close(
        "rmsnorm_grouped_rows",
        &cuda_read(&g, &got),
        &cpu_read(&c, &want),
    );

    let names = g
        .launch_histogram()
        .expect("the card backend counts its launches by name");
    let launches: u64 = names.iter().map(|(_, count)| *count).sum();
    assert_eq!(launches, 1, "the norm of a window is one launch: {names:?}");

    // A row of the window is that row on its own, to the last bit.
    let whole = cuda_read(&g, &got);
    for t in 0..rows {
        let mut alone = g.alloc_bytes(one * 4).unwrap();
        g.rmsnorm_grouped(
            &g.upload_bytes(&f32_bytes(&x[t * one..(t + 1) * one]))
                .unwrap(),
            &g.upload_bytes(&f32_bytes(&w)).unwrap(),
            groups,
            len,
            1e-6,
            &mut alone,
        )
        .unwrap();
        assert_eq!(
            &whole[t * one..(t + 1) * one],
            &cuda_read(&g, &alone)[..],
            "row {t} of the window is that row on its own"
        );
    }

    refuses(
        "rmsnorm_grouped_rows of a window it does not hold",
        g.rmsnorm_grouped_rows(
            &g.upload_bytes(&f32_bytes(&x[..one])).unwrap(),
            &g.upload_bytes(&f32_bytes(&w)).unwrap(),
            groups,
            len,
            rows,
            1e-6,
            &mut g.alloc_bytes(one * 4).unwrap(),
        ),
    );
}

/// The split of the merged projection of a window on the card: every row of it
/// is the row on its own, to the last bit, in one launch.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn mix_split_silu_rows_matches_the_rows_on_their_own() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let (rows, low_rank, streams) = (4usize, 256usize, 3usize);
    let width = low_rank + streams;
    let merged = random_f32(rows * width, 2201);

    let mut want_low = c.alloc(rows * low_rank * 4).unwrap();
    let mut want_inject = c.alloc(rows * streams * 4).unwrap();
    c.mix_split_silu_rows(
        &cpu_f32(&c, &merged),
        0.25,
        low_rank,
        streams,
        rows,
        &mut want_low,
        &mut want_inject,
    )
    .unwrap();

    let mut got_low = g.alloc_bytes(rows * low_rank * 4).unwrap();
    let mut got_inject = g.alloc_bytes(rows * streams * 4).unwrap();
    g.reset_stats();
    g.mix_split_silu_rows(
        &g.upload_bytes(&f32_bytes(&merged)).unwrap(),
        0.25,
        low_rank,
        streams,
        rows,
        &mut got_low,
        &mut got_inject,
    )
    .unwrap();
    g.sync_stream().unwrap();
    assert_close(
        "mix_split_silu_rows low",
        &cuda_read(&g, &got_low),
        &cpu_read(&c, &want_low),
    );
    assert_close(
        "mix_split_silu_rows inject",
        &cuda_read(&g, &got_inject),
        &cpu_read(&c, &want_inject),
    );

    let names = g
        .launch_histogram()
        .expect("the card backend counts its launches by name");
    let launches: u64 = names.iter().map(|(_, count)| *count).sum();
    assert_eq!(
        launches, 1,
        "the split of a window is one launch: {names:?}"
    );

    let whole_low = cuda_read(&g, &got_low);
    let whole_inject = cuda_read(&g, &got_inject);
    for t in 0..rows {
        let mut alone_low = g.alloc_bytes(low_rank * 4).unwrap();
        let mut alone_inject = g.alloc_bytes(streams * 4).unwrap();
        g.mix_split_silu(
            &g.upload_bytes(&f32_bytes(&merged[t * width..(t + 1) * width]))
                .unwrap(),
            0.25,
            low_rank,
            streams,
            &mut alone_low,
            &mut alone_inject,
        )
        .unwrap();
        assert_eq!(
            &whole_low[t * low_rank..(t + 1) * low_rank],
            &cuda_read(&g, &alone_low)[..],
            "row {t} of the low-rank half is that row on its own"
        );
        assert_eq!(
            &whole_inject[t * streams..(t + 1) * streams],
            &cuda_read(&g, &alone_inject)[..],
            "row {t} of the injection half is that row on its own"
        );
    }

    refuses(
        "mix_split_silu_rows of a window it does not hold",
        g.mix_split_silu_rows(
            &g.upload_bytes(&f32_bytes(&merged[..width])).unwrap(),
            0.25,
            low_rank,
            streams,
            rows,
            &mut g.alloc_bytes(low_rank * 4).unwrap(),
            &mut g.alloc_bytes(streams * 4).unwrap(),
        ),
    );
}

/// The gate and the mean of a window on the card: every row of it is the row on
/// its own, to the last bit, in one launch.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn mix_gate_mean_rows_matches_the_rows_on_their_own() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let (rows, streams, len) = (4usize, 4usize, 300usize);
    let one = streams * len;
    let normed = random_f32(rows * one, 2301);
    let gate = random_f32(rows * one, 2302);

    let mut want = c.alloc(rows * len * 4).unwrap();
    c.mix_gate_mean_rows(
        &cpu_f32(&c, &normed),
        &cpu_f32(&c, &gate),
        streams,
        len,
        rows,
        &mut want,
    )
    .unwrap();

    let mut got = g.alloc_bytes(rows * len * 4).unwrap();
    g.reset_stats();
    g.mix_gate_mean_rows(
        &g.upload_bytes(&f32_bytes(&normed)).unwrap(),
        &g.upload_bytes(&f32_bytes(&gate)).unwrap(),
        streams,
        len,
        rows,
        &mut got,
    )
    .unwrap();
    g.sync_stream().unwrap();
    assert_close(
        "mix_gate_mean_rows",
        &cuda_read(&g, &got),
        &cpu_read(&c, &want),
    );

    let names = g
        .launch_histogram()
        .expect("the card backend counts its launches by name");
    let launches: u64 = names.iter().map(|(_, count)| *count).sum();
    assert_eq!(
        launches, 1,
        "the gate and the mean of a window is one launch: {names:?}"
    );

    let whole = cuda_read(&g, &got);
    for t in 0..rows {
        let mut alone = g.alloc_bytes(len * 4).unwrap();
        g.mix_gate_mean(
            &g.upload_bytes(&f32_bytes(&normed[t * one..(t + 1) * one]))
                .unwrap(),
            &g.upload_bytes(&f32_bytes(&gate[t * one..(t + 1) * one]))
                .unwrap(),
            streams,
            len,
            &mut alone,
        )
        .unwrap();
        assert_eq!(
            &whole[t * len..(t + 1) * len],
            &cuda_read(&g, &alone)[..],
            "row {t} of the window is that row on its own"
        );
    }

    refuses(
        "mix_gate_mean_rows of a window it does not hold",
        g.mix_gate_mean_rows(
            &g.upload_bytes(&f32_bytes(&normed[..one])).unwrap(),
            &g.upload_bytes(&f32_bytes(&gate[..one])).unwrap(),
            streams,
            len,
            rows,
            &mut g.alloc_bytes(len * 4).unwrap(),
        ),
    );
}

/// A hyper-connection normalises every stream on its own, so a stream that
/// is large and a stream that is small come out of it with the same root
/// mean square.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn rmsnorm_grouped_matches_the_cpu_reference() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();

    // Two groups of three: the first is ten times the second.
    let x = vec![10.0f32, 20.0, 30.0, 1.0, 2.0, 3.0];
    let w = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut want = c.alloc(x.len() * 4).unwrap();
    c.rmsnorm_grouped(&cpu_f32(&c, &x), &cpu_f32(&c, &w), 2, 3, 0.0, &mut want)
        .unwrap();
    let mut got = g.alloc_bytes(x.len() * 4).unwrap();
    g.rmsnorm_grouped(
        &g.upload_bytes(&f32_bytes(&x)).unwrap(),
        &g.upload_bytes(&f32_bytes(&w)).unwrap(),
        2,
        3,
        0.0,
        &mut got,
    )
    .unwrap();
    assert_close("rmsnorm_grouped small", &cuda_read(&g, &got), &cpu_read(&c, &want));

    // A group wider than one block of threads, so the reduction inside a
    // group runs over more elements than the block has threads.
    let (groups, group_len) = (3usize, 300usize);
    let x = random_f32(groups * group_len, 1101);
    let w = random_f32(groups * group_len, 1102);
    let mut want = c.alloc(groups * group_len * 4).unwrap();
    c.rmsnorm_grouped(
        &cpu_f32(&c, &x),
        &cpu_f32(&c, &w),
        groups,
        group_len,
        1e-6,
        &mut want,
    )
    .unwrap();
    let mut got = g.alloc_bytes(groups * group_len * 4).unwrap();
    g.rmsnorm_grouped(
        &g.upload_bytes(&f32_bytes(&x)).unwrap(),
        &g.upload_bytes(&f32_bytes(&w)).unwrap(),
        groups,
        group_len,
        1e-6,
        &mut got,
    )
    .unwrap();
    assert_close(
        "rmsnorm_grouped wide",
        &cuda_read(&g, &got),
        &cpu_read(&c, &want),
    );
}

/// The gate of a hyper-connection mixer and of a gated delta net is the
/// sigmoid of a projection, not the silu of one.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn sigmoid_mul_matches_the_cpu_reference() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let len = 777usize;
    let x = random_f32(len, 1201);
    let y = random_f32(len, 1202);

    let mut want = c.alloc(len * 4).unwrap();
    c.sigmoid_mul(&cpu_f32(&c, &x), &cpu_f32(&c, &y), len, &mut want)
        .unwrap();
    let mut got = g.alloc_bytes(len * 4).unwrap();
    g.sigmoid_mul(
        &g.upload_bytes(&f32_bytes(&x)).unwrap(),
        &g.upload_bytes(&f32_bytes(&y)).unwrap(),
        len,
        &mut got,
    )
    .unwrap();
    assert_close("sigmoid_mul", &cuda_read(&g, &got), &cpu_read(&c, &want));
}

/// The low-rank projection of a hyper-connection mixer goes through a plain
/// silu.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn silu_matches_the_cpu_reference() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let len = 777usize;
    let x = random_f32(len, 1301);

    let mut want = c.alloc(len * 4).unwrap();
    c.silu(&cpu_f32(&c, &x), len, &mut want).unwrap();
    let mut got = g.alloc_bytes(len * 4).unwrap();
    g.silu(&g.upload_bytes(&f32_bytes(&x)).unwrap(), len, &mut got)
        .unwrap();
    assert_close("silu", &cuda_read(&g, &got), &cpu_read(&c, &want));
}

/// The injection weights of a hyper-connection are turned into scatter
/// weights centred on one.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn sigmoid_matches_the_cpu_reference() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let len = 777usize;
    let x = random_f32(len, 1401);

    let mut want = c.alloc(len * 4).unwrap();
    c.sigmoid(&cpu_f32(&c, &x), len, &mut want).unwrap();
    let mut got = g.alloc_bytes(len * 4).unwrap();
    g.sigmoid(&g.upload_bytes(&f32_bytes(&x)).unwrap(), len, &mut got)
        .unwrap();
    assert_close("sigmoid", &cuda_read(&g, &got), &cpu_read(&c, &want));
}

/// The mixed stream of a hyper-connection is the mean of the gated streams.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn stream_mean_matches_the_cpu_reference() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let (streams, stream_len) = (3usize, 256usize);
    let x = random_f32(streams * stream_len, 1501);

    let mut want = c.alloc(stream_len * 4).unwrap();
    c.stream_mean(&cpu_f32(&c, &x), streams, stream_len, &mut want)
        .unwrap();
    let mut got = g.alloc_bytes(stream_len * 4).unwrap();
    g.stream_mean(
        &g.upload_bytes(&f32_bytes(&x)).unwrap(),
        streams,
        stream_len,
        &mut got,
    )
    .unwrap();
    assert_close("stream_mean", &cuda_read(&g, &got), &cpu_read(&c, &want));
}

/// The combine of a hyper-connection adds the block output to every stream,
/// each scaled by its own weight.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn stream_axpy_matches_the_cpu_reference() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let (streams, stream_len) = (3usize, 200usize);
    let residual = random_f32(streams * stream_len, 1601);
    let block = random_f32(stream_len, 1602);
    let w = random_f32(streams, 1603);

    let mut want = cpu_f32(&c, &residual);
    c.stream_axpy(
        &mut want,
        &cpu_f32(&c, &block),
        &cpu_f32(&c, &w),
        streams,
        stream_len,
    )
    .unwrap();
    let mut got = g.upload_bytes(&f32_bytes(&residual)).unwrap();
    g.stream_axpy(
        &mut got,
        &g.upload_bytes(&f32_bytes(&block)).unwrap(),
        &g.upload_bytes(&f32_bytes(&w)).unwrap(),
        streams,
        stream_len,
    )
    .unwrap();
    assert_close("stream_axpy", &cuda_read(&g, &got), &cpu_read(&c, &want));
}

/// The scatter of a whole window on the card: every row of it is the row
/// scattered on its own, to the last bit, in one launch.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn stream_axpy_rows_matches_the_rows_on_their_own() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let (rows, streams, stream_len) = (4usize, 3usize, 200usize);
    let residual = random_f32(rows * streams * stream_len, 1701);
    let block = random_f32(rows * stream_len, 1702);
    let w = random_f32(rows * streams, 1703);

    let mut want = cpu_f32(&c, &residual);
    c.stream_axpy_rows(
        &mut want,
        &cpu_f32(&c, &block),
        &cpu_f32(&c, &w),
        rows,
        streams,
        stream_len,
    )
    .unwrap();

    let mut got = g.upload_bytes(&f32_bytes(&residual)).unwrap();
    g.reset_stats();
    g.stream_axpy_rows(
        &mut got,
        &g.upload_bytes(&f32_bytes(&block)).unwrap(),
        &g.upload_bytes(&f32_bytes(&w)).unwrap(),
        rows,
        streams,
        stream_len,
    )
    .unwrap();
    g.sync_stream().unwrap();
    assert_close(
        "stream_axpy_rows",
        &cuda_read(&g, &got),
        &cpu_read(&c, &want),
    );

    let names = g
        .launch_histogram()
        .expect("the card backend counts its launches by name");
    let launches: u64 = names.iter().map(|(_, count)| *count).sum();
    assert_eq!(
        launches, 1,
        "the scatter of a window is one launch: {names:?}"
    );

    // A row of the window is that row scattered alone, to the last bit.
    let whole = cuda_read(&g, &got);
    for t in 0..rows {
        let mut alone = g
            .upload_bytes(&f32_bytes(
                &residual[t * streams * stream_len..(t + 1) * streams * stream_len],
            ))
            .unwrap();
        g.stream_axpy(
            &mut alone,
            &g.upload_bytes(&f32_bytes(&block[t * stream_len..(t + 1) * stream_len]))
                .unwrap(),
            &g.upload_bytes(&f32_bytes(&w[t * streams..(t + 1) * streams]))
                .unwrap(),
            streams,
            stream_len,
        )
        .unwrap();
        assert_eq!(
            &whole[t * streams * stream_len..(t + 1) * streams * stream_len],
            &cuda_read(&g, &alone)[..],
            "row {t} of the window is that row on its own"
        );
    }
}

/// A range copy moves exactly the elements it names, in both directions: the
/// device copies the source range into a scratch buffer and the scratch into
/// the destination, which is how the host reference keeps the semantics of a
/// range that overlaps itself.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn copy_range_moves_exactly_the_elements_it_names() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let src = vec![1.0f32, 2.0, 3.0, 4.0, 5.0];

    // A destination below the source.
    let mut want = cpu_f32(&c, &[0.0; 5]);
    c.copy_range(&cpu_f32(&c, &src), 1, &mut want, 3, 2).unwrap();
    let mut got = g.upload_bytes(&f32_bytes(&[0.0; 5])).unwrap();
    g.copy_range(
        &g.upload_bytes(&f32_bytes(&src)).unwrap(),
        1,
        &mut got,
        3,
        2,
    )
    .unwrap();
    assert_close("copy_range down", &cuda_read(&g, &got), &cpu_read(&c, &want));

    // A destination above the source: the direction the host reads the other
    // way round.
    let mut want = cpu_f32(&c, &[0.0; 5]);
    c.copy_range(&cpu_f32(&c, &src), 3, &mut want, 0, 2).unwrap();
    let mut got = g.upload_bytes(&f32_bytes(&[0.0; 5])).unwrap();
    g.copy_range(
        &g.upload_bytes(&f32_bytes(&src)).unwrap(),
        3,
        &mut got,
        0,
        2,
    )
    .unwrap();
    assert_close("copy_range up", &cuda_read(&g, &got), &cpu_read(&c, &want));

    // A range that runs past the end of either buffer is refused.
    let src_buf = g.upload_bytes(&f32_bytes(&src)).unwrap();
    let mut dst = g.alloc_bytes(5 * 4).unwrap();
    assert!(
        g.copy_range(&src_buf, 4, &mut dst, 0, 2).is_err(),
        "a range past the end of the source is refused"
    );
    assert!(
        g.copy_range(&src_buf, 0, &mut dst, 4, 2).is_err(),
        "a range past the end of the destination is refused"
    );
}

/// The depthwise convolution of a gated delta net pairs the oldest sample of
/// the window with the first tap and advances the rolling state.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn conv1d_depthwise_pairs_the_oldest_sample_with_the_first_tap() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let (channels, taps) = (5usize, 4usize);
    let history = taps - 1;
    let state = random_f32(channels * history, 1701);
    let x = random_f32(channels, 1702);
    let kernel = random_f32(taps * channels, 1703);

    let mut want_state = cpu_f32(&c, &state);
    let mut want_out = c.alloc(channels * 4).unwrap();
    c.conv1d_depthwise(
        &mut want_state,
        &cpu_f32(&c, &x),
        &cpu_f32(&c, &kernel),
        channels,
        taps,
        &mut want_out,
    )
    .unwrap();

    let mut got_state = g.upload_bytes(&f32_bytes(&state)).unwrap();
    let mut got_out = g.alloc_bytes(channels * 4).unwrap();
    g.conv1d_depthwise(
        &mut got_state,
        &g.upload_bytes(&f32_bytes(&x)).unwrap(),
        &g.upload_bytes(&f32_bytes(&kernel)).unwrap(),
        channels,
        taps,
        &mut got_out,
    )
    .unwrap();

    assert_close("conv1d_depthwise out", &cuda_read(&g, &got_out), &cpu_read(&c, &want_out));
    assert_close(
        "conv1d_depthwise state",
        &cuda_read(&g, &got_state),
        &cpu_read(&c, &want_state),
    );
}

/// One step of the gated delta rule: the decay, the prediction, the error,
/// the correction along the key and the scaled output.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn gdn_delta_rule_matches_the_cpu_reference() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let (k_heads, v_heads, head_dim) = (2usize, 4usize, 8usize);
    let q = random_f32(k_heads * head_dim, 1801);
    let k = random_f32(k_heads * head_dim, 1802);
    let v = random_f32(v_heads * head_dim, 1803);
    let gate = random_f32(v_heads, 1804);
    let beta = random_f32(v_heads, 1805);
    let state = random_f32(v_heads * head_dim * head_dim, 1806);

    let mut want_state = cpu_f32(&c, &state);
    let mut want_out = c.alloc(v_heads * head_dim * 4).unwrap();
    c.gdn_delta_rule(
        &cpu_f32(&c, &q),
        &cpu_f32(&c, &k),
        &cpu_f32(&c, &v),
        &cpu_f32(&c, &gate),
        &cpu_f32(&c, &beta),
        &mut want_state,
        k_heads,
        v_heads,
        head_dim,
        &mut want_out,
    )
    .unwrap();

    let mut got_state = g.upload_bytes(&f32_bytes(&state)).unwrap();
    let mut got_out = g.alloc_bytes(v_heads * head_dim * 4).unwrap();
    g.gdn_delta_rule(
        &g.upload_bytes(&f32_bytes(&q)).unwrap(),
        &g.upload_bytes(&f32_bytes(&k)).unwrap(),
        &g.upload_bytes(&f32_bytes(&v)).unwrap(),
        &g.upload_bytes(&f32_bytes(&gate)).unwrap(),
        &g.upload_bytes(&f32_bytes(&beta)).unwrap(),
        &mut got_state,
        k_heads,
        v_heads,
        head_dim,
        &mut got_out,
    )
    .unwrap();

    assert_close("gdn_delta_rule out", &cuda_read(&g, &got_out), &cpu_read(&c, &want_out));
    assert_close(
        "gdn_delta_rule state",
        &cuda_read(&g, &got_state),
        &cpu_read(&c, &want_state),
    );
}

/// A value head reads the key head at its own index modulo the key heads, so
/// the value heads 0 and 2 of four read key head 0 and the heads 1 and 3 read
/// key head 1.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn a_value_head_reads_the_key_head_at_its_index_modulo_the_key_heads() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let head_dim = 2usize;
    let q = vec![1.0f32, 0.0, 0.0, 2.0];
    let k = vec![1.0f32, 0.0, 0.0, 1.0];
    let v = vec![1.0f32, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0];
    let gate = vec![1.0f32; 4];
    let beta = vec![1.0f32; 4];

    let mut want_state = cpu_f32(&c, &[0.0; 16]);
    let mut want_out = c.alloc(8 * 4).unwrap();
    c.gdn_delta_rule(
        &cpu_f32(&c, &q),
        &cpu_f32(&c, &k),
        &cpu_f32(&c, &v),
        &cpu_f32(&c, &gate),
        &cpu_f32(&c, &beta),
        &mut want_state,
        2,
        4,
        head_dim,
        &mut want_out,
    )
    .unwrap();

    let mut got_state = g.upload_bytes(&f32_bytes(&[0.0f32; 16])).unwrap();
    let mut got_out = g.alloc_bytes(8 * 4).unwrap();
    g.gdn_delta_rule(
        &g.upload_bytes(&f32_bytes(&q)).unwrap(),
        &g.upload_bytes(&f32_bytes(&k)).unwrap(),
        &g.upload_bytes(&f32_bytes(&v)).unwrap(),
        &g.upload_bytes(&f32_bytes(&gate)).unwrap(),
        &g.upload_bytes(&f32_bytes(&beta)).unwrap(),
        &mut got_state,
        2,
        4,
        head_dim,
        &mut got_out,
    )
    .unwrap();

    assert_close("gdn key head out", &cuda_read(&g, &got_out), &cpu_read(&c, &want_out));
    assert_close(
        "gdn key head state",
        &cuda_read(&g, &got_state),
        &cpu_read(&c, &want_state),
    );
}

/// IMROPE for a text token takes the position of the sequence on the first
/// three axes and zero on the fourth, so the pairs of the fourth section are
/// left alone and the others are rotated exactly as NeoX rotates them.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn rope_imrope_leaves_the_fourth_section_alone() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let x = vec![1.0f32, 0.0, 0.0, 1.0, 5.0, 6.0, 7.0, 8.0];
    let p = RopeParams {
        heads: 1,
        head_dim: 8,
        rope_dim: 4,
        pos: 1,
        base: 10_000.0,
        freq_scale: 1.0,
        mscale: 1.0,
    };

    let mut want = cpu_f32(&c, &x);
    c.rope_imrope(&mut want, p, [1, 1, 0, 0]).unwrap();
    let mut got = g.upload_bytes(&f32_bytes(&x)).unwrap();
    g.rope_imrope(&mut got, p, [1, 1, 0, 0]).unwrap();
    assert_close("rope_imrope", &cuda_read(&g, &got), &cpu_read(&c, &want));

    // A section layout that puts one pair on the first axis and one on the
    // fourth.
    let p = RopeParams {
        heads: 1,
        head_dim: 4,
        rope_dim: 4,
        pos: 7,
        base: 10_000.0,
        freq_scale: 1.0,
        mscale: 1.0,
    };
    let x = vec![1.0f32, 0.0, 0.0, 1.0];
    let mut want = cpu_f32(&c, &x);
    c.rope_imrope(&mut want, p, [1, 0, 0, 1]).unwrap();
    let mut got = g.upload_bytes(&f32_bytes(&x)).unwrap();
    g.rope_imrope(&mut got, p, [1, 0, 0, 1]).unwrap();
    assert_close("rope_imrope fourth section", &cuda_read(&g, &got), &cpu_read(&c, &want));

    // A negative section is refused, as it is on the host.
    let mut got = g.upload_bytes(&f32_bytes(&x)).unwrap();
    assert!(
        g.rope_imrope(&mut got, p, [-1, 0, 0, 1]).is_err(),
        "a negative section is refused"
    );
}

/// The lightning indexer of a sparse attention sums the rectified dot product
/// of every head, unweighted, and scales the sum by the reciprocal of the
/// square root of the head width.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn indexer_score_is_the_rectified_sum_over_the_heads() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let (heads, head_dim, pools) = (4usize, 16usize, 33usize);
    let q = random_f32(heads * head_dim, 1901);
    let pooled = random_f32(pools * head_dim, 1902);

    let mut want = c.alloc(pools * 4).unwrap();
    c.indexer_score(&cpu_f32(&c, &q), &cpu_f32(&c, &pooled), heads, head_dim, pools, &mut want)
        .unwrap();
    let mut got = g.alloc_bytes(pools * 4).unwrap();
    g.indexer_score(
        &g.upload_bytes(&f32_bytes(&q)).unwrap(),
        &g.upload_bytes(&f32_bytes(&pooled)).unwrap(),
        heads,
        head_dim,
        pools,
        &mut got,
    )
    .unwrap();
    assert_close("indexer_score", &cuda_read(&g, &got), &cpu_read(&c, &want));
}

/// A pooled key that is not there yet is invisible, and an invisible score is
/// minus infinity so that no selection can pick it.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn an_invisible_pool_scores_minus_infinity() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let (heads, head_dim, pools) = (2usize, 8usize, 5usize);
    let q = random_f32(heads * head_dim, 2001);
    let pooled = random_f32(pools * head_dim, 2002);
    let visible: Vec<bool> = (0..pools).map(|p| p % 2 == 0).collect();

    let mut want = c.alloc(pools * 4).unwrap();
    c.indexer_score_masked(
        &cpu_f32(&c, &q),
        &cpu_f32(&c, &pooled),
        &visible,
        heads,
        head_dim,
        pools,
        &mut want,
    )
    .unwrap();
    let mut got = g.alloc_bytes(pools * 4).unwrap();
    g.indexer_score_masked(
        &g.upload_bytes(&f32_bytes(&q)).unwrap(),
        &g.upload_bytes(&f32_bytes(&pooled)).unwrap(),
        &visible,
        heads,
        head_dim,
        pools,
        &mut got,
    )
    .unwrap();

    let got = cuda_read(&g, &got);
    let want = cpu_read(&c, &want);
    assert_eq!(got.len(), want.len(), "indexer_score_masked: length mismatch");
    for (p, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        if visible[p] {
            let tol = 1e-3 * w.abs().max(1.0);
            assert!(
                (g - w).abs() <= tol,
                "indexer_score_masked[{p}]: got {g}, want {w}, tol {tol}"
            );
        } else {
            assert!(
                *g == f32::NEG_INFINITY,
                "indexer_score_masked[{p}]: an invisible pool is minus infinity, got {g}"
            );
        }
    }
}

/// The device refuses exactly what the host reference refuses: a buffer that
/// is too small, a head count of zero, a value head count that does not
/// divide into the key heads, a kernel with no taps, a mask that is too
/// short and a section that is negative.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn the_qwen4exp_ops_refuse_what_the_reference_refuses() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let len = 64usize;

    let dev_short = g.upload_bytes(&f32_bytes(&random_f32(len - 1, 2101))).unwrap();
    let dev_full = g.upload_bytes(&f32_bytes(&random_f32(len, 2102))).unwrap();
    let dev_tiny = g.alloc_bytes(2).unwrap();
    let mut dev_out = g.alloc_bytes(len * 4).unwrap();
    let mut dev_out2 = g.alloc_bytes(len * 4).unwrap();
    let mut dev_short_out = g.alloc_bytes((len - 1) * 4).unwrap();

    let mut cpu_short = c.alloc((len - 1) * 4).unwrap();
    c.upload(&mut cpu_short, &f32_bytes(&random_f32(len - 1, 2101)))
        .unwrap();
    let mut cpu_full = c.alloc(len * 4).unwrap();
    c.upload(&mut cpu_full, &f32_bytes(&random_f32(len, 2102)))
        .unwrap();
    let mut cpu_out = c.alloc(len * 4).unwrap();

    // rmsnorm_grouped: a group that does not fit in x, in the weight or in
    // the output.
    assert!(
        c.rmsnorm_grouped(&cpu_short, &cpu_full, 1, len, 1e-6, &mut cpu_out)
            .is_err(),
        "the reference refuses a short x"
    );
    refuses(
        "rmsnorm_grouped x",
        g.rmsnorm_grouped(&dev_short, &dev_full, 1, len, 1e-6, &mut dev_out),
    );
    refuses(
        "rmsnorm_grouped weight",
        g.rmsnorm_grouped(&dev_full, &dev_short, 1, len, 1e-6, &mut dev_out),
    );
    refuses(
        "rmsnorm_grouped out",
        g.rmsnorm_grouped(&dev_full, &dev_full, 1, len, 1e-6, &mut dev_short_out),
    );

    // sigmoid_mul, silu and sigmoid.
    refuses(
        "sigmoid_mul x",
        g.sigmoid_mul(&dev_short, &dev_full, len, &mut dev_out),
    );
    refuses(
        "sigmoid_mul out",
        g.sigmoid_mul(&dev_full, &dev_full, len, &mut dev_short_out),
    );
    refuses("silu x", g.silu(&dev_short, len, &mut dev_out));
    refuses("silu out", g.silu(&dev_full, len, &mut dev_short_out));
    refuses("sigmoid x", g.sigmoid(&dev_short, len, &mut dev_out));
    refuses("sigmoid out", g.sigmoid(&dev_full, len, &mut dev_short_out));

    // stream_mean and stream_axpy.
    refuses(
        "stream_mean x",
        g.stream_mean(&dev_short, 1, len, &mut dev_out),
    );
    refuses(
        "stream_mean out",
        g.stream_mean(&dev_full, 1, len, &mut dev_short_out),
    );
    refuses(
        "stream_axpy residual",
        g.stream_axpy(&mut dev_short_out, &dev_full, &dev_full, 1, len),
    );
    refuses(
        "stream_axpy block",
        g.stream_axpy(&mut dev_out, &dev_short, &dev_full, 1, len),
    );
    refuses(
        "stream_axpy w",
        g.stream_axpy(&mut dev_out, &dev_full, &dev_tiny, 1, len),
    );

    // conv1d_depthwise: a kernel with no taps convolves nothing, and a
    // state that does not hold the window is refused.
    refuses(
        "conv1d_depthwise taps",
        g.conv1d_depthwise(&mut dev_out2, &dev_full, &dev_full, 2, 0, &mut dev_out),
    );
    refuses(
        "conv1d_depthwise state",
        g.conv1d_depthwise(&mut dev_short_out, &dev_full, &dev_full, 32, 4, &mut dev_out),
    );

    // gdn_delta_rule: a head count of zero is not a layer, value heads that
    // do not divide into key heads are refused, and a state that does not
    // hold the matrices of every head is refused.
    refuses(
        "gdn_delta_rule heads",
        g.gdn_delta_rule(
            &dev_full,
            &dev_full,
            &dev_full,
            &dev_full,
            &dev_full,
            &mut dev_out2,
            0,
            1,
            1,
            &mut dev_out,
        ),
    );
    refuses(
        "gdn_delta_rule divide",
        g.gdn_delta_rule(
            &dev_full,
            &dev_full,
            &dev_full,
            &dev_full,
            &dev_full,
            &mut dev_out2,
            2,
            3,
            1,
            &mut dev_out,
        ),
    );
    refuses(
        "gdn_delta_rule state",
        g.gdn_delta_rule(
            &dev_full,
            &dev_full,
            &dev_full,
            &dev_full,
            &dev_full,
            &mut dev_out2,
            1,
            2,
            8,
            &mut dev_out,
        ),
    );

    // rope_imrope: a negative section is refused, as it is on the host.
    let p = RopeParams {
        heads: 1,
        head_dim: 4,
        rope_dim: 4,
        pos: 7,
        base: 10_000.0,
        freq_scale: 1.0,
        mscale: 1.0,
    };
    let mut cpu_rope = cpu_f32(&c, &[1.0, 0.0, 0.0, 1.0]);
    assert!(
        c.rope_imrope(&mut cpu_rope, p, [-1, 0, 0, 1]).is_err(),
        "the reference refuses a negative section"
    );
    refuses(
        "rope_imrope section",
        g.rope_imrope(&mut dev_out, p, [-1, 0, 0, 1]),
    );

    // indexer_score: a head width of zero scores nothing, and a query that
    // does not hold the heads is refused.
    refuses(
        "indexer_score head width",
        g.indexer_score(&dev_full, &dev_full, 1, 0, 1, &mut dev_out),
    );
    refuses(
        "indexer_score q",
        g.indexer_score(&dev_short, &dev_full, 1, len, 1, &mut dev_out),
    );
    refuses(
        "indexer_score_masked mask",
        g.indexer_score_masked(
            &dev_full,
            &dev_full,
            &[true],
            1,
            4,
            4,
            &mut dev_out,
        ),
    );
}

/// The split of the query and the gate of every head is what the reference
/// does, and the device does the whole of it in one launch: the split used to
/// be two range copies a head, which is thirty-two launches a layer.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn split_q_gate_matches_the_cpu_reference_in_one_launch() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let heads = 4usize;
    let head_dim = 3usize;
    let src = random_f32(2 * heads * head_dim, 7);

    let mut want_q = c.alloc(heads * head_dim * 4).unwrap();
    let mut want_gate = c.alloc(heads * head_dim * 4).unwrap();
    c.split_q_gate(
        &cpu_f32(&c, &src),
        heads,
        head_dim,
        &mut want_q,
        &mut want_gate,
    )
    .unwrap();

    let mut got_q = g.alloc_bytes(heads * head_dim * 4).unwrap();
    let mut got_gate = g.alloc_bytes(heads * head_dim * 4).unwrap();
    let dev_src = g.upload_bytes(&f32_bytes(&src)).unwrap();
    g.reset_stats();
    g.split_q_gate(&dev_src, heads, head_dim, &mut got_q, &mut got_gate)
        .unwrap();
    g.sync_stream().unwrap();

    assert_close(
        "split_q_gate q",
        &cuda_read(&g, &got_q),
        &cpu_read(&c, &want_q),
    );
    assert_close(
        "split_q_gate gate",
        &cuda_read(&g, &got_gate),
        &cpu_read(&c, &want_gate),
    );

    let names = g
        .launch_histogram()
        .expect("the card backend counts its launches by name");
    let launches: u64 = names.iter().map(|(_, count)| *count).sum();
    assert_eq!(launches, 1, "the split is one launch: {names:?}");
}

/// The gate and the beta of a gated delta net are what the reference computes,
/// in one launch, and a projection that is too short is refused.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn gdn_gate_beta_matches_the_cpu_reference_in_one_launch() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let v_heads = 8usize;
    let ba = random_f32(2 * v_heads, 11);
    let dt = random_f32(v_heads, 12);
    let a = random_f32(v_heads, 13);

    let mut want_gate = c.alloc(v_heads * 4).unwrap();
    let mut want_beta = c.alloc(v_heads * 4).unwrap();
    c.gdn_gate_beta(
        &cpu_f32(&c, &ba),
        &cpu_f32(&c, &dt),
        &cpu_f32(&c, &a),
        v_heads,
        &mut want_gate,
        &mut want_beta,
    )
    .unwrap();

    let mut got_gate = g.alloc_bytes(v_heads * 4).unwrap();
    let mut got_beta = g.alloc_bytes(v_heads * 4).unwrap();
    let dev_ba = g.upload_bytes(&f32_bytes(&ba)).unwrap();
    let dev_dt = g.upload_bytes(&f32_bytes(&dt)).unwrap();
    let dev_a = g.upload_bytes(&f32_bytes(&a)).unwrap();
    g.reset_stats();
    g.gdn_gate_beta(
        &dev_ba,
        &dev_dt,
        &dev_a,
        v_heads,
        &mut got_gate,
        &mut got_beta,
    )
    .unwrap();
    g.sync_stream().unwrap();

    assert_close(
        "gdn_gate_beta gate",
        &cuda_read(&g, &got_gate),
        &cpu_read(&c, &want_gate),
    );
    assert_close(
        "gdn_gate_beta beta",
        &cuda_read(&g, &got_beta),
        &cpu_read(&c, &want_beta),
    );

    let names = g
        .launch_histogram()
        .expect("the card backend counts its launches by name");
    let launches: u64 = names.iter().map(|(_, count)| *count).sum();
    assert_eq!(
        launches, 1,
        "the gate and the beta are one launch: {names:?}"
    );

    // A projection that does not hold two values a head is refused rather than
    // read past its end.
    let short = g.upload_bytes(&f32_bytes(&ba[..v_heads])).unwrap();
    refuses(
        "gdn_gate_beta ba",
        g.gdn_gate_beta(
            &short,
            &dev_dt,
            &dev_a,
            v_heads,
            &mut got_gate,
            &mut got_beta,
        ),
    );
}

/// A vector scaled by the sigmoid of a value the device holds is what the
/// reference computes, in one launch, and a scalar of no bytes is refused.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn sigmoid_scale_matches_the_cpu_reference_in_one_launch() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let len = 37usize;
    let scalar = random_f32(1, 21);
    let x = random_f32(len, 22);

    let mut want = c.alloc(len * 4).unwrap();
    c.sigmoid_scale(&cpu_f32(&c, &scalar), &cpu_f32(&c, &x), len, &mut want)
        .unwrap();

    let mut got = g.alloc_bytes(len * 4).unwrap();
    let dev_scalar = g.upload_bytes(&f32_bytes(&scalar)).unwrap();
    let dev_x = g.upload_bytes(&f32_bytes(&x)).unwrap();
    g.reset_stats();
    g.sigmoid_scale(&dev_scalar, &dev_x, len, &mut got).unwrap();
    g.sync_stream().unwrap();

    assert_close(
        "sigmoid_scale out",
        &cuda_read(&g, &got),
        &cpu_read(&c, &want),
    );

    let names = g
        .launch_histogram()
        .expect("the card backend counts its launches by name");
    let launches: u64 = names.iter().map(|(_, count)| *count).sum();
    assert_eq!(launches, 1, "the scale is one launch: {names:?}");

    let empty = g.alloc_bytes(0).unwrap();
    refuses(
        "sigmoid_scale scalar",
        g.sigmoid_scale(&empty, &dev_x, len, &mut got),
    );
}

/// A window of vectors scaled row by row is what the reference computes, in
/// one launch, every row of it is that row scaled on its own to the last bit,
/// and a window that does not hold every row is refused.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn sigmoid_scale_rows_matches_the_cpu_reference_in_one_launch() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let rows = 5usize;
    let len = 37usize;
    let scalars = random_f32(rows, 31);
    let x = random_f32(rows * len, 32);

    let mut want = c.alloc(rows * len * 4).unwrap();
    c.sigmoid_scale_rows(
        &cpu_f32(&c, &scalars),
        &cpu_f32(&c, &x),
        rows,
        len,
        &mut want,
    )
    .unwrap();

    let mut got = g.alloc_bytes(rows * len * 4).unwrap();
    let dev_scalars = g.upload_bytes(&f32_bytes(&scalars)).unwrap();
    let dev_x = g.upload_bytes(&f32_bytes(&x)).unwrap();
    g.reset_stats();
    g.sigmoid_scale_rows(&dev_scalars, &dev_x, rows, len, &mut got)
        .unwrap();
    g.sync_stream().unwrap();

    assert_close(
        "sigmoid_scale_rows out",
        &cuda_read(&g, &got),
        &cpu_read(&c, &want),
    );

    let names = g
        .launch_histogram()
        .expect("the card backend counts its launches by name");
    let launches: u64 = names.iter().map(|(_, count)| *count).sum();
    assert_eq!(launches, 1, "the scale of a window is one launch: {names:?}");

    // The window and the single vector run the same arithmetic, so a row of
    // the window is that row scaled alone, to the last bit.
    let whole = cuda_read(&g, &got);
    for row in 0..rows {
        let dev_row = g
            .upload_bytes(&f32_bytes(&x[row * len..(row + 1) * len]))
            .unwrap();
        let dev_scalar = g.upload_bytes(&f32_bytes(&scalars[row..row + 1])).unwrap();
        let mut alone = g.alloc_bytes(len * 4).unwrap();
        g.sigmoid_scale(&dev_scalar, &dev_row, len, &mut alone).unwrap();
        assert_eq!(
            &whole[row * len..(row + 1) * len],
            &cuda_read(&g, &alone)[..],
            "row {row} of the window is that row on its own"
        );
    }

    let empty = g.alloc_bytes(0).unwrap();
    refuses(
        "sigmoid_scale_rows scalars",
        g.sigmoid_scale_rows(&empty, &dev_x, rows, len, &mut got),
    );
}

/// The gate and the beta of a window on the card: every token of it is the
/// token on its own, to the last bit, in one launch.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn gdn_gate_beta_rows_matches_the_rows_on_their_own() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let (v_heads, rows) = (32usize, 6usize);
    let ba = random_f32(rows * 2 * v_heads, 3101);
    let dt = random_f32(v_heads, 3102);
    let a = random_f32(v_heads, 3103);

    let mut want_gate = c.alloc(rows * v_heads * 4).unwrap();
    let mut want_beta = c.alloc(rows * v_heads * 4).unwrap();
    c.gdn_gate_beta_rows(
        &cpu_f32(&c, &ba),
        &cpu_f32(&c, &dt),
        &cpu_f32(&c, &a),
        v_heads,
        rows,
        &mut want_gate,
        &mut want_beta,
    )
    .unwrap();

    let mut got_gate = g.alloc_bytes(rows * v_heads * 4).unwrap();
    let mut got_beta = g.alloc_bytes(rows * v_heads * 4).unwrap();
    g.reset_stats();
    g.gdn_gate_beta_rows(
        &g.upload_bytes(&f32_bytes(&ba)).unwrap(),
        &g.upload_bytes(&f32_bytes(&dt)).unwrap(),
        &g.upload_bytes(&f32_bytes(&a)).unwrap(),
        v_heads,
        rows,
        &mut got_gate,
        &mut got_beta,
    )
    .unwrap();
    g.sync_stream().unwrap();
    assert_close(
        "gdn_gate_beta_rows gate",
        &cuda_read(&g, &got_gate),
        &cpu_read(&c, &want_gate),
    );
    assert_close(
        "gdn_gate_beta_rows beta",
        &cuda_read(&g, &got_beta),
        &cpu_read(&c, &want_beta),
    );

    let names = g
        .launch_histogram()
        .expect("the card backend counts its launches by name");
    let launches: u64 = names.iter().map(|(_, count)| *count).sum();
    assert_eq!(
        launches, 1,
        "the gate and the beta of a window is one launch: {names:?}"
    );

    // The window and the single token run the same arithmetic, so a row of the
    // window is that row on its own, to the last bit.
    let whole_gate = cuda_read(&g, &got_gate);
    let whole_beta = cuda_read(&g, &got_beta);
    for t in 0..rows {
        let mut alone_gate = g.alloc_bytes(v_heads * 4).unwrap();
        let mut alone_beta = g.alloc_bytes(v_heads * 4).unwrap();
        g.gdn_gate_beta(
            &g.upload_bytes(&f32_bytes(&ba[t * 2 * v_heads..(t + 1) * 2 * v_heads]))
                .unwrap(),
            &g.upload_bytes(&f32_bytes(&dt)).unwrap(),
            &g.upload_bytes(&f32_bytes(&a)).unwrap(),
            v_heads,
            &mut alone_gate,
            &mut alone_beta,
        )
        .unwrap();
        assert_eq!(
            &whole_gate[t * v_heads..(t + 1) * v_heads],
            &cuda_read(&g, &alone_gate)[..],
            "token {t} of the gate is that token on its own"
        );
        assert_eq!(
            &whole_beta[t * v_heads..(t + 1) * v_heads],
            &cuda_read(&g, &alone_beta)[..],
            "token {t} of the beta is that token on its own"
        );
    }

    refuses(
        "gdn_gate_beta_rows of a window it does not hold",
        g.gdn_gate_beta_rows(
            &g.upload_bytes(&f32_bytes(&ba[..2 * v_heads])).unwrap(),
            &g.upload_bytes(&f32_bytes(&dt)).unwrap(),
            &g.upload_bytes(&f32_bytes(&a)).unwrap(),
            v_heads,
            rows,
            &mut got_gate,
            &mut got_beta,
        ),
    );
}

/// The convolution of a window on the card: every token of it is the token on
/// its own, to the last bit, and the window leaves the rolling state a token
/// at a time leaves.
///
/// The rows are wider than the channels the convolution reads, which is the
/// shape a layer has: the projection carries the gate of the output norm
/// beside the convolution input.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn conv1d_depthwise_rows_matches_the_rows_on_their_own() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let (channels, taps, rows, row_stride) = (8192usize, 4usize, 6usize, 12288usize);
    let history = taps - 1;
    let x = random_f32(rows * row_stride, 3201);
    let kernel = random_f32(taps * channels, 3202);
    let start = random_f32(history * channels, 3203);

    let mut want_state = cpu_f32(&c, &start);
    let mut want = c.alloc(rows * channels * 4).unwrap();
    c.conv1d_depthwise_rows(
        &mut want_state,
        &cpu_f32(&c, &x),
        &cpu_f32(&c, &kernel),
        channels,
        taps,
        rows,
        row_stride,
        &mut want,
    )
    .unwrap();

    let mut got_state = g.upload_bytes(&f32_bytes(&start)).unwrap();
    let mut got = g.alloc_bytes(rows * channels * 4).unwrap();
    g.reset_stats();
    g.conv1d_depthwise_rows(
        &mut got_state,
        &g.upload_bytes(&f32_bytes(&x)).unwrap(),
        &g.upload_bytes(&f32_bytes(&kernel)).unwrap(),
        channels,
        taps,
        rows,
        row_stride,
        &mut got,
    )
    .unwrap();
    g.sync_stream().unwrap();
    assert_close(
        "conv1d_depthwise_rows out",
        &cuda_read(&g, &got),
        &cpu_read(&c, &want),
    );
    assert_close(
        "conv1d_depthwise_rows state",
        &cuda_read(&g, &got_state),
        &cpu_read(&c, &want_state),
    );

    let names = g
        .launch_histogram()
        .expect("the card backend counts its launches by name");
    let launches: u64 = names.iter().map(|(_, count)| *count).sum();
    assert_eq!(
        launches, 1,
        "the convolution of a window is one launch: {names:?}"
    );

    // A token of the window is that token on its own, and the state a token at
    // a time leaves is the state the window leaves.
    let whole = cuda_read(&g, &got);
    let mut alone_state = g.upload_bytes(&f32_bytes(&start)).unwrap();
    for t in 0..rows {
        let mut alone = g.alloc_bytes(channels * 4).unwrap();
        g.conv1d_depthwise(
            &mut alone_state,
            &g.upload_bytes(&f32_bytes(&x[t * row_stride..t * row_stride + channels]))
                .unwrap(),
            &g.upload_bytes(&f32_bytes(&kernel)).unwrap(),
            channels,
            taps,
            &mut alone,
        )
        .unwrap();
        assert_eq!(
            &whole[t * channels..(t + 1) * channels],
            &cuda_read(&g, &alone)[..],
            "token {t} of the window is that token on its own"
        );
    }
    assert_eq!(
        cuda_read(&g, &got_state),
        cuda_read(&g, &alone_state),
        "the window leaves the state a token at a time leaves"
    );

    refuses(
        "conv1d_depthwise_rows of rows narrower than the channels",
        g.conv1d_depthwise_rows(
            &mut got_state,
            &g.upload_bytes(&f32_bytes(&x)).unwrap(),
            &g.upload_bytes(&f32_bytes(&kernel)).unwrap(),
            channels,
            taps,
            rows,
            channels - 1,
            &mut got,
        ),
    );
    refuses(
        "conv1d_depthwise_rows of a window it does not hold",
        g.conv1d_depthwise_rows(
            &mut got_state,
            &g.upload_bytes(&f32_bytes(&x[..row_stride])).unwrap(),
            &g.upload_bytes(&f32_bytes(&kernel)).unwrap(),
            channels,
            taps,
            rows,
            row_stride,
            &mut got,
        ),
    );
}

/// The split of a window on the card: every token of it is the token on its
/// own, to the last bit, in one launch.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn gdn_split_silu_rows_matches_the_rows_on_their_own() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let (key_dim, value_dim, rows) = (256usize, 512usize, 6usize);
    let width = 2 * key_dim + value_dim;
    let x = random_f32(rows * width, 3301);

    let mut want_q = c.alloc(rows * key_dim * 4).unwrap();
    let mut want_k = c.alloc(rows * key_dim * 4).unwrap();
    let mut want_v = c.alloc(rows * value_dim * 4).unwrap();
    c.gdn_split_silu_rows(
        &cpu_f32(&c, &x),
        key_dim,
        value_dim,
        rows,
        &mut want_q,
        &mut want_k,
        &mut want_v,
    )
    .unwrap();

    let mut got_q = g.alloc_bytes(rows * key_dim * 4).unwrap();
    let mut got_k = g.alloc_bytes(rows * key_dim * 4).unwrap();
    let mut got_v = g.alloc_bytes(rows * value_dim * 4).unwrap();
    g.reset_stats();
    g.gdn_split_silu_rows(
        &g.upload_bytes(&f32_bytes(&x)).unwrap(),
        key_dim,
        value_dim,
        rows,
        &mut got_q,
        &mut got_k,
        &mut got_v,
    )
    .unwrap();
    g.sync_stream().unwrap();
    assert_close(
        "gdn_split_silu_rows q",
        &cuda_read(&g, &got_q),
        &cpu_read(&c, &want_q),
    );
    assert_close(
        "gdn_split_silu_rows k",
        &cuda_read(&g, &got_k),
        &cpu_read(&c, &want_k),
    );
    assert_close(
        "gdn_split_silu_rows v",
        &cuda_read(&g, &got_v),
        &cpu_read(&c, &want_v),
    );

    let names = g
        .launch_histogram()
        .expect("the card backend counts its launches by name");
    let launches: u64 = names.iter().map(|(_, count)| *count).sum();
    assert_eq!(
        launches, 1,
        "the split of a window is one launch: {names:?}"
    );

    let whole_q = cuda_read(&g, &got_q);
    let whole_k = cuda_read(&g, &got_k);
    let whole_v = cuda_read(&g, &got_v);
    for t in 0..rows {
        let mut alone_q = g.alloc_bytes(key_dim * 4).unwrap();
        let mut alone_k = g.alloc_bytes(key_dim * 4).unwrap();
        let mut alone_v = g.alloc_bytes(value_dim * 4).unwrap();
        g.gdn_split_silu(
            &g.upload_bytes(&f32_bytes(&x[t * width..(t + 1) * width]))
                .unwrap(),
            key_dim,
            value_dim,
            &mut alone_q,
            &mut alone_k,
            &mut alone_v,
        )
        .unwrap();
        assert_eq!(
            &whole_q[t * key_dim..(t + 1) * key_dim],
            &cuda_read(&g, &alone_q)[..],
            "token {t} of the query is that token on its own"
        );
        assert_eq!(
            &whole_k[t * key_dim..(t + 1) * key_dim],
            &cuda_read(&g, &alone_k)[..],
            "token {t} of the key is that token on its own"
        );
        assert_eq!(
            &whole_v[t * value_dim..(t + 1) * value_dim],
            &cuda_read(&g, &alone_v)[..],
            "token {t} of the value is that token on its own"
        );
    }

    refuses(
        "gdn_split_silu_rows of a window it does not hold",
        g.gdn_split_silu_rows(
            &g.upload_bytes(&f32_bytes(&x[..width])).unwrap(),
            key_dim,
            value_dim,
            rows,
            &mut got_q,
            &mut got_k,
            &mut got_v,
        ),
    );
}

/// The scaled norm of the heads of a window on the card: every token of it is
/// the token on its own, to the last bit, in one launch.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn rmsnorm_heads_scaled_rows_matches_the_rows_on_their_own() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let (heads, head_dim, rows) = (4usize, 128usize, 6usize);
    let one = heads * head_dim;
    let x = random_f32(rows * one, 3401);
    let w = random_f32(head_dim, 3402);

    let mut want = c.alloc(rows * one * 4).unwrap();
    c.rmsnorm_heads_scaled_rows(
        &cpu_f32(&c, &x),
        &cpu_f32(&c, &w),
        heads,
        head_dim,
        rows,
        1e-6,
        0.125,
        &mut want,
    )
    .unwrap();

    let mut got = g.alloc_bytes(rows * one * 4).unwrap();
    g.reset_stats();
    g.rmsnorm_heads_scaled_rows(
        &g.upload_bytes(&f32_bytes(&x)).unwrap(),
        &g.upload_bytes(&f32_bytes(&w)).unwrap(),
        heads,
        head_dim,
        rows,
        1e-6,
        0.125,
        &mut got,
    )
    .unwrap();
    g.sync_stream().unwrap();
    assert_close(
        "rmsnorm_heads_scaled_rows",
        &cuda_read(&g, &got),
        &cpu_read(&c, &want),
    );

    let names = g
        .launch_histogram()
        .expect("the card backend counts its launches by name");
    let launches: u64 = names.iter().map(|(_, count)| *count).sum();
    assert_eq!(
        launches, 1,
        "the scaled norm of a window is one launch: {names:?}"
    );

    let whole = cuda_read(&g, &got);
    for t in 0..rows {
        let mut alone = g.alloc_bytes(one * 4).unwrap();
        g.rmsnorm_heads_scaled(
            &g.upload_bytes(&f32_bytes(&x[t * one..(t + 1) * one]))
                .unwrap(),
            &g.upload_bytes(&f32_bytes(&w)).unwrap(),
            heads,
            head_dim,
            1e-6,
            0.125,
            &mut alone,
        )
        .unwrap();
        assert_eq!(
            &whole[t * one..(t + 1) * one],
            &cuda_read(&g, &alone)[..],
            "token {t} of the window is that token on its own"
        );
    }

    refuses(
        "rmsnorm_heads_scaled_rows of a window it does not hold",
        g.rmsnorm_heads_scaled_rows(
            &g.upload_bytes(&f32_bytes(&x[..one])).unwrap(),
            &g.upload_bytes(&f32_bytes(&w)).unwrap(),
            heads,
            head_dim,
            rows,
            1e-6,
            0.125,
            &mut got,
        ),
    );
}

/// The in-place norm of the heads of a window on the card: every token of it
/// is the token on its own, to the last bit, in one launch.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn rmsnorm_heads_rows_matches_the_rows_on_their_own() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let (heads, head_dim, rows) = (4usize, 128usize, 6usize);
    let one = heads * head_dim;
    let x = random_f32(rows * one, 3501);
    let w = random_f32(head_dim, 3502);

    let mut want = cpu_f32(&c, &x);
    c.rmsnorm_heads_rows(&mut want, &cpu_f32(&c, &w), heads, head_dim, rows, 1e-6)
        .unwrap();

    let mut got = g.upload_bytes(&f32_bytes(&x)).unwrap();
    g.reset_stats();
    g.rmsnorm_heads_rows(
        &mut got,
        &g.upload_bytes(&f32_bytes(&w)).unwrap(),
        heads,
        head_dim,
        rows,
        1e-6,
    )
    .unwrap();
    g.sync_stream().unwrap();
    assert_close(
        "rmsnorm_heads_rows",
        &cuda_read(&g, &got),
        &cpu_read(&c, &want),
    );

    let names = g
        .launch_histogram()
        .expect("the card backend counts its launches by name");
    let launches: u64 = names.iter().map(|(_, count)| *count).sum();
    assert_eq!(launches, 1, "the norm of a window is one launch: {names:?}");

    let whole = cuda_read(&g, &got);
    for t in 0..rows {
        let mut alone = g
            .upload_bytes(&f32_bytes(&x[t * one..(t + 1) * one]))
            .unwrap();
        g.rmsnorm_heads(
            &mut alone,
            &g.upload_bytes(&f32_bytes(&w)).unwrap(),
            heads,
            head_dim,
            1e-6,
        )
        .unwrap();
        assert_eq!(
            &whole[t * one..(t + 1) * one],
            &cuda_read(&g, &alone)[..],
            "token {t} of the window is that token on its own"
        );
    }

    refuses(
        "rmsnorm_heads_rows of a window it does not hold",
        g.rmsnorm_heads_rows(
            &mut g.upload_bytes(&f32_bytes(&x[..one])).unwrap(),
            &g.upload_bytes(&f32_bytes(&w)).unwrap(),
            heads,
            head_dim,
            rows,
            1e-6,
        ),
    );
}

/// The gated norm of a window on the card: every token of it is the token on
/// its own, to the last bit, in one launch.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn sigmoid_mul_offset_rows_matches_the_rows_on_their_own() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let (len, y_width, y_offset, rows) = (256usize, 384usize, 128usize, 6usize);
    let x = random_f32(rows * len, 3601);
    let y = random_f32(rows * y_width, 3602);

    let mut want = c.alloc(rows * len * 4).unwrap();
    c.sigmoid_mul_offset_rows(
        &cpu_f32(&c, &x),
        &cpu_f32(&c, &y),
        y_offset,
        y_width,
        len,
        rows,
        &mut want,
    )
    .unwrap();

    let mut got = g.alloc_bytes(rows * len * 4).unwrap();
    g.reset_stats();
    g.sigmoid_mul_offset_rows(
        &g.upload_bytes(&f32_bytes(&x)).unwrap(),
        &g.upload_bytes(&f32_bytes(&y)).unwrap(),
        y_offset,
        y_width,
        len,
        rows,
        &mut got,
    )
    .unwrap();
    g.sync_stream().unwrap();
    assert_close(
        "sigmoid_mul_offset_rows",
        &cuda_read(&g, &got),
        &cpu_read(&c, &want),
    );

    let names = g
        .launch_histogram()
        .expect("the card backend counts its launches by name");
    let launches: u64 = names.iter().map(|(_, count)| *count).sum();
    assert_eq!(
        launches, 1,
        "the gated norm of a window is one launch: {names:?}"
    );

    let whole = cuda_read(&g, &got);
    for t in 0..rows {
        let mut alone = g.alloc_bytes(len * 4).unwrap();
        g.sigmoid_mul_offset(
            &g.upload_bytes(&f32_bytes(&x[t * len..(t + 1) * len]))
                .unwrap(),
            &g.upload_bytes(&f32_bytes(&y[t * y_width..(t + 1) * y_width]))
                .unwrap(),
            y_offset,
            len,
            &mut alone,
        )
        .unwrap();
        assert_eq!(
            &whole[t * len..(t + 1) * len],
            &cuda_read(&g, &alone)[..],
            "token {t} of the window is that token on its own"
        );
    }

    refuses(
        "sigmoid_mul_offset_rows of a gate it does not hold",
        g.sigmoid_mul_offset_rows(
            &g.upload_bytes(&f32_bytes(&x)).unwrap(),
            &g.upload_bytes(&f32_bytes(&y[..y_width])).unwrap(),
            y_offset,
            y_width,
            len,
            rows,
            &mut got,
        ),
    );
}

/// The scan of a window on the card: every token of it is the token on its own,
/// to the last bit, and the scan leaves the state a token at a time leaves.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn gdn_delta_rule_rows_matches_the_rows_on_their_own() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let (k_heads, v_heads, head_dim, rows) = (16usize, 32usize, 128usize, 6usize);
    let keys = k_heads * head_dim;
    let values = v_heads * head_dim;
    let q = random_f32(rows * keys, 3701);
    let k = random_f32(rows * keys, 3702);
    let v = random_f32(rows * values, 3703);
    let gate = random_f32(rows * v_heads, 3704);
    let beta = random_f32(rows * v_heads, 3705);
    let start = random_f32(v_heads * head_dim * head_dim, 3706);

    let mut want_state = cpu_f32(&c, &start);
    let mut want = c.alloc(rows * values * 4).unwrap();
    c.gdn_delta_rule_rows(
        &cpu_f32(&c, &q),
        &cpu_f32(&c, &k),
        &cpu_f32(&c, &v),
        &cpu_f32(&c, &gate),
        &cpu_f32(&c, &beta),
        &mut want_state,
        k_heads,
        v_heads,
        head_dim,
        rows,
        &mut want,
    )
    .unwrap();

    let mut got_state = g.upload_bytes(&f32_bytes(&start)).unwrap();
    let mut got = g.alloc_bytes(rows * values * 4).unwrap();
    g.reset_stats();
    g.gdn_delta_rule_rows(
        &g.upload_bytes(&f32_bytes(&q)).unwrap(),
        &g.upload_bytes(&f32_bytes(&k)).unwrap(),
        &g.upload_bytes(&f32_bytes(&v)).unwrap(),
        &g.upload_bytes(&f32_bytes(&gate)).unwrap(),
        &g.upload_bytes(&f32_bytes(&beta)).unwrap(),
        &mut got_state,
        k_heads,
        v_heads,
        head_dim,
        rows,
        &mut got,
    )
    .unwrap();
    g.sync_stream().unwrap();
    assert_close(
        "gdn_delta_rule_rows out",
        &cuda_read(&g, &got),
        &cpu_read(&c, &want),
    );
    assert_close(
        "gdn_delta_rule_rows state",
        &cuda_read(&g, &got_state),
        &cpu_read(&c, &want_state),
    );

    let names = g
        .launch_histogram()
        .expect("the card backend counts its launches by name");
    let launches: u64 = names.iter().map(|(_, count)| *count).sum();
    assert_eq!(launches, 1, "the scan of a window is one launch: {names:?}");

    // A token of the scan is that token on its own, and the state a token at a
    // time leaves is the state the scan leaves.
    let whole = cuda_read(&g, &got);
    let mut alone_state = g.upload_bytes(&f32_bytes(&start)).unwrap();
    for t in 0..rows {
        let mut alone = g.alloc_bytes(values * 4).unwrap();
        g.gdn_delta_rule(
            &g.upload_bytes(&f32_bytes(&q[t * keys..(t + 1) * keys]))
                .unwrap(),
            &g.upload_bytes(&f32_bytes(&k[t * keys..(t + 1) * keys]))
                .unwrap(),
            &g.upload_bytes(&f32_bytes(&v[t * values..(t + 1) * values]))
                .unwrap(),
            &g.upload_bytes(&f32_bytes(&gate[t * v_heads..(t + 1) * v_heads]))
                .unwrap(),
            &g.upload_bytes(&f32_bytes(&beta[t * v_heads..(t + 1) * v_heads]))
                .unwrap(),
            &mut alone_state,
            k_heads,
            v_heads,
            head_dim,
            &mut alone,
        )
        .unwrap();
        assert_eq!(
            &whole[t * values..(t + 1) * values],
            &cuda_read(&g, &alone)[..],
            "token {t} of the scan is that token on its own"
        );
    }
    assert_eq!(
        cuda_read(&g, &got_state),
        cuda_read(&g, &alone_state),
        "the scan leaves the state a token at a time leaves"
    );

    refuses(
        "gdn_delta_rule_rows of a window it does not hold",
        g.gdn_delta_rule_rows(
            &g.upload_bytes(&f32_bytes(&q[..keys])).unwrap(),
            &g.upload_bytes(&f32_bytes(&k[..keys])).unwrap(),
            &g.upload_bytes(&f32_bytes(&v[..values])).unwrap(),
            &g.upload_bytes(&f32_bytes(&gate[..v_heads])).unwrap(),
            &g.upload_bytes(&f32_bytes(&beta[..v_heads])).unwrap(),
            &mut got_state,
            k_heads,
            v_heads,
            head_dim,
            rows,
            &mut got,
        ),
    );
    refuses(
        "gdn_delta_rule_rows of heads that do not divide",
        g.gdn_delta_rule_rows(
            &g.upload_bytes(&f32_bytes(&q)).unwrap(),
            &g.upload_bytes(&f32_bytes(&k)).unwrap(),
            &g.upload_bytes(&f32_bytes(&v)).unwrap(),
            &g.upload_bytes(&f32_bytes(&gate)).unwrap(),
            &g.upload_bytes(&f32_bytes(&beta)).unwrap(),
            &mut got_state,
            5,
            v_heads,
            head_dim,
            rows,
            &mut got,
        ),
    );
}

/// A head that the threads sharing a row do not divide evenly: some threads own
/// one element more than the others, and a head narrower than the group leaves
/// threads with nothing. The scan still answers what the reference answers, and
/// still leaves the state a token at a time leaves.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn gdn_delta_rule_rows_splits_a_head_the_group_does_not_divide() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    // A hundred is not a multiple of any power of two a warp holds, and it is
    // wider than a head of eight, so both the whole spans and the remainder
    // are read by threads that share a row.
    let (k_heads, v_heads, head_dim, rows) = (2usize, 4usize, 100usize, 3usize);
    let keys = k_heads * head_dim;
    let values = v_heads * head_dim;
    let q = random_f32(rows * keys, 3901);
    let k = random_f32(rows * keys, 3902);
    let v = random_f32(rows * values, 3903);
    let gate = random_f32(rows * v_heads, 3904);
    let beta = random_f32(rows * v_heads, 3905);
    let start = random_f32(v_heads * head_dim * head_dim, 3906);

    let mut want_state = cpu_f32(&c, &start);
    let mut want = c.alloc(rows * values * 4).unwrap();
    c.gdn_delta_rule_rows(
        &cpu_f32(&c, &q),
        &cpu_f32(&c, &k),
        &cpu_f32(&c, &v),
        &cpu_f32(&c, &gate),
        &cpu_f32(&c, &beta),
        &mut want_state,
        k_heads,
        v_heads,
        head_dim,
        rows,
        &mut want,
    )
    .unwrap();

    let mut got_state = g.upload_bytes(&f32_bytes(&start)).unwrap();
    let mut got = g.alloc_bytes(rows * values * 4).unwrap();
    g.reset_stats();
    g.gdn_delta_rule_rows(
        &g.upload_bytes(&f32_bytes(&q)).unwrap(),
        &g.upload_bytes(&f32_bytes(&k)).unwrap(),
        &g.upload_bytes(&f32_bytes(&v)).unwrap(),
        &g.upload_bytes(&f32_bytes(&gate)).unwrap(),
        &g.upload_bytes(&f32_bytes(&beta)).unwrap(),
        &mut got_state,
        k_heads,
        v_heads,
        head_dim,
        rows,
        &mut got,
    )
    .unwrap();
    g.sync_stream().unwrap();
    assert_close(
        "an uneven head, out",
        &cuda_read(&g, &got),
        &cpu_read(&c, &want),
    );
    assert_close(
        "an uneven head, state",
        &cuda_read(&g, &got_state),
        &cpu_read(&c, &want_state),
    );

    let names = g
        .launch_histogram()
        .expect("the card backend counts its launches by name");
    let launches: u64 = names.iter().map(|(_, count)| *count).sum();
    assert_eq!(launches, 1, "the scan of a window is one launch: {names:?}");

    // The scan and a token at a time share the partition and the reduction, so
    // they agree to the last bit whatever the split leaves over.
    let whole = cuda_read(&g, &got);
    let mut alone_state = g.upload_bytes(&f32_bytes(&start)).unwrap();
    for t in 0..rows {
        let mut alone = g.alloc_bytes(values * 4).unwrap();
        g.gdn_delta_rule(
            &g.upload_bytes(&f32_bytes(&q[t * keys..(t + 1) * keys]))
                .unwrap(),
            &g.upload_bytes(&f32_bytes(&k[t * keys..(t + 1) * keys]))
                .unwrap(),
            &g.upload_bytes(&f32_bytes(&v[t * values..(t + 1) * values]))
                .unwrap(),
            &g.upload_bytes(&f32_bytes(&gate[t * v_heads..(t + 1) * v_heads]))
                .unwrap(),
            &g.upload_bytes(&f32_bytes(&beta[t * v_heads..(t + 1) * v_heads]))
                .unwrap(),
            &mut alone_state,
            k_heads,
            v_heads,
            head_dim,
            &mut alone,
        )
        .unwrap();
        assert_eq!(
            &whole[t * values..(t + 1) * values],
            &cuda_read(&g, &alone)[..],
            "token {t} of the scan is that token on its own"
        );
    }
    assert_eq!(
        cuda_read(&g, &got_state),
        cuda_read(&g, &alone_state),
        "the scan leaves the state a token at a time leaves"
    );
}

/// A window is rotated by one launch, and every token of it is rotated by its
/// own position: the window is what a token at a time leaves, bit for bit.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn rope_imrope_rows_rotates_every_token_by_its_own_position() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let heads = 4usize;
    let head_dim = 8usize;
    let rows = 5usize;
    let first = 11usize;
    let p = RopeParams {
        heads,
        head_dim,
        rope_dim: 8,
        pos: first,
        base: 10_000.0,
        freq_scale: 1.0,
        mscale: 1.0,
    };
    let sections = [1, 1, 1, 0];
    let row_len = heads * head_dim;
    let x = random_f32(rows * row_len, 91);

    let mut want = cpu_f32(&c, &x);
    c.rope_imrope_rows(&mut want, p, rows, sections).unwrap();
    let mut got = g.upload_bytes(&f32_bytes(&x)).unwrap();
    g.reset_stats();
    g.rope_imrope_rows(&mut got, p, rows, sections).unwrap();
    g.sync_stream().unwrap();
    assert_close(
        "rope_imrope_rows",
        &cuda_read(&g, &got),
        &cpu_read(&c, &want),
    );

    // Every token of the window is the token on its own, rotated by the
    // position of that token and not by the position of the first token.
    let whole = cuda_read(&g, &got);
    for row in 0..rows {
        let alone_params = RopeParams {
            pos: first + row,
            ..p
        };
        let mut alone = g
            .upload_bytes(&f32_bytes(&x[row * row_len..(row + 1) * row_len]))
            .unwrap();
        g.rope_imrope(&mut alone, alone_params, sections).unwrap();
        g.sync_stream().unwrap();
        assert_eq!(
            &whole[row * row_len..(row + 1) * row_len],
            &cuda_read(&g, &alone)[..],
            "token {row} of the window is that token rotated at {}",
            first + row
        );
    }

    let names = g
        .launch_histogram()
        .expect("the card backend counts its launches by name");
    let window_launches: u64 = names
        .iter()
        .filter(|(name, _)| name == "rope_imrope_rows")
        .map(|(_, count)| *count)
        .sum();
    assert_eq!(window_launches, 1, "a window is one launch: {names:?}");

    refuses(
        "rope_imrope_rows of a negative section",
        g.rope_imrope_rows(&mut got, p, rows, [-1, 1, 1, 0]),
    );
}

/// The split of a window is the split of every token of it, and it is one
/// launch for the whole window.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn split_q_gate_rows_is_every_token_split_on_its_own() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let heads = 4usize;
    let head_dim = 6usize;
    let rows = 7usize;
    let total = heads * head_dim;
    let src = random_f32(rows * 2 * total, 23);

    let mut want_q = c.alloc(rows * total * 4).unwrap();
    let mut want_gate = c.alloc(rows * total * 4).unwrap();
    c.split_q_gate_rows(
        &cpu_f32(&c, &src),
        heads,
        head_dim,
        rows,
        &mut want_q,
        &mut want_gate,
    )
    .unwrap();

    let mut got_q = g.alloc_bytes(rows * total * 4).unwrap();
    let mut got_gate = g.alloc_bytes(rows * total * 4).unwrap();
    let dev_src = g.upload_bytes(&f32_bytes(&src)).unwrap();
    g.reset_stats();
    g.split_q_gate_rows(&dev_src, heads, head_dim, rows, &mut got_q, &mut got_gate)
        .unwrap();
    g.sync_stream().unwrap();
    assert_close(
        "split_q_gate_rows q",
        &cuda_read(&g, &got_q),
        &cpu_read(&c, &want_q),
    );
    assert_close(
        "split_q_gate_rows gate",
        &cuda_read(&g, &got_gate),
        &cpu_read(&c, &want_gate),
    );

    let whole_q = cuda_read(&g, &got_q);
    let whole_gate = cuda_read(&g, &got_gate);
    for row in 0..rows {
        let row_src = g
            .upload_bytes(&f32_bytes(&src[row * 2 * total..(row + 1) * 2 * total]))
            .unwrap();
        let mut alone_q = g.alloc_bytes(total * 4).unwrap();
        let mut alone_gate = g.alloc_bytes(total * 4).unwrap();
        g.split_q_gate(&row_src, heads, head_dim, &mut alone_q, &mut alone_gate)
            .unwrap();
        g.sync_stream().unwrap();
        assert_eq!(
            &whole_q[row * total..(row + 1) * total],
            &cuda_read(&g, &alone_q)[..],
            "the query of token {row} of the window is that token on its own"
        );
        assert_eq!(
            &whole_gate[row * total..(row + 1) * total],
            &cuda_read(&g, &alone_gate)[..],
            "the gate of token {row} of the window is that token on its own"
        );
    }

    refuses(
        "split_q_gate_rows of a window it does not hold",
        g.split_q_gate_rows(
            &g.upload_bytes(&f32_bytes(&src[..2 * total])).unwrap(),
            heads,
            head_dim,
            rows,
            &mut got_q,
            &mut got_gate,
        ),
    );
}

/// The indexer scores a whole window in one launch, and the score of a token
/// is the score that token gets on its own.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn indexer_score_rows_scores_every_token_of_a_window() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let heads = 4usize;
    let head_dim = 16usize;
    let pools = 9usize;
    let rows = 6usize;
    let q = random_f32(rows * heads * head_dim, 5);
    let pooled = random_f32(pools * head_dim, 17);

    let mut want = c.alloc(rows * pools * 4).unwrap();
    c.indexer_score_rows(
        &cpu_f32(&c, &q),
        &cpu_f32(&c, &pooled),
        heads,
        head_dim,
        pools,
        rows,
        &mut want,
    )
    .unwrap();

    let mut got = g.alloc_bytes(rows * pools * 4).unwrap();
    g.reset_stats();
    g.indexer_score_rows(
        &g.upload_bytes(&f32_bytes(&q)).unwrap(),
        &g.upload_bytes(&f32_bytes(&pooled)).unwrap(),
        heads,
        head_dim,
        pools,
        rows,
        &mut got,
    )
    .unwrap();
    g.sync_stream().unwrap();
    assert_close(
        "indexer_score_rows",
        &cuda_read(&g, &got),
        &cpu_read(&c, &want),
    );

    let whole = cuda_read(&g, &got);
    let dev_pooled = g.upload_bytes(&f32_bytes(&pooled)).unwrap();
    for row in 0..rows {
        let mut alone = g.alloc_bytes(pools * 4).unwrap();
        g.indexer_score(
            &g.upload_bytes(&f32_bytes(
                &q[row * heads * head_dim..(row + 1) * heads * head_dim],
            ))
            .unwrap(),
            &dev_pooled,
            heads,
            head_dim,
            pools,
            &mut alone,
        )
        .unwrap();
        g.sync_stream().unwrap();
        assert_eq!(
            &whole[row * pools..(row + 1) * pools],
            &cuda_read(&g, &alone)[..],
            "the scores of token {row} of the window are that token on its own"
        );
    }

    let names = g
        .launch_histogram()
        .expect("the card backend counts its launches by name");
    let window_launches: u64 = names
        .iter()
        .filter(|(name, _)| name == "indexer_score_rows")
        .map(|(_, count)| *count)
        .sum();
    assert_eq!(window_launches, 1, "a window is one launch: {names:?}");

    refuses(
        "indexer_score_rows of a window it does not hold",
        g.indexer_score_rows(
            &g.upload_bytes(&f32_bytes(&q[..heads * head_dim])).unwrap(),
            &dev_pooled,
            heads,
            head_dim,
            pools,
            rows,
            &mut got,
        ),
    );
}
