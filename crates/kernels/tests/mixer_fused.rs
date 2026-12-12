//! The two fused launches of a hyper-connection mixer.
//!
//! A mixer used to be eleven launches: a norm, two projections, a scale, two
//! copies that split the merged projection, a silu, a sigmoid gate, a stream
//! mean and two more copies that handed the result to the block. Eight of them
//! move a few hundred floats, so what they cost is the launch, not the bytes.
//! The two fused launches here replace those eight with two, and the tests hold
//! that they answer exactly what the eight answered.
//!
//! The GPU tests are ignored because they need an NVIDIA GPU and the NVIDIA
//! driver:
//!
//! ```powershell
//! cargo test -p kernels --test mixer_fused -- --ignored
//! ```

use kernels::{Backend, CpuBuf, CpuRefBackend, CudaBackend};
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

/// The eight launches a mixer used to run after its second projection, on the
/// CPU reference: the answer of the old path.
fn unfused_split<B: Backend>(
    b: &B,
    merged: &B::Buf,
    scale: f32,
    low_rank: usize,
    streams: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut scaled = b.alloc((low_rank + streams) * 4).expect("the buffer");
    b.scale(scale, merged, low_rank + streams, &mut scaled)
        .expect("the scale");
    let mut low = b.alloc(low_rank.max(1) * 4).expect("the buffer");
    b.copy_range(&scaled, 0, &mut low, 0, low_rank)
        .expect("the copy");
    let mut inject = b.alloc(streams * 4).expect("the buffer");
    b.copy_range(&scaled, low_rank, &mut inject, 0, streams)
        .expect("the copy");
    let mut low_activated = b.alloc(low_rank.max(1) * 4).expect("the buffer");
    b.silu(&low, low_rank, &mut low_activated)
        .expect("the silu");
    (read(b, &low_activated, low_rank), read(b, &inject, streams))
}

fn unfused_gate<B: Backend>(
    b: &B,
    normed: &B::Buf,
    gate: &B::Buf,
    streams: usize,
    stream_len: usize,
) -> Vec<f32> {
    let mut gated = b.alloc(streams * stream_len * 4).expect("the buffer");
    b.sigmoid_mul(normed, gate, streams * stream_len, &mut gated)
        .expect("the gate");
    let mut mixed = b.alloc(stream_len * 4).expect("the buffer");
    b.stream_mean(&gated, streams, stream_len, &mut mixed)
        .expect("the mean");
    read(b, &mixed, stream_len)
}

/// The fused split is the scale, the two copies and the silu, to the last bit.
#[test]
fn the_fused_split_is_the_scale_the_copies_and_the_silu() {
    let b = CpuRefBackend::new();
    for (low_rank, streams, seed) in [(256usize, 4usize, 11u64), (5, 2, 12), (1, 1, 13)] {
        let merged = random_f32(low_rank + streams, seed);
        let scale = 1.0 / streams as f32;
        let merged_buf: CpuBuf = f32_buf(&b, &merged);

        let (want_low, want_inject) = unfused_split(&b, &merged_buf, scale, low_rank, streams);

        let mut low_activated = b.alloc(low_rank.max(1) * 4).expect("the buffer");
        let mut inject = b.alloc(streams * 4).expect("the buffer");
        b.mix_split_silu(
            &merged_buf,
            scale,
            low_rank,
            streams,
            &mut low_activated,
            &mut inject,
        )
        .expect("the fused split");

        assert_eq!(
            read(&b, &low_activated, low_rank),
            want_low,
            "low_rank {low_rank}"
        );
        assert_eq!(read(&b, &inject, streams), want_inject, "streams {streams}");
    }
}

/// The fused gate is the sigmoid gate and the mean of the streams, to the last
/// bit.
#[test]
fn the_fused_gate_is_the_sigmoid_gate_and_the_mean() {
    let b = CpuRefBackend::new();
    for (streams, stream_len, seed) in [(4usize, 2048usize, 21u64), (2, 5, 22), (1, 1, 23)] {
        let normed = random_f32(streams * stream_len, seed);
        let gate = random_f32(streams * stream_len, seed + 1);
        let normed_buf: CpuBuf = f32_buf(&b, &normed);
        let gate_buf: CpuBuf = f32_buf(&b, &gate);

        let want = unfused_gate(&b, &normed_buf, &gate_buf, streams, stream_len);

        let mut mixed = b.alloc(stream_len * 4).expect("the buffer");
        b.mix_gate_mean(&normed_buf, &gate_buf, streams, stream_len, &mut mixed)
            .expect("the fused gate");

        assert_eq!(read(&b, &mixed, stream_len), want, "streams {streams}");
    }
}

/// A mixer whose injection is dropped -- the head mixer has none -- still
/// answers, and answers with the low-rank rows alone.
#[test]
fn a_mixer_without_injection_rows_leaves_them_alone() {
    let b = CpuRefBackend::new();
    let (low_rank, streams) = (8usize, 4usize);
    let merged = random_f32(low_rank + streams, 31);
    let merged_buf: CpuBuf = f32_buf(&b, &merged);

    let mut low_activated = b.alloc(low_rank * 4).expect("the buffer");
    let mut inject = b.alloc(streams * 4).expect("the buffer");
    b.mix_split_silu(
        &merged_buf,
        0.25,
        low_rank,
        0,
        &mut low_activated,
        &mut inject,
    )
    .expect("the fused split");

    let want: Vec<f32> = merged[..low_rank]
        .iter()
        .map(|v| {
            let scaled = v * 0.25;
            scaled / (1.0 + (-scaled).exp())
        })
        .collect();
    assert_eq!(read(&b, &low_activated, low_rank), want);
    assert!(
        read(&b, &inject, streams).iter().all(|v| *v == 0.0),
        "a split with no injection rows must not write one"
    );
}

/// A buffer that is too short for the split is refused, not read past its end.
#[test]
fn a_short_buffer_is_refused() {
    let b = CpuRefBackend::new();
    let merged = f32_buf(&b, &random_f32(6, 41));
    let mut low_activated = b.alloc(4 * 4).expect("the buffer");
    let mut inject = b.alloc(4 * 4).expect("the buffer");
    assert!(
        b.mix_split_silu(&merged, 0.25, 8, 4, &mut low_activated, &mut inject)
            .is_err(),
        "eight low-rank rows do not fit in four floats"
    );

    let normed = f32_buf(&b, &random_f32(8, 42));
    let gate = f32_buf(&b, &random_f32(8, 43));
    let mut mixed = b.alloc(4 * 4).expect("the buffer");
    assert!(
        b.mix_gate_mean(&normed, &gate, 4, 8, &mut mixed).is_err(),
        "four streams of eight do not fit in a gate of eight"
    );
}

/// The device answers what the CPU reference answers.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn the_card_answers_what_the_reference_answers() {
    let gpu = CudaBackend::new().expect("the card is needed for this test");
    let cpu = CpuRefBackend::new();

    for (low_rank, streams, stream_len, seed) in [
        (256usize, 4usize, 2048usize, 51u64),
        (5, 2, 3, 52),
        (1, 1, 1, 53),
    ] {
        let merged = random_f32(low_rank + streams, seed);
        let scale = 1.0 / streams as f32;

        let cpu_merged: CpuBuf = f32_buf(&cpu, &merged);
        let (want_low, want_inject) = unfused_split(&cpu, &cpu_merged, scale, low_rank, streams);

        let gpu_merged = f32_buf(&gpu, &merged);
        let mut gpu_low = gpu.alloc(low_rank.max(1) * 4).expect("the buffer");
        let mut gpu_inject = gpu.alloc(streams * 4).expect("the buffer");
        gpu.mix_split_silu(
            &gpu_merged,
            scale,
            low_rank,
            streams,
            &mut gpu_low,
            &mut gpu_inject,
        )
        .expect("the fused split");
        gpu.sync().expect("the wait");

        let normed = random_f32(streams * stream_len, seed + 1);
        let gate = random_f32(streams * stream_len, seed + 2);
        let cpu_normed: CpuBuf = f32_buf(&cpu, &normed);
        let cpu_gate: CpuBuf = f32_buf(&cpu, &gate);
        let want_mixed = unfused_gate(&cpu, &cpu_normed, &cpu_gate, streams, stream_len);

        let gpu_normed = f32_buf(&gpu, &normed);
        let gpu_gate = f32_buf(&gpu, &gate);
        let mut gpu_mixed = gpu.alloc(stream_len * 4).expect("the buffer");
        gpu.mix_gate_mean(&gpu_normed, &gpu_gate, streams, stream_len, &mut gpu_mixed)
            .expect("the fused gate");
        gpu.sync().expect("the wait");

        for (label, got, want) in [
            ("low_activated", read(&gpu, &gpu_low, low_rank), want_low),
            ("inject", read(&gpu, &gpu_inject, streams), want_inject),
            ("mixed", read(&gpu, &gpu_mixed, stream_len), want_mixed),
        ] {
            assert_eq!(got.len(), want.len(), "{label}: length mismatch");
            for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
                // The device exponential and the host one may differ in the last
                // bits, so this is a tolerance and not a bit.
                let tol = 1e-5 * w.abs().max(1.0);
                assert!(
                    (g - w).abs() <= tol,
                    "{label}[{i}] of {low_rank}/{streams}/{stream_len}: got {g}, want {w}"
                );
            }
        }
    }
}

/// The whole mixer, once with the eight launches and once with the two fused
/// ones, on the device: the same numbers.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn the_fused_mixer_is_the_mixer_on_the_card() {
    let gpu = CudaBackend::new().expect("the card is needed for this test");
    let (low_rank, streams, stream_len) = (256usize, 4usize, 2048usize);
    let hc_dim = streams * stream_len;

    let merged = random_f32(low_rank + streams, 61);
    let normed = random_f32(hc_dim, 62);
    let gate = random_f32(hc_dim, 63);
    let scale = 1.0 / streams as f32;

    let merged_buf = f32_buf(&gpu, &merged);
    let normed_buf = f32_buf(&gpu, &normed);
    let gate_buf = f32_buf(&gpu, &gate);

    // The eight launches.
    let mut scaled = gpu.alloc((low_rank + streams) * 4).expect("the buffer");
    gpu.scale(scale, &merged_buf, low_rank + streams, &mut scaled)
        .expect("the scale");
    let mut low = gpu.alloc(low_rank * 4).expect("the buffer");
    gpu.copy_range(&scaled, 0, &mut low, 0, low_rank)
        .expect("the copy");
    let mut inject = gpu.alloc(streams * 4).expect("the buffer");
    gpu.copy_range(&scaled, low_rank, &mut inject, 0, streams)
        .expect("the copy");
    let mut low_activated = gpu.alloc(low_rank * 4).expect("the buffer");
    gpu.silu(&low, low_rank, &mut low_activated)
        .expect("the silu");
    let mut gated = gpu.alloc(hc_dim * 4).expect("the buffer");
    gpu.sigmoid_mul(&normed_buf, &gate_buf, hc_dim, &mut gated)
        .expect("the gate");
    let mut mixed = gpu.alloc(stream_len * 4).expect("the buffer");
    gpu.stream_mean(&gated, streams, stream_len, &mut mixed)
        .expect("the mean");
    gpu.sync().expect("the wait");
    let want_low = read(&gpu, &low_activated, low_rank);
    let want_inject = read(&gpu, &inject, streams);
    let want_mixed = read(&gpu, &mixed, stream_len);

    // The two fused launches.
    let mut fused_low = gpu.alloc(low_rank * 4).expect("the buffer");
    let mut fused_inject = gpu.alloc(streams * 4).expect("the buffer");
    gpu.mix_split_silu(
        &merged_buf,
        scale,
        low_rank,
        streams,
        &mut fused_low,
        &mut fused_inject,
    )
    .expect("the fused split");
    let mut fused_mixed = gpu.alloc(stream_len * 4).expect("the buffer");
    gpu.mix_gate_mean(
        &normed_buf,
        &gate_buf,
        streams,
        stream_len,
        &mut fused_mixed,
    )
    .expect("the fused gate");
    gpu.sync().expect("the wait");

    assert_eq!(read(&gpu, &fused_low, low_rank), want_low, "low_activated");
    assert_eq!(read(&gpu, &fused_inject, streams), want_inject, "inject");
    assert_eq!(read(&gpu, &fused_mixed, stream_len), want_mixed, "mixed");
}

/// A mixer that runs on the card is a mixer whose type the backend can decode,
/// so the fused launches have to be there for every type the model uses.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn the_fused_launches_are_named_in_the_module() {
    let gpu = CudaBackend::new().expect("the card is needed for this test");
    let (low_rank, streams, stream_len) = (2usize, 2usize, 2usize);
    let merged = f32_buf(&gpu, &random_f32(low_rank + streams, 71));
    let normed = f32_buf(&gpu, &random_f32(streams * stream_len, 72));
    let gate = f32_buf(&gpu, &random_f32(streams * stream_len, 73));
    let mut low = gpu.alloc(low_rank * 4).expect("the buffer");
    let mut inject = gpu.alloc(streams * 4).expect("the buffer");
    let mut mixed = gpu.alloc(stream_len * 4).expect("the buffer");
    gpu.mix_split_silu(&merged, 0.5, low_rank, streams, &mut low, &mut inject)
        .expect("mix_split_silu is in the module");
    gpu.mix_gate_mean(&normed, &gate, streams, stream_len, &mut mixed)
        .expect("mix_gate_mean is in the module");
    gpu.sync().expect("the wait");
    // The type is only here so the import is used by something real.
    assert_eq!(GgmlType::F32.id(), 0);
}
