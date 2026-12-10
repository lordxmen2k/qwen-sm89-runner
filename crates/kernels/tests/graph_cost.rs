//! What a captured graph costs against the launches it replaces.
//!
//! A token of this engine is a little over two thousand launches, and the host
//! time of those launches is a large part of the token. A CUDA graph records a
//! sequence of launches once and replays it with one call, so the question this
//! answers is how much of that host time a graph gives back, measured in this
//! backend with the kernels and the launch path a token really uses.
//!
//! It is ignored because it is a measurement and not a check:
//!
//! ```powershell
//! cargo test --release -p kernels --test graph_cost -- --ignored --nocapture
//! ```
//!
//! | variable | default | meaning |
//! |---|---|---|
//! | `BARRACUDA_GRAPH_LAUNCHES` | `50` | how many launches the graph holds |
//! | `BARRACUDA_GRAPH_REPLAYS` | `40` | how many times the graph is replayed |

use std::time::Instant;

use kernels::{Backend, CudaBackend};

fn number(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(default)
}

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver; run with --ignored"]
fn a_graph_is_measured_against_the_launches_it_replaces() {
    let launches = number("BARRACUDA_GRAPH_LAUNCHES", 50);
    let replays = number("BARRACUDA_GRAPH_REPLAYS", 40);
    let len = 2048usize;

    let g = CudaBackend::new().expect("the card opens");
    let x: Vec<f32> = (0..len).map(|at| (at as f32 * 0.0137).sin()).collect();
    let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let dev_x = g.upload_bytes(&bytes).expect("the input");
    let mut dev_y = g.alloc_bytes(len * 4).expect("the output");

    // A sequence a token really runs: an accumulation of a small vector, many
    // times, with the same arguments every time.
    let run = |g: &CudaBackend, y: &mut kernels::CudaBuf| {
        for _ in 0..launches {
            g.axpy(0.5, &dev_x, y, len).expect("the launch");
        }
    };

    // The launches on their own, with the stream drained at the end so the
    // measurement is the host time of the launches and nothing else.
    run(&g, &mut dev_y);
    g.sync_stream().expect("the stream");
    let mut dev_z = g.alloc_bytes(len * 4).expect("the second output");
    let started = Instant::now();
    run(&g, &mut dev_z);
    let host_of_launches = started.elapsed();
    g.sync_stream().expect("the stream");

    // The same sequence recorded once and replayed. The graph writes the
    // buffer it was captured with, so the buffer it is checked on is the one
    // the capture was given.
    let mut dev_w = g.alloc_bytes(len * 4).expect("the third output");
    g.begin_capture().expect("the capture starts");
    run(&g, &mut dev_w);
    let graph = g.end_capture().expect("the capture ends");
    g.sync_stream().expect("the stream");

    // What one replay computes is what the launches computed.
    graph.launch().expect("the replay");
    g.sync_stream().expect("the stream");
    let mut raw = vec![0u8; len * 4];
    g.download_bytes(&dev_w, &mut raw).expect("the download");
    let got: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let want: Vec<f32> = x.iter().map(|v| v * 0.5 * launches as f32).collect();
    for (at, (got, want)) in got.iter().zip(want.iter()).enumerate() {
        let tol = 1e-3 * want.abs().max(1.0);
        assert!(
            (got - want).abs() <= tol,
            "element {at}: got {got}, want {want}"
        );
    }

    let started = Instant::now();
    for _ in 0..replays {
        graph.launch().expect("the replay");
    }
    let host_of_replays = started.elapsed();
    g.sync_stream().expect("the stream");

    let per_launch_us = host_of_launches.as_secs_f64() * 1e6 / launches as f64;
    let per_replay_us = host_of_replays.as_secs_f64() * 1e6 / replays as f64;
    println!(
        "{launches} launches on their own: {:.1} us of host time, {per_launch_us:.2} us a launch",
        host_of_launches.as_secs_f64() * 1e6
    );
    println!("the same {launches} launches as one graph: {per_replay_us:.2} us a replay");
    println!(
        "a token of 2361 launches would spend {:.1} ms on launches and {:.2} ms on {} graph replays",
        2361.0 * per_launch_us / 1000.0,
        (2361.0 / launches as f64) * per_replay_us / 1000.0,
        2361 / launches
    );
}

/// A copy that was recorded reads its host source again when it replays, so a
/// sequence that was recorded once can carry a value that changes from token to
/// token without being recorded again.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver; run with --ignored"]
fn a_recorded_copy_reads_its_host_source_again_when_it_replays() {
    let len = 64usize;
    let g = CudaBackend::new().expect("the card opens");
    let mut host = vec![0u8; len * 4];
    let mut dev = g.alloc_bytes(len * 4).expect("the buffer");
    let mut out = g.alloc_bytes(len * 4).expect("the output");

    let fill = |host: &mut Vec<u8>, value: f32| {
        for at in 0..len {
            host[at * 4..at * 4 + 4].copy_from_slice(&value.to_le_bytes());
        }
    };
    let read = |g: &CudaBackend, out: &kernels::CudaBuf| {
        g.sync_stream().expect("the stream");
        let mut raw = vec![0u8; len * 4];
        g.download_bytes(out, &mut raw).expect("the download");
        raw.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect::<Vec<f32>>()
    };

    fill(&mut host, 1.0);
    g.capture_begin().expect("the capture starts");
    g.upload_into(&mut dev, &host).expect("the copy");
    g.scale(2.0, &dev, len, &mut out).expect("the launch");
    g.capture_end(9).expect("the capture ends");

    assert!(g.replay(9).expect("the replay"), "the slot was recorded");
    let first = read(&g, &out);
    assert!(
        first.iter().all(|v| (v - 2.0).abs() < 1e-6),
        "a copy of one scaled by two is two: {first:?}"
    );

    // The same host bytes, changed in place, and the recording replayed again.
    fill(&mut host, 3.0);
    assert!(g.replay(9).expect("the replay"), "the slot was recorded");
    let second = read(&g, &out);
    assert!(
        second.iter().all(|v| (v - 6.0).abs() < 1e-6),
        "a copy that was recorded reads its source again: {second:?}"
    );
}

/// A gather that was recorded reads the offsets of its caller when it replays,
/// so a recorded layer of experts can be handed the experts of the next token
/// without being recorded again.
///
/// The offsets are the only thing about a mixture-of-experts layer that changes
/// from one token to the next: the weights live in one slab whose address never
/// moves, and the offsets say which part of it the token reads.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver; run with --ignored"]
fn a_recorded_gather_reads_the_offsets_of_its_caller_when_it_replays() {
    let (rows, cols) = (4usize, 64usize);
    let g = CudaBackend::new().expect("the card opens");

    // Two matrices one after the other: the first answers `cols`, the second
    // twice that, so an output that came from the wrong one is unmistakable.
    let matrix_bytes = rows * cols * 4;
    let mut weights = vec![0u8; 2 * matrix_bytes];
    for at in 0..rows * cols {
        weights[at * 4..at * 4 + 4].copy_from_slice(&1.0f32.to_le_bytes());
        weights[matrix_bytes + at * 4..matrix_bytes + at * 4 + 4]
            .copy_from_slice(&2.0f32.to_le_bytes());
    }
    let x: Vec<u8> = (0..cols).flat_map(|_| 1.0f32.to_le_bytes()).collect();

    let gw = g.upload_bytes(&weights).expect("the weights");
    let gx = g.upload_bytes(&x).expect("the input");
    let mut gy = g.alloc_bytes(rows * 4).expect("the output");
    let mut offsets: Vec<u64> = vec![0];

    let read = |g: &CudaBackend, out: &kernels::CudaBuf| {
        g.sync_stream().expect("the stream");
        let mut raw = vec![0u8; rows * 4];
        g.download_bytes(out, &mut raw).expect("the download");
        raw.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect::<Vec<f32>>()
    };

    // The buffer the gather copies its offsets into has to exist before the
    // recording starts: a recording that allocates replays once and then fails.
    g.reserve_gather_offsets(1)
        .expect("the buffer of the gather");
    g.capture_begin().expect("the capture starts");
    g.gemv_gather(
        quant::GgmlType::F32,
        &gw,
        &offsets,
        rows,
        cols,
        1,
        0,
        &gx,
        &mut gy,
    )
    .expect("the recorded gather");
    g.capture_end(21).expect("the capture ends");

    assert!(g.replay(21).expect("the replay"), "the slot was recorded");
    let first = read(&g, &gy);
    assert!(
        first.iter().all(|v| (v - cols as f32).abs() < 1e-3),
        "the first matrix answers the sum of the input: {first:?}"
    );

    // The offsets of the next token, written into the list the recording was
    // given, and the recording replayed without being recorded again.
    offsets[0] = matrix_bytes as u64;
    assert!(g.replay(21).expect("the replay"), "the slot was recorded");
    let second = read(&g, &gy);
    assert!(
        second.iter().all(|v| (v - 2.0 * cols as f32).abs() < 1e-3),
        "a recorded gather reads the offsets of its caller again: {second:?}"
    );
}

/// A backend that cannot record says so, so a caller asks instead of finding
/// out from an error in the middle of a token.
#[test]
fn a_backend_that_cannot_record_says_so() {
    let cpu = kernels::CpuRefBackend::new();
    assert!(
        !cpu.supports_capture(),
        "the CPU reference runs every launch, it does not record one"
    );
    assert!(
        cpu.capture_begin().is_err(),
        "a backend that cannot record refuses to start"
    );
}

/// The card says it can record, which is what lets an engine ask.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver; run with --ignored"]
fn the_card_says_it_can_record() {
    let g = CudaBackend::new().expect("the card opens");
    assert!(g.supports_capture());
}

/// A recording is made in the middle of a token, while the work of the layers
/// before it is still queued on the same stream, and a recording of an earlier
/// layer may itself be in flight. So a capture has to be possible with work
/// pending, and with a graph of its own pending.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver; run with --ignored"]
fn a_capture_starts_while_work_is_still_queued_on_the_stream() {
    let len = 512usize;
    let g = CudaBackend::new().expect("the card opens");
    let x: Vec<u8> = (0..len).flat_map(|_| 1.0f32.to_le_bytes()).collect();
    let dev_x = g.upload_bytes(&x).expect("the input");
    let mut dev_y = g.alloc_bytes(len * 4).expect("the output");

    // The first recording, standing in for the token mixer of a layer.
    g.capture_begin().expect("the first capture starts");
    g.axpy(0.5, &dev_x, &mut dev_y, len).expect("the launch");
    g.capture_end(41).expect("the first capture ends");

    // A hundred launches of plain work, none of it waited for.
    for _ in 0..100 {
        g.axpy(0.25, &dev_x, &mut dev_y, len).expect("the launch");
    }
    assert!(g.replay(41).expect("the replay"), "the slot was recorded");

    // The second recording, made while all of that is still queued.
    g.reserve_gather_offsets(1)
        .expect("the buffer of the gather");
    g.capture_begin().expect("the second capture starts");
    g.gemv_gather(
        quant::GgmlType::F32,
        &dev_x,
        &[0u64],
        8,
        64,
        1,
        0,
        &dev_x,
        &mut dev_y,
    )
    .expect("the recorded gather");
    g.capture_end(42).expect("the second capture ends");

    assert!(g.replay(42).expect("the replay"), "the slot was recorded");
    g.sync_stream().expect("the stream");
}

/// The tail of a mixture-of-experts layer, recorded operation by operation, so
/// the first prefix that cannot be replayed names the operation that is not
/// recordable.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver; run with --ignored"]
fn every_prefix_of_the_tail_of_a_layer_of_experts_replays() {
    use quant::GgmlType;

    let (hidden, width, shared, used) = (32usize, 16usize, 24usize, 4usize);
    let g = CudaBackend::new().expect("the card opens");

    let ones = |n: usize| -> Vec<u8> { (0..n).flat_map(|_| 1.0f32.to_le_bytes()).collect() };
    let slab = g
        .upload_bytes(&ones(used * (width + width + hidden) * hidden))
        .expect("the slab");
    let x = g.upload_bytes(&ones(hidden)).expect("the input");
    let moe_gate = g.alloc_bytes(used * width * 4).expect("the gate");
    let moe_up = g.alloc_bytes(used * width * 4).expect("the up");
    let moe_tmp = g.alloc_bytes(used * width * 4).expect("the swiglu");
    let moe_down = g.alloc_bytes(used * hidden * 4).expect("the down");
    let moe_weights = g.upload_bytes(&ones(used)).expect("the weights");
    let out = g.alloc_bytes(hidden * 4).expect("the output");
    let gate_input = g.upload_bytes(&ones(hidden)).expect("the gate input");
    let sh_gate = g
        .upload_bytes(&ones(shared * hidden))
        .expect("the shared gate");
    let sh_up = g
        .upload_bytes(&ones(shared * hidden))
        .expect("the shared up");
    let sh_down = g
        .upload_bytes(&ones(hidden * shared))
        .expect("the shared down");
    let scalar = g.alloc_bytes(4).expect("the scalar");
    let gate = g.alloc_bytes(shared * 4).expect("the gate");
    let up = g.alloc_bytes(shared * 4).expect("the up");
    let gate_tmp = g.alloc_bytes(shared * 4).expect("the swiglu");
    let expert_out = g.alloc_bytes(hidden * 4).expect("the expert output");
    let proj = g.alloc_bytes(hidden * 4).expect("the projection");

    let gate_offsets: Vec<u64> = vec![0; used];
    let up_offsets: Vec<u64> = vec![(width * hidden * 4) as u64; used];
    let down_offsets: Vec<u64> = vec![(2 * width * hidden * 4) as u64; used];

    /// The buffers of one tail, and the steps of it.
    struct Tail {
        slab: kernels::CudaBuf,
        x: kernels::CudaBuf,
        moe_gate: kernels::CudaBuf,
        moe_up: kernels::CudaBuf,
        moe_tmp: kernels::CudaBuf,
        moe_down: kernels::CudaBuf,
        moe_weights: kernels::CudaBuf,
        out: kernels::CudaBuf,
        gate_input: kernels::CudaBuf,
        sh_gate: kernels::CudaBuf,
        sh_up: kernels::CudaBuf,
        sh_down: kernels::CudaBuf,
        scalar: kernels::CudaBuf,
        gate: kernels::CudaBuf,
        up: kernels::CudaBuf,
        gate_tmp: kernels::CudaBuf,
        expert_out: kernels::CudaBuf,
        proj: kernels::CudaBuf,
        gate_offsets: Vec<u64>,
        up_offsets: Vec<u64>,
        down_offsets: Vec<u64>,
        hidden: usize,
        width: usize,
        shared: usize,
        used: usize,
    }

    impl Tail {
        const LABELS: [&'static str; 12] = [
            "gather gate",
            "gather up",
            "swiglu of the experts",
            "gather down",
            "weighted sum",
            "gate of the shared expert",
            "shared gate projection",
            "shared up projection",
            "swiglu of the shared expert",
            "shared down projection",
            "sigmoid of the gate",
            "accumulate",
        ];

        /// The first `upto` steps of the tail, in the order a layer runs them.
        fn run(&mut self, g: &CudaBackend, upto: usize) -> Result<(), kernels::KernelError> {
            for step in 0..upto {
                match step {
                    0 => g.gemv_gather(
                        GgmlType::F32,
                        &self.slab,
                        &self.gate_offsets,
                        self.width,
                        self.hidden,
                        self.used,
                        0,
                        &self.x,
                        &mut self.moe_gate,
                    )?,
                    1 => g.gemv_gather(
                        GgmlType::F32,
                        &self.slab,
                        &self.up_offsets,
                        self.width,
                        self.hidden,
                        self.used,
                        0,
                        &self.x,
                        &mut self.moe_up,
                    )?,
                    2 => g.silu_mul(
                        &self.moe_gate,
                        &self.moe_up,
                        self.used * self.width,
                        &mut self.moe_tmp,
                    )?,
                    3 => g.gemv_gather(
                        GgmlType::F32,
                        &self.slab,
                        &self.down_offsets,
                        self.hidden,
                        self.width,
                        self.used,
                        self.width,
                        &self.moe_tmp,
                        &mut self.moe_down,
                    )?,
                    4 => g.weighted_sum(
                        &self.moe_down,
                        &self.moe_weights,
                        self.hidden,
                        self.used,
                        &mut self.out,
                    )?,
                    5 => g.gemv(
                        GgmlType::F32,
                        &self.gate_input,
                        1,
                        self.hidden,
                        &self.x,
                        &mut self.scalar,
                    )?,
                    6 => g.gemv(
                        GgmlType::F32,
                        &self.sh_gate,
                        self.shared,
                        self.hidden,
                        &self.x,
                        &mut self.gate,
                    )?,
                    7 => g.gemv(
                        GgmlType::F32,
                        &self.sh_up,
                        self.shared,
                        self.hidden,
                        &self.x,
                        &mut self.up,
                    )?,
                    8 => g.silu_mul(&self.gate, &self.up, self.shared, &mut self.gate_tmp)?,
                    9 => g.gemv(
                        GgmlType::F32,
                        &self.sh_down,
                        self.hidden,
                        self.shared,
                        &self.gate_tmp,
                        &mut self.expert_out,
                    )?,
                    10 => g.sigmoid_scale(
                        &self.scalar,
                        &self.expert_out,
                        self.hidden,
                        &mut self.proj,
                    )?,
                    11 => g.axpy(1.0, &self.proj, &mut self.out, self.hidden)?,
                    _ => unreachable!("a step past the end of the tail"),
                }
            }
            Ok(())
        }
    }

    let mut tail = Tail {
        slab,
        x,
        moe_gate,
        moe_up,
        moe_tmp,
        moe_down,
        moe_weights,
        out,
        gate_input,
        sh_gate,
        sh_up,
        sh_down,
        scalar,
        gate,
        up,
        gate_tmp,
        expert_out,
        proj,
        gate_offsets,
        up_offsets,
        down_offsets,
        hidden,
        width,
        shared,
        used,
    };

    g.reserve_gather_offsets(used)
        .expect("the buffer of the gathers");

    for upto in 1..=Tail::LABELS.len() {
        let slot = 100 + upto as u32;
        let label = Tail::LABELS[upto - 1];
        g.capture_begin().expect("the capture starts");
        let recorded = tail.run(&g, upto);
        let ended = g.capture_end(slot);
        if let Err(err) = recorded {
            panic!("recording up to {label} ({upto} steps) failed: {err}");
        }
        if let Err(err) = ended {
            panic!("ending the capture up to {label} ({upto} steps) failed: {err}");
        }
        match g.replay(slot) {
            Ok(true) => println!("{upto:2} steps, up to {label}: replays"),
            Ok(false) => panic!("{upto} steps, up to {label}: the slot holds nothing"),
            Err(err) => panic!("{upto} steps, up to {label}: the replay failed: {err}"),
        }
        g.sync_stream().expect("the stream");
    }
}

/// The tail of a layer of experts, recorded once and replayed for every token
/// after it: three gathers of one slab whose offsets change between replays,
/// which is what a model does with the experts each token routes to.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver; run with --ignored"]
fn a_recorded_tail_of_experts_replays_for_every_token_after_it() {
    use quant::GgmlType;

    let (hidden, width, used) = (32usize, 16usize, 4usize);
    let g = CudaBackend::new().expect("the card opens");
    let ones = |n: usize| -> Vec<u8> { (0..n).flat_map(|_| 1.0f32.to_le_bytes()).collect() };

    let slab = g
        .upload_bytes(&ones(used * 2 * width * hidden))
        .expect("the slab");
    let x = g.upload_bytes(&ones(hidden)).expect("the input");
    let mut moe_gate = g.alloc_bytes(used * width * 4).expect("the gate");
    let mut moe_up = g.alloc_bytes(used * width * 4).expect("the up");
    let mut moe_tmp = g.alloc_bytes(used * width * 4).expect("the swiglu");
    let mut moe_down = g.alloc_bytes(used * hidden * 4).expect("the down");
    let moe_weights = g.upload_bytes(&ones(used)).expect("the weights");
    let mut out = g.alloc_bytes(hidden * 4).expect("the output");

    let mut gate_offsets: Vec<u64> = vec![0; used];
    let up_offsets: Vec<u64> = vec![(width * hidden * 4) as u64; used];
    let down_offsets: Vec<u64> = vec![(2 * width * hidden * 4) as u64; used];

    g.reserve_gather_offsets(used)
        .expect("the buffer of the gathers");
    g.capture_begin().expect("the capture starts");
    g.gemv_gather(
        GgmlType::F32,
        &slab,
        &gate_offsets,
        width,
        hidden,
        used,
        0,
        &x,
        &mut moe_gate,
    )
    .expect("the gate");
    g.gemv_gather(
        GgmlType::F32,
        &slab,
        &up_offsets,
        width,
        hidden,
        used,
        0,
        &x,
        &mut moe_up,
    )
    .expect("the up");
    g.silu_mul(&moe_gate, &moe_up, used * width, &mut moe_tmp)
        .expect("the swiglu");
    g.gemv_gather(
        GgmlType::F32,
        &slab,
        &down_offsets,
        hidden,
        width,
        used,
        width,
        &moe_tmp,
        &mut moe_down,
    )
    .expect("the down");
    g.weighted_sum(&moe_down, &moe_weights, hidden, used, &mut out)
        .expect("the sum");
    g.capture_end(51).expect("the capture ends");

    for token in 0..4 {
        // The next token routes to other experts: the offsets of the recording
        // are rewritten, and the recording is not made again.
        for at in 0..used {
            gate_offsets[at] = ((token + at) % (2 * width) * hidden * 4) as u64;
        }
        assert!(g.replay(51).expect("the replay"), "the slot was recorded");
        g.sync_stream().expect("the stream");
        let mut raw = vec![0u8; hidden * 4];
        g.download_bytes(&out, &mut raw).expect("the download");
        let got: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert!(
            got.iter().all(|v| v.is_finite()),
            "token {token}: the recorded tail ran: {got:?}"
        );
    }
}

/// The scratch of a gather is allocated by the first gather a backend is asked
/// for, and a recording is made of the first token, so the allocation happens
/// while the stream is recording. On a device whose memory is nearly all held by
/// a model that recording has to replay too, which is what a real run looks
/// like.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver; run with --ignored"]
fn a_gather_recorded_on_a_device_whose_memory_is_nearly_all_held_replays() {
    use quant::GgmlType;

    let (hidden, width, used) = (32usize, 16usize, 4usize);
    let g = CudaBackend::new().expect("the card opens");
    let ones = |n: usize| -> Vec<u8> { (0..n).flat_map(|_| 1.0f32.to_le_bytes()).collect() };

    // What a model that does not fit the card holds: most of the device.
    let held = match g.alloc_bytes(8 * 1024 * 1024 * 1024) {
        Ok(held) => held,
        Err(err) => {
            println!("this device cannot hold 8 GiB ({err}): nothing to measure");
            return;
        }
    };
    println!("the device holds {} bytes before the capture", held.len());

    let slab = g
        .upload_bytes(&ones(used * 2 * width * hidden))
        .expect("the slab");
    let x = g.upload_bytes(&ones(hidden)).expect("the input");
    let mut moe_gate = g.alloc_bytes(used * width * 4).expect("the gate");
    let offsets: Vec<u64> = vec![0; used];

    g.reserve_gather_offsets(used)
        .expect("the buffer of the gather");
    g.capture_begin().expect("the capture starts");
    g.gemv_gather(
        GgmlType::F32,
        &slab,
        &offsets,
        width,
        hidden,
        used,
        0,
        &x,
        &mut moe_gate,
    )
    .expect("the recorded gather");
    g.capture_end(61).expect("the capture ends");

    assert!(g.replay(61).expect("the replay"), "the slot was recorded");
    g.sync_stream().expect("the stream");
    println!("the recording replayed with the device nearly full");
}

/// A gather that would have to allocate the buffer it copies its offsets into
/// cannot be recorded.
///
/// An allocation made while a stream is recording becomes part of the
/// recording, and a recording that allocates replays once and then fails with
/// an invalid argument: the second replay has nothing to allocate from. A
/// recording that cannot be replayed twice is worse than no recording, so the
/// gather refuses rather than leaving a recording that dies on its second use.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver; run with --ignored"]
fn a_gather_that_would_have_to_allocate_cannot_be_recorded() {
    use quant::GgmlType;

    let (rows, cols, used) = (4usize, 64usize, 2usize);
    let g = CudaBackend::new().expect("the card opens");
    let ones = |n: usize| -> Vec<u8> { (0..n).flat_map(|_| 1.0f32.to_le_bytes()).collect() };

    let slab = g.upload_bytes(&ones(used * rows * cols)).expect("the slab");
    let x = g.upload_bytes(&ones(cols)).expect("the input");
    let mut y = g.alloc_bytes(used * rows * 4).expect("the output");
    let offsets: Vec<u64> = vec![0; used];

    g.capture_begin().expect("the capture starts");
    let recorded = g.gemv_gather(
        GgmlType::F32,
        &slab,
        &offsets,
        rows,
        cols,
        used,
        0,
        &x,
        &mut y,
    );
    let ended = g.capture_end(71);
    assert!(
        recorded.is_err(),
        "a gather that has to allocate must refuse while the stream is recording: {recorded:?}"
    );
    // The capture has to be closed whatever the gather said, or every later
    // launch on this stream fails.
    if let Err(err) = ended {
        println!("ending the capture of a refused gather: {err}");
    }
    g.sync_stream().expect("the stream");

    // The gather itself still works when it is not being recorded.
    g.gemv_gather(
        GgmlType::F32,
        &slab,
        &offsets,
        rows,
        cols,
        used,
        0,
        &x,
        &mut y,
    )
    .expect("the gather outside a recording");
    g.sync_stream().expect("the stream");
}

/// A gather whose buffer was asked for first is recorded once and replays as
/// many times as it is asked to, which is what a token of a model does.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver; run with --ignored"]
fn a_gather_whose_buffer_was_reserved_replays_as_many_times_as_it_is_asked() {
    use quant::GgmlType;

    let (rows, cols, used) = (4usize, 64usize, 2usize);
    let g = CudaBackend::new().expect("the card opens");
    let ones = |n: usize| -> Vec<u8> { (0..n).flat_map(|_| 1.0f32.to_le_bytes()).collect() };

    let slab = g.upload_bytes(&ones(used * rows * cols)).expect("the slab");
    let x = g.upload_bytes(&ones(cols)).expect("the input");
    let mut y = g.alloc_bytes(used * rows * 4).expect("the output");
    let offsets: Vec<u64> = vec![0; used];

    g.reserve_gather_offsets(used).expect("the buffer");
    g.capture_begin().expect("the capture starts");
    g.gemv_gather(
        GgmlType::F32,
        &slab,
        &offsets,
        rows,
        cols,
        used,
        0,
        &x,
        &mut y,
    )
    .expect("the recorded gather");
    g.capture_end(72).expect("the capture ends");

    for replay in 0..8 {
        assert!(
            g.replay(72).expect("the replay"),
            "replay {replay} of a recording that did not allocate"
        );
        g.sync_stream().expect("the stream");
    }
}

/// A slot that was recorded replays what was recorded, a slot that holds
/// nothing says so rather than failing, and forgetting a slot takes the
/// recording away.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver; run with --ignored"]
fn a_slot_replays_what_it_recorded_and_an_empty_slot_says_so() {
    let len = 512usize;
    let g = CudaBackend::new().expect("the card opens");
    let x: Vec<f32> = (0..len).map(|at| (at as f32 * 0.0113).sin()).collect();
    let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let dev_x = g.upload_bytes(&bytes).expect("the input");
    let mut dev_y = g.alloc_bytes(len * 4).expect("the output");

    assert!(
        !g.replay(7).expect("an empty slot is not an error"),
        "a slot that was never recorded holds nothing"
    );

    g.capture_begin().expect("the capture starts");
    for _ in 0..4 {
        g.axpy(0.25, &dev_x, &mut dev_y, len).expect("the launch");
    }
    g.capture_end(7).expect("the capture ends");
    g.sync_stream().expect("the stream");

    assert!(g.replay(7).expect("the replay"), "the slot was recorded");
    g.sync_stream().expect("the stream");

    let mut raw = vec![0u8; len * 4];
    g.download_bytes(&dev_y, &mut raw).expect("the download");
    let got: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let want: Vec<f32> = x.iter().map(|v| v * 0.25 * 4.0).collect();
    for (at, (got, want)) in got.iter().zip(want.iter()).enumerate() {
        let tol = 1e-3 * want.abs().max(1.0);
        assert!(
            (got - want).abs() <= tol,
            "element {at}: got {got}, want {want}"
        );
    }

    g.forget_capture(7);
    assert!(
        !g.replay(7).expect("a forgotten slot is not an error"),
        "a forgotten slot holds nothing"
    );
}
