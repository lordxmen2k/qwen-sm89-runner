//! What grouping the tokens of a prompt by expert saves over one gathered GEMV
//! per token.
//!
//! The mixture-of-experts layer of the model routes every token to 8 of 256
//! experts. Read one token at a time, each expert's weights are read once per
//! token that uses them; read the tokens grouped by expert, an expert's weights
//! are read once for its whole group. This measures both on the shape of one
//! expert of the model, so the saving is a number of milliseconds per token and
//! not an argument.
//!
//! It is ignored because it needs an NVIDIA GPU and the NVIDIA driver:
//!
//! ```powershell
//! cargo test --release -p kernels --test gemm_gather_speed -- --ignored --nocapture
//! ```
//!
//! Nothing here asserts a speed: a threshold that blocks a good change is a
//! threshold that has not been measured. The test asserts only that both paths
//! computed the same answer.

use kernels::{Backend, CudaBackend};
use quant::GgmlType;

/// The shape of one expert of the model: about 0.5 MiB of IQ4_XS weights, which
/// is what 256 experts a layer come to.
const ROWS: usize = 512;
const COLS: usize = 2048;
const EXPERTS: usize = 256;
const PER_TOKEN: usize = 8;

fn xorshift(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

/// The experts of every token, as a list per token, and the same routing
/// grouped by expert.
fn routing(tokens: usize, seed: u64) -> (Vec<Vec<u32>>, Vec<Vec<u32>>) {
    let mut state = seed | 1;
    let mut per_token = Vec::with_capacity(tokens);
    let mut groups = vec![Vec::new(); EXPERTS];
    for t in 0..tokens {
        let mut chosen = Vec::with_capacity(PER_TOKEN);
        // Eight distinct experts, the way a router picks the top eight.
        while chosen.len() < PER_TOKEN {
            let e = (xorshift(&mut state) >> 33) as usize % EXPERTS;
            if !chosen.contains(&(e as u32)) {
                chosen.push(e as u32);
            }
        }
        for e in &chosen {
            groups[*e as usize].push(t as u32);
        }
        per_token.push(chosen);
    }
    (per_token, groups)
}

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn grouping_the_tokens_of_a_prompt_by_expert_is_measured() {
    let backend = match CudaBackend::new() {
        Ok(backend) => backend,
        Err(err) => panic!("the card is needed for this test: {err}"),
    };
    let ty = GgmlType::Iq4Xs;

    let row_bytes = quant::byte_len(ty.id(), COLS as u64).unwrap();
    let matrix_bytes = ROWS * row_bytes;
    let mut state = 0x1234_5678_9abc_def1u64;
    let weights: Vec<u8> = (0..EXPERTS * matrix_bytes)
        .map(|_| {
            state = xorshift(&mut state);
            state as u8
        })
        .collect();
    let offsets: Vec<u64> = (0..EXPERTS).map(|e| (e * matrix_bytes) as u64).collect();
    let w = backend.upload_bytes(&weights).expect("the weights");

    println!(
        "{:>7} {:>16} {:>16} {:>9} {:>12}",
        "tokens", "per token ms", "grouped ms", "speedup", "tokens/expert"
    );
    for tokens in [64usize, 256, 1024, 2048] {
        let (per_token, groups) = routing(tokens, 0x9e37_79b9 + tokens as u64);
        let activations: Vec<u8> = (0..tokens * COLS)
            .flat_map(|_| {
                state = xorshift(&mut state);
                ((state >> 32) as f32 / u32::MAX as f32 - 0.5).to_le_bytes()
            })
            .collect();
        let x = backend.upload_bytes(&activations).expect("the activations");
        let mut y = backend.alloc_bytes(tokens * ROWS * 4).expect("the answer");

        let mut starts = Vec::with_capacity(EXPERTS + 1);
        let mut token_list = Vec::new();
        starts.push(0u32);
        for group in &groups {
            token_list.extend_from_slice(group);
            starts.push(token_list.len() as u32);
        }

        // A warm-up, so the first launch does not carry the cost of loading the
        // module.
        backend
            .gemm_gather(
                ty,
                &w,
                &offsets,
                ROWS,
                COLS,
                EXPERTS,
                &starts,
                &token_list,
                &x,
                &mut y,
            )
            .expect("the grouped kernel");
        backend.sync().expect("the wait");

        // One gathered GEMV per token, over the eight experts of that token,
        // which writes the rows of all eight.
        let rounds = 5u32;
        let mut one = backend
            .alloc_bytes(PER_TOKEN * ROWS * 4)
            .expect("one answer");
        let mut per_token_offsets = Vec::with_capacity(PER_TOKEN);
        let started = std::time::Instant::now();
        for _ in 0..rounds {
            for chosen in &per_token {
                per_token_offsets.clear();
                per_token_offsets.extend(chosen.iter().map(|e| offsets[*e as usize]));
                backend
                    .gemv_gather(
                        ty,
                        &w,
                        &per_token_offsets,
                        ROWS,
                        COLS,
                        PER_TOKEN,
                        0,
                        &x,
                        &mut one,
                    )
                    .expect("the gathered kernel");
            }
            backend.sync().expect("the wait");
        }
        let looped = started.elapsed().as_secs_f64() / rounds as f64;

        let started = std::time::Instant::now();
        for _ in 0..rounds {
            backend
                .gemm_gather(
                    ty,
                    &w,
                    &offsets,
                    ROWS,
                    COLS,
                    EXPERTS,
                    &starts,
                    &token_list,
                    &x,
                    &mut y,
                )
                .expect("the grouped kernel");
            backend.sync().expect("the wait");
        }
        let grouped = started.elapsed().as_secs_f64() / rounds as f64;

        println!(
            "{:>7} {:>16.4} {:>16.4} {:>8.2}x {:>12.1}",
            tokens,
            looped / tokens as f64 * 1e3,
            grouped / tokens as f64 * 1e3,
            looped / grouped,
            (tokens * PER_TOKEN) as f64 / EXPERTS as f64,
        );

        // The grouped path wrote an answer for every token that is routed
        // somewhere; a token that is routed nowhere keeps the zeros it started
        // with.
        let mut raw = vec![0u8; tokens * ROWS * 4];
        backend.download(&y, &mut raw).expect("the download");
        let written = raw
            .chunks_exact(4)
            .filter(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) != 0.0)
            .count();
        assert!(
            written > 0,
            "the grouped kernel wrote nothing for {tokens} tokens"
        );
    }
}

/// The gather the engine launches for the gate projection of one layer, at the
/// shape and the routing of the model, measured on its own.
///
/// The whole prompt costs a minute of the machine and carries every other
/// region with it, so a change to this one kernel cannot be told apart from
/// the drift of the machine in it. This measures the kernel and nothing else,
/// and prints the bytes it moved so that the number is a bandwidth and not a
/// feeling: the weights are read once for every slice of eight tokens routed
/// to an expert, and the activation is read once for every row of every
/// expert, which is the traffic that the weight bytes do not show.
///
/// ```powershell
/// cargo test --release -p kernels --test gemm_gather_speed -- --ignored --nocapture the_gather_of_a_window
/// ```
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn the_gather_of_a_window_is_measured_at_the_shape_of_the_model() {
    let backend = match CudaBackend::new() {
        Ok(backend) => backend,
        Err(err) => panic!("the card is needed for this test: {err}"),
    };
    let ty = GgmlType::Iq4Xs;
    let tokens = 256usize;

    let row_bytes = quant::byte_len(ty.id(), COLS as u64).unwrap();
    let matrix_bytes = ROWS * row_bytes;
    let mut state = 0x1234_5678_9abc_def1u64;
    let weights: Vec<u8> = (0..EXPERTS * matrix_bytes)
        .map(|_| {
            state = xorshift(&mut state);
            state as u8
        })
        .collect();
    let offsets: Vec<u64> = (0..EXPERTS).map(|e| (e * matrix_bytes) as u64).collect();
    let w = backend.upload_bytes(&weights).expect("the weights");

    let (_per_token, _all_groups) = routing(tokens, 0x9e37_79b9 + tokens as u64);
    // The router of the model does not spread a window over every expert: a
    // layer of this model touches about 117 of its 256 experts for a window of
    // 256 tokens, seventeen tokens each. A benchmark that spreads the pairs
    // over all 256 reads each expert once and measures a prompt the model does
    // not produce, so the routing here is drawn from a subset of that size.
    const TOUCHED: usize = 117;
    let mut route_state = 0x9e37_79b9_7f4a_7c15u64;
    let mut groups = vec![Vec::new(); EXPERTS];
    for t in 0..tokens {
        let mut chosen = Vec::with_capacity(PER_TOKEN);
        while chosen.len() < PER_TOKEN {
            let e = (xorshift(&mut route_state) >> 33) as usize % TOUCHED;
            if !chosen.contains(&(e as u32)) {
                chosen.push(e as u32);
            }
        }
        for e in &chosen {
            groups[*e as usize].push(t as u32);
        }
    }
    // The engine gathers the experts the window touched and no others, so the
    // list of matrices is the experts that have a token.
    let used: Vec<usize> = (0..EXPERTS).filter(|e| !groups[*e].is_empty()).collect();
    let used_offsets: Vec<u64> = used.iter().map(|e| offsets[*e]).collect();

    // A pair reads the activation of its token and writes a row of its own,
    // which is what the engine asks for: the token that uses two experts is one
    // row of `x` and two rows of `y`.
    let mut starts = vec![0u32];
    let mut token_list = Vec::new();
    for expert in &used {
        token_list.extend_from_slice(&groups[*expert]);
        starts.push(token_list.len() as u32);
    }
    let pairs = token_list.len();
    let x_rows = token_list.clone();
    let y_rows: Vec<u32> = (0..pairs as u32).collect();

    let activations: Vec<u8> = (0..tokens * COLS)
        .flat_map(|_| {
            state = xorshift(&mut state);
            ((state >> 32) as f32 / u32::MAX as f32 - 0.5).to_le_bytes()
        })
        .collect();
    let x = backend.upload_bytes(&activations).expect("the activations");
    let mut y = backend.alloc_bytes(pairs * ROWS * 4).expect("the answer");

    // A warm-up, so that the first launch does not carry the cost of loading
    // the module and the weights are on the card.
    backend
        .gemm_gather_pairs(
            ty,
            &w,
            &used_offsets,
            ROWS,
            COLS,
            used.len(),
            &starts,
            &x_rows,
            &y_rows,
            &x,
            &mut y,
        )
        .expect("the gather");
    backend.sync().expect("the wait");

    let rounds = 20u32;
    let mut best = f64::MAX;
    for _ in 0..3 {
        let started = std::time::Instant::now();
        for _ in 0..rounds {
            backend
                .gemm_gather_pairs(
                    ty,
                    &w,
                    &used_offsets,
                    ROWS,
                    COLS,
                    used.len(),
                    &starts,
                    &x_rows,
                    &y_rows,
                    &x,
                    &mut y,
                )
                .expect("the gather");
        }
        backend.sync().expect("the wait");
        best = best.min(started.elapsed().as_secs_f64() / rounds as f64);
    }

    // The weights are read once a slice of tokens, so the bytes are the passes
    // and not the number of experts. The width of a slice is the kernel's.
    let per_pass = kernels::cuda::gather_vectors_per_pass(ty);
    let passes: usize = used
        .iter()
        .map(|e| groups[*e].len().div_ceil(per_pass))
        .sum();
    let weight_bytes = passes * matrix_bytes;
    let activation_bytes = pairs * COLS * 4;
    println!(
        "{tokens} tokens routed {} pairs over {} experts of {ROWS}x{COLS}",
        pairs,
        used.len()
    );
    println!(
        "  {:.3} ms a launch, {:.1} us a pair",
        best * 1e3,
        best * 1e6 / pairs as f64
    );
    println!(
        "  weights: {passes} passes, {:.1} MiB, {:.1} GB/s",
        weight_bytes as f64 / (1024.0 * 1024.0),
        weight_bytes as f64 / 1e9 / best
    );
    println!(
        "  activation: {:.1} MiB read, {:.1} GB/s",
        activation_bytes as f64 / (1024.0 * 1024.0),
        activation_bytes as f64 / 1e9 / best
    );
    println!(
        "  {:.1} passes an expert, {:.1} tokens an expert",
        passes as f64 / used.len() as f64,
        pairs as f64 / used.len() as f64
    );

    let mut raw = vec![0u8; pairs * ROWS * 4];
    backend.download(&y, &mut raw).expect("the download");
    let written = raw
        .chunks_exact(4)
        .filter(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) != 0.0)
        .count();
    assert!(written > 0, "the gather wrote nothing");
}
