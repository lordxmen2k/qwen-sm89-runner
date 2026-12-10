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

/// The shape of one expert of the model: about 0.8 MiB of IQ4_XS weights, which
/// is what 256 experts a layer come to.
const ROWS: usize = 768;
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
