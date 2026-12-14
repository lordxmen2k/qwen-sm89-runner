//! What the two lists of a token cost the host, measured rather than assumed.
//!
//! A token of the 35B asks the residency for every tensor it reads and the
//! expert cache for every expert it routes to, and both answer by moving a key
//! to the end of a list: the list is a `Vec`, so every ask scans it for the key
//! and moves the tail of the vector down to close the hole. The device is
//! idle while the host does that, because the launch that would have kept it
//! busy has not been issued yet, so the time is not hidden anywhere.
//!
//! This replays the asks of a token against both caches on the CPU backend,
//! with the sizes the model has, and reports what a token costs in each. The
//! bytes of a slot are made small on purpose: a slot of sixteen bytes costs the
//! list nothing that a slot of a megabyte does not, and a real fill would
//! measure the copy instead of the list.
//!
//! It needs no card and no model:
//!
//! ```powershell
//! cargo test --release -p engine --test cache_cost -- --nocapture
//! ```

use std::time::Instant;

use engine::expert_cache::ExpertCache;
use engine::residency::Residency;
use kernels::{Backend, CpuRefBackend};

/// The tensors the 35B holds: forty layers of a dozen projections each, and
/// the few that are not in a layer. The residency holds all of them at once,
/// because its budget is the part of the card the experts do not take.
const TENSORS: usize = 530;

/// How many times a token asks the residency for a tensor: every projection of
/// every layer, and the sets a recording asks for are touched again.
const ASKS_OF_A_TOKEN: usize = 900;

/// The slots of the expert slab at the budget of 9913 MiB, and the experts a
/// token reads: eight of two hundred and fifty-six, in forty layers.
const SLOTS: usize = 4650;
const LAYERS: usize = 40;
const EXPERTS: usize = 256;
const USED: usize = 8;

/// How many tokens are replayed, enough for the lists to be as long as they
/// are in a run and for the answer to be a mean rather than a first impression.
const TOKENS: usize = 400;

/// A small generator, so the trace of a run is the same every time it is run.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// The experts of every layer of every token, skewed the way a router skews
/// them: a few experts of a layer carry most of its traffic, which is what
/// leaves a cache of this size missing on some of the asks.
fn trace() -> Vec<Vec<Vec<usize>>> {
    let mut state = Lcg(0x2545_f491_4f6c_dd1d);
    let mut tokens = Vec::with_capacity(TOKENS);
    for _ in 0..TOKENS {
        let mut layer = Vec::with_capacity(LAYERS);
        for _ in 0..LAYERS {
            let mut experts = Vec::with_capacity(USED);
            while experts.len() < USED {
                // Two draws multiplied give a distribution with a long tail:
                // the small values are asked for far more often than the large.
                let a = state.next() % 16;
                let b = state.next() % 16;
                let expert = (a * b) as usize % EXPERTS;
                if !experts.contains(&expert) {
                    experts.push(expert);
                }
            }
            layer.push(experts);
        }
        tokens.push(layer);
    }
    tokens
}

#[test]
fn the_host_cost_of_the_two_lists_of_a_token_is_measured() {
    let backend = CpuRefBackend::new();
    let tokens = trace();

    // The residency: every tensor asked for, one after the other, in the order
    // a forward pass asks for them.
    let names: Vec<String> = (0..TENSORS)
        .map(|at| format!("blk.{at}.attn_q.weight"))
        .collect();
    let bytes = [0u8; 4];
    let mut residency: Residency<CpuRefBackend> = Residency::new(None);
    for name in &names {
        residency.take(&backend, name, &bytes).expect("the tensor");
    }
    let mut state = Lcg(0x9e37_79b9_7f4a_7c15);
    let started = Instant::now();
    let mut asks = 0usize;
    for _ in 0..TOKENS {
        for _ in 0..ASKS_OF_A_TOKEN {
            let name = &names[(state.next() % TENSORS as u64) as usize];
            residency.take(&backend, name, &bytes).expect("the tensor");
            asks += 1;
        }
    }
    let residency_nanos = started.elapsed().as_nanos() as f64;

    // The expert cache: the same slab the device has, and the asks of a run.
    let mut cache: ExpertCache<CpuRefBackend> = ExpertCache::new(Some(SLOTS * 16), 16, SLOTS * 16);
    let fills = std::cell::Cell::new(0usize);
    let fill = |buf: &mut kernels::CpuBuf, at: usize| {
        fills.set(fills.get() + 1);
        backend
            .upload_at(buf, at, &[0u8; 16])
            .map_err(engine::EngineError::Kernel)
    };
    // The slab is filled first, as it is after the first tokens of a run, so
    // the measurement is of the asks of a full cache and not of a cold one.
    for layer in 0..LAYERS {
        for expert in 0..EXPERTS {
            let _ = cache.take(&backend, layer, expert, 16, &fill);
        }
        cache.release();
    }
    let cold_fills = fills.get();
    let started = Instant::now();
    for token in &tokens {
        for (layer, experts) in token.iter().enumerate() {
            for expert in experts {
                cache
                    .take(&backend, layer, *expert, 16, &fill)
                    .expect("the expert");
            }
            cache.release();
        }
    }
    let expert_nanos = started.elapsed().as_nanos() as f64;
    let fills = fills.get();

    let per_token = |nanos: f64| nanos / TOKENS as f64 / 1e6;
    println!("{TOKENS} tokens replayed, {TENSORS} tensors resident, {SLOTS} expert slots");
    println!(
        "  the residency: {:.3} ms a token, {:.2} us an ask, {ASKS_OF_A_TOKEN} asks a token",
        per_token(residency_nanos),
        residency_nanos / asks as f64 / 1e3
    );
    println!(
        "  the expert cache: {:.3} ms a token, {:.2} us an ask, {} asks a token, \
         {} misses a token ({:.1}%)",
        per_token(expert_nanos),
        expert_nanos / (TOKENS * LAYERS * USED) as f64 / 1e3,
        LAYERS * USED,
        (fills - cold_fills) as f64 / TOKENS as f64,
        100.0 * (fills - cold_fills) as f64 / (TOKENS * LAYERS * USED) as f64
    );
    println!(
        "  together {:.3} ms a token, of a token that takes about 30 ms",
        per_token(residency_nanos + expert_nanos)
    );
}
