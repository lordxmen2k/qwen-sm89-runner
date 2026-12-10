//! What the bookkeeping of one token costs on the host.
//!
//! Two pieces of a token are pure host bookkeeping: the indexer picks the best
//! pools out of one score per pool of the window, and the expert cache marks
//! the experts a token routed to as used. Neither touches the device, so both
//! are measured here on their own, at the shapes of the real model, and a
//! decision about them is taken on a number.
//!
//! It is ignored because it is a measurement and not a check:
//!
//! ```powershell
//! cargo test --release -p engine --test bookkeeping_cost -- --ignored --nocapture
//! ```
//!
//! | variable | default | meaning |
//! |---|---|---|
//! | `BARRACUDA_BOOKKEEPING_POOLS` | `16384` | how many pools the indexer scores |
//! | `BARRACUDA_BOOKKEEPING_TOP` | `512` | how many pools a token keeps |
//! | `BARRACUDA_BOOKKEEPING_SLOTS` | `4660` | how many experts the device holds |
//! | `BARRACUDA_BOOKKEEPING_LOOKUPS` | `320` | how many experts a token asks for |

use std::time::Instant;

use engine::qwen4exp_model::best_pools;
use engine::{EngineError, ExpertCache};
use kernels::{Backend, CpuRefBackend, KernelError};

fn number(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(default)
}

#[test]
#[ignore = "a measurement of the host bookkeeping of a token; run with --ignored"]
fn the_bookkeeping_of_a_token_is_measured_on_the_host() {
    let pools = number("BARRACUDA_BOOKKEEPING_POOLS", 16_384);
    let top = number("BARRACUDA_BOOKKEEPING_TOP", 512);
    let slots = number("BARRACUDA_BOOKKEEPING_SLOTS", 4660);
    let lookups = number("BARRACUDA_BOOKKEEPING_LOOKUPS", 320);

    // The indexer: one score per pool of the window, ten attention layers a
    // token, and the same buffer read ten times so the second read is the one
    // that is measured.
    let scores: Vec<f32> = (0..pools).map(|at| (at as f32 * 0.0173).sin()).collect();
    let layers = 10;
    let started = Instant::now();
    for _ in 0..layers {
        let kept = best_pools(&scores, pools, top);
        assert_eq!(kept.len(), top.min(pools));
    }
    let picking = started.elapsed().as_secs_f64() * 1e3;
    println!("picking the best {top} of {pools} pools, {layers} layers: {picking:.3} ms a token");

    // The expert cache: the bytes of a slot do not change what the list costs,
    // so the slots here are small and only their number is the real one.
    let backend = CpuRefBackend::new();
    let slot_bytes = 16;
    let mut cache: ExpertCache<CpuRefBackend> =
        ExpertCache::new(Some(slots * slot_bytes), slot_bytes, slots * slot_bytes);
    for at in 0..slots {
        let layer = at % 40;
        let expert = at / 40;
        cache
            .take(&backend, layer, expert, slot_bytes, |buf, offset| {
                backend
                    .upload_at(buf, offset, &[0u8; 16])
                    .map_err(EngineError::Kernel)
            })
            .expect("the expert is taken");
    }
    assert_eq!(cache.len(), slots);

    // Every ask is a hit, which is what the list costs when the device holds
    // what the token routes to.
    let started = Instant::now();
    for at in 0..lookups {
        let layer = at % 40;
        let expert = (at * 7) % (slots / 40);
        cache
            .take(&backend, layer, expert, slot_bytes, |_, _| {
                Err::<(), EngineError>(EngineError::Kernel(KernelError::Backend(
                    "a hit must not fill".to_string(),
                )))
            })
            .expect("the expert is held");
    }
    let touching = started.elapsed().as_secs_f64() * 1e3;
    println!("{lookups} hits in a cache of {slots} slots: {touching:.3} ms a token");
}
