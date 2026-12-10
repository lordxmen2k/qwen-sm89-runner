//! What the sparse attention of one token costs on the host.
//!
//! The attention of a token reads the cells the indexer kept, and on a long
//! context that is the largest single piece of host work a token does. This
//! measures that piece alone, at the shapes of the real model, so a decision
//! about where the attention should run is taken on a number rather than on an
//! estimate.
//!
//! It is ignored because it is a measurement and not a check:
//!
//! ```powershell
//! cargo test --release -p engine --test sparse_attention_cost -- --ignored --nocapture
//! ```
//!
//! | variable | default | meaning |
//! |---|---|---|
//! | `BARRACUDA_ATTENTION_ROWS` | `65536` | how many cells the cache holds |
//! | `BARRACUDA_ATTENTION_CELLS` | `2048` | how many cells one token reads |
//! | `BARRACUDA_ATTENTION_LAYERS` | `10` | how many attention layers a token runs |
//! | `BARRACUDA_ATTENTION_THREADS` | `0` | threads of the pool, or every core when 0 |

use std::time::Instant;

use engine::sparse_attention::sparse_attention;

fn number(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(default)
}

#[test]
#[ignore = "a measurement of the host cost of the attention; run with --ignored"]
fn the_sparse_attention_of_a_token_is_measured_on_the_host() {
    let rows = number("BARRACUDA_ATTENTION_ROWS", 65_536);
    let kept = number("BARRACUDA_ATTENTION_CELLS", 2048);
    let layers = number("BARRACUDA_ATTENTION_LAYERS", 10);
    let threads = number("BARRACUDA_ATTENTION_THREADS", 0);

    // The shapes of the 35B: sixteen heads over two key heads of 256 values.
    let heads = 16;
    let kv_heads = 2;
    let head_dim = 256;
    let kv_dim = kv_heads * head_dim;

    let mut keys = Vec::with_capacity(rows * kv_dim);
    let mut values = Vec::with_capacity(rows * kv_dim);
    for at in 0..rows * kv_dim {
        keys.push((at as f32 * 0.0137).sin());
        values.push((at as f32 * 0.0071).cos());
    }
    let q: Vec<f32> = (0..heads * head_dim)
        .map(|at| (at as f32 * 0.0113).sin())
        .collect();

    // Cells that are spread over the whole cache, as the indexer leaves them:
    // a token does not read a window of the cache, it reads scattered cells.
    let cells: Vec<usize> = (0..kept).map(|at| (at * 7919 + 13) % rows).collect();

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("the pool");
    let cores = std::thread::available_parallelism().map_or(0, |c| c.get());
    println!(
        "rows {rows}, cells {kept}, layers {layers}, threads {}",
        if threads == 0 { cores } else { threads }
    );

    // One warm pass, so the first measurement is not the page faults of the
    // cache being touched for the first time.
    pool.install(|| sparse_attention(&q, &keys, &values, &cells, heads, kv_heads, head_dim))
        .expect("the attention");

    let started = Instant::now();
    for _ in 0..layers {
        let out = pool
            .install(|| sparse_attention(&q, &keys, &values, &cells, heads, kv_heads, head_dim))
            .expect("the attention");
        assert_eq!(out.len(), heads * head_dim);
    }
    let elapsed = started.elapsed().as_secs_f64();
    println!(
        "{layers} layers of {kept} cells took {:.2} ms: {:.3} ms a layer, {:.2} ms a token",
        elapsed * 1e3,
        elapsed * 1e3 / layers as f64,
        elapsed * 1e3
    );
}
