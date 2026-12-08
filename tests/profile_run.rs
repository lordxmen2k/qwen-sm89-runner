//! Where the seconds of a token go.
//!
//! The acceptance run says how fast a model runs; this says why. It runs the
//! same prompt and the same number of tokens and prints what the device
//! measured while it did: the bytes moved onto the card and how long the copies
//! took, the bytes read back, how long the host waited for the card, and how
//! many kernels were launched. What is left of the wall clock is the host's own
//! work, and it is printed as what it is rather than hidden.
//!
//! It is ignored because it needs an NVIDIA GPU, the NVIDIA driver and a model
//! of this machine. The model is `BARRACUDA_PROFILE_MODEL`, then
//! `BARRACUDA_REAL_MODEL`, then `QWEN_SM89_REAL_MODEL`, then the 32B of
//! `G:\models`, and the budget is `BARRACUDA_WEIGHT_BUDGET_MB`:
//!
//! ```powershell
//! cargo test --release --test profile_run -- --ignored --nocapture
//! ```
//!
//! A machine without the file says so and passes, and a device that does not
//! measure prints `unknown` rather than a number.

use std::path::PathBuf;
use std::time::Instant;

use engine::{sample_greedy, Engine};
use gguf::GgufModel;
use kernels::CudaBackend;
use model::{validate, ArchConfig};
use tokenizer::Tokenizer;

fn profile_model() -> Option<PathBuf> {
    for name in [
        "BARRACUDA_PROFILE_MODEL",
        "BARRACUDA_REAL_MODEL",
        "QWEN_SM89_REAL_MODEL",
    ] {
        if let Ok(value) = std::env::var(name) {
            let path = PathBuf::from(value);
            if path.is_file() {
                return Some(path);
            }
        }
    }
    let default = PathBuf::from("G:/models/Qwen_Qwen3-32B-IQ3_XS.gguf");
    default.is_file().then_some(default)
}

/// A share of the wall clock, as a percentage.
fn share(part: f64, whole: f64) -> String {
    if whole > 0.0 {
        format!("{:.1}%", 100.0 * part / whole)
    } else {
        "unknown".to_string()
    }
}

#[test]
#[ignore = "requires an NVIDIA GPU, the NVIDIA driver and the model"]
fn the_seconds_of_a_token_are_attributed() {
    let Some(path) = profile_model() else {
        println!("no model on this machine: nothing to profile");
        return;
    };
    println!("model: {}", path.display());

    let model = GgufModel::open(&path).expect("the model opens");
    let cfg = ArchConfig::from_metadata(model.metadata(), &model).expect("the architecture");
    let map = validate(&model, &cfg).expect("the tensor roles");
    let tokenizer = Tokenizer::from_metadata(model.metadata()).expect("the tokenizer");

    let budget_mb: usize = std::env::var("BARRACUDA_WEIGHT_BUDGET_MB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4096);
    let budget = budget_mb * 1024 * 1024;
    let ctx = 512usize;
    println!(
        "architecture {}, {} layers, weight budget {} MiB, context {ctx}",
        cfg.arch,
        cfg.block_count,
        budget / (1024 * 1024)
    );

    let backend = CudaBackend::new().expect("the card");
    let mut engine = Engine::with_weight_budget(backend, &model, &cfg, &map, ctx, budget)
        .expect("the engine");

    let prompt = "The capital of France is";
    let ids = tokenizer.encode(prompt).expect("the prompt encodes");

    let mut pos = 0usize;
    for id in &ids {
        engine.forward(*id, pos).expect("a prompt token");
        pos += 1;
    }

    // The measurement starts here, so the counters hold the decode alone.
    engine.reset_stats();
    let tokens = 16usize;
    let mut last = *ids.last().expect("a prompt token");
    let mut text = String::new();
    let started = Instant::now();
    for _ in 0..tokens {
        let logits = engine.forward(last, pos).expect("a decode step");
        last = sample_greedy(&logits);
        pos += 1;
        text.push_str(&tokenizer.decode(&[last]).expect("the token decodes"));
    }
    let wall = started.elapsed().as_secs_f64();

    println!("continuation: {text}");
    println!(
        "decode {tokens} tokens in {wall:.2} s ({:.2} tokens/s, {:.3} s per token)",
        tokens as f64 / wall,
        wall / tokens as f64
    );
    println!("resident tensors at the end: {}", engine.resident_tensors());
    println!(
        "resident experts at the end: {} ({} MiB of a budget of {} MiB)",
        engine.resident_experts(),
        engine.resident_expert_bytes() / (1024 * 1024),
        engine
            .expert_budget()
            .map(|b| b / (1024 * 1024))
            .unwrap_or(0)
    );

    let Some(stats) = engine.stats() else {
        println!("this device does not measure, so the attribution is unknown");
        return;
    };
    let upload_s = stats.upload_nanos as f64 / 1e9;
    let download_s = stats.download_nanos as f64 / 1e9;
    let sync_s = stats.sync_nanos as f64 / 1e9;
    let upload_gib = stats.upload_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let rest = (wall - upload_s - download_s - sync_s).max(0.0);

    println!("--- attribution of the {wall:.2} s of decode ---");
    println!(
        "upload   : {:.2} GiB in {upload_s:.2} s ({:.2} GiB/s), {} of the wall clock",
        upload_gib,
        upload_gib / upload_s.max(1e-9),
        share(upload_s, wall)
    );
    println!(
        "download : {:.2} MiB in {download_s:.3} s, {} of the wall clock",
        stats.download_bytes as f64 / (1024.0 * 1024.0),
        share(download_s, wall)
    );
    println!(
        "waiting  : {} waits for the card, {sync_s:.2} s, {} of the wall clock",
        stats.syncs,
        share(sync_s, wall)
    );
    println!(
        "host     : {rest:.2} s outside the copies and the waits, {} of the wall clock",
        share(rest, wall)
    );
    println!(
        "kernels  : {} launches, {:.0} per token",
        stats.launches,
        stats.launches as f64 / tokens as f64
    );
    println!(
        "per token: {:.2} GiB uploaded, {:.1} waits, {:.0} launches",
        upload_gib / tokens as f64,
        stats.syncs as f64 / tokens as f64,
        stats.launches as f64 / tokens as f64
    );
}
