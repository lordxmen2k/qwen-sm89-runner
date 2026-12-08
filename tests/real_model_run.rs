//! A real model, larger than the card, run end to end with streamed weights.
//!
//! This is the acceptance run of "run any model on whatever hardware exists":
//! the weights stay in the file, the ones a layer needs are moved onto the
//! device while that layer is computed, and the answers come out anyway.
//!
//! It is ignored because it needs an NVIDIA GPU, the NVIDIA driver and a model
//! of this machine. The model is `BARRACUDA_REAL_MODEL`, then
//! `QWEN_SM89_REAL_MODEL`, then the 32B of `G:\models`:
//!
//! ```powershell
//! cargo test --test real_model_run -- --ignored --nocapture
//! ```
//!
//! Nothing here is a claim about a model that was not run: a machine without
//! the file says so and passes.

use std::path::PathBuf;
use std::time::Instant;

use engine::{sample_greedy, Engine};
use gguf::GgufModel;
use kernels::CudaBackend;
use model::{validate, ArchConfig};
use tokenizer::Tokenizer;

fn real_model() -> Option<PathBuf> {
    for name in ["BARRACUDA_REAL_MODEL", "QWEN_SM89_REAL_MODEL"] {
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

#[test]
#[ignore = "requires an NVIDIA GPU, the NVIDIA driver and the model"]
fn a_model_larger_than_the_card_runs_with_streamed_weights() {
    let Some(path) = real_model() else {
        println!("no real model on this machine: nothing to run");
        return;
    };
    println!("model: {}", path.display());

    let model = GgufModel::open(&path).expect("the model opens");
    let cfg = ArchConfig::from_metadata(model.metadata(), &model).expect("the architecture");
    let map = validate(&model, &cfg).expect("the tensor roles");
    let tokenizer = Tokenizer::from_metadata(model.metadata()).expect("the tokenizer");

    let weights: u64 = model
        .tensor_infos()
        .iter()
        .map(|t| {
            quant::byte_len(t.ggml_type, t.element_count()).unwrap_or(0) as u64
        })
        .sum();
    println!(
        "weights: {} MiB, architecture {}, {} layers",
        weights / (1024 * 1024),
        cfg.arch,
        cfg.block_count
    );

    // A budget far below the size of the model, so the weights have to stream.
    // `BARRACUDA_WEIGHT_BUDGET_MB` sets another one, so the same run can be
    // measured at several budgets without editing the test.
    let budget_mb: usize = std::env::var("BARRACUDA_WEIGHT_BUDGET_MB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4096);
    let budget = budget_mb * 1024 * 1024;
    let ctx = 512usize;
    println!("weight budget: {} MiB, context {ctx}", budget / (1024 * 1024));

    let backend = CudaBackend::new().expect("the card");
    let mut engine = Engine::with_weight_budget(backend, &model, &cfg, &map, ctx, budget)
        .expect("the engine");

    let prompt = "The capital of France is";
    let ids = tokenizer.encode(prompt).expect("the prompt encodes");
    println!("prompt: {prompt} ({} tokens)", ids.len());

    let started = Instant::now();
    let mut pos = 0usize;
    for id in &ids {
        engine.forward(*id, pos).expect("a prompt token");
        pos += 1;
    }
    let prefill = started.elapsed();

    let mut text = String::new();
    let mut last = *ids.last().expect("a prompt token");
    let tokens = 16usize;
    let decode_started = Instant::now();
    for _ in 0..tokens {
        let logits = engine.forward(last, pos).expect("a decode step");
        last = sample_greedy(&logits);
        pos += 1;
        text.push_str(&tokenizer.decode(&[last]).expect("the token decodes"));
    }
    let decode = decode_started.elapsed();

    println!("continuation: {text}");
    println!(
        "prefill {} tokens in {:.2} s; decode {tokens} tokens in {:.2} s ({:.2} tokens/s)",
        ids.len(),
        prefill.as_secs_f64(),
        decode.as_secs_f64(),
        tokens as f64 / decode.as_secs_f64()
    );
    println!("resident tensors at the end: {}", engine.resident_tensors());

    assert!(!text.is_empty(), "the model produced no text");
}
