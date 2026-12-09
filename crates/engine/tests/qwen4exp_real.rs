//! The real 35B model on the card, answering a prompt whose answer is known.
//!
//! The fixture tests of `qwen4exp.rs` compare the engine against a reference
//! written in plain loops, and they are what caught the layout of the
//! depthwise convolution kernels. They cannot catch a mistake the reference
//! shares with the engine, because both read the same file. This test reads
//! the real file, with the real quantisation, on the real card, and asks for an
//! answer that does not depend on any of our own reading of the weights.
//!
//! It is ignored because it needs the model of this machine and an NVIDIA GPU:
//!
//! ```powershell
//! cargo test --release -p engine --test qwen4exp_real -- --ignored --nocapture
//! ```
//!
//! The model is `BARRACUDA_QWEN4EXP_MODEL`, then `BARRACUDA_REAL_MODEL`, then
//! `QWEN_SM89_REAL_MODEL`, then the 35B of `G:\models\UD-IQ4_XS`.

use std::path::PathBuf;

use engine::qwen4exp_model::Qwen4ExpEngine;
use gguf::GgufModel;
use kernels::CudaBackend;
use model::qwen4exp::{validate, Qwen4ExpConfig};

/// The tokens of "The capital of France is", as the tokenizer of the model
/// writes them: `The`, ` capital`, ` of`, ` France`, ` is`.
const PROMPT: [u32; 5] = [760, 6511, 314, 9338, 369];

/// The token the model answers with: ` Paris`.
const PARIS: u32 = 11751;

/// How much of the device the weights may keep.
///
/// The model is larger than the card, so the engine streams the weights of a
/// layer onto the device while that layer is computed. A budget far below the
/// size of the model is what makes this test exercise that path.
const WEIGHT_BUDGET_BYTES: usize = 6 * 1024 * 1024 * 1024;

fn real_model() -> Option<PathBuf> {
    for name in [
        "BARRACUDA_QWEN4EXP_MODEL",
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
    let path = PathBuf::from(r"G:\models\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf");
    path.is_file().then_some(path)
}

#[test]
#[ignore = "needs the local 35B model and an NVIDIA GPU; run with --ignored"]
fn the_real_model_answers_paris_after_the_capital_of_france_is() {
    let Some(path) = real_model() else {
        println!("no qwen4exp model on this machine: nothing to check");
        return;
    };
    println!("model: {}", path.display());

    let model = GgufModel::open(&path).expect("the model opens");
    let cfg = Qwen4ExpConfig::from_metadata(model.metadata(), &model).expect("the configuration");
    let map = validate(&model, &cfg).expect("every tensor the forward pass reads");
    println!(
        "architecture qwen4exp: {} layers of the trunk, {} blocks, embedding {}, vocabulary {}",
        cfg.trunk_layers, cfg.block_count, cfg.embedding_length, cfg.vocab_size
    );

    let backend = CudaBackend::new().expect("the card is opened");
    let mut engine =
        Qwen4ExpEngine::with_weight_budget(backend, &model, &cfg, &map, 64, WEIGHT_BUDGET_BYTES)
            .expect("the engine on the card");

    let mut logits = Vec::new();
    for (pos, token) in PROMPT.iter().enumerate() {
        logits = engine.forward(*token, pos).expect("the forward pass");
        println!("position {pos}: token {token} read");
    }

    assert_eq!(
        logits.len(),
        cfg.vocab_size,
        "one logit per token of the vocabulary"
    );

    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|a, b| logits[*b].partial_cmp(&logits[*a]).expect("a logit"));
    let best = order[0] as u32;
    println!("top five:");
    for at in &order[..5] {
        println!("  token {at} logit {}", logits[*at]);
    }

    assert_eq!(
        best, PARIS,
        "the model answered token {best} (logit {}) rather than {PARIS} (logit {})",
        logits[best as usize], logits[PARIS as usize]
    );
}
