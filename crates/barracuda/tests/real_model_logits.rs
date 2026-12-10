//! The logits of the real model at one position, and what greedy decoding
//! makes of them.
//!
//! This exists to compare two builds of the same engine: a change that only
//! reorders a floating-point sum can move a logit in the last digits, and a
//! greedy decoder turns that into a different token when the top two are
//! close. Printing the logits themselves, and not only the text, says whether
//! a change in the answer came from a real difference or from a near tie.
//!
//! It is ignored because it needs the model of this machine and a free NVIDIA
//! GPU:
//!
//! ```powershell
//! cargo test --release -p barracuda --test real_model_logits -- --ignored --nocapture
//! ```
//!
//! | variable | default | meaning |
//! |---|---|---|
//! | `BARRACUDA_LOGITS_PROMPT` | the needle question | the prompt that is read |
//! | `BARRACUDA_LOGITS_TOKENS` | `24` | how many tokens are generated |
//! | `BARRACUDA_LOGITS_CTX` | `32768` | the window the engine is built at |
//! | `BARRACUDA_LOGITS_BUDGET_MIB` | `9913` | the bytes of weights the device may hold |
//! | `BARRACUDA_LOGITS_OUT` | none | a file the logits are written to, as little-endian f32 |
//!
//! The model is `BARRACUDA_QWEN4EXP_MODEL`, then `BARRACUDA_REAL_MODEL`, then
//! `QWEN_SM89_REAL_MODEL`, then the 35B of `G:\models\UD-IQ4_XS`.

use std::path::PathBuf;

use engine::qwen4exp_model::Qwen4ExpEngine;
use gguf::GgufModel;
use kernels::CudaBackend;
use model::qwen4exp::{validate, Qwen4ExpConfig};
use tokenizer::Tokenizer;

const NEEDLE: &str = "The vault code of the harbour office is 7391.";
const QUESTION: &str = "What is the vault code of the harbour office? Answer with the number only.";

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

fn number(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(default)
}

#[test]
#[ignore = "needs the local 35B model and a free NVIDIA GPU; run with --ignored"]
fn the_logits_of_the_real_model_at_one_position_are_printed() {
    let Some(path) = real_model() else {
        println!("no qwen4exp model on this machine: nothing to print");
        return;
    };
    let prompt = std::env::var("BARRACUDA_LOGITS_PROMPT")
        .unwrap_or_else(|_| format!("{NEEDLE}\n\n{QUESTION}"));
    let generated = number("BARRACUDA_LOGITS_TOKENS", 24);
    let ctx = number("BARRACUDA_LOGITS_CTX", 32_768);
    let budget_mib = number("BARRACUDA_LOGITS_BUDGET_MIB", 9913);

    let model = GgufModel::open(&path).expect("the model opens");
    let cfg = Qwen4ExpConfig::from_metadata(model.metadata(), &model).expect("the configuration");
    let map = validate(&model, &cfg).expect("the tensor map");
    let tok = Tokenizer::from_metadata(model.metadata()).expect("the tokenizer");
    let backend = CudaBackend::new().expect("the card opens");
    let mut engine = Qwen4ExpEngine::with_weight_budget(
        backend,
        &model,
        &cfg,
        &map,
        ctx,
        budget_mib * 1024 * 1024,
    )
    .expect("the engine is built");

    let ids = tok.encode(&prompt).expect("the prompt is tokenized");
    println!("the prompt is {} tokens", ids.len());
    let mut logits = Vec::new();
    for (pos, id) in ids.iter().enumerate() {
        logits = engine.forward(*id, pos).expect("the forward pass");
    }

    if let Ok(out) = std::env::var("BARRACUDA_LOGITS_OUT") {
        let mut bytes = Vec::with_capacity(logits.len() * 4);
        for value in &logits {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        std::fs::write(&out, &bytes).expect("the logits are written");
        println!("{} logits written to {out}", logits.len());
    }

    // The best of the vocabulary, with the gap to the next one: a near tie is
    // what turns a last-digit difference into a different token.
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|left, right| logits[*right].total_cmp(&logits[*left]));
    println!("the best logits of the next token:");
    for rank in 0..8.min(order.len()) {
        let id = order[rank];
        let text = tok.decode(&[id as u32]).unwrap_or_default();
        println!(
            "  {rank}: token {id} logit {:.6} gap to the next {:.6} {text:?}",
            logits[id],
            if rank + 1 < order.len() {
                logits[id] - logits[order[rank + 1]]
            } else {
                0.0
            }
        );
    }

    // What greedy decoding makes of them.
    let mut pos = ids.len();
    let mut produced = Vec::with_capacity(generated);
    let mut current = logits;
    while produced.len() < generated && pos < ctx {
        let mut best = 0usize;
        for (index, value) in current.iter().enumerate() {
            if *value > current[best] {
                best = index;
            }
        }
        if Some(best as u32) == tok.eos() {
            break;
        }
        produced.push(best as u32);
        current = engine.forward(best as u32, pos).expect("the forward pass");
        pos += 1;
    }
    println!("generated {} tokens: {:?}", produced.len(), produced);
    println!(
        "generated text: {:?}",
        tok.decode(&produced).unwrap_or_default()
    );
}
