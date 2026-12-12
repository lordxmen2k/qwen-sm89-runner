//! What a prompt reads, on the real model, and what reading it in windows
//! would save.
//!
//! The prompt path reads a prompt one token at a time, so a prompt costs what a
//! token costs, and a path that reads a window of tokens together needs each
//! expert of the window once where this one needs it once per token that chose
//! it. That factor is the one number a batched path has to be judged against,
//! and it is a property of the routing of a real prompt, so it is measured here
//! on real text rather than assumed.
//!
//! It is ignored because it needs the model of this machine and a free NVIDIA
//! GPU:
//!
//! ```powershell
//! cargo test --release -p barracuda --test real_model_experts -- --ignored --nocapture
//! ```
//!
//! | variable | default | meaning |
//! |---|---|---|
//! | `BARRACUDA_PROFILE_CTX` | `65536` | the window the engine is built at |
//! | `BARRACUDA_PROFILE_BUDGET_MIB` | `9913` | the bytes of weights the device may hold |
//! | `BARRACUDA_EXPERTS_TOKENS` | `512` | how many tokens of the text are read |
//!
//! The model is `BARRACUDA_QWEN4EXP_MODEL`, then `BARRACUDA_REAL_MODEL`, then
//! `QWEN_SM89_REAL_MODEL`, then the 35B of `G:\models\UD-IQ4_XS`.

use std::path::PathBuf;

use engine::qwen4exp_model::Qwen4ExpEngine;
use gguf::GgufModel;
use kernels::CudaBackend;
use model::qwen4exp::{validate, Qwen4ExpConfig};
use tokenizer::Tokenizer;

/// The text the prompt is made of: plain English, read as the tokenizer of the
/// model writes it, so the routing is the routing of real tokens and not of
/// token ids chosen by a formula.
const TEXT: &str = "\
The harbour of a small town is a busy place in the morning. Boats leave before \
the sun is up, carrying fish and ice and the people who work the water. The \
market opens at seven, and by eight the stalls are full of crates that were \
still in the sea a few hours before. A crane lifts the heavier boxes onto the \
quay, and a boy with a ledger writes down what each boat brought in. The \
weather decides everything here: a good week fills the market, a bad one empties \
it. The people who live by the harbour say that the sea gives and the sea takes, \
and that a town on the water learns to wait. When the wind turns, the boats come \
back early and the stalls are covered with tarpaulins against the rain. The \
ledger is closed at noon, and the boy walks home along the road that follows \
the shore, counting the boats that are still out and the ones that have come \
back. In the afternoon the harbour is quiet. The nets are hung to dry, the \
crates are stacked and washed, and the ice that is left is carried to the \
smokehouse. In the evening the lamps are lit along the quay, and the water \
throws the light back at the houses. Then the boats go out again, one by one, \
and the town watches them until they are only points on the horizon. That is \
the whole day of a harbour, and it has been the same for longer than anyone \
can remember. The names of the boats change, and the people change, but the \
work does not. A town that lives from the sea has to be patient, and it has to \
be ready, and it has to know what the weather will do before the weather knows \
it itself. The old fishermen can tell from the colour of the sky at dawn, from \
the way the gulls fly, from the smell of the wind. They are wrong sometimes, \
but not often, and when they are wrong they say so, and the whole town learns \
something. The boy with the ledger is learning too, though he does not know it \
yet. He thinks he is writing down fish, and he is writing down the weather.";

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
fn the_experts_of_a_real_prompt_overlap_by_a_measured_factor() {
    let Some(path) = real_model() else {
        println!("no qwen4exp model on this machine: nothing to measure");
        return;
    };
    let ctx = number("BARRACUDA_PROFILE_CTX", 65_536);
    let budget_mib = number("BARRACUDA_PROFILE_BUDGET_MIB", 9913);
    let wanted = number("BARRACUDA_EXPERTS_TOKENS", 512);

    let model = GgufModel::open(&path).expect("the model opens");
    let cfg = Qwen4ExpConfig::from_metadata(model.metadata(), &model).expect("the configuration");
    let map = validate(&model, &cfg).expect("the tensor map");
    let tokenizer = Tokenizer::from_metadata(model.metadata()).expect("the tokenizer of the model");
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

    let mut tokens = tokenizer.encode(TEXT).expect("the text is tokenised");
    if tokens.len() > wanted {
        tokens.truncate(wanted);
    }
    println!(
        "{} tokens of text, {} experts a layer, {} of them used by a token, {} layers in the trunk",
        tokens.len(),
        cfg.expert_count,
        cfg.expert_used_count,
        cfg.trunk_layers
    );

    engine.record_expert_use(true);
    engine.forward_prompt(&tokens, 0).expect("the prompt");
    let record = engine.expert_use().expect("the record was asked for");

    println!("\nwhat a window of tokens reads");
    println!("| window | expert reads | distinct experts | reads per expert |");
    println!("|---|---|---|---|");
    for window in [1usize, 2, 4, 8, 16, 32, 64, 128, 256, 512] {
        let (reads, distinct) = record.window_reads(window);
        if distinct == 0 {
            continue;
        }
        println!(
            "| {window} | {reads} | {distinct} | {:.2} |",
            reads as f64 / distinct as f64
        );
    }

    println!("\nwhat each layer reads over the whole prompt");
    println!("| layer | distinct experts | expert reads | reads per expert |");
    println!("|---|---|---|---|");
    let mut working = Vec::new();
    for layer in 0..cfg.trunk_layers {
        let (distinct, reads) = record.layer_working_set(layer);
        if reads == 0 {
            continue;
        }
        working.push(distinct);
        println!(
            "| {layer} | {distinct} | {reads} | {:.2} |",
            reads as f64 / distinct as f64
        );
    }
    working.sort_unstable();
    if let (Some(least), Some(most)) = (working.first(), working.last()) {
        println!(
            "\nthe working set of a layer runs from {least} to {most} experts of {}",
            cfg.expert_count
        );
    }

    println!(
        "\nthe device holds {} experts and {} MiB of them after the prompt",
        engine.resident_experts(),
        engine.resident_expert_bytes() / (1024 * 1024)
    );
}
