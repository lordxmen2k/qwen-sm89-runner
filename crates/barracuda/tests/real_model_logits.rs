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
use std::sync::{Mutex, MutexGuard};

use engine::graph_plan::CapturePlan;
use engine::qwen4exp_model::Qwen4ExpEngine;
use gguf::GgufModel;
use kernels::{Backend, CudaBackend};
use model::qwen4exp::{validate, Qwen4ExpConfig};
use tokenizer::Tokenizer;

const NEEDLE: &str = "The vault code of the harbour office is 7391.";
const QUESTION: &str = "What is the vault code of the harbour office? Answer with the number only.";

/// The card, which the tests of this file may only use one at a time.
///
/// Each test here builds an engine of its own, and an engine of this model asks
/// the card for most of what it has. The harness runs the tests of one binary
/// at the same time, so two engines at once ask for more than the card holds and
/// the second one fails to allocate. A test takes this lock before it opens the
/// card and keeps it until its engine is gone.
static CARD: Mutex<()> = Mutex::new(());

/// The lock that keeps two real-model engines off the card at once.
///
/// A test that failed while it held the lock leaves it poisoned, and the next
/// test takes it anyway: the lock is here to keep the engines apart, not to
/// report that a test failed.
fn card() -> MutexGuard<'static, ()> {
    CARD.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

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
    let _card = card();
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

/// Every plan records a different part of a token, and a plan must not change
/// what a token answers.
///
/// The engine is the same engine under all four plans: it is reset between
/// them, so each plan reads the same prompt from the same state. The logits of
/// the last position of the prompt are compared with the logits of the plan
/// that records nothing, which is the engine as it runs on a device that cannot
/// record at all.
#[test]
#[ignore = "needs the local 35B model and a free NVIDIA GPU; run with --ignored"]
fn every_capture_plan_gives_the_same_logits() {
    let _card = card();
    let Some(path) = real_model() else {
        println!("no qwen4exp model on this machine: nothing to compare");
        return;
    };
    let prompt = std::env::var("BARRACUDA_LOGITS_PROMPT")
        .unwrap_or_else(|_| format!("{NEEDLE}\n\n{QUESTION}"));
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

    let plans = [
        CapturePlan::Nothing,
        CapturePlan::Tail,
        CapturePlan::TailAndBlock,
        CapturePlan::Everything,
    ];
    let mut reference: Option<(Vec<f32>, u64)> = None;
    let mut previous_launches: Option<u64> = None;
    for plan in plans {
        engine.reset();
        engine.set_capture_plan(plan);
        let before = engine.backend().stats().unwrap_or_default();
        let mut logits = Vec::new();
        for (pos, id) in ids.iter().enumerate() {
            logits = engine.forward(*id, pos).expect("the forward pass");
        }
        let after = engine.backend().stats().unwrap_or_default();
        let launches = after.launches - before.launches;
        println!(
            "{:>10}: {} launches over {} tokens, {:.0} a token",
            plan.name(),
            launches,
            ids.len(),
            launches as f64 / ids.len().max(1) as f64
        );

        // A plan that records more of a token makes fewer calls for it, so the
        // launches fall from plan to plan. A gate that recorded what it was not
        // asked to would show up here as a plan that did not fall.
        if let Some(previous) = previous_launches {
            assert!(
                launches < previous,
                "plan {} made {launches} launches, which is not fewer than the {previous} of the \
                 plan before it",
                plan.name()
            );
        }
        previous_launches = Some(launches);

        let mut best = 0usize;
        for (index, value) in logits.iter().enumerate() {
            if *value > logits[best] {
                best = index;
            }
        }
        match &reference {
            None => {
                println!(
                    "{:>10}: the reference, best token {best} logit {:.6}",
                    plan.name(),
                    logits[best]
                );
                reference = Some((logits, best as u64));
            }
            Some((want, want_best)) => {
                let mut worst = 0.0f32;
                for (left, right) in want.iter().zip(&logits) {
                    worst = worst.max((left - right).abs());
                }
                println!(
                    "{:>10}: max |delta| {worst:.9}, best token {best} logit {:.6}",
                    plan.name(),
                    logits[best]
                );
                assert_eq!(
                    want.len(),
                    logits.len(),
                    "plan {} answered with {} logits and the reference with {}",
                    plan.name(),
                    logits.len(),
                    want.len()
                );
                assert!(
                    worst <= 1e-5,
                    "plan {} moved a logit by {worst}",
                    plan.name()
                );
                assert_eq!(
                    *want_best as usize, best,
                    "plan {} chose token {best} and the reference token {want_best}",
                    plan.name()
                );
            }
        }
    }
}

/// A prompt read through the prompt path gives the logits of its last token,
/// and they are the logits the decode path gives for that token.
///
/// The two paths differ in what they take off the device: the decode path
/// brings the logits of every token back to the host, and the prompt path
/// brings back the logits of the last one alone. Nothing else may change, so
/// the answers are held to be the same.
#[test]
#[ignore = "needs the local 35B model and a free NVIDIA GPU; run with --ignored"]
fn a_prompt_gives_the_logits_of_its_last_token() {
    let _card = card();
    let Some(path) = real_model() else {
        println!("no qwen4exp model on this machine: nothing to compare");
        return;
    };
    let prompt = std::env::var("BARRACUDA_LOGITS_PROMPT")
        .unwrap_or_else(|_| format!("{NEEDLE}\n\n{QUESTION}"));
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

    // The decode path, one token at a time, with the logits of every token
    // brought back to the host.
    let mut decode_logits = Vec::new();
    for (pos, id) in ids.iter().enumerate() {
        decode_logits = engine.forward(*id, pos).expect("the forward pass");
    }

    // The same prompt through the prompt path, from the same state.
    engine.reset();
    let prompt_logits = engine.forward_prompt(&ids, 0).expect("the prompt pass");

    assert_eq!(
        decode_logits.len(),
        prompt_logits.len(),
        "the prompt path answered with {} logits and the decode path with {}",
        prompt_logits.len(),
        decode_logits.len()
    );
    let mut worst = 0.0f32;
    for (left, right) in decode_logits.iter().zip(&prompt_logits) {
        worst = worst.max((left - right).abs());
    }
    println!("max |delta| between the decode path and the prompt path: {worst:.9}");
    assert!(worst <= 1e-5, "the prompt path moved a logit by {worst}");

    // A prompt that runs past the window is refused before it runs, and a
    // prompt of no tokens has no logits to give.
    assert!(
        engine.forward_prompt(&ids, ctx).is_err(),
        "a prompt that starts at the end of the window was accepted"
    );
    assert!(
        engine.forward_prompt(&[], 0).is_err(),
        "a prompt of no tokens was accepted"
    );
}
