//! The prompt of a qwen4exp model read as windows of tokens.
//!
//! A prompt is read to know what follows it, and a path that reads one token at
//! a time pays for a whole forward pass for every token of it. A window reads
//! several tokens together. What a window changes is how the work is arranged,
//! never what the work computes: the answer of a prompt read in windows is the
//! answer of the same prompt read one token at a time, to the last bit.
//!
//! The fixture is the structurally complete qwen4exp model of the test
//! utilities: three gated delta net layers and one sparse attention layer with
//! an indexer, four experts of which a token uses two, a shared expert, and an
//! n-gram embedding on layer 1. Every block a window has to arrange is there.

use engine::qwen4exp_model::Qwen4ExpEngine;
use gguf::GgufModel;
use kernels::CpuRefBackend;
use model::qwen4exp::{validate, Qwen4ExpConfig};
use testutil::qwen4exp_fixture_scaled;

/// How far from zero the weights of the fixture reach.
///
/// A forward pass is a chain of products, so a fixture whose weights are all
/// tiny leaves the deep blocks contributing almost nothing to the answer, and a
/// window that dropped one of them would still pass. The wider range is what
/// makes a window that loses a block visible.
const AMPLITUDE: f32 = 0.5;

/// A prompt of nineteen tokens, longer than every window it is read with, so a
/// window always has a token before it and a token after it.
const TOKENS: [u32; 19] = [
    3, 7, 11, 2, 5, 9, 13, 17, 19, 23, 4, 6, 8, 10, 12, 14, 16, 18, 1,
];

/// The fixture on disk, opened the way a real model is opened.
fn open(bytes: &[u8]) -> (tempfile::NamedTempFile, GgufModel) {
    let file = tempfile::NamedTempFile::new().expect("a temporary file");
    std::fs::write(file.path(), bytes).expect("the fixture is written");
    let model = GgufModel::open(file.path()).expect("the fixture opens");
    (file, model)
}

/// The fixture, its configuration and its tensor map.
fn fixture(
    seed: u32,
) -> (
    tempfile::NamedTempFile,
    GgufModel,
    Qwen4ExpConfig,
    model::Qwen4ExpMap,
) {
    let (keep, model) = open(&qwen4exp_fixture_scaled(
        seed,
        AMPLITUDE,
        |_kv, _tensors| {},
    ));
    let cfg = Qwen4ExpConfig::from_metadata(model.metadata(), &model).expect("the configuration");
    let map = validate(&model, &cfg).expect("every tensor the forward pass reads");
    (keep, model, cfg, map)
}

/// An engine over the fixture that reads a prompt `window` tokens at a time.
fn engine(
    model: &GgufModel,
    cfg: &Qwen4ExpConfig,
    map: &model::Qwen4ExpMap,
    ctx: usize,
    window: usize,
) -> Qwen4ExpEngine<CpuRefBackend> {
    let mut engine = Qwen4ExpEngine::new(CpuRefBackend::new(), model, cfg, map, ctx)
        .expect("the engine is built");
    engine.set_prompt_window(window);
    engine
}

/// Two answers are the same answer: the same length, and every value with the
/// same bits. A window is allowed to rearrange the work, never to round it.
fn same_bits(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(
        got.len(),
        want.len(),
        "{what}: the two answers hold the same vocabulary"
    );
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{what}: logit {i} of the window is {a} and of the single tokens is {b}"
        );
    }
}

/// The logits of the last token of a prompt, read one token at a time.
fn one_token_at_a_time(
    model: &GgufModel,
    cfg: &Qwen4ExpConfig,
    map: &model::Qwen4ExpMap,
    ctx: usize,
    tokens: &[u32],
) -> Vec<f32> {
    let mut engine = engine(model, cfg, map, ctx, 1);
    let mut want = Vec::new();
    for (pos, token) in tokens.iter().enumerate() {
        want = engine.forward(*token, pos).expect("the forward pass");
    }
    want
}

#[test]
fn a_prompt_read_in_windows_gives_the_logits_of_its_last_token() {
    let ctx = 64;
    let (_keep, model, cfg, map) = fixture(11);
    let want = one_token_at_a_time(&model, &cfg, &map, ctx, &TOKENS);

    // A window of one token is the path that reads one token at a time, and the
    // others cut the same prompt into windows that are not a whole number of
    // tokens: the last window of a prompt of nineteen tokens is one token long
    // at a window of three and three tokens long at a window of five.
    for window in [1usize, 2, 3, 5, 16] {
        let mut windows = engine(&model, &cfg, &map, ctx, window);
        let got = windows.forward_prompt(&TOKENS, 0).expect("the prompt");
        same_bits(&got, &want, &format!("a window of {window} tokens"));
    }
}

#[test]
fn a_window_that_starts_after_a_prompt_continues_it() {
    let ctx = 64;
    let (_keep, model, cfg, map) = fixture(13);
    let want = one_token_at_a_time(&model, &cfg, &map, ctx, &TOKENS);

    // The first two tokens are read as a prompt of their own, and the rest as a
    // prompt that starts at position two: the state the first prompt leaves
    // behind is the state the tokens left behind, and the second prompt is cut
    // into windows of three tokens.
    let mut windows = engine(&model, &cfg, &map, ctx, 3);
    windows
        .forward_prompt(&TOKENS[..2], 0)
        .expect("the first prompt");
    let got = windows
        .forward_prompt(&TOKENS[2..], 2)
        .expect("the second prompt");
    same_bits(&got, &want, "a window that continues a prompt");
}

#[test]
fn a_prompt_of_one_token_is_that_token() {
    let ctx = 64;
    let (_keep, model, cfg, map) = fixture(11);

    let mut alone = engine(&model, &cfg, &map, ctx, 1);
    let want = alone.forward(7, 0).expect("the forward pass");

    for window in [1usize, 4, 16] {
        let mut windows = engine(&model, &cfg, &map, ctx, window);
        let got = windows.forward_prompt(&[7], 0).expect("the prompt");
        same_bits(
            &got,
            &want,
            &format!("a prompt of one token at a window of {window}"),
        );
    }
}

#[test]
fn a_prompt_that_ends_outside_the_context_is_refused() {
    let ctx = 8;
    let (_keep, model, cfg, map) = fixture(11);
    let mut windows = engine(&model, &cfg, &map, ctx, 3);

    // Nine tokens end at position eight, which is outside a window of eight
    // positions, and a window of three tokens would put the last token in the
    // third window: the refusal has to come before any of them is read.
    let refused = windows.forward_prompt(&TOKENS[..9], 0);
    let reason = match refused {
        Err(err) => err.to_string(),
        Ok(logits) => panic!(
            "a prompt that ends outside the context was accepted: {} logits",
            logits.len()
        ),
    };
    assert!(
        reason.contains("context"),
        "the refusal names the context: {reason}"
    );
}

#[test]
fn an_empty_prompt_is_refused() {
    let ctx = 8;
    let (_keep, model, cfg, map) = fixture(11);
    let mut windows = engine(&model, &cfg, &map, ctx, 4);
    assert!(
        windows.forward_prompt(&[], 0).is_err(),
        "a prompt of no tokens has no token to answer for"
    );
}

#[test]
fn a_token_outside_the_vocabulary_is_refused_by_a_window() {
    let ctx = 64;
    let (_keep, model, cfg, map) = fixture(11);
    let mut windows = engine(&model, &cfg, &map, ctx, 4);

    // The token is the second of the second window, so a window that checked
    // only the tokens it read first would let it through.
    let refused = windows.forward_prompt(&[3, 7, 11, 999], 0);
    let reason = match refused {
        Err(err) => err.to_string(),
        Ok(logits) => panic!(
            "a token outside the vocabulary was accepted: {} logits",
            logits.len()
        ),
    };
    assert!(
        reason.contains("vocabulary"),
        "the refusal names the vocabulary: {reason}"
    );
}

#[test]
fn a_window_reads_every_expert_of_its_tokens_once() {
    let ctx = 64;
    let (_keep, model, cfg, map) = fixture(11);

    // What a window is for: the mixture-of-experts layer of a window reads every
    // expert its tokens route to once, where the path that reads one token at a
    // time reads each of them once for every token that chose it. The record of
    // what a run read says what that is worth, and the engine counts what it
    // really asked the device for: the two have to be the same number.
    let mut reads = Vec::new();
    for window in [1usize, 4, 16] {
        let mut engine = engine(&model, &cfg, &map, ctx, window);
        engine.record_expert_use(true);
        engine.forward_prompt(&TOKENS, 0).expect("the prompt");

        let record = engine.expert_use().expect("the record");
        let (one_at_a_time, distinct) = record.window_reads(window);
        assert_eq!(
            engine.expert_reads(),
            distinct,
            "a window of {window} tokens read {} experts and the routing of the \
             prompt asks for {distinct} distinct ones",
            engine.expert_reads()
        );
        assert!(
            distinct <= one_at_a_time,
            "a window never reads more experts than the tokens would one at a time"
        );
        reads.push((window, engine.expert_reads(), one_at_a_time));
    }

    // A window of one token is the path that reads one token at a time: it reads
    // an expert once for every token that chose it.
    assert_eq!(
        reads[0].1, reads[0].2,
        "a window of one token reads every expert of every token"
    );
    // And a larger window reads fewer, because tokens of a window share experts.
    assert!(
        reads[1].1 < reads[0].1,
        "a window of four tokens read {} experts and one token at a time read {}",
        reads[1].1,
        reads[0].1
    );
}

#[test]
fn the_experts_of_a_window_are_recorded_in_the_order_of_its_tokens() {
    let ctx = 64;
    let (_keep, model, cfg, map) = fixture(11);

    // A window reads the mixture-of-experts layer of its tokens together, and a
    // record of what a run read is a record of every token, in the order the
    // tokens came. A window that recorded its tokens layer by layer in another
    // order would give a record that is the same set and not the same list.
    let mut one_at_a_time = engine(&model, &cfg, &map, ctx, 1);
    one_at_a_time.record_expert_use(true);
    one_at_a_time
        .forward_prompt(&TOKENS, 0)
        .expect("the prompt");
    let want = one_at_a_time.expert_use().expect("the record").clone();

    let mut windows = engine(&model, &cfg, &map, ctx, 4);
    windows.record_expert_use(true);
    windows.forward_prompt(&TOKENS, 0).expect("the prompt");
    let got = windows.expert_use().expect("the record");

    assert_eq!(
        got, &want,
        "the experts a window read are the experts its tokens read, token by token"
    );
    assert_eq!(
        got.tokens(),
        TOKENS.len(),
        "every token of the prompt is in the record"
    );
}
