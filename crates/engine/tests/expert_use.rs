//! The record of the experts a run reads, and what it says about reading a
//! window of tokens together.
//!
//! A mixture-of-experts layer reads a token through a few of its experts, and
//! a path that reads a whole prompt at once needs each expert of a window once
//! where a path that reads one token at a time needs it once per token that
//! chose it. The record is what says how much that is worth on a real run, so
//! it has to be the experts the engine really routed to: every expert it names
//! is held to be one the device was given.

use engine::moe_forward::ExpertUse;
use engine::qwen4exp_model::Qwen4ExpEngine;
use gguf::GgufModel;
use kernels::CpuRefBackend;
use model::qwen4exp::{validate, Qwen4ExpConfig, Qwen4ExpMap};
use testutil::qwen4exp_fixture;

/// The fixture on disk, opened the way a real model is opened.
fn fixture(
    seed: u32,
) -> (
    tempfile::NamedTempFile,
    GgufModel,
    Qwen4ExpConfig,
    Qwen4ExpMap,
) {
    let file = tempfile::NamedTempFile::new().expect("a temporary file");
    std::fs::write(file.path(), qwen4exp_fixture(seed, |_kv, _tensors| {}))
        .expect("the fixture is written");
    let model = GgufModel::open(file.path()).expect("the fixture opens");
    let cfg = Qwen4ExpConfig::from_metadata(model.metadata(), &model).expect("the configuration");
    let map = validate(&model, &cfg).expect("every tensor the forward pass reads");
    (file, model, cfg, map)
}

/// Eighteen tokens of the fixture, every one of them inside its vocabulary.
const TOKENS: [u32; 18] = [
    3, 7, 11, 2, 5, 9, 13, 17, 19, 23, 4, 6, 8, 10, 12, 14, 16, 18,
];

#[test]
fn nothing_is_recorded_until_it_is_asked_for() {
    let ctx = 32;
    let (_keep, model, cfg, map) = fixture(11);
    let mut engine =
        Qwen4ExpEngine::new(CpuRefBackend::new(), &model, &cfg, &map, ctx).expect("the engine");
    engine.forward_prompt(&TOKENS, 0).expect("the prompt");

    assert!(
        engine.expert_use().is_none(),
        "an engine that was not asked to record holds no record"
    );
    assert!(
        engine.resident_experts() > 0,
        "the run read experts whether or not it wrote them down"
    );
}

#[test]
fn the_record_holds_the_experts_of_every_token_of_every_layer() {
    let ctx = 32;
    let (_keep, model, cfg, map) = fixture(11);
    let mut engine =
        Qwen4ExpEngine::new(CpuRefBackend::new(), &model, &cfg, &map, ctx).expect("the engine");
    engine.record_expert_use(true);
    engine.forward_prompt(&TOKENS, 0).expect("the prompt");

    let record = engine.expert_use().expect("the record was asked for");
    assert_eq!(record.tokens(), TOKENS.len(), "one entry per token");
    assert_eq!(
        record.layers(),
        cfg.trunk_layers,
        "every layer of the trunk routed"
    );
    for layer in 0..cfg.trunk_layers {
        let tokens = record.layer(layer);
        assert_eq!(
            tokens.len(),
            TOKENS.len(),
            "layer {layer} recorded {} tokens",
            tokens.len()
        );
        for (at, experts) in tokens.iter().enumerate() {
            assert_eq!(
                experts.len(),
                cfg.expert_used_count,
                "token {at} of layer {layer} used {} experts",
                experts.len()
            );
            let mut sorted = experts.clone();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(sorted.len(), experts.len(), "an expert was named twice");
            assert!(
                experts.iter().all(|expert| *expert < cfg.expert_count),
                "an expert outside the {0} of the layer: {experts:?}",
                cfg.expert_count
            );
        }
    }
}

/// The record is written beside the forward pass, not inside it: the experts
/// it names are the ones the device was given, and the device holds every one
/// of them afterwards.
#[test]
fn every_expert_the_record_names_is_one_the_device_was_given() {
    let ctx = 32;
    let (_keep, model, cfg, map) = fixture(11);
    let mut engine =
        Qwen4ExpEngine::new(CpuRefBackend::new(), &model, &cfg, &map, ctx).expect("the engine");
    engine.record_expert_use(true);
    engine.forward_prompt(&TOKENS, 0).expect("the prompt");

    let record = engine.expert_use().expect("the record was asked for");
    let mut pairs = std::collections::BTreeSet::new();
    for layer in 0..cfg.trunk_layers {
        for experts in record.layer(layer) {
            for expert in experts {
                assert!(
                    engine.holds_expert(layer, *expert),
                    "the record names expert {expert} of layer {layer}, which the device never held"
                );
                pairs.insert((layer, *expert));
            }
        }
    }
    assert_eq!(
        engine.resident_experts(),
        pairs.len(),
        "the device holds {} experts and the record names {}",
        engine.resident_experts(),
        pairs.len()
    );
}

#[test]
fn the_same_run_records_the_same_experts() {
    let ctx = 32;
    let (_keep, model, cfg, map) = fixture(11);
    let mut first =
        Qwen4ExpEngine::new(CpuRefBackend::new(), &model, &cfg, &map, ctx).expect("the engine");
    let mut second =
        Qwen4ExpEngine::new(CpuRefBackend::new(), &model, &cfg, &map, ctx).expect("the engine");
    first.record_expert_use(true);
    second.record_expert_use(true);
    first.forward_prompt(&TOKENS, 0).expect("the prompt");
    second.forward_prompt(&TOKENS, 0).expect("the prompt");

    assert_eq!(
        first.expert_use().expect("the first record"),
        second.expert_use().expect("the second record"),
        "the routing of a token depends on the tokens before it, and both runs read the same ones"
    );
}

#[test]
fn recording_changes_no_answer() {
    let ctx = 32;
    let (_keep, model, cfg, map) = fixture(11);
    let mut plain =
        Qwen4ExpEngine::new(CpuRefBackend::new(), &model, &cfg, &map, ctx).expect("the engine");
    let mut recording =
        Qwen4ExpEngine::new(CpuRefBackend::new(), &model, &cfg, &map, ctx).expect("the engine");
    recording.record_expert_use(true);

    let want = plain.forward_prompt(&TOKENS, 0).expect("the prompt");
    let got = recording.forward_prompt(&TOKENS, 0).expect("the prompt");
    assert_eq!(
        want, got,
        "a run that writes down what it reads answered differently"
    );
}

#[test]
fn turning_recording_off_forgets_what_was_written_down() {
    let ctx = 32;
    let (_keep, model, cfg, map) = fixture(11);
    let mut engine =
        Qwen4ExpEngine::new(CpuRefBackend::new(), &model, &cfg, &map, ctx).expect("the engine");
    engine.record_expert_use(true);
    engine.forward_prompt(&TOKENS, 0).expect("the prompt");
    assert!(engine.expert_use().is_some());

    engine.record_expert_use(false);
    assert!(
        engine.expert_use().is_none(),
        "the record of the run before is still there"
    );
}

/// The arithmetic of a window, on a record written by hand: four tokens of one
/// layer, two experts each, that overlap as `0 1`, `1 2`, `2 3`, `0 3`.
#[test]
fn a_window_reads_every_expert_of_its_tokens_once() {
    let mut record = ExpertUse::new();
    for experts in [[0, 1], [1, 2], [2, 3], [0, 3]] {
        record.record(0, &experts);
    }

    assert_eq!(record.layers(), 1);
    assert_eq!(record.tokens(), 4);
    assert_eq!(
        record.layer(1),
        &[] as &[Vec<usize>],
        "a layer that never routed holds nothing"
    );

    // One token at a time: every token reads its own two experts.
    assert_eq!(record.window_reads(1), (8, 8));
    // Two at a time: {0,1,2} and {2,3,0}, three experts each.
    assert_eq!(record.window_reads(2), (8, 6));
    // Four at a time: the four experts of the window, once each.
    assert_eq!(record.window_reads(4), (8, 4));
    // A window that is not a whole number of tokens keeps the last token alone.
    assert_eq!(record.window_reads(3), (8, 6));
    // A window of zero is read as one token.
    assert_eq!(record.window_reads(0), record.window_reads(1));

    assert_eq!(record.layer_working_set(0), (4, 8));
    assert_eq!(record.layer_working_set(7), (0, 0));
}

#[test]
fn an_empty_record_says_nothing_was_read() {
    let record = ExpertUse::new();
    assert_eq!(record.layers(), 0);
    assert_eq!(record.tokens(), 0);
    assert_eq!(record.layer(0), &[] as &[Vec<usize>]);
    assert_eq!(record.window_reads(16), (0, 0));
    assert_eq!(record.layer_working_set(0), (0, 0));
}

/// A layer that is asked for twice as many tokens as another keeps its own
/// count, and the windows of the two layers are added together.
#[test]
fn the_windows_of_every_layer_are_added_together() {
    let mut record = ExpertUse::new();
    record.record(0, &[1, 2]);
    record.record(0, &[1, 2]);
    record.record(3, &[4]);

    assert_eq!(record.layers(), 2, "layer 3 routed once");
    assert_eq!(record.tokens(), 2, "the longest layer holds two tokens");
    assert_eq!(record.layer(3).len(), 1);
    assert_eq!(record.window_reads(2), (5, 3));
    // One at a time: the two tokens of layer 0 read {1,2} twice between them,
    // and a window of one token cannot share.
    assert_eq!(record.window_reads(1), (5, 5));
}
