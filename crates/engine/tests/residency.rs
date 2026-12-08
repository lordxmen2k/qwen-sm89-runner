//! A model that does not fit in the memory of the device still runs: the
//! engine keeps the weights in the file and moves the ones a layer needs onto
//! the device while it computes that layer, giving them back afterwards.
//!
//! The tests here pin the two properties that matter. Streaming must not
//! change a single bit of the answer, and the engine must never hold more
//! weight bytes on the device than it was given.

use std::fs;
use std::path::PathBuf;

use engine::{Engine, EngineError};
use gguf::GgufModel;
use kernels::CpuRefBackend;
use model::{validate, ArchConfig, LayerMap};
use tempfile::tempdir;
use testutil::qwen3_fixture_seeded;

/// Writes a fixture to a file and returns the directory and the path.
fn fixture(seed: u32) -> (tempfile::TempDir, PathBuf) {
    let dir = tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    fs::write(&path, qwen3_fixture_seeded(seed)).unwrap();
    (dir, path)
}

/// The model at `path`, its configuration and its tensor map.
fn open(path: &std::path::Path) -> (GgufModel, ArchConfig, LayerMap) {
    let model = GgufModel::open(path).unwrap();
    let cfg = ArchConfig::from_metadata(model.metadata(), &model).unwrap();
    let map = validate(&model, &cfg).unwrap();
    (model, cfg, map)
}

/// The largest tensor of the fixture, in bytes.
fn largest_tensor_bytes(model: &GgufModel) -> usize {
    model
        .tensors()
        .unwrap()
        .iter()
        .map(|t| t.data.len())
        .max()
        .unwrap()
}

#[test]
fn a_model_larger_than_the_budget_gives_the_same_logits_as_a_model_that_fits() {
    let (_dir, path) = fixture(7);
    let (model, cfg, map) = open(&path);

    let mut whole = Engine::new(CpuRefBackend::new(), &model, &cfg, &map, 32).unwrap();
    // Room for a couple of tensors and no more: every layer has to give its
    // weights back before the next one can take theirs.
    let mut streamed =
        Engine::with_weight_budget(CpuRefBackend::new(), &model, &cfg, &map, 32, 96 * 1024).unwrap();

    let mut token = 3u32;
    for pos in 0..4 {
        let expected = whole.forward(token, pos).unwrap();
        let got = streamed.forward(token, pos).unwrap();
        assert_eq!(
            expected, got,
            "streaming changed the logits of position {pos}"
        );
        token = engine::sample_greedy(&expected);
    }
}

#[test]
fn a_budget_that_cannot_hold_one_tensor_is_refused_and_names_the_tensor() {
    let (_dir, path) = fixture(7);
    let (model, cfg, map) = open(&path);
    let largest = largest_tensor_bytes(&model);

    let err = Engine::with_weight_budget(CpuRefBackend::new(), &model, &cfg, &map, 32, largest / 2)
        .err()
        .expect("a budget of half the largest tensor cannot hold it");

    match err {
        EngineError::WeightTooLarge { name, bytes, budget } => {
            assert_eq!(bytes, largest, "the refusal states the size of the tensor");
            assert_eq!(budget, largest / 2, "the refusal states the budget");
            assert!(!name.is_empty(), "the refusal names the tensor");
        }
        other => panic!("expected a weight that is too large, got {other}"),
    }
}

#[test]
fn the_engine_never_holds_more_weight_bytes_than_its_budget() {
    let (_dir, path) = fixture(11);
    let (model, cfg, map) = open(&path);
    let budget = 96 * 1024;

    let mut engine =
        Engine::with_weight_budget(CpuRefBackend::new(), &model, &cfg, &map, 32, budget).unwrap();
    for pos in 0..4 {
        engine.forward(1, pos).unwrap();
        assert!(
            engine.resident_bytes() <= budget,
            "position {pos} left {} resident bytes under a budget of {budget}",
            engine.resident_bytes()
        );
        assert!(
            engine.resident_tensors() > 0,
            "the engine holds nothing at all after position {pos}"
        );
    }
}

#[test]
fn an_engine_without_a_budget_holds_every_weight_it_used() {
    let (_dir, path) = fixture(13);
    let (model, cfg, map) = open(&path);

    let mut engine = Engine::new(CpuRefBackend::new(), &model, &cfg, &map, 32).unwrap();
    engine.forward(5, 0).unwrap();

    assert_eq!(engine.weight_budget(), None);
    let total: usize = model.tensors().unwrap().iter().map(|t| t.data.len()).sum();
    assert_eq!(
        engine.resident_bytes(),
        total,
        "an engine with no budget keeps every weight it has touched"
    );
}

#[test]
fn a_second_pass_over_the_same_weights_does_not_upload_them_again() {
    let (_dir, path) = fixture(17);
    let (model, cfg, map) = open(&path);

    let mut engine = Engine::new(CpuRefBackend::new(), &model, &cfg, &map, 32).unwrap();
    engine.forward(2, 0).unwrap();
    let after_first = engine.resident_tensors();
    engine.forward(2, 1).unwrap();
    assert_eq!(
        after_first,
        engine.resident_tensors(),
        "a model that fits is not uploaded twice"
    );
}
