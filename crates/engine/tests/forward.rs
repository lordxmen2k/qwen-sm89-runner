use std::fs;

use engine::{sample_greedy, Engine};
use gguf::GgufModel;
use kernels::CpuRefBackend;
use model::{validate, ArchConfig};
use tempfile::tempdir;
use testutil::{qwen3_fixture, qwen3_fixture_seeded};

fn load(bytes: Vec<u8>, ctx: usize) -> (tempfile::TempDir, Engine<CpuRefBackend>) {
    let dir = tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    fs::write(&path, bytes).unwrap();
    let model = GgufModel::open(&path).unwrap();
    let cfg = ArchConfig::from_metadata(model.metadata(), &model).unwrap();
    let map = validate(&model, &cfg).unwrap();
    let engine = Engine::new(CpuRefBackend::new(), &model, &cfg, &map, ctx).unwrap();
    (dir, engine)
}

#[test]
fn zero_weights_produce_zero_logits() {
    let (_dir, mut engine) = load(qwen3_fixture(), 64);
    let logits = engine.forward(0, 0).unwrap();
    assert_eq!(logits.len(), 32);
    assert!(logits.iter().all(|v| *v == 0.0), "expected all zero, got {logits:?}");
    assert_eq!(sample_greedy(&logits), 0);
}

#[test]
fn seeded_model_is_finite_and_deterministic() {
    let (_dir, mut a) = load(qwen3_fixture_seeded(7), 64);
    let (_dir2, mut b) = load(qwen3_fixture_seeded(7), 64);
    let la = a.forward(3, 0).unwrap();
    let lb = b.forward(3, 0).unwrap();
    assert!(la.iter().all(|v| v.is_finite()), "non-finite logits: {la:?}");
    assert_eq!(la, lb);
}

#[test]
fn greedy_decode_is_stable_and_respects_context() {
    let (_dir, mut engine) = load(qwen3_fixture_seeded(11), 8);
    let mut tokens = Vec::new();
    for pos in 0..8 {
        let logits = engine.forward(*tokens.last().unwrap_or(&0), pos).unwrap();
        tokens.push(sample_greedy(&logits));
    }
    assert_eq!(tokens.len(), 8);
    assert!(engine.forward(0, 8).is_err(), "position 8 should exceed ctx 8");
}

#[test]
fn positions_change_the_logits() {
    let (_dir, mut engine) = load(qwen3_fixture_seeded(5), 16);
    // The same token at two different positions over the same history. The
    // cached key and value of position 0 and the RoPE rotation at each position
    // must change the attention mix, so the two logits cannot be equal.
    engine.forward(7, 0).unwrap();
    let first = engine.forward(1, 1).unwrap();
    let second = engine.forward(1, 2).unwrap();
    assert_ne!(first, second, "RoPE and the KV cache must make the logits depend on the position");
}
