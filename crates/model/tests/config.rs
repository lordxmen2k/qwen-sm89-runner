use std::fs;

use gguf::GgufModel;
use model::{validate, ArchConfig};
use tempfile::tempdir;
use testutil::qwen3_fixture;

fn fixture_model() -> GgufModel {
    let dir = tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    fs::write(&path, qwen3_fixture()).unwrap();
    // Leak the temp dir so the mmap stays valid for the test body.
    let dir = Box::leak(Box::new(dir));
    let _ = &dir;
    GgufModel::open(&path).unwrap()
}

#[test]
fn reads_qwen3_config_from_metadata() {
    let model = fixture_model();
    let cfg = ArchConfig::from_metadata(model.metadata(), &model).unwrap();
    assert_eq!(cfg.arch, "qwen3");
    assert_eq!(cfg.block_count, 2);
    assert_eq!(cfg.embedding_length, 64);
    assert_eq!(cfg.feed_forward_length, 128);
    assert_eq!(cfg.head_count, 4);
    assert_eq!(cfg.head_count_kv, 2);
    assert_eq!(cfg.key_length, 16);
    assert_eq!(cfg.value_length, 16);
    assert_eq!(cfg.rope_dimension_count, 16);
    assert_eq!(cfg.vocab_size, 32);
    assert!(cfg.has_qk_norm);
    assert!(!cfg.tied_output);
}

#[test]
fn validates_and_maps_every_tensor_role() {
    let model = fixture_model();
    let cfg = ArchConfig::from_metadata(model.metadata(), &model).unwrap();
    let map = validate(&model, &cfg).unwrap();
    assert_eq!(map.layers.len(), 2);
    assert_eq!(map.token_embd, "token_embd.weight");
    assert_eq!(map.output_norm, "output_norm.weight");
    assert_eq!(map.output.as_deref(), Some("output.weight"));
    assert_eq!(map.layers[1].attn_q, "blk.1.attn_q.weight");
    assert_eq!(map.layers[0].ffn_down, "blk.0.ffn_down.weight");
}

#[test]
fn rejects_a_model_missing_a_required_tensor() {
    let dir = tempdir().unwrap();
    let mut bytes = qwen3_fixture();
    let needle = b"blk.1.ffn_down.weight";
    let at = bytes
        .windows(needle.len())
        .position(|w| w == needle)
        .expect("fixture should contain the tensor name");
    // Rename it so the required tensor is absent.
    bytes[at..at + needle.len()].copy_from_slice(b"blk.1.ffn_dowX.weight");
    let path = dir.path().join("broken.gguf");
    fs::write(&path, bytes).unwrap();
    let model = GgufModel::open(&path).unwrap();
    let cfg = ArchConfig::from_metadata(model.metadata(), &model).unwrap();
    assert!(validate(&model, &cfg).is_err());
}
