//! The tensor roles of a model: what `validate` hands the engine.
//!
//! A layer carries one feed-forward or the other -- dense or a mixture of
//! experts -- and never both. These tests pin the shapes `validate` accepts,
//! the ones it refuses, and the names it hands back.

use std::fs;

use gguf::GgufModel;
use model::{validate, ArchConfig, ModelError, RotaryConvention};
use tempfile::tempdir;
use testutil::{moe_fixture_seeded, moe_fixture_seeded_without_shared_expert, qwen3_fixture};

/// A model written to a file that outlives the test body.
fn model_from(bytes: Vec<u8>, name: &str) -> GgufModel {
    let dir = Box::leak(Box::new(tempdir().unwrap()));
    let path = dir.path().join(name);
    fs::write(&path, bytes).unwrap();
    GgufModel::open(&path).unwrap()
}

/// The configuration of a dense model, written out so a test does not depend
/// on the detector.
fn dense_config() -> ArchConfig {
    ArchConfig {
        arch: "qwen3".to_owned(),
        block_count: 2,
        embedding_length: 64,
        feed_forward_length: 128,
        head_count: 4,
        head_count_kv: 2,
        key_length: 16,
        value_length: 16,
        rope_dimension_count: 16,
        rope_theta: 10_000.0,
        rotary: RotaryConvention::NeoX,
        rope_freq_scale: 1.0,
        rope_mscale: 1.0,
        rms_norm_eps: 1e-6,
        vocab_size: 32,
        has_qk_norm: true,
        tied_output: false,
        expert_count: None,
        expert_used_count: None,
        expert_ffn_length: None,
        shared_expert_ffn_length: None,
        expert_weights_scale: 1.0,
        shared_expert_gate: false,
    }
}

/// The configuration of the mixture-of-experts fixture.
fn moe_config(shared: bool) -> ArchConfig {
    ArchConfig {
        arch: "qwen3moe".to_owned(),
        block_count: 2,
        embedding_length: 64,
        feed_forward_length: 32,
        head_count: 4,
        head_count_kv: 2,
        key_length: 16,
        value_length: 16,
        rope_dimension_count: 16,
        rope_theta: 10_000.0,
        rotary: RotaryConvention::NeoX,
        rope_freq_scale: 1.0,
        rope_mscale: 1.0,
        rms_norm_eps: 1e-6,
        vocab_size: 32,
        has_qk_norm: true,
        tied_output: false,
        expert_count: Some(4),
        expert_used_count: Some(2),
        expert_ffn_length: Some(32),
        shared_expert_ffn_length: if shared { Some(32) } else { None },
        expert_weights_scale: 1.0,
        shared_expert_gate: shared,
    }
}

#[test]
fn a_dense_layer_carries_its_three_feed_forward_tensors_and_no_experts() {
    let model = model_from(qwen3_fixture(), "dense.gguf");
    let map = validate(&model, &dense_config()).unwrap();

    for (index, layer) in map.layers.iter().enumerate() {
        assert_eq!(
            layer.ffn_gate.as_deref(),
            Some(format!("blk.{index}.ffn_gate.weight").as_str())
        );
        assert_eq!(
            layer.ffn_up.as_deref(),
            Some(format!("blk.{index}.ffn_up.weight").as_str())
        );
        assert_eq!(
            layer.ffn_down.as_deref(),
            Some(format!("blk.{index}.ffn_down.weight").as_str())
        );
        assert!(layer.moe.is_none(), "a dense layer has no experts");
    }
}

#[test]
fn a_mixture_of_experts_layer_carries_its_router_and_expert_tensors() {
    let model = model_from(moe_fixture_seeded(3), "moe.gguf");
    let map = validate(&model, &moe_config(true)).unwrap();

    let moe = map.layers[0].moe.as_ref().expect("the layer has experts");
    assert_eq!(moe.router, "blk.0.ffn_gate_inp.weight");
    assert_eq!(moe.gate_experts, "blk.0.ffn_gate_exps.weight");
    assert_eq!(moe.up_experts, "blk.0.ffn_up_exps.weight");
    assert_eq!(moe.down_experts, "blk.0.ffn_down_exps.weight");
    assert_eq!(
        moe.shared_gate_input.as_deref(),
        Some("blk.0.ffn_gate_inp_shexp.weight")
    );
    assert_eq!(
        moe.shared_gate.as_deref(),
        Some("blk.0.ffn_gate_shexp.weight")
    );
    assert!(map.layers[0].ffn_gate.is_none(), "a routed layer has no dense gate");
    assert!(map.layers[0].ffn_up.is_none());
    assert!(map.layers[0].ffn_down.is_none());
}

#[test]
fn a_model_without_a_shared_expert_maps_no_shared_tensors() {
    let model = model_from(moe_fixture_seeded_without_shared_expert(3), "moe.gguf");
    let map = validate(&model, &moe_config(false)).unwrap();

    let moe = map.layers[0].moe.as_ref().expect("the layer has experts");
    assert!(moe.shared_gate_input.is_none());
    assert!(moe.shared_gate.is_none());
    assert!(moe.shared_up.is_none());
    assert!(moe.shared_down.is_none());
}

#[test]
fn an_expert_tensor_shaped_for_another_expert_count_is_refused() {
    let model = model_from(moe_fixture_seeded(3), "moe.gguf");
    let mut cfg = moe_config(true);
    cfg.expert_count = Some(8);

    match validate(&model, &cfg) {
        Err(ModelError::BadShape { name, .. }) => {
            assert!(
                name.contains("ffn_gate_inp") || name.contains("_exps"),
                "the refusal names {name}"
            );
        }
        other => panic!("expected a shape that does not match, got {other:?}"),
    }
}

#[test]
fn an_expert_tensor_shaped_for_another_expert_width_is_refused() {
    let model = model_from(moe_fixture_seeded(3), "moe.gguf");
    let mut cfg = moe_config(true);
    cfg.expert_ffn_length = Some(16);

    match validate(&model, &cfg) {
        Err(ModelError::BadShape { name, .. }) => {
            assert!(name.contains("_exps"), "the refusal names {name}");
        }
        other => panic!("expected a shape that does not match, got {other:?}"),
    }
}

#[test]
fn expert_tensors_without_an_expert_count_in_the_metadata_are_refused() {
    let model = model_from(moe_fixture_seeded(3), "moe.gguf");
    let mut cfg = moe_config(true);
    cfg.expert_count = None;

    match validate(&model, &cfg) {
        Err(ModelError::Unsupported(reason)) => {
            assert!(reason.contains("expert_count"), "the refusal says {reason}");
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn a_shared_expert_without_its_width_in_the_metadata_is_refused() {
    let model = model_from(moe_fixture_seeded(3), "moe.gguf");
    let mut cfg = moe_config(true);
    cfg.shared_expert_ffn_length = None;

    match validate(&model, &cfg) {
        Err(ModelError::Unsupported(reason)) => {
            assert!(
                reason.contains("expert_shared_feed_forward_length"),
                "the refusal says {reason}"
            );
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn a_layer_with_no_feed_forward_at_all_is_refused() {
    // Rename the dense gate of layer 0, so the layer has neither a dense nor a
    // mixture-of-experts feed-forward.
    let mut bytes = qwen3_fixture();
    let needle = b"blk.0.ffn_gate.weight";
    let at = bytes
        .windows(needle.len())
        .position(|w| w == needle)
        .expect("the fixture holds the tensor name");
    bytes[at..at + needle.len()].copy_from_slice(b"blk.0.ffn_gatX.weight");

    let broken = model_from(bytes, "broken.gguf");
    let mut cfg = dense_config();
    cfg.expert_count = Some(4);
    cfg.expert_ffn_length = Some(32);

    match validate(&broken, &cfg) {
        Err(ModelError::Unsupported(reason)) => {
            assert!(reason.contains("layer 0"), "the refusal says {reason}");
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn a_dense_layer_without_a_width_in_the_metadata_is_refused() {
    let model = model_from(qwen3_fixture(), "dense.gguf");
    let mut cfg = dense_config();
    cfg.feed_forward_length = 0;

    match validate(&model, &cfg) {
        Err(ModelError::Unsupported(reason)) => {
            assert!(
                reason.contains("feed_forward_length"),
                "the refusal says {reason}"
            );
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
}
