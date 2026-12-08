//! The qwen4exp architecture: what this build has to know to run it.
//!
//! Every assertion here is about a model whose tensors and metadata are the
//! ones a real qwen4exp file carries, so a build that passes these tests
//! accepts the architecture because it understands it and not because it
//! recognised a name.

use gguf::{GgufModel, Value};
use model::detect::detect_model;
use model::qwen4exp::{validate, Qwen4ExpAttention, Qwen4ExpConfig};
use testutil::{qwen4exp_fixture, qwen4exp_fixture_seeded, QWEN4EXP_TRUNK_LAYERS};

/// The fixture on disk, opened the way a real model is opened.
fn open(bytes: &[u8]) -> (tempfile::NamedTempFile, GgufModel) {
    let file = tempfile::NamedTempFile::new().expect("a temporary file");
    std::fs::write(file.path(), bytes).expect("the fixture is written");
    let model = GgufModel::open(file.path()).expect("the fixture opens");
    (file, model)
}

#[test]
fn a_qwen4exp_model_is_one_this_build_runs() {
    let (_keep, model) = open(&qwen4exp_fixture_seeded(11));
    let detection = detect_model(&model);
    assert_eq!(
        detection.refusal_reason(),
        None,
        "the detector refuses a qwen4exp model it should run"
    );
}

#[test]
fn a_qwen4exp_model_that_carries_a_component_this_build_does_not_run_is_refused() {
    let bytes = qwen4exp_fixture(11, |_kv, tensors| {
        tensors.push(testutil::TensorSpec {
            name: "blk.0.mystery.weight".to_owned(),
            dims: vec![32, 32],
            ty: 0,
            data: vec![0u8; 32 * 32 * 4],
        });
    });
    let (_keep, model) = open(&bytes);
    let reason = detect_model(&model)
        .refusal_reason()
        .expect("a tensor this build does not run is a refusal");
    assert!(
        reason.contains("mystery"),
        "the refusal names the component: {reason}"
    );
}

#[test]
fn the_configuration_reads_what_the_file_says() {
    let (_keep, model) = open(&qwen4exp_fixture_seeded(11));
    let cfg = Qwen4ExpConfig::from_metadata(model.metadata(), &model).expect("the configuration");

    assert_eq!(cfg.block_count, 5, "the trunk and the prediction head");
    assert_eq!(cfg.trunk_layers, QWEN4EXP_TRUNK_LAYERS as usize);
    assert_eq!(cfg.embedding_length, 32);
    assert_eq!(cfg.vocab_size, 32);
    assert_eq!(cfg.hc_count, 2);
    assert_eq!(cfg.hc_low_rank, 4);
    assert_eq!(cfg.head_count, 2);
    assert_eq!(cfg.head_count_kv, 1);
    assert_eq!(cfg.key_length, 8);
    assert_eq!(cfg.rope_dimension_count, 4);
    assert_eq!(cfg.rope_sections, [1, 1, 0, 0]);
    assert_eq!(cfg.recurrent_layers, vec![true, true, true, false, false]);
    assert_eq!(cfg.ssm_state, 4);
    assert_eq!(cfg.ssm_group_count, 2);
    assert_eq!(cfg.ssm_dt_rank, 4);
    assert_eq!(cfg.ssm_conv_kernel, 3);
    assert_eq!(cfg.indexer_heads, 2);
    assert_eq!(cfg.indexer_dim, 4);
    assert_eq!(cfg.indexer_top_k, 8);
    assert_eq!(cfg.indexer_kpool, 4);
    assert_eq!(cfg.expert_count, 4);
    assert_eq!(cfg.expert_used_count, 2);
    assert_eq!(cfg.expert_ffn_length, 16);
    assert_eq!(cfg.shared_expert_ffn_length, 16);
    assert_eq!(cfg.ple_layer, Some(1));
    assert_eq!(cfg.ple_ngram, 3);
    assert_eq!(cfg.ple_heads_per_ngram, 2);
    assert_eq!(cfg.ple_heads, 4);
    assert_eq!(cfg.ple_head_dim, 8);
    assert_eq!(cfg.ple_conv_kernel, 2);
    assert_eq!(cfg.ple_eos, 1);
    assert_eq!(cfg.ple_multipliers.len(), 3);
    assert_eq!(cfg.ple_head_offsets, vec![0, 8, 16, 24]);
    assert_eq!(cfg.ple_head_vocab_sizes, vec![8, 8, 8, 8]);
}

#[test]
fn every_layer_of_the_map_names_the_tensors_of_its_kind() {
    let (_keep, model) = open(&qwen4exp_fixture_seeded(11));
    let cfg = Qwen4ExpConfig::from_metadata(model.metadata(), &model).expect("the configuration");
    let map = validate(&model, &cfg).expect("the layer map");

    assert_eq!(map.layers.len(), QWEN4EXP_TRUNK_LAYERS as usize);
    // A linear layer carries the merged projection and the state of a gated
    // delta net; an attention layer carries the gated query and the indexer.
    assert!(matches!(
        map.layers[0].attention,
        Qwen4ExpAttention::Linear { .. }
    ));
    assert!(matches!(
        map.layers[3].attention,
        Qwen4ExpAttention::Full { .. }
    ));
    // The n-gram embedding belongs to one layer and to no other.
    assert!(map.layers[1].ple.is_some());
    assert!(map.layers[0].ple.is_none());
    assert!(map.layers[3].ple.is_none());
    // Every layer mixes the streams twice, once before each block.
    for (i, layer) in map.layers.iter().enumerate() {
        assert_eq!(layer.hc_attn_norm, format!("blk.{i}.hc_attn_norm.weight"));
        assert_eq!(
            layer.hc_attn_down_inject,
            format!("blk.{i}.hc_attn_down_inject.weight")
        );
        assert_eq!(layer.hc_ffn_norm, format!("blk.{i}.hc_ffn_norm.weight"));
        assert_eq!(
            layer.hc_ffn_down_inject,
            format!("blk.{i}.hc_ffn_down_inject.weight")
        );
        assert_eq!(layer.moe.router, format!("blk.{i}.ffn_gate_inp.weight"));
    }
    // There is no output_norm: the head mixer is the norm.
    assert_eq!(map.head_norm, "output_hc_norm.weight");
    assert_eq!(map.head_down, "output_hc_down.weight");
    assert_eq!(map.head_up, "output_hc_up.weight");
    assert_eq!(
        map.per_layer_token_embd.as_deref(),
        Some("per_layer_token_embd.weight")
    );
}

#[test]
fn a_model_without_its_head_mixer_is_refused() {
    let bytes = qwen4exp_fixture(11, |_kv, tensors| {
        tensors.retain(|t| t.name != "output_hc_norm.weight");
    });
    let (_keep, model) = open(&bytes);
    let cfg = Qwen4ExpConfig::from_metadata(model.metadata(), &model).expect("the configuration");
    let err = validate(&model, &cfg).expect_err("a model without its head mixer is refused");
    assert!(
        err.to_string().contains("output_hc_norm"),
        "the refusal names the tensor that is missing: {err}"
    );
}

#[test]
fn a_model_whose_ngram_layer_is_not_a_linear_layer_is_refused() {
    let bytes = qwen4exp_fixture(11, |kv, _tensors| {
        for (key, value) in kv.iter_mut() {
            if key.ends_with("attention.recurrent_layers") {
                // Layer 1 becomes an attention layer, so the n-gram embedding
                // of layer 1 would have no state to keep its convolution in.
                *value = Value::Array(vec![
                    Value::Bool(true),
                    Value::Bool(false),
                    Value::Bool(true),
                    Value::Bool(false),
                    Value::Bool(false),
                ]);
            }
        }
    });
    let (_keep, model) = open(&bytes);
    let err = Qwen4ExpConfig::from_metadata(model.metadata(), &model)
        .expect_err("an n-gram layer that is not a linear layer is refused");
    assert!(
        err.to_string().contains("layer 1"),
        "the refusal names the layer: {err}"
    );
}

#[test]
fn a_model_whose_attention_layers_pool_differently_is_refused() {
    let bytes = qwen4exp_fixture(11, |kv, _tensors| {
        for (key, value) in kv.iter_mut() {
            if key.ends_with("attention.compress_ratios") {
                *value = Value::Array(vec![
                    Value::I32(0),
                    Value::I32(0),
                    Value::I32(0),
                    Value::I32(4),
                    Value::I32(2),
                ]);
            }
        }
    });
    let (_keep, model) = open(&bytes);
    let err = Qwen4ExpConfig::from_metadata(model.metadata(), &model)
        .expect_err("two pool sizes are refused");
    assert!(
        err.to_string().contains("4") && err.to_string().contains("2"),
        "the refusal names both pool sizes: {err}"
    );
}
