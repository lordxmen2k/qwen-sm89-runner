use std::fs;

use gguf::{GgufModel, Value};
use model::{validate, ArchConfig};
use tempfile::tempdir;
use testutil::{gguf_bytes_with_data, qwen3_fixture, qwen4exp_fixture_seeded, TensorSpec};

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
    assert_eq!(cfg.rope_theta, 10_000.0);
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
    assert_eq!(
        map.layers[0].ffn_down.as_deref(),
        Some("blk.0.ffn_down.weight")
    );
    assert!(map.layers[0].moe.is_none(), "a dense layer has no experts");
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

    // The model is refused, and the refusal names the tensor that is not one
    // this build runs -- whether the gate refuses it or the tensor map does.
    let reason = match ArchConfig::from_metadata(model.metadata(), &model) {
        Err(err) => err.to_string(),
        Ok(cfg) => validate(&model, &cfg)
            .expect_err("a layer without a feed-forward cannot be mapped")
            .to_string(),
    };
    assert!(
        reason.contains("ffn_dowX") || reason.contains("feed-forward"),
        "the refusal says what is wrong: {reason}"
    );
}

fn model_with_rope_theta(theta: Option<f32>) -> GgufModel {
    let mut kv: Vec<(&str, Value)> = vec![
        ("general.architecture", Value::String("qwen3".into())),
        ("general.alignment", Value::U32(32)),
        ("qwen3.block_count", Value::U32(1)),
        ("qwen3.embedding_length", Value::U32(8)),
        ("qwen3.feed_forward_length", Value::U32(16)),
        ("qwen3.attention.head_count", Value::U32(2)),
        ("qwen3.attention.head_count_kv", Value::U32(1)),
        ("qwen3.attention.layer_norm_rms_epsilon", Value::F32(1e-6)),
    ];
    if let Some(t) = theta {
        kv.push(("qwen3.rope.freq_base", Value::F32(t)));
    }
    let mut specs = vec![spec("token_embd.weight", &[8, 16])];
    specs.extend(dense_block());
    specs.push(spec("output_norm.weight", &[8]));
    specs.push(spec("output.weight", &[8, 16]));
    let bytes = gguf_bytes_with_data(&kv, &specs, 32);
    let dir = Box::leak(Box::new(tempdir().unwrap()));
    let path = dir.path().join("theta.gguf");
    fs::write(&path, bytes).unwrap();
    GgufModel::open(&path).unwrap()
}

/// Real Qwen3 GGUFs carry qwen3.rope.freq_base = 1e6. Reading it is not
/// optional: with the 1e4 default every position past the first few is wrong.
#[test]
fn reads_rope_theta_from_metadata() {
    let model = model_with_rope_theta(Some(1_000_000.0));
    let cfg = ArchConfig::from_metadata(model.metadata(), &model).unwrap();
    assert_eq!(cfg.rope_theta, 1_000_000.0);
}

#[test]
fn rope_theta_defaults_to_ten_thousand_when_absent() {
    let model = model_with_rope_theta(None);
    let cfg = ArchConfig::from_metadata(model.metadata(), &model).unwrap();
    assert_eq!(cfg.rope_theta, 10_000.0);
}

/// A tensor spec with the right amount of F32 data for its shape.
fn spec(name: &str, dims: &[u64]) -> TensorSpec {
    let count: u64 = dims.iter().product();
    TensorSpec {
        name: name.to_owned(),
        dims: dims.to_vec(),
        ty: 0,
        data: vec![0u8; (count * 4) as usize],
    }
}

/// The tensors of one dense block: hidden 8, two query heads of 4, one
/// key-value head, a feed-forward of 16.
fn dense_block() -> Vec<TensorSpec> {
    vec![
        spec("blk.0.attn_norm.weight", &[8]),
        spec("blk.0.attn_q.weight", &[8, 8]),
        spec("blk.0.attn_k.weight", &[8, 4]),
        spec("blk.0.attn_v.weight", &[8, 4]),
        spec("blk.0.attn_output.weight", &[8, 8]),
        spec("blk.0.ffn_norm.weight", &[8]),
        spec("blk.0.ffn_gate.weight", &[8, 16]),
        spec("blk.0.ffn_up.weight", &[8, 16]),
        spec("blk.0.ffn_down.weight", &[16, 8]),
    ]
}

/// The keys of a model of `arch`, under its own namespace.
fn keys_of(arch: &str) -> Vec<(&'static str, Value)> {
    let key = |suffix: &str| -> &'static str {
        Box::leak(format!("{arch}.{suffix}").into_boxed_str())
    };
    vec![
        ("general.architecture", Value::String(arch.to_owned())),
        ("general.alignment", Value::U32(32)),
        (key("block_count"), Value::U32(1)),
        (key("embedding_length"), Value::U32(8)),
        (key("feed_forward_length"), Value::U32(16)),
        (key("attention.head_count"), Value::U32(2)),
        (key("attention.head_count_kv"), Value::U32(1)),
        (key("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
    ]
}

/// A model of another architecture, with the keys under its own namespace.
fn model_of_architecture(arch: &str) -> GgufModel {
    let kv = keys_of(arch);
    let mut specs = vec![spec("token_embd.weight", &[8, 16])];
    specs.extend(dense_block());
    specs.push(spec("output_norm.weight", &[8]));
    specs.push(spec("output.weight", &[8, 16]));
    write_model(&kv, &specs)
}

/// A mixture-of-experts model: the metadata names the experts and the tensors
/// are shaped for them.
fn mixture_of_experts_model(expert_count: u32, experts_used: u32) -> GgufModel {
    let key = |suffix: &str| -> &'static str {
        Box::leak(format!("qwen3.{suffix}").into_boxed_str())
    };
    let mut kv = keys_of("qwen3");
    kv.push((key("expert_count"), Value::U32(expert_count)));
    kv.push((key("expert_used_count"), Value::U32(experts_used)));
    kv.push((key("expert_feed_forward_length"), Value::U32(16)));
    let e = expert_count as u64;
    let mut specs = vec![
        spec("token_embd.weight", &[8, 16]),
        spec("blk.0.attn_norm.weight", &[8]),
        spec("blk.0.attn_q.weight", &[8, 8]),
        spec("blk.0.attn_k.weight", &[8, 4]),
        spec("blk.0.attn_v.weight", &[8, 4]),
        spec("blk.0.attn_output.weight", &[8, 8]),
        spec("blk.0.ffn_norm.weight", &[8]),
        spec("blk.0.ffn_gate_inp.weight", &[8, e]),
        spec("blk.0.ffn_gate_exps.weight", &[8, 16, e]),
        spec("blk.0.ffn_up_exps.weight", &[8, 16, e]),
        spec("blk.0.ffn_down_exps.weight", &[16, 8, e]),
        spec("output_norm.weight", &[8]),
        spec("output.weight", &[8, 16]),
    ];
    specs.shrink_to_fit();
    write_model(&kv, &specs)
}

/// Writes a model to disk and opens it.
fn write_model(kv: &[(&str, Value)], specs: &[TensorSpec]) -> GgufModel {
    let bytes = gguf_bytes_with_data(kv, specs, 32);
    let dir = Box::leak(Box::new(tempdir().unwrap()));
    let path = dir.path().join("model.gguf");
    fs::write(&path, bytes).unwrap();
    GgufModel::open(&path).unwrap()
}

/// The gate of the configuration is the tensor roles a model carries, not the
/// name of its architecture: a model whose blocks are the ones this build
/// implements runs whatever it calls itself.
#[test]
fn runs_a_model_of_another_architecture_whose_blocks_are_the_ones_this_build_implements() {
    let model = model_of_architecture("llama");
    let cfg = ArchConfig::from_metadata(model.metadata(), &model)
        .expect("a dense block this build implements runs under any name");
    assert_eq!(cfg.arch, "llama");
    assert_eq!(cfg.expert_count, None);
}

/// A model that carries a role this build does not run is refused, and the
/// reason names the role and what this build runs.
#[test]
fn refuses_a_model_carrying_a_role_this_build_does_not_run() {
    let kv = keys_of("llama");
    let mut specs = vec![spec("token_embd.weight", &[8, 16])];
    specs.extend(dense_block());
    specs.push(spec("blk.0.ssm_conv1d.weight", &[4, 8]));
    specs.push(spec("output_norm.weight", &[8]));
    specs.push(spec("output.weight", &[8, 16]));
    let model = write_model(&kv, &specs);

    let err = ArchConfig::from_metadata(model.metadata(), &model)
        .expect_err("this build does not run a state-space convolution");
    let reason = err.to_string();
    assert!(
        reason.contains("ssm_conv1d"),
        "the reason names the role: {reason}"
    );
    assert!(
        reason.contains("it runs"),
        "the reason names what this build runs: {reason}"
    );
}

/// A mixture-of-experts model is read, not refused: its experts and the number
/// a token uses come from the metadata.
#[test]
fn reads_a_mixture_of_experts_model() {
    let model = mixture_of_experts_model(8, 2);
    let cfg = ArchConfig::from_metadata(model.metadata(), &model)
        .expect("a mixture-of-experts model whose blocks are implemented runs");
    assert_eq!(cfg.expert_count, Some(8));
    assert_eq!(cfg.expert_used_count, Some(2));
    assert_eq!(cfg.expert_ffn_length, Some(16));
    assert_eq!(cfg.expert_weights_scale, 1.0);
}

/// A detection that was already taken is used as it is: the caller that
/// detected the model does not pay for a second detection, and the gate of the
/// configuration is the same rule.
#[test]
fn builds_the_configuration_from_a_detection_that_was_already_taken() {
    let model = fixture_model();
    let detection = model::detect::detect_model(&model);
    assert!(detection.can_run(), "the fixture is a dense qwen3 model");
    let cfg = ArchConfig::from_detected(model.metadata(), &model, &detection).unwrap();
    assert_eq!(cfg.arch, "qwen3");
    assert_eq!(cfg.block_count, 2);
}

/// The same constructor refuses what the detection refuses, so a caller cannot
/// reach the configuration of a model this build does not run by handing it a
/// detection it took itself.
#[test]
fn a_detection_that_refuses_keeps_the_configuration_refused() {
    let kv = keys_of("llama");
    let mut specs = vec![spec("token_embd.weight", &[8, 16])];
    specs.extend(dense_block());
    specs.push(spec("blk.0.ssm_conv1d.weight", &[4, 8]));
    specs.push(spec("output_norm.weight", &[8]));
    specs.push(spec("output.weight", &[8, 16]));
    let model = write_model(&kv, &specs);

    let detection = model::detect::detect_model(&model);
    assert!(!detection.can_run());
    let err = ArchConfig::from_detected(model.metadata(), &model, &detection)
        .expect_err("the detection refuses the model");
    assert!(
        err.to_string().contains("ssm_conv1d"),
        "the reason names the role: {err}"
    );
}

/// A qwen4exp model is not described by the configuration of a classic
/// transformer: its blocks carry hyper-connection mixers, a gated delta net,
/// an indexer and an n-gram embedding, and none of them is a field here.
///
/// The refusal says that, and not what used to be true, that its rotary
/// convention is unknown.  A refusal that names the wrong thing sends the
/// reader after the wrong fix.  The model is run through its own
/// configuration, which is read and checked in `qwen4exp.rs`.
#[test]
fn a_qwen4exp_model_is_refused_here_and_not_for_its_rotary() {
    let dir = Box::leak(Box::new(tempdir().unwrap()));
    let path = dir.path().join("qwen4exp.gguf");
    fs::write(&path, qwen4exp_fixture_seeded(11)).unwrap();
    let model = GgufModel::open(&path).unwrap();

    let detection = model::detect::detect_model(&model);
    assert!(
        detection.can_run(),
        "the detector knows every tensor of this model: {:?}",
        detection.refusal_reason()
    );

    let err = ArchConfig::from_detected(model.metadata(), &model, &detection)
        .expect_err("the classic configuration cannot describe this model");
    let reason = err.to_string();
    assert!(
        !reason.contains("IMROPE"),
        "the refusal does not blame a convention this build implements for text: {reason}"
    );
    assert!(
        reason.contains("Qwen4ExpConfig"),
        "the refusal says where the model is described instead: {reason}"
    );
}