//! The gate that refuses a model whose attention or output behaviour this
//! build does not implement.
//!
//! Every case here is a behaviour a model states in its metadata and this
//! build would otherwise ignore, which gives wrong tokens and no error.

use std::fs;

use gguf::{GgufModel, Value};
use model::detect::detect_model;
use tempfile::tempdir;
use testutil::{gguf_bytes_with_data, TensorSpec};

fn spec(name: &str, dims: &[u64]) -> TensorSpec {
    let count: u64 = dims.iter().product();
    TensorSpec {
        name: name.to_owned(),
        dims: dims.to_vec(),
        ty: 0,
        data: vec![0u8; (count * 4) as usize],
    }
}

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
        (key("attention.key_length"), Value::U32(4)),
        (key("attention.value_length"), Value::U32(4)),
        (key("rope.dimension_count"), Value::U32(4)),
        (key("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
    ]
}

fn model_of(arch: &str, extra: &[(&'static str, Value)]) -> GgufModel {
    let mut kv = keys_of(arch);
    kv.extend_from_slice(extra);
    let mut specs = vec![spec("token_embd.weight", &[8, 16])];
    specs.extend(dense_block());
    specs.push(spec("output_norm.weight", &[8]));
    specs.push(spec("output.weight", &[8, 16]));
    let bytes = gguf_bytes_with_data(&kv, &specs, 32);
    let dir = Box::leak(Box::new(tempdir().unwrap()));
    let path = dir.path().join("model.gguf");
    fs::write(&path, bytes).unwrap();
    GgufModel::open(&path).unwrap()
}

fn qwen3_key(suffix: &str) -> &'static str {
    Box::leak(format!("qwen3.{suffix}").into_boxed_str())
}

/// A model that asks for nothing beyond what this build does runs.
#[test]
fn a_model_that_asks_for_nothing_runs() {
    let detection = detect_model(&model_of("qwen3", &[]));
    assert!(
        detection.can_run(),
        "a plain model runs: {:?}",
        detection.refusal_reason()
    );
}

/// Sliding-window attention: this build attends over the whole history, so a
/// model that attends over a window would read tokens it must not read.
#[test]
fn a_model_with_a_sliding_window_is_refused() {
    let model = model_of(
        "qwen3",
        &[(qwen3_key("attention.sliding_window"), Value::U32(512))],
    );
    let detection = detect_model(&model);
    assert!(!detection.can_run());
    let reason = detection.refusal_reason().unwrap();
    assert!(reason.contains("sliding window"), "the reason says it: {reason}");
    assert!(reason.contains("512"), "the reason gives the window: {reason}");
}

/// A window of zero is no window, and is not a reason to refuse.
#[test]
fn a_window_of_zero_is_not_a_refusal() {
    let model = model_of(
        "qwen3",
        &[(qwen3_key("attention.sliding_window"), Value::U32(0))],
    );
    assert!(detect_model(&model).can_run());
}

/// A model that rotates its queries and keys per layer leaves some layers
/// unrotated, which this build does not do.
#[test]
fn a_model_with_a_per_layer_rotary_pattern_is_refused() {
    let model = model_of(
        "qwen3",
        &[(
            qwen3_key("attention.rope_pattern"),
            Value::Array(vec![Value::U32(1), Value::U32(0)]),
        )],
    );
    let detection = detect_model(&model);
    assert!(!detection.can_run());
    assert!(detection
        .refusal_reason()
        .unwrap()
        .contains("per layer"));
}

/// The caps a model may put on its logits, its attention scores and its
/// routing scores are refused by name.
#[test]
fn a_model_that_caps_its_scores_is_refused() {
    for (suffix, what) in [
        ("final_logit_softcapping", "its logits"),
        ("final_logit_sigmoid_capping", "its logits"),
        ("attn_logit_softcapping", "its attention scores"),
        ("router_logit_softcapping", "its routing scores"),
    ] {
        let model = model_of("qwen3", &[(qwen3_key(suffix), Value::F32(30.0))]);
        let detection = detect_model(&model);
        assert!(!detection.can_run(), "{suffix} is not implemented");
        let reason = detection.refusal_reason().unwrap();
        assert!(reason.contains(suffix), "the reason names the key: {reason}");
        assert!(reason.contains(what), "the reason says what is capped: {reason}");
    }
}

/// A cap of zero caps nothing.
#[test]
fn a_cap_of_zero_is_not_a_refusal() {
    let model = model_of(
        "qwen3",
        &[(qwen3_key("final_logit_softcapping"), Value::F32(0.0))],
    );
    assert!(detect_model(&model).can_run());
}

/// The attention scale this build uses is the reciprocal of the square root of
/// the key length. A model that states that scale is not refused; a model that
/// states another one is.
#[test]
fn an_attention_scale_other_than_the_one_this_build_uses_is_refused() {
    let ours = 1.0 / 4.0f32.sqrt();
    let same = model_of("qwen3", &[(qwen3_key("attention.scale"), Value::F32(ours))]);
    assert!(
        detect_model(&same).can_run(),
        "a model that states the scale this build uses runs"
    );

    let other = model_of("qwen3", &[(qwen3_key("attention.scale"), Value::F32(0.25))]);
    let detection = detect_model(&other);
    assert!(!detection.can_run());
    let reason = detection.refusal_reason().unwrap();
    assert!(
        reason.contains("attention.scale"),
        "the reason names the key: {reason}"
    );
}

/// The scales of the values and of the attention output.
#[test]
fn a_value_or_output_scale_other_than_one_is_refused() {
    for suffix in ["attention.value_scale", "attention.output_scale"] {
        let model = model_of("qwen3", &[(qwen3_key(suffix), Value::F32(2.0))]);
        let detection = detect_model(&model);
        assert!(!detection.can_run(), "{suffix} is not implemented");
        assert!(detection.refusal_reason().unwrap().contains(suffix));
    }
    for suffix in ["attention.value_scale", "attention.output_scale"] {
        let model = model_of("qwen3", &[(qwen3_key(suffix), Value::F32(1.0))]);
        assert!(detect_model(&model).can_run(), "{suffix} of one is no scale");
    }
}

/// A model that states that its attention is not causal cannot be decoded one
/// token at a time.
#[test]
fn a_model_that_is_not_causal_is_refused() {
    let model = model_of(
        "qwen3",
        &[(qwen3_key("attention.causal"), Value::Bool(false))],
    );
    let detection = detect_model(&model);
    assert!(!detection.can_run());
    assert!(detection
        .refusal_reason()
        .unwrap()
        .contains("not causal"));

    let causal = model_of(
        "qwen3",
        &[(qwen3_key("attention.causal"), Value::Bool(true))],
    );
    assert!(detect_model(&causal).can_run());
}

/// Relative position buckets are a bias this build does not add.
#[test]
fn a_model_with_relative_buckets_is_refused() {
    let model = model_of(
        "qwen3",
        &[(qwen3_key("attention.relative_buckets_count"), Value::U32(32))],
    );
    let detection = detect_model(&model);
    assert!(!detection.can_run());
    assert!(detection
        .refusal_reason()
        .unwrap()
        .contains("relative position buckets"));
}

/// A key that is there but is not a number is said so rather than ignored.
#[test]
fn a_key_that_is_not_a_number_is_refused() {
    let model = model_of(
        "qwen3",
        &[(
            qwen3_key("attention.sliding_window"),
            Value::String("512".into()),
        )],
    );
    let detection = detect_model(&model);
    assert!(!detection.can_run());
    assert!(detection
        .refusal_reason()
        .unwrap()
        .contains("attention.sliding_window"));
}
