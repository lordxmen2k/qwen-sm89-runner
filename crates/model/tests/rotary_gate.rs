//! The gate that refuses a model whose rotary convention this build does not
//! run.
//!
//! The role gate answers "are these the tensors this build implements"; this
//! gate answers "does this build rotate them the way the architecture does".
//! A model whose blocks are all implemented is still refused when its
//! convention is one this build does not implement, and the refusal names the
//! convention.

use std::fs;

use gguf::{GgufModel, Value};
use model::detect::detect_model;
use tempfile::tempdir;
use testutil::{gguf_bytes_with_data, TensorSpec};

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
    let key =
        |suffix: &str| -> &'static str { Box::leak(format!("{arch}.{suffix}").into_boxed_str()) };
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

/// A model of `arch` whose blocks are the ones this build implements, with
/// the extra keys it is given.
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

/// An architecture this build runs is not refused by the rotary gate.
#[test]
fn a_model_whose_convention_this_build_runs_is_supported() {
    for arch in ["qwen3", "llama"] {
        let model = model_of(arch, &[]);
        let detection = detect_model(&model);
        assert!(
            detection.can_run(),
            "{arch} runs: {:?}",
            detection.refusal_reason()
        );
    }
}

/// A model whose blocks are all implemented and whose convention is not one
/// this build implements is refused, and the refusal names the convention.
#[test]
fn a_model_whose_convention_this_build_does_not_run_is_refused_by_name() {
    let model = model_of("qwen2vl", &[]);
    let detection = detect_model(&model);
    assert!(!detection.can_run());
    let reason = detection.refusal_reason().unwrap();
    assert!(
        reason.contains("MROPE"),
        "the refusal names the convention: {reason}"
    );
    assert!(
        reason.contains("qwen2vl"),
        "the refusal names the architecture: {reason}"
    );
}

/// A text model of an architecture that rotates with interleaved multi-modal
/// positions is not refused for its convention: a text token carries the
/// position of the sequence on the first three axes and zero on the fourth,
/// which is a rotation this build follows section by section.
///
/// The model here is refused for its blocks, which are not the blocks of that
/// architecture; what it is not refused for is the way it rotates.
#[test]
fn a_text_model_of_an_imrope_architecture_is_not_refused_for_its_convention() {
    let model = model_of("qwen4exp", &[]);
    let detection = detect_model(&model);
    let reason = detection.refusal_reason().unwrap();
    assert!(
        !reason.contains("IMROPE"),
        "the rotary gate does not refuse a text model of this architecture: {reason}"
    );
}

/// An architecture that applies no rotary embedding at all is refused: this
/// build would rotate what the model leaves alone.
#[test]
fn an_architecture_without_a_rotary_embedding_is_refused() {
    let model = model_of("mamba", &[]);
    let detection = detect_model(&model);
    assert!(!detection.can_run());
    let reason = detection.refusal_reason().unwrap();
    assert!(
        reason.contains("rotary") || reason.contains("rope"),
        "the refusal says why: {reason}"
    );
}

/// An architecture this build has never heard of is refused rather than
/// rotated the wrong way.
#[test]
fn an_unknown_architecture_is_refused_by_the_rotary_gate() {
    let model = model_of("definitely-not-an-architecture", &[]);
    let detection = detect_model(&model);
    assert!(!detection.can_run());
    let reason = detection.refusal_reason().unwrap();
    assert!(
        reason.contains("definitely-not-an-architecture"),
        "the refusal names the architecture: {reason}"
    );
    assert!(
        reason.contains("rotary") || reason.contains("rope"),
        "the refusal says what could not be settled: {reason}"
    );
}

/// The multi-modal sections of a file decide the convention of the
/// architectures whose convention depends on them.
#[test]
fn the_multi_modal_sections_decide_the_refusal() {
    let key = |suffix: &str| -> &'static str {
        Box::leak(format!("bailingmoe3.{suffix}").into_boxed_str())
    };
    let text_only = model_of("bailingmoe3", &[]);
    assert!(
        detect_model(&text_only).can_run(),
        "a text-only bailingmoe3 rotates consecutive pairs"
    );

    let multimodal = model_of(
        "bailingmoe3",
        &[(
            key("rope.dimension_sections"),
            Value::Array(vec![
                Value::I32(4),
                Value::I32(4),
                Value::I32(0),
                Value::I32(0),
            ]),
        )],
    );
    let detection = detect_model(&multimodal);
    assert!(!detection.can_run(), "a multi-modal file needs MROPE");
    assert!(detection.refusal_reason().unwrap().contains("MROPE"));
}

/// YaRN is refused, and the refusal says the scaling is the reason.
#[test]
fn a_model_that_scales_with_yarn_is_refused() {
    let key =
        |suffix: &str| -> &'static str { Box::leak(format!("qwen3.{suffix}").into_boxed_str()) };
    let model = model_of(
        "qwen3",
        &[(key("rope.scaling.type"), Value::String("yarn".into()))],
    );
    let detection = detect_model(&model);
    assert!(!detection.can_run());
    let reason = detection.refusal_reason().unwrap();
    assert!(reason.contains("yarn"), "the refusal names it: {reason}");
}

/// Linear scaling is implemented, so a model that asks for it runs.
#[test]
fn a_model_that_scales_linearly_runs() {
    let key =
        |suffix: &str| -> &'static str { Box::leak(format!("qwen3.{suffix}").into_boxed_str()) };
    let model = model_of(
        "qwen3",
        &[
            (key("rope.scaling.type"), Value::String("linear".into())),
            (key("rope.scaling.factor"), Value::F32(2.0)),
        ],
    );
    let detection = detect_model(&model);
    assert!(
        detection.can_run(),
        "linear scaling is implemented: {:?}",
        detection.refusal_reason()
    );
}
