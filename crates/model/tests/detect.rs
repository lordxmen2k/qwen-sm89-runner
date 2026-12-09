//! Tests for the architecture and model-kind detector.
//!
//! Everything here runs without a GPU and without the network: the models
//! are built in memory from the workspace's own fixture builders.

use std::fs;
use std::path::{Path, PathBuf};

use gguf::{GgufModel, Value};
use model::detect::{
    detect_file, detect_model, detect_path, has_think_tokens, Detection, ModelKind, Support,
};
use tempfile::tempdir;
use testutil::{gguf_bytes, gguf_bytes_with_data, qwen3_fixture, TensorSpec};

/// Writes bytes to a temp file and returns the path.
fn temp_file(name: &str, bytes: &[u8]) -> PathBuf {
    let dir = tempdir().unwrap();
    let path = dir.path().join(name);
    fs::write(&path, bytes).unwrap();
    // Leak the directory so the file outlives it.
    let _ = Box::leak(Box::new(dir));
    path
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

/// The metadata of a small dense transformer.
///
/// The keys live under the architecture's own namespace, as the keys of a
/// real file do: the gate reads them under the name the file gives the
/// architecture, and not under the name of the fixture.
fn dense_kv(arch: &str) -> Vec<(&'static str, Value)> {
    let key = |suffix: &str| -> &'static str {
        Box::leak(format!("{arch}.{suffix}").into_boxed_str())
    };
    vec![
        ("general.architecture", Value::String(arch.to_owned())),
        ("general.alignment", Value::U32(32)),
        (key("block_count"), Value::U32(1)),
        (key("embedding_length"), Value::U32(64)),
        (key("feed_forward_length"), Value::U32(128)),
        (key("attention.head_count"), Value::U32(4)),
        (key("attention.head_count_kv"), Value::U32(2)),
        (key("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
    ]
}

/// What this build runs, as the refusal names it.
const RUNS: &str =
    "it runs models whose blocks are attention plus a dense or a mixture-of-experts feed-forward";

/// The tensors of a small dense transformer.
fn dense_tensors() -> Vec<TensorSpec> {
    vec![
        spec("token_embd.weight", &[64, 32]),
        spec("blk.0.attn_norm.weight", &[64]),
        spec("blk.0.attn_q.weight", &[64, 64]),
        spec("blk.0.attn_k.weight", &[64, 32]),
        spec("blk.0.attn_v.weight", &[64, 32]),
        spec("blk.0.attn_output.weight", &[64, 64]),
        spec("blk.0.ffn_norm.weight", &[64]),
        spec("blk.0.ffn_gate.weight", &[64, 128]),
        spec("blk.0.ffn_up.weight", &[64, 128]),
        spec("blk.0.ffn_down.weight", &[128, 64]),
        spec("output_norm.weight", &[64]),
        spec("output.weight", &[64, 32]),
    ]
}

/// A small mixture-of-experts model: the metadata says how many experts
/// there are and how many are used, and the tensors are shaped for that many
/// experts.
fn moe_model(expert_count: u32, experts_used: u32) -> GgufModel {
    let mut kv = dense_kv("qwen3");
    kv.push(("qwen3.expert_count", Value::U32(expert_count)));
    kv.push(("qwen3.expert_used_count", Value::U32(experts_used)));

    let e = expert_count as u64;
    let mut tensors = dense_tensors();
    tensors.push(spec("blk.0.ffn_gate_inp.weight", &[64, e]));
    tensors.push(spec("blk.0.ffn_gate_exps.weight", &[64, 128, e]));
    tensors.push(spec("blk.0.ffn_up_exps.weight", &[64, 128, e]));
    tensors.push(spec("blk.0.ffn_down_exps.weight", &[128, 64, e]));

    write_model(&kv, &tensors)
}

/// Writes a model to disk and opens it.
fn write_model(kv: &[(&str, Value)], tensors: &[TensorSpec]) -> GgufModel {
    let bytes = gguf_bytes_with_data(kv, tensors, 32);
    let path = temp_file("model.gguf", &bytes);
    GgufModel::open(&path).unwrap()
}

/// Detects from bytes, through the parsed header.
fn detect_bytes(kv: &[(&str, Value)], tensors: &[TensorSpec]) -> Detection {
    let bytes = gguf_bytes_with_data(kv, tensors, 32);
    let file = gguf::parse(&bytes).unwrap();
    detect_file(&file)
}

// ---------------------------------------------------------------------
// The dense qwen3 model this build supports.
// ---------------------------------------------------------------------

#[test]
fn detects_a_dense_qwen3_model() {
    let file = gguf::parse(&qwen3_fixture()).unwrap();
    let detection = detect_file(&file);

    assert_eq!(detection.architecture.as_deref(), Some("qwen3"));
    assert_eq!(detection.kind, ModelKind::Dense);
    assert_eq!(detection.support, Support::Supported);
    assert!(detection.can_run());
    assert!(detection.contradictions.is_empty());
}

#[test]
fn reports_the_facts_around_the_architecture() {
    let file = gguf::parse(&qwen3_fixture()).unwrap();
    let detection = detect_file(&file);
    let facts = &detection.facts;

    assert_eq!(facts.layer_count, Some(2));
    assert_eq!(facts.embedding_length, Some(64));
    assert_eq!(facts.feed_forward_length, Some(128));
    assert_eq!(facts.head_count, Some(4));
    assert_eq!(facts.head_count_kv, Some(2));
    assert_eq!(facts.vocab_size, Some(32));
    assert_eq!(facts.dominant_quantisation.as_deref(), Some("F32"));
    assert_eq!(facts.dominant_quantisation_share, Some(1.0));
    assert!(facts.tensor_count > 0);
}

#[test]
fn detects_a_dense_model_from_disk() {
    let path = temp_file("qwen3.gguf", &qwen3_fixture());

    let from_path = detect_path(&path).unwrap();
    assert_eq!(from_path.architecture.as_deref(), Some("qwen3"));
    assert_eq!(from_path.kind, ModelKind::Dense);
    assert!(from_path.can_run());

    let from_model = detect_model(&GgufModel::open(&path).unwrap());
    assert_eq!(from_model.kind, ModelKind::Dense);
    assert_eq!(from_model.facts.vocab_size, Some(32));
}

// ---------------------------------------------------------------------
// Mixture of experts.
// ---------------------------------------------------------------------

#[test]
fn detects_a_mixture_of_experts_model() {
    let detection = detect_bytes(
        &{
            let mut kv = dense_kv("qwen3");
            kv.push(("qwen3.expert_count", Value::U32(8)));
            kv.push(("qwen3.expert_used_count", Value::U32(2)));
            kv
        },
        &{
            let mut tensors = dense_tensors();
            tensors.push(spec("blk.0.ffn_gate_inp.weight", &[64, 8]));
            tensors.push(spec("blk.0.ffn_gate_exps.weight", &[64, 128, 8]));
            tensors.push(spec("blk.0.ffn_up_exps.weight", &[64, 128, 8]));
            tensors.push(spec("blk.0.ffn_down_exps.weight", &[128, 64, 8]));
            tensors
        },
    );

    assert_eq!(detection.architecture.as_deref(), Some("qwen3"));
    assert_eq!(
        detection.kind,
        ModelKind::MixtureOfExperts {
            expert_count: Some(8),
            experts_used: Some(2),
        }
    );
    assert!(detection.contradictions.is_empty());
}

/// A mixture of experts is a model this build runs: the experts are a
/// feed-forward, and the build implements the expert tensors.  The old gate
/// refused every mixture of experts because it named one architecture and
/// one kind; the gate is the roles a model carries.
#[test]
fn supports_a_mixture_of_experts_model() {
    let model = moe_model(40, 3);
    let detection = detect_model(&model);

    assert_eq!(
        detection.kind,
        ModelKind::MixtureOfExperts {
            expert_count: Some(40),
            experts_used: Some(3),
        }
    );
    assert!(
        detection.can_run(),
        "a mixture of experts is a model this build runs: {:?}",
        detection.refusal_reason()
    );
    assert!(
        detection.unsupported_components().is_empty(),
        "nothing of the model is outside the roles this build runs: {:?}",
        detection.unsupported_components()
    );
}

/// A mixture of experts whose experts are not complete is refused, and the
/// refusal names the block that is short of a feed-forward.
#[test]
fn refuses_a_mixture_of_experts_model_with_an_incomplete_expert_set() {
    // The block carries the router and two of the three expert tensors, and
    // no dense feed-forward: it has no feed-forward this build can run.
    let tensors = vec![
        spec("token_embd.weight", &[64, 32]),
        spec("blk.0.attn_norm.weight", &[64]),
        spec("blk.0.attn_q.weight", &[64, 64]),
        spec("blk.0.attn_k.weight", &[64, 32]),
        spec("blk.0.attn_v.weight", &[64, 32]),
        spec("blk.0.attn_output.weight", &[64, 64]),
        spec("blk.0.ffn_norm.weight", &[64]),
        spec("blk.0.ffn_gate_inp.weight", &[64, 8]),
        spec("blk.0.ffn_gate_exps.weight", &[64, 128, 8]),
        spec("blk.0.ffn_up_exps.weight", &[64, 128, 8]),
        spec("output_norm.weight", &[64]),
        spec("output.weight", &[64, 32]),
    ];
    let detection = detect_bytes(&dense_kv("qwen3"), &tensors);

    assert!(!detection.can_run());
    let reason = detection.refusal_reason().expect("a refusal reason");
    assert!(
        reason.contains("block 0"),
        "the reason names the block that is short: {reason}"
    );
    assert!(
        reason.contains("feed-forward"),
        "the reason names what the block is short of: {reason}"
    );
}

/// A shared expert is optional: a model that carries one runs.
#[test]
fn supports_a_mixture_of_experts_model_with_a_shared_expert() {
    let mut kv = dense_kv("qwen3");
    kv.push(("qwen3.expert_count", Value::U32(8)));
    kv.push(("qwen3.expert_used_count", Value::U32(2)));

    let mut tensors = dense_tensors();
    tensors.push(spec("blk.0.ffn_gate_inp.weight", &[64, 8]));
    tensors.push(spec("blk.0.ffn_gate_exps.weight", &[64, 128, 8]));
    tensors.push(spec("blk.0.ffn_up_exps.weight", &[64, 128, 8]));
    tensors.push(spec("blk.0.ffn_down_exps.weight", &[128, 64, 8]));
    tensors.push(spec("blk.0.ffn_gate_shexp.weight", &[64, 128]));
    tensors.push(spec("blk.0.ffn_up_shexp.weight", &[64, 128]));
    tensors.push(spec("blk.0.ffn_down_shexp.weight", &[128, 64]));

    let detection = detect_bytes(&kv, &tensors);
    assert!(
        detection.can_run(),
        "a shared expert is optional: {:?}",
        detection.refusal_reason()
    );
}

#[test]
fn reads_the_expert_count_from_the_tensor_shapes_when_the_metadata_is_silent() {
    // No expert_count key at all, but the tensors are shaped for 8 experts.
    let detection = detect_bytes(&dense_kv("qwen3"), &{
        let mut tensors = dense_tensors();
        tensors.push(spec("blk.0.ffn_gate_inp.weight", &[64, 8]));
        tensors.push(spec("blk.0.ffn_gate_exps.weight", &[64, 128, 8]));
        tensors.push(spec("blk.0.ffn_up_exps.weight", &[64, 128, 8]));
        tensors.push(spec("blk.0.ffn_down_exps.weight", &[128, 64, 8]));
        tensors
    });

    // The metadata names no experts but the tensor names do: a contradiction,
    // not a silent pick.
    assert_eq!(detection.kind, ModelKind::Unknown);
    assert_eq!(detection.contradictions.len(), 1);
    assert_eq!(detection.contradictions[0].subject, "mixture of experts");
}

// ---------------------------------------------------------------------
// Architectures this build does not support.
// ---------------------------------------------------------------------

#[test]
fn refuses_a_model_whose_tensor_types_this_build_cannot_decode() {
    // The header is read whatever the types are, so the detector sees the type
    // and says what it is. Without this the model is called supported and the
    // load fails later, inside the mapping, with an id nobody can read.
    let mut tensors = dense_tensors();
    for tensor in tensors.iter_mut() {
        tensor.ty = 29; // IQ1_M, which this build does not decode
    }
    let detection = detect_bytes(&dense_kv("qwen3"), &tensors);

    assert_eq!(detection.architecture.as_deref(), Some("qwen3"));
    assert_eq!(detection.kind, ModelKind::Dense);
    assert!(
        !detection.can_run(),
        "a type this build cannot decode is not runnable"
    );

    let reason = detection.refusal_reason().expect("a refusal reason");
    assert!(
        reason.contains("IQ1_M"),
        "the reason names the quantisation: {reason}"
    );
    assert!(
        reason.contains("Q8_0"),
        "the reason names what this build decodes: {reason}"
    );
}

/// A type this build decodes is named as ggml names it, on the path that
/// accepts it: the refusal of a model that mixes it with a type this build
/// cannot decode lists it among the decodable ones.
#[test]
fn a_decoded_type_is_named_as_ggml_names_it() {
    let mut tensors = dense_tensors();
    for (at, tensor) in tensors.iter_mut().enumerate() {
        tensor.ty = if at == 0 { 29 } else { 30 }; // one IQ1_M, the rest BF16
    }
    let detection = detect_bytes(&dense_kv("qwen3"), &tensors);

    assert!(!detection.can_run());
    let reason = detection.refusal_reason().expect("a refusal reason");
    assert!(
        reason.contains("IQ1_M"),
        "the undecodable type is named: {reason}"
    );
    assert!(
        reason.contains("BF16"),
        "ggml type 30 is named BF16, and the reason says: {reason}"
    );
}

#[test]
fn a_type_nobody_has_a_name_for_is_reported_by_its_id() {
    let mut tensors = dense_tensors();
    for tensor in tensors.iter_mut() {
        tensor.ty = 99;
    }
    let detection = detect_bytes(&dense_kv("qwen3"), &tensors);

    assert!(!detection.can_run());
    let reason = detection.refusal_reason().expect("a refusal reason");
    assert!(
        reason.contains("ggml type 99"),
        "an id with no name is reported as it is: {reason}"
    );
}

#[test]
fn every_tensor_type_of_ggml_is_named_as_ggml_names_it() {
    // The names in a refusal have to be the names of ggml, or the reason tells
    // the reader a type the file does not hold. The ids from 24 up are the
    // integers and the double of ggml, then IQ1_M and BF16: a table that says
    // otherwise names a type that is not in the file, and a reader who looks it
    // up finds something else.
    //
    // Every id here is one this build does not decode. A type it does decode
    // is named on the accepting path instead, which
    // `a_decoded_type_is_named_as_ggml_names_it` covers.
    for (id, name) in [
        (24u32, "I8"),
        (25, "I16"),
        (26, "I32"),
        (27, "I64"),
        (28, "F64"),
        (29, "IQ1_M"),
        (34, "TQ1_0"),
        (35, "TQ2_0"),
        (39, "MXFP4"),
        (40, "NVFP4"),
    ] {
        let mut tensors = dense_tensors();
        for tensor in tensors.iter_mut() {
            tensor.ty = id;
        }
        let detection = detect_bytes(&dense_kv("qwen3"), &tensors);
        assert!(!detection.can_run(), "type {id} is not one this build decodes");
        let reason = detection.refusal_reason().expect("a refusal reason");
        assert!(
            reason.contains(name),
            "ggml type {id} is named {name}, and the reason says: {reason}"
        );
    }
}

#[test]
fn a_model_whose_types_are_all_decodable_stays_supported() {
    let mut tensors = dense_tensors();
    // Q4_K is a type this build decodes, and a mixture of types is what a real
    // quantised model looks like: the norms stay F32.
    for tensor in tensors.iter_mut().skip(1) {
        tensor.ty = 12;
    }
    let detection = detect_bytes(&dense_kv("qwen3"), &tensors);

    assert!(
        detection.can_run(),
        "a model this build can decode stays supported: {:?}",
        detection.refusal_reason()
    );
}

/// The name of the architecture does not decide what this build runs: the
/// roles the tensors carry do.  A model of another architecture that carries
/// the roles this build runs is runnable.
#[test]
fn supports_a_model_of_another_architecture_that_carries_the_roles_this_build_runs() {
    let detection = detect_bytes(&dense_kv("llama"), &dense_tensors());

    assert_eq!(detection.architecture.as_deref(), Some("llama"));
    assert_eq!(detection.kind, ModelKind::Dense);
    assert!(
        detection.can_run(),
        "the roles of the model are the ones this build runs: {:?}",
        detection.refusal_reason()
    );
}

/// A model of the architecture this build names, carrying a role this build
/// does not run, is refused: the gate is the roles, not the name.
#[test]
fn refuses_a_model_that_carries_a_role_this_build_does_not_run() {
    let mut tensors = dense_tensors();
    tensors.push(spec("blk.0.ssm_conv1d.weight", &[64, 64]));
    let detection = detect_bytes(&dense_kv("qwen3"), &tensors);

    assert_eq!(detection.architecture.as_deref(), Some("qwen3"));
    assert!(!detection.can_run());

    let components = detection.unsupported_components();
    assert_eq!(components.len(), 1, "one role is outside the gate: {components:?}");
    assert_eq!(components[0].role, "ssm_conv1d");
    assert_eq!(components[0].blocks, 1);
    assert_eq!(components[0].example, "blk.0.ssm_conv1d.weight");

    let reason = detection.refusal_reason().expect("a refusal reason");
    assert!(
        reason.contains("ssm_conv1d"),
        "the reason names the role: {reason}"
    );
    assert!(
        reason.contains("1 block"),
        "the reason names how many blocks carry it: {reason}"
    );
    assert!(
        reason.contains("blk.0.ssm_conv1d.weight"),
        "the reason names one tensor that carries it: {reason}"
    );
    assert!(
        reason.contains(RUNS),
        "the reason names what this build runs: {reason}"
    );
}

/// The components this build does not run are sorted by role, so the
/// refusal reads the same way every time.
#[test]
fn the_unsupported_components_are_sorted_by_role() {
    let mut tensors = dense_tensors();
    tensors.push(spec("blk.0.ssm_conv1d.weight", &[64, 64]));
    tensors.push(spec("blk.0.hc_attn_up.weight", &[64, 64]));
    tensors.push(spec("blk.0.aaa_tensor.weight", &[64, 64]));

    let detection = detect_bytes(&dense_kv("qwen3"), &tensors);
    let roles: Vec<&str> = detection
        .unsupported_components()
        .iter()
        .map(|c| c.role.as_str())
        .collect();

    assert_eq!(
        roles,
        vec!["aaa_tensor", "hc_attn_up", "ssm_conv1d"],
        "the components are sorted by role: {roles:?}"
    );
}

/// A tensor of the whole model that this build does not run is refused too,
/// and it is named as it is in the file.
#[test]
fn refuses_a_model_that_carries_a_global_tensor_this_build_does_not_run() {
    let mut tensors = dense_tensors();
    tensors.push(spec("per_layer_token_embd.weight", &[64, 32]));

    let detection = detect_bytes(&dense_kv("qwen3"), &tensors);
    assert!(!detection.can_run());

    let components = detection.unsupported_components();
    assert_eq!(components.len(), 1, "one role is outside the gate: {components:?}");
    assert_eq!(components[0].role, "per_layer_token_embd");
    assert_eq!(components[0].blocks, 0);
    assert_eq!(components[0].example, "per_layer_token_embd.weight");
}

/// A bias is a component this build does not run: the build has no bias to
/// add.
#[test]
fn refuses_a_model_that_carries_a_bias() {
    let mut tensors = dense_tensors();
    tensors.push(spec("blk.0.attn_q.bias", &[64]));

    let detection = detect_bytes(&dense_kv("qwen3"), &tensors);
    assert!(!detection.can_run());

    let components = detection.unsupported_components();
    assert_eq!(components.len(), 1, "one role is outside the gate: {components:?}");
    assert_eq!(components[0].role, "attn_q.bias");
    assert_eq!(components[0].example, "blk.0.attn_q.bias");
}

/// A model whose later blocks have no attention is refused, and the refusal
/// names the block that is short.
#[test]
fn refuses_a_model_whose_later_blocks_are_missing_attention() {
    let mut kv = dense_kv("qwen3");
    for (k, v) in kv.iter_mut() {
        if k.ends_with(".block_count") {
            *v = Value::U32(2);
        }
    }

    let detection = detect_bytes(&kv, &dense_tensors());
    assert!(!detection.can_run());

    let reason = detection.refusal_reason().expect("a refusal reason");
    assert!(
        reason.contains("block 1"),
        "the reason names the block: {reason}"
    );
    assert!(
        reason.contains("attn"),
        "the reason names what the block is missing: {reason}"
    );
}

/// A model without the root-mean-square epsilon of its attention is refused,
/// and the refusal names the key.
#[test]
fn refuses_a_model_that_is_missing_the_rms_epsilon_key() {
    let mut kv = dense_kv("qwen3");
    kv.retain(|(k, _)| !k.ends_with("attention.layer_norm_rms_epsilon"));

    let detection = detect_bytes(&kv, &dense_tensors());
    assert!(!detection.can_run());

    let reason = detection.refusal_reason().expect("a refusal reason");
    assert!(
        reason.contains("attention.layer_norm_rms_epsilon"),
        "the reason names the key: {reason}"
    );
}

/// The same model gives the same refusal every time: the text is built from
/// the roles and the metadata, and never from an order that could change.
#[test]
fn the_refusal_is_the_same_text_every_time() {
    let mut tensors = dense_tensors();
    tensors.push(spec("blk.0.ssm_conv1d.weight", &[64, 64]));
    tensors.push(spec("blk.0.hc_attn_up.weight", &[64, 64]));

    let first = detect_bytes(&dense_kv("qwen3"), &tensors);
    let second = detect_bytes(&dense_kv("qwen3"), &tensors);

    assert_eq!(first.refusal_reason(), second.refusal_reason());
    assert_eq!(
        first.unsupported_components(),
        second.unsupported_components()
    );
}

#[test]
fn reports_unknown_when_the_architecture_is_missing() {
    let mut kv = dense_kv("qwen3");
    kv.retain(|(k, _)| *k != "general.architecture");
    let detection = detect_bytes(&kv, &dense_tensors());

    assert_eq!(detection.architecture, None);
    assert_eq!(detection.kind, ModelKind::Unknown);
    assert!(!detection.can_run());

    let reason = detection.refusal_reason().expect("a refusal reason");
    assert!(
        reason.contains("could not be identified"),
        "the reason says the architecture is unknown: {reason}"
    );
    assert!(
        reason.contains(RUNS),
        "the reason names what this build runs: {reason}"
    );
    assert!(
        detection
            .notes
            .iter()
            .any(|n| n.contains("general.architecture")),
        "the notes say the key is missing: {:?}",
        detection.notes
    );
}

// ---------------------------------------------------------------------
// Malformed metadata.
// ---------------------------------------------------------------------

#[test]
fn does_not_invent_an_expert_count_that_the_metadata_gets_wrong() {
    let mut kv = dense_kv("qwen3");
    kv.push(("qwen3.expert_count", Value::String("eight".to_owned())));
    kv.push(("qwen3.expert_used_count", Value::U32(2)));
    let detection = detect_bytes(&kv, &{
        let mut tensors = dense_tensors();
        tensors.push(spec("blk.0.ffn_gate_inp.weight", &[64, 8]));
        tensors.push(spec("blk.0.ffn_gate_exps.weight", &[64, 128, 8]));
        tensors.push(spec("blk.0.ffn_up_exps.weight", &[64, 128, 8]));
        tensors.push(spec("blk.0.ffn_down_exps.weight", &[128, 64, 8]));
        tensors
    });

    // The count comes from the tensor shapes, never from the broken value.
    assert_eq!(
        detection.kind,
        ModelKind::MixtureOfExperts {
            expert_count: Some(8),
            experts_used: Some(2),
        }
    );
    assert!(
        detection
            .notes
            .iter()
            .any(|n| n.contains("expert_count") && n.contains("usable integer")),
        "the notes report the malformed key: {:?}",
        detection.notes
    );
    assert!(
        !detection.describe().contains("eight"),
        "the broken value never reaches the description"
    );
}

#[test]
fn reports_a_malformed_expert_count_with_no_expert_tensors_as_a_contradiction() {
    let mut kv = dense_kv("qwen3");
    kv.push(("qwen3.expert_count", Value::String("eight".to_owned())));
    let detection = detect_bytes(&kv, &dense_tensors());

    // The metadata claims experts, the file holds none, and the count is
    // unreadable: the detector reports the disagreement instead of guessing.
    assert_eq!(detection.kind, ModelKind::Unknown);
    assert_eq!(detection.contradictions.len(), 1);
    assert_eq!(detection.contradictions[0].subject, "mixture of experts");
    assert!(
        detection.notes.iter().any(|n| n.contains("usable integer")),
        "the notes report the malformed key: {:?}",
        detection.notes
    );
}

#[test]
fn reports_a_malformed_layer_count_instead_of_a_number() {
    let mut kv = dense_kv("qwen3");
    kv.retain(|(k, _)| *k != "qwen3.block_count");
    kv.push(("qwen3.block_count", Value::F32(2.0)));
    let detection = detect_bytes(&kv, &dense_tensors());

    assert_eq!(detection.facts.layer_count, None);
    assert!(
        detection.notes.iter().any(|n| n.contains("block_count")),
        "the notes report the malformed key: {:?}",
        detection.notes
    );
}

// ---------------------------------------------------------------------
// Contradictions between the metadata and the tensor names.
// ---------------------------------------------------------------------

#[test]
fn reports_a_contradiction_when_the_metadata_and_the_tensor_names_disagree() {
    // The metadata says nothing about experts, the tensor names show them.
    let detection = detect_bytes(&dense_kv("qwen3"), &{
        let mut tensors = dense_tensors();
        tensors.push(spec("blk.0.ffn_gate_exps.weight", &[64, 128, 8]));
        tensors
    });

    assert_eq!(detection.kind, ModelKind::Unknown);
    assert_eq!(detection.contradictions.len(), 1);
    let c = &detection.contradictions[0];
    assert_eq!(c.subject, "mixture of experts");
    assert!(c.metadata.contains("expert_count"));
    assert!(c.tensors.contains("ffn_gate_exps"));

    let reason = detection.refusal_reason().expect("a refusal reason");
    assert!(
        reason.contains("disagree"),
        "the reason reports the disagreement: {reason}"
    );
    assert!(
        reason.contains(RUNS),
        "the reason names what this build runs: {reason}"
    );
}

#[test]
fn reports_a_contradiction_when_the_expert_counts_disagree() {
    let mut kv = dense_kv("qwen3");
    kv.push(("qwen3.expert_count", Value::U32(40)));
    kv.push(("qwen3.expert_used_count", Value::U32(3)));
    let detection = detect_bytes(&kv, &{
        let mut tensors = dense_tensors();
        tensors.push(spec("blk.0.ffn_gate_exps.weight", &[64, 128, 8]));
        tensors.push(spec("blk.0.ffn_down_exps.weight", &[128, 64, 8]));
        tensors
    });

    assert_eq!(detection.kind, ModelKind::Unknown);
    assert_eq!(detection.contradictions.len(), 1);
    let c = &detection.contradictions[0];
    assert_eq!(c.subject, "expert count");
    assert!(c.metadata.contains("40"));
    assert!(c.tensors.contains("8"));
}

#[test]
fn does_not_pick_an_expert_count_when_the_expert_tensors_disagree() {
    let mut kv = dense_kv("qwen3");
    kv.push(("qwen3.expert_count", Value::U32(8)));
    let detection = detect_bytes(&kv, &{
        let mut tensors = dense_tensors();
        tensors.push(spec("blk.0.ffn_gate_exps.weight", &[64, 128, 8]));
        tensors.push(spec("blk.0.ffn_down_exps.weight", &[128, 64, 16]));
        tensors
    });

    // The count comes from the metadata, and the disagreement between the
    // tensor shapes is reported rather than resolved.
    assert_eq!(
        detection.kind,
        ModelKind::MixtureOfExperts {
            expert_count: Some(8),
            experts_used: None,
        }
    );
    assert!(
        detection
            .notes
            .iter()
            .any(|n| n.contains("more than one number of experts")),
        "the notes report the disagreement: {:?}",
        detection.notes
    );
}

// ---------------------------------------------------------------------
// Hybrid models.
// ---------------------------------------------------------------------

#[test]
fn detects_a_hybrid_model_that_is_also_a_mixture_of_experts() {
    let mut kv = dense_kv("qwen3");
    kv.push(("qwen3.expert_count", Value::U32(16)));
    kv.push(("qwen3.expert_used_count", Value::U32(4)));
    kv.push(("qwen3.ssm.inner_size", Value::U32(4096)));
    kv.push(("qwen3.ssm.state_size", Value::U32(128)));
    kv.push((
        "qwen3.attention.recurrent_layers",
        Value::Array(vec![Value::Bool(true), Value::Bool(false)]),
    ));

    let mut tensors = dense_tensors();
    tensors.push(spec("blk.0.ssm_out.weight", &[64, 64]));
    tensors.push(spec("blk.1.attn_q.weight", &[64, 64]));
    tensors.push(spec("blk.1.attn_output.weight", &[64, 64]));
    tensors.push(spec("blk.0.ffn_gate_exps.weight", &[64, 128, 16]));

    let detection = detect_bytes(&kv, &tensors);

    assert_eq!(
        detection.kind,
        ModelKind::Hybrid {
            other_block_kind: "ssm".to_owned(),
            attention_blocks: Some(1),
            other_blocks: Some(1),
            experts: Some(model::detect::ExpertCounts {
                expert_count: Some(16),
                experts_used: Some(4),
            }),
        }
    );

    let reason = detection.refusal_reason().expect("a refusal reason");
    assert!(
        reason.contains("hybrid"),
        "the reason names the kind: {reason}"
    );
    assert!(
        reason.contains("ssm"),
        "the reason names the other block kind: {reason}"
    );
    assert!(
        reason.contains("16 experts"),
        "the reason names the expert count: {reason}"
    );
}

// ---------------------------------------------------------------------
// Robustness.
// ---------------------------------------------------------------------

#[test]
fn does_not_panic_on_a_model_with_no_tensors() {
    let bytes = gguf_bytes(&dense_kv("qwen3"), &[]);
    let file = gguf::parse(&bytes).unwrap();
    let detection = detect_file(&file);

    assert_eq!(detection.architecture.as_deref(), Some("qwen3"));
    // No tensors and no expert metadata: the attention metadata is still
    // enough to call it dense.
    assert_eq!(detection.kind, ModelKind::Dense);
    assert_eq!(detection.facts.tensor_count, 0);
    assert_eq!(detection.facts.dominant_quantisation, None);
}

#[test]
fn does_not_panic_on_a_file_that_is_not_a_gguf() {
    let path = temp_file("broken.gguf", b"not a gguf at all");
    assert!(detect_path(&path).is_err());
}

#[test]
fn does_not_panic_on_an_empty_file() {
    let path = temp_file("empty.gguf", b"");
    assert!(detect_path(&path).is_err());
}

#[test]
fn does_not_panic_when_the_architecture_is_not_a_string() {
    let mut kv = dense_kv("qwen3");
    kv.retain(|(k, _)| *k != "general.architecture");
    kv.push(("general.architecture", Value::U32(7)));
    let detection = detect_bytes(&kv, &dense_tensors());

    assert_eq!(detection.architecture, None);
    assert_eq!(detection.kind, ModelKind::Unknown);
    assert!(
        detection.notes.iter().any(|n| n.contains("not a string")),
        "the notes report the bad type: {:?}",
        detection.notes
    );
}

#[test]
fn describes_what_it_found_in_plain_english() {
    let file = gguf::parse(&qwen3_fixture()).unwrap();
    let detection = detect_file(&file);
    let text = detection.describe();

    assert!(text.contains("qwen3"), "{text}");
    assert!(text.contains("dense"), "{text}");
}

// ---------------------------------------------------------------------
// The real 35B mixture-of-experts model.
// ---------------------------------------------------------------------

/// The real model on this machine.  It is read through a read-only memory
/// map of its header; the weights are never loaded and the GPU is never
/// touched.
const REAL_MODEL_DIR: &str = r"G:\models\UD-IQ4_XS";
const REAL_MODEL_FILE: &str = "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";

fn real_model_path() -> Option<PathBuf> {
    let path = Path::new(REAL_MODEL_DIR).join(REAL_MODEL_FILE);
    if path.exists() {
        Some(path)
    } else {
        None
    }
}

#[test]
#[ignore = "needs the local 35B model; run with --ignored"]
fn detects_the_real_35b_mixture_of_experts_model() {
    let path = match real_model_path() {
        Some(p) => p,
        None => {
            println!("no real model at {REAL_MODEL_DIR}, nothing to check");
            return;
        }
    };

    let detection = detect_path(&path).unwrap();
    println!("architecture: {:?}", detection.architecture);
    println!("kind: {:?}", detection.kind);
    println!("facts: {:?}", detection.facts);
    println!("describe: {}", detection.describe());
    println!("refusal: {:?}", detection.refusal_reason());
    println!("notes: {:?}", detection.notes);
    println!("contradictions: {:?}", detection.contradictions);

    assert_eq!(detection.architecture.as_deref(), Some("qwen4exp"));
    assert_eq!(detection.facts.layer_count, Some(41));
    assert_eq!(detection.facts.embedding_length, Some(2048));
    assert_eq!(detection.facts.head_count, Some(16));
    assert_eq!(detection.facts.head_count_kv, Some(2));
    assert_eq!(detection.facts.vocab_size, Some(248_320));
    assert!(detection.contradictions.is_empty());
    // This build runs the architecture.  Until the qwen4exp forward pass was
    // written the model was refused, and that refusal is what this test used
    // to check; a refusal now is a regression.
    assert!(
        detection.can_run(),
        "the model is refused: {:?}",
        detection.refusal_reason()
    );
    assert_eq!(detection.refusal_reason(), None);

    match &detection.kind {
        ModelKind::Hybrid {
            other_block_kind,
            attention_blocks,
            other_blocks,
            experts,
        } => {
            assert_eq!(other_block_kind, "ssm");
            // The file holds 41 blocks: the 40 layers of the trunk and the
            // prediction head.  The head carries `recurrent_layers[40] =
            // false`, which is not the flag of a layer a forward pass reads,
            // so the counts are over the 40 layers of the trunk: attention at
            // 3, 7, ... 39 and a gated delta net in the other 30.  The 30
            // blocks that carry `ssm_` tensors are exactly those.
            assert_eq!(*attention_blocks, Some(10));
            assert_eq!(*other_blocks, Some(30));
            let experts = experts.expect("the experts");
            assert_eq!(experts.expert_count, Some(256));
            assert_eq!(experts.experts_used, Some(8));
        }
        other => panic!("expected a hybrid model, got {other:?}"),
    }
}

// ---------------------------------------------------------------------
// The context a model was trained for, and what its cache costs.
// ---------------------------------------------------------------------

/// The metadata of a model whose cache can be counted: `layers` blocks, of
/// which the ones `recurrent` marks are not attention blocks.
fn cache_kv(
    arch: &str,
    layers: u32,
    kv_heads: u32,
    key_length: u32,
    value_length: u32,
    recurrent: Option<&[bool]>,
) -> Vec<(&'static str, Value)> {
    let key = |suffix: &str| -> &'static str {
        Box::leak(format!("{arch}.{suffix}").into_boxed_str())
    };
    let mut kv = vec![
        ("general.architecture", Value::String(arch.to_owned())),
        ("general.alignment", Value::U32(32)),
        (key("block_count"), Value::U32(layers)),
        (key("embedding_length"), Value::U32(64)),
        (key("feed_forward_length"), Value::U32(128)),
        (key("attention.head_count"), Value::U32(4)),
        (key("attention.head_count_kv"), Value::U32(kv_heads)),
        (key("attention.key_length"), Value::U32(key_length)),
        (key("attention.value_length"), Value::U32(value_length)),
        (key("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
    ];
    if let Some(flags) = recurrent {
        kv.push((
            key("attention.recurrent_layers"),
            Value::Array(flags.iter().map(|flag| Value::Bool(*flag)).collect()),
        ));
    }
    kv
}

/// The tensors of one attention block.
fn attention_block(index: usize) -> Vec<TensorSpec> {
    vec![
        spec(&format!("blk.{index}.attn_norm.weight"), &[64]),
        spec(&format!("blk.{index}.attn_q.weight"), &[64, 64]),
        spec(&format!("blk.{index}.attn_k.weight"), &[64, 32]),
        spec(&format!("blk.{index}.attn_v.weight"), &[64, 32]),
        spec(&format!("blk.{index}.attn_output.weight"), &[64, 64]),
        spec(&format!("blk.{index}.ffn_norm.weight"), &[64]),
        spec(&format!("blk.{index}.ffn_gate.weight"), &[64, 128]),
        spec(&format!("blk.{index}.ffn_up.weight"), &[64, 128]),
        spec(&format!("blk.{index}.ffn_down.weight"), &[128, 64]),
    ]
}

#[test]
fn the_context_a_model_was_trained_for_is_read_from_its_metadata() {
    let mut kv = cache_kv("qwen3", 1, 2, 16, 16, None);
    kv.push(("qwen3.context_length", Value::U32(32_768)));
    let detection = detect_bytes(&kv, &dense_tensors());
    assert_eq!(detection.facts.context_length, Some(32_768));
}

#[test]
fn a_model_that_does_not_say_its_context_has_none() {
    let detection = detect_bytes(&cache_kv("qwen3", 1, 2, 16, 16, None), &dense_tensors());
    assert_eq!(detection.facts.context_length, None);
}

#[test]
fn every_layer_of_a_dense_model_keeps_a_cache() {
    let detection = detect_bytes(&cache_kv("qwen3", 1, 2, 16, 16, None), &dense_tensors());
    assert_eq!(detection.attention_layers(), Some(1));
    // 1 layer x 2 kv heads x (16 keys + 16 values) x 2 bytes.
    assert_eq!(detection.kv_bytes_per_token(), Some(128));
}

#[test]
fn only_the_attention_layers_of_a_hybrid_keep_a_cache() {
    // Three blocks: one gated delta net and two attention blocks.
    let mut kv = cache_kv("qwen3", 3, 2, 16, 16, Some(&[true, false, false]));
    kv.push(("qwen3.ssm.inner_size", Value::U32(64)));
    let mut tensors = vec![
        spec("token_embd.weight", &[64, 32]),
        spec("blk.0.ssm_out.weight", &[64, 64]),
        spec("output_norm.weight", &[64]),
        spec("output.weight", &[64, 32]),
    ];
    tensors.extend(attention_block(1));
    tensors.extend(attention_block(2));
    let detection = detect_bytes(&kv, &tensors);
    assert!(
        matches!(detection.kind, ModelKind::Hybrid { .. }),
        "the model is a hybrid: {:?}",
        detection.kind
    );
    assert_eq!(detection.attention_layers(), Some(2));
    assert_eq!(detection.kv_bytes_per_token(), Some(256));
}

#[test]
fn a_model_that_does_not_say_how_wide_its_cache_is_has_no_cost() {
    let kv = cache_kv("qwen3", 1, 2, 16, 16, None)
        .into_iter()
        .filter(|(key, _)| !key.ends_with("attention.key_length"))
        .collect::<Vec<_>>();
    let detection = detect_bytes(&kv, &dense_tensors());
    assert_eq!(detection.kv_bytes_per_token(), None);
}

#[test]
fn a_vocabulary_that_holds_the_think_tokens_is_read() {
    let vocabulary = |items: &[&str]| {
        Value::Array(
            items
                .iter()
                .map(|token| Value::String((*token).to_owned()))
                .collect(),
        )
    };
    let metadata_of = |tokens: Option<Value>| {
        let mut kv = vec![("general.architecture", Value::String("qwen3".to_owned()))];
        if let Some(tokens) = tokens {
            kv.push(("tokenizer.ggml.tokens", tokens));
        }
        let file = gguf::parse(&gguf_bytes(&kv, &[])).unwrap();
        file.metadata
    };

    assert_eq!(
        has_think_tokens(&metadata_of(Some(vocabulary(&["a", "<think>", "b", "</think>"])))),
        Some(true)
    );
    // One of the two is not a thought that can be opened and closed.
    assert_eq!(
        has_think_tokens(&metadata_of(Some(vocabulary(&["a", "<think>", "b"])))),
        Some(false)
    );
    assert_eq!(
        has_think_tokens(&metadata_of(Some(vocabulary(&["a", "b"])))),
        Some(false)
    );
    // A file with no vocabulary says nothing about it.
    assert_eq!(has_think_tokens(&metadata_of(None)), None);
}
