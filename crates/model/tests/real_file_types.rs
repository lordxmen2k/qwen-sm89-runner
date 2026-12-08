//! The detector on a file opened as a model, not on a tensor list handed to it.
//!
//! The header of a GGUF file states the type of every tensor whatever the type
//! is, so a model that holds a quantisation this build does not decode can
//! still be read, its roles can still be checked, and the refusal can name the
//! quantisation. Reading the tensor list through the data of each tensor threw
//! that away: one type this build does not know made the whole list unreadable,
//! and the refusal said "the tensor list could not be read" instead of naming
//! the type the reader has to look up.

use std::fs;

use gguf::{GgufModel, Value};
use model::detect::{detect_model, ModelKind};
use tempfile::tempdir;
use testutil::{gguf_bytes_with_data, TensorSpec};

const ARCH: &str = "qwen3";

fn key(suffix: &str) -> String {
    format!("{ARCH}.{suffix}")
}

/// One tensor of `ty`, with the bytes its type says it holds.
fn spec(name: &str, dims: &[u64], ty: u32) -> TensorSpec {
    let count: u64 = dims.iter().product();
    let len = quant::byte_len(ty, count).unwrap_or((count * 4) as usize);
    TensorSpec {
        name: name.to_owned(),
        dims: dims.to_vec(),
        ty,
        data: vec![0u8; len],
    }
}

fn keys(hidden: u64, ffn: u64, head: u64) -> Vec<(String, Value)> {
    vec![
        ("general.architecture".to_owned(), Value::String(ARCH.to_owned())),
        ("general.alignment".to_owned(), Value::U32(32)),
        (key("block_count"), Value::U32(1)),
        (key("embedding_length"), Value::U32(hidden as u32)),
        (key("feed_forward_length"), Value::U32(ffn as u32)),
        (key("attention.head_count"), Value::U32(2)),
        (key("attention.head_count_kv"), Value::U32(1)),
        (key("attention.key_length"), Value::U32(head as u32)),
        (key("attention.value_length"), Value::U32(head as u32)),
        (key("rope.dimension_count"), Value::U32(head as u32)),
        (key("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
    ]
}

fn write_model(kv: &[(String, Value)], specs: &[TensorSpec], cut: usize) -> GgufModel {
    let kv_ref: Vec<(&str, Value)> = kv.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let mut bytes = gguf_bytes_with_data(&kv_ref, specs, 32);
    bytes.truncate(bytes.len() - cut);
    let dir = Box::leak(Box::new(tempdir().unwrap()));
    let path = dir.path().join("model.gguf");
    fs::write(&path, bytes).unwrap();
    GgufModel::open(&path).unwrap()
}

/// A dense model of one block, hidden 8, whose tensors all carry `ty`.
fn small_model_of(ty: u32) -> GgufModel {
    let kv = keys(8, 16, 4);
    let specs = vec![
        spec("token_embd.weight", &[8, 16], ty),
        spec("blk.0.attn_norm.weight", &[8], ty),
        spec("blk.0.attn_q.weight", &[8, 8], ty),
        spec("blk.0.attn_k.weight", &[8, 4], ty),
        spec("blk.0.attn_v.weight", &[8, 4], ty),
        spec("blk.0.attn_output.weight", &[8, 8], ty),
        spec("blk.0.ffn_norm.weight", &[8], ty),
        spec("blk.0.ffn_gate.weight", &[8, 16], ty),
        spec("blk.0.ffn_up.weight", &[8, 16], ty),
        spec("blk.0.ffn_down.weight", &[16, 8], ty),
        spec("output_norm.weight", &[8], ty),
        spec("output.weight", &[8, 16], ty),
    ];
    write_model(&kv, &specs, 0)
}

/// A dense model of one block whose every tensor holds a multiple of 256
/// elements, so a quantisation of a 256-element block can be laid over it.
fn block_aligned_model_of(ty: u32) -> GgufModel {
    let kv = keys(256, 256, 128);
    let specs = vec![
        spec("token_embd.weight", &[256, 256], ty),
        spec("blk.0.attn_norm.weight", &[256], ty),
        spec("blk.0.attn_q.weight", &[256, 256], ty),
        spec("blk.0.attn_k.weight", &[256, 128], ty),
        spec("blk.0.attn_v.weight", &[256, 128], ty),
        spec("blk.0.attn_output.weight", &[256, 256], ty),
        spec("blk.0.ffn_norm.weight", &[256], ty),
        spec("blk.0.ffn_gate.weight", &[256, 256], ty),
        spec("blk.0.ffn_up.weight", &[256, 256], ty),
        spec("blk.0.ffn_down.weight", &[256, 256], ty),
        spec("output_norm.weight", &[256], ty),
        spec("output.weight", &[256, 256], ty),
    ];
    write_model(&kv, &specs, 0)
}

/// The same model, with the last `cut` bytes of the file taken away.
fn cut_short_model_of(ty: u32, cut: usize) -> GgufModel {
    let kv = keys(256, 256, 128);
    let specs = vec![
        spec("token_embd.weight", &[256, 256], ty),
        spec("blk.0.attn_norm.weight", &[256], ty),
        spec("blk.0.attn_q.weight", &[256, 256], ty),
        spec("blk.0.attn_k.weight", &[256, 128], ty),
        spec("blk.0.attn_v.weight", &[256, 128], ty),
        spec("blk.0.attn_output.weight", &[256, 256], ty),
        spec("blk.0.ffn_norm.weight", &[256], ty),
        spec("blk.0.ffn_gate.weight", &[256, 256], ty),
        spec("blk.0.ffn_up.weight", &[256, 256], ty),
        spec("blk.0.ffn_down.weight", &[256, 256], ty),
        spec("output_norm.weight", &[256], ty),
        spec("output.weight", &[256, 256], ty),
    ];
    write_model(&kv, &specs, cut)
}

/// The reason a model that holds a quantisation this build does not decode is
/// refused: the quantisation, by the name ggml gives it.
#[test]
fn a_real_file_names_the_quantisation_it_holds() {
    let detection = detect_model(&small_model_of(19)); // IQ1_S

    assert_eq!(detection.architecture.as_deref(), Some(ARCH));
    assert_eq!(detection.kind, ModelKind::Dense);
    assert!(!detection.can_run());

    let reason = detection.refusal_reason().expect("a refusal reason");
    assert!(
        reason.contains("IQ1_S"),
        "the reason names the quantisation: {reason}"
    );
    assert!(
        reason.contains("Q8_0"),
        "the reason names what this build decodes: {reason}"
    );
}

/// The roles are read from the header, so a model is not also refused for
/// tensors it does hold, and nothing claims the list was unreadable.
#[test]
fn a_real_file_is_read_whatever_the_types_are() {
    let detection = detect_model(&small_model_of(19));
    let reason = detection.refusal_reason().expect("a refusal reason");

    assert!(
        !reason.contains("could not be read"),
        "the tensor list of a real file is readable: {reason}"
    );
    assert!(
        !reason.contains("missing"),
        "the model holds every tensor a block needs: {reason}"
    );
    assert!(
        !detection
            .notes
            .iter()
            .any(|note| note.contains("metadata alone")),
        "the detection did not fall back to the metadata: {:?}",
        detection.notes
    );
}

/// A model whose tensors this build decodes still runs through the same path.
#[test]
fn a_real_file_whose_types_are_decoded_runs() {
    assert!(
        detect_model(&small_model_of(0)).can_run(),
        "an F32 model runs: {:?}",
        detect_model(&small_model_of(0)).refusal_reason()
    );
    assert!(
        detect_model(&block_aligned_model_of(12)).can_run(),
        "a Q4_K model runs: {:?}",
        detect_model(&block_aligned_model_of(12)).refusal_reason()
    );
    assert!(
        detect_model(&block_aligned_model_of(18)).can_run(),
        "an IQ3_XXS model runs: {:?}",
        detect_model(&block_aligned_model_of(18)).refusal_reason()
    );
    assert!(
        detect_model(&block_aligned_model_of(21)).can_run(),
        "an IQ3_S model runs: {:?}",
        detect_model(&block_aligned_model_of(21)).refusal_reason()
    );
}

/// Every type id of ggml a real file can hold is named, or the refusal tells
/// the reader an id they cannot look up. The ids here are the ones a file
/// carries today and this build does not decode.
#[test]
fn every_undecoded_type_of_a_real_file_is_named() {
    for (id, name) in [
        (9u32, "Q8_1"),
        (15, "Q8_K"),
        (16, "IQ2_XXS"),
        (17, "IQ2_XS"),
        (19, "IQ1_S"),
        (22, "IQ2_S"),
        (29, "IQ1_M"),
    ] {
        let detection = detect_model(&small_model_of(id));
        assert!(!detection.can_run(), "{name} is not decoded");
        let reason = detection.refusal_reason().expect("a refusal reason");
        assert!(reason.contains(name), "{id} is named as {name}: {reason}");
    }
}

/// A file that was cut short is refused, and the refusal says which tensor
/// runs past the end of the file rather than letting the load fail later.
#[test]
fn a_file_that_was_cut_short_is_refused_by_the_tensor_that_runs_past_its_end() {
    let detection = detect_model(&cut_short_model_of(12, 4096));
    assert!(!detection.can_run());
    let reason = detection.refusal_reason().expect("a refusal reason");
    assert!(
        reason.contains("the file ends before the tensor"),
        "the reason says the file is short: {reason}"
    );
    assert!(
        reason.contains("output.weight"),
        "the reason names the tensor: {reason}"
    );
}

/// A tensor whose element count is not a multiple of the block of its type has
/// no length that can be said, and is refused for that.
#[test]
fn a_tensor_that_is_not_a_whole_number_of_blocks_is_refused() {
    let detection = detect_model(&small_model_of(12)); // Q4_K, of 256 elements
    assert!(!detection.can_run());
    let reason = detection.refusal_reason().expect("a refusal reason");
    assert!(
        reason.contains("not a multiple of the block of 256"),
        "the reason says what is wrong: {reason}"
    );
}
