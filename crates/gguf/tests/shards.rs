use std::fs;

use gguf::{GgufError, GgufModel, Value};
use tempfile::tempdir;
use testutil::{gguf_bytes_with_data, TensorSpec};

fn shard_kv(split_no: u16) -> Vec<(String, Value)> {
    vec![
        (
            "general.architecture".to_string(),
            Value::String("qwen3".into()),
        ),
        ("general.split.count".to_string(), Value::U32(2)),
        ("general.split.no".to_string(), Value::U16(split_no)),
        ("general.alignment".to_string(), Value::U32(32)),
    ]
}

#[test]
fn opens_two_shards_as_one_model() {
    let dir = tempdir().unwrap();
    let first_data: Vec<u8> = (0..128u8).collect();
    // The plan wrote (200..264u8), but 264 does not fit in a u8 literal. The range is
    // widened to u16 and truncated back, which keeps the same 64 distinct bytes.
    let second_data: Vec<u8> = (200u16..264u16).map(|x| x as u8).collect();

    let kv1 = shard_kv(0);
    let kv1_ref: Vec<(&str, Value)> = kv1.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let bytes1 = gguf_bytes_with_data(
        &kv1_ref,
        &[TensorSpec {
            name: "token_embd.weight".into(),
            dims: vec![4, 8],
            ty: 0,
            data: first_data.clone(),
        }],
        32,
    );
    fs::write(dir.path().join("model-00001-of-00002.gguf"), bytes1).unwrap();

    let kv2 = shard_kv(1);
    let kv2_ref: Vec<(&str, Value)> = kv2.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let bytes2 = gguf_bytes_with_data(
        &kv2_ref,
        &[TensorSpec {
            name: "blk.0.attn_q.weight".into(),
            dims: vec![2, 8],
            ty: 0,
            data: second_data.clone(),
        }],
        32,
    );
    fs::write(dir.path().join("model-00002-of-00002.gguf"), bytes2).unwrap();

    let model = GgufModel::open(&dir.path().join("model-00001-of-00002.gguf")).unwrap();
    assert_eq!(
        model.metadata().str("general.architecture").unwrap(),
        "qwen3"
    );

    let tensors = model.tensors().unwrap();
    assert_eq!(tensors.len(), 2);
    assert_eq!(tensors[0].info.name, "token_embd.weight");
    assert_eq!(tensors[0].data, first_data.as_slice());
    assert_eq!(tensors[1].info.name, "blk.0.attn_q.weight");
    assert_eq!(tensors[1].data, second_data.as_slice());

    let one = model.tensor("blk.0.attn_q.weight").unwrap().unwrap();
    assert_eq!(one.data, second_data.as_slice());
    assert!(model.tensor("does.not.exist").unwrap().is_none());
}

#[test]
fn single_file_model_has_no_shards() {
    let dir = tempdir().unwrap();
    let kv = vec![(
        "general.architecture".to_string(),
        Value::String("qwen3".into()),
    )];
    let kv_ref: Vec<(&str, Value)> = kv.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let bytes = gguf_bytes_with_data(
        &kv_ref,
        &[TensorSpec {
            name: "token_embd.weight".into(),
            dims: vec![2, 2],
            ty: 0,
            data: vec![7u8; 16],
        }],
        32,
    );
    let path = dir.path().join("single.gguf");
    fs::write(&path, bytes).unwrap();

    let model = GgufModel::open(&path).unwrap();
    assert_eq!(model.tensors().unwrap().len(), 1);
}

/// The keys a real writer puts in a split model.
///
/// `gguf-split` writes `split.count`, `split.no` and `split.tensors.count`, and
/// never `general.split.count`. A reader that looks only for the second opens a
/// two-shard model as one shard and loses every tensor of the second file
/// without saying so.
fn real_shard_kv(split_no: u16, tensors: i32) -> Vec<(String, Value)> {
    vec![
        (
            "general.architecture".to_string(),
            Value::String("qwen4exp".into()),
        ),
        ("split.count".to_string(), Value::U16(2)),
        ("split.no".to_string(), Value::U16(split_no)),
        ("split.tensors.count".to_string(), Value::I32(tensors)),
        ("general.alignment".to_string(), Value::U32(32)),
    ]
}

fn write_real_split(dir: &std::path::Path, tensors: i32) -> (Vec<u8>, Vec<u8>) {
    let first: Vec<u8> = (0..64u8).collect();
    let second: Vec<u8> = (100..164u8).collect();

    let kv1 = real_shard_kv(0, tensors);
    let kv1_ref: Vec<(&str, Value)> = kv1.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let bytes1 = gguf_bytes_with_data(
        &kv1_ref,
        &[TensorSpec {
            name: "token_embd.weight".into(),
            dims: vec![4, 4],
            ty: 0,
            data: first.clone(),
        }],
        32,
    );
    fs::write(dir.join("model-00001-of-00002.gguf"), bytes1).unwrap();

    let kv2 = real_shard_kv(1, tensors);
    let kv2_ref: Vec<(&str, Value)> = kv2.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let bytes2 = gguf_bytes_with_data(
        &kv2_ref,
        &[TensorSpec {
            name: "per_layer_token_embd.weight".into(),
            dims: vec![2, 8],
            ty: 0,
            data: second.clone(),
        }],
        32,
    );
    fs::write(dir.join("model-00002-of-00002.gguf"), bytes2).unwrap();

    (first, second)
}

#[test]
fn a_model_split_the_way_a_real_writer_splits_it_opens_every_shard() {
    let dir = tempdir().unwrap();
    let (first, second) = write_real_split(dir.path(), 2);

    let model = GgufModel::open(&dir.path().join("model-00001-of-00002.gguf")).unwrap();
    let tensors = model.tensors().unwrap();
    assert_eq!(
        tensors.len(),
        2,
        "the tensor of the second shard has to be there"
    );
    assert_eq!(tensors[0].info.name, "token_embd.weight");
    assert_eq!(tensors[0].data, first.as_slice());
    assert_eq!(tensors[1].info.name, "per_layer_token_embd.weight");
    assert_eq!(tensors[1].data, second.as_slice());
}

/// A model that says it is split in two and has only one file on disk is
/// refused. Opening it as a one-shard model would hand back a model that is
/// missing a tensor and say nothing about it.
#[test]
fn a_model_whose_second_shard_is_missing_is_refused() {
    let dir = tempdir().unwrap();
    write_real_split(dir.path(), 2);
    fs::remove_file(dir.path().join("model-00002-of-00002.gguf")).unwrap();

    let outcome = GgufModel::open(&dir.path().join("model-00001-of-00002.gguf"));
    assert!(
        outcome.is_err(),
        "a split model with a shard missing must be refused, not opened short"
    );
}

/// The count a split model declares is checked against what its shards hold, so
/// a shard that was truncated or replaced by another model is refused.
#[test]
fn a_model_that_declares_a_tensor_count_it_does_not_have_is_refused() {
    let dir = tempdir().unwrap();
    // Two shards, two tensors, and a declaration of three.
    write_real_split(dir.path(), 3);

    match GgufModel::open(&dir.path().join("model-00001-of-00002.gguf")) {
        Err(GgufError::ShardTensorCount { found, declared }) => {
            assert_eq!(found, 2);
            assert_eq!(declared, 3);
        }
        Err(other) => panic!("expected a tensor count that does not match, got {other}"),
        Ok(_) => panic!("a model that declares three tensors and holds two must be refused"),
    }
}

/// A shard that says it is another shard is refused: two files that both claim
/// to be the first shard are not a model.
#[test]
fn a_shard_that_says_it_is_another_shard_is_refused() {
    let dir = tempdir().unwrap();
    write_real_split(dir.path(), 2);

    let kv = real_shard_kv(0, 2);
    let kv_ref: Vec<(&str, Value)> = kv.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let bytes = gguf_bytes_with_data(
        &kv_ref,
        &[TensorSpec {
            name: "blk.0.attn_q.weight".into(),
            dims: vec![2, 4],
            ty: 0,
            data: vec![1u8; 32],
        }],
        32,
    );
    // The second file now says it is shard 0.
    fs::write(dir.path().join("model-00002-of-00002.gguf"), bytes).unwrap();

    match GgufModel::open(&dir.path().join("model-00001-of-00002.gguf")) {
        Err(GgufError::ShardNumber { found, declared }) => {
            assert_eq!(found, 2);
            assert_eq!(declared, 1, "the file says it is the first shard");
        }
        Err(other) => panic!("expected a shard number that does not match, got {other}"),
        Ok(_) => panic!("two files that both say they are shard 0 are not a model"),
    }
}
