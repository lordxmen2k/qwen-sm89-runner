mod fixture;

use std::fs;

use gguf::{GgufModel, Value};
use tempfile::tempdir;

fn shard_kv(split_no: u16) -> Vec<(String, Value)> {
    vec![
        ("general.architecture".to_string(), Value::String("qwen3".into())),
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
    let bytes1 = fixture::gguf_bytes_with_data(
        &kv1_ref,
        &[fixture::TensorSpec {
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
    let bytes2 = fixture::gguf_bytes_with_data(
        &kv2_ref,
        &[fixture::TensorSpec {
            name: "blk.0.attn_q.weight".into(),
            dims: vec![2, 8],
            ty: 0,
            data: second_data.clone(),
        }],
        32,
    );
    fs::write(dir.path().join("model-00002-of-00002.gguf"), bytes2).unwrap();

    let model = GgufModel::open(&dir.path().join("model-00001-of-00002.gguf")).unwrap();
    assert_eq!(model.metadata().str("general.architecture").unwrap(), "qwen3");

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
    let kv = vec![("general.architecture".to_string(), Value::String("qwen3".into()))];
    let kv_ref: Vec<(&str, Value)> = kv.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let bytes = fixture::gguf_bytes_with_data(
        &kv_ref,
        &[fixture::TensorSpec {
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
