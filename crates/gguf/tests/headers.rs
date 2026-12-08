//! The tensor headers of a model, and what the file can hold of their data.
//!
//! `tensors` hands over the bytes of every tensor, so it has to say how long
//! each one is, and one type this build does not decode makes the whole list
//! unreadable. `tensor_infos` reads the headers alone, and
//! `unreadable_tensors` says which data the file cannot hold.

use std::fs;

use gguf::{GgufModel, TensorFault, Value};
use tempfile::tempdir;
use testutil::{gguf_bytes_with_data, TensorSpec};

fn spec(name: &str, dims: &[u64], ty: u32, len: usize) -> TensorSpec {
    TensorSpec {
        name: name.to_owned(),
        dims: dims.to_vec(),
        ty,
        data: vec![0u8; len],
    }
}

fn model_of(specs: &[TensorSpec], cut: usize) -> GgufModel {
    let kv = vec![
        ("general.architecture", Value::String("qwen3".into())),
        ("general.alignment", Value::U32(32)),
    ];
    let mut bytes = gguf_bytes_with_data(&kv, specs, 32);
    bytes.truncate(bytes.len() - cut);
    let dir = Box::leak(Box::new(tempdir().unwrap()));
    let path = dir.path().join("model.gguf");
    fs::write(&path, bytes).unwrap();
    GgufModel::open(&path).unwrap()
}

/// The headers of a model are read whatever the type of each tensor is.
#[test]
fn the_headers_of_a_model_are_read_whatever_the_types_are() {
    let model = model_of(
        &[
            spec("a.weight", &[256], 12, 144),  // Q4_K
            spec("b.weight", &[256], 19, 50),   // IQ1_S, which this build does not decode
            spec("c.weight", &[8], 0, 32),      // F32
        ],
        0,
    );

    let names: Vec<&str> = model.tensor_infos().iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, ["a.weight", "b.weight", "c.weight"]);
    assert_eq!(model.tensor_infos()[1].ggml_type, 19);

    // The bytes of such a model still cannot be handed over.
    assert!(
        model.tensors().is_err(),
        "the data of a type this build does not decode cannot be handed over"
    );
}

/// A file that holds every tensor is not said to be short of one.
#[test]
fn a_whole_file_has_no_unreadable_tensor() {
    let model = model_of(
        &[spec("a.weight", &[256], 12, 144), spec("b.weight", &[8], 0, 32)],
        0,
    );
    assert!(model.unreadable_tensors().is_empty());
}

/// A file that was cut short is said to be short of the tensor that runs past
/// its end, with the numbers a reader needs to see it.
#[test]
fn a_file_that_was_cut_short_is_short_of_a_tensor() {
    let model = model_of(
        &[spec("a.weight", &[256], 12, 144), spec("b.weight", &[8], 0, 32)],
        16,
    );
    let faults = model.unreadable_tensors();
    assert_eq!(faults.len(), 1, "{faults:?}");
    let (info, fault) = &faults[0];
    assert_eq!(info.name, "b.weight");
    match fault {
        TensorFault::Truncated { offset, len, file_len } => {
            assert_eq!(*len, 32);
            assert!(offset + len > *file_len, "the tensor runs past the end");
        }
        other => panic!("a cut-short file is truncated, not {other:?}"),
    }
}

/// A tensor whose element count is not a multiple of the block of its type
/// has no length that can be said.
#[test]
fn a_tensor_that_is_not_a_whole_number_of_blocks_has_no_length() {
    let model = model_of(&[spec("a.weight", &[100], 12, 144)], 0);
    let faults = model.unreadable_tensors();
    assert_eq!(faults.len(), 1, "{faults:?}");
    assert_eq!(
        faults[0].1,
        TensorFault::NotBlockAligned { count: 100, block: 256 }
    );
}

/// A type this build does not decode is not called truncated: its length
/// cannot be said, so nothing is claimed about its data.
#[test]
fn a_type_this_build_does_not_decode_is_not_called_truncated() {
    let model = model_of(&[spec("a.weight", &[256], 19, 0)], 0);
    assert!(
        model.unreadable_tensors().is_empty(),
        "nothing is claimed about the data of a type that cannot be measured"
    );
}
