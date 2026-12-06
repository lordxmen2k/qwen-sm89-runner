mod fixture;

use gguf::{parse, Value};

#[test]
fn parses_header_metadata_and_tensor_infos() {
    let bytes = fixture::gguf_bytes(
        &[
            ("general.architecture", Value::String("qwen3".into())),
            ("general.alignment", Value::U32(32)),
            ("qwen3.block_count", Value::U32(36)),
            (
                "tokenizer.ggml.tokens",
                Value::Array(vec![Value::String("a".into()), Value::String("b".into())]),
            ),
        ],
        &[
            ("token_embd.weight", &[151936, 4096], 12),
            ("blk.0.attn_q.weight", &[4096, 4096], 12),
        ],
    );

    let file = parse(&bytes).expect("parse should succeed");
    assert_eq!(file.version, 3);
    assert_eq!(file.alignment, 32);
    assert_eq!(file.metadata.u32("qwen3.block_count").unwrap(), 36);
    assert_eq!(file.metadata.str("general.architecture").unwrap(), "qwen3");
    assert_eq!(file.tensors.len(), 2);
    assert_eq!(file.tensors[0].name, "token_embd.weight");
    assert_eq!(file.tensors[0].dims, vec![151936u64, 4096]);
    assert_eq!(file.tensors[0].ggml_type, 12);
    assert_eq!(file.tensors[0].element_count(), 151936 * 4096);
    match file.metadata.get("tokenizer.ggml.tokens") {
        Some(Value::Array(items)) => assert_eq!(items.len(), 2),
        other => panic!("expected array, got {other:?}"),
    }
}

#[test]
fn rejects_bad_magic() {
    let mut bytes = fixture::gguf_bytes(&[], &[]);
    bytes[0] = b'X';
    assert!(parse(&bytes).is_err());
}

#[test]
fn rejects_truncated_input() {
    let bytes = fixture::gguf_bytes(&[("general.architecture", Value::String("qwen3".into()))], &[]);
    assert!(parse(&bytes[..bytes.len() - 3]).is_err());
}
