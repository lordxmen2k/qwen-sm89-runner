use quant::{byte_len, GgmlType};

#[test]
fn known_ids_and_sizes() {
    assert_eq!(GgmlType::from_id(0).unwrap(), GgmlType::F32);
    assert_eq!(GgmlType::from_id(1).unwrap(), GgmlType::F16);
    assert_eq!(GgmlType::from_id(12).unwrap(), GgmlType::Q4K);
    assert_eq!(GgmlType::from_id(14).unwrap(), GgmlType::Q6K);
    assert_eq!(GgmlType::from_id(23).unwrap(), GgmlType::Iq4Xs);
    assert!(GgmlType::from_id(99).is_err());
}

#[test]
fn block_and_type_sizes_match_ggml() {
    assert_eq!(GgmlType::F32.block_size(), 1);
    assert_eq!(GgmlType::F32.type_size(), 4);
    assert_eq!(GgmlType::F16.type_size(), 2);
    assert_eq!(GgmlType::Q4K.block_size(), 256);
    assert_eq!(GgmlType::Q4K.type_size(), 144);
    assert_eq!(GgmlType::Q6K.type_size(), 210);
    assert_eq!(GgmlType::Iq4Xs.type_size(), 136);
    assert!((GgmlType::Q4K.bits_per_weight() - 4.5).abs() < 1e-6);
    assert!((GgmlType::Q6K.bits_per_weight() - 6.5625).abs() < 1e-6);
    assert!((GgmlType::Iq4Xs.bits_per_weight() - 4.25).abs() < 1e-6);
}

#[test]
fn byte_len_rejects_misaligned_counts() {
    assert_eq!(byte_len(12, 256).unwrap(), 144);
    assert_eq!(byte_len(0, 32).unwrap(), 128);
    assert_eq!(byte_len(23, 512).unwrap(), 272);
    assert!(byte_len(12, 100).is_err());
}
