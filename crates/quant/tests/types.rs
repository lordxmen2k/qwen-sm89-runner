use quant::{byte_len, GgmlType};

/// Every type this build decodes, with the block size and the block byte size
/// of `ggml/src/ggml-common.h`. The ids are ggml's own: they are read from
/// `ggml/include/ggml.h`, never guessed.
const SUPPORTED: &[(u32, GgmlType, usize, usize)] = &[
    (0, GgmlType::F32, 1, 4),
    (1, GgmlType::F16, 1, 2),
    (2, GgmlType::Q4_0, 32, 18),
    (3, GgmlType::Q4_1, 32, 20),
    (6, GgmlType::Q5_0, 32, 22),
    (7, GgmlType::Q5_1, 32, 24),
    (8, GgmlType::Q8_0, 32, 34),
    (10, GgmlType::Q2K, 256, 84),
    (11, GgmlType::Q3K, 256, 110),
    (12, GgmlType::Q4K, 256, 144),
    (13, GgmlType::Q5K, 256, 176),
    (14, GgmlType::Q6K, 256, 210),
    (18, GgmlType::Iq3Xxs, 256, 98),
    (20, GgmlType::Iq4Nl, 32, 18),
    (21, GgmlType::Iq3S, 256, 110),
    (23, GgmlType::Iq4Xs, 256, 136),
    (30, GgmlType::Bf16, 1, 2),
];

#[test]
fn known_ids_and_sizes() {
    for (id, ty, _, _) in SUPPORTED {
        assert_eq!(GgmlType::from_id(*id).unwrap(), *ty, "id {id}");
        assert_eq!(ty.id(), *id, "id of {ty:?}");
    }
    assert!(GgmlType::from_id(99).is_err());
}

#[test]
fn block_and_type_sizes_match_ggml() {
    for (id, ty, block, size) in SUPPORTED {
        assert_eq!(ty.block_size(), *block, "block size of id {id}");
        assert_eq!(ty.type_size(), *size, "type size of id {id}");
    }
}

#[test]
fn bits_per_weight_are_the_documented_ones() {
    for (id, ty, _, _) in SUPPORTED {
        let want = ty.type_size() as f32 * 8.0 / ty.block_size() as f32;
        assert!(
            (ty.bits_per_weight() - want).abs() < 1e-6,
            "bits per weight of id {id}"
        );
    }
    assert!((GgmlType::Q8_0.bits_per_weight() - 8.5).abs() < 1e-6);
    assert!((GgmlType::Q5K.bits_per_weight() - 5.5).abs() < 1e-6);
    assert!((GgmlType::Q3K.bits_per_weight() - 3.4375).abs() < 1e-6);
    assert!((GgmlType::Q2K.bits_per_weight() - 2.625).abs() < 1e-6);
    assert!((GgmlType::Q4_0.bits_per_weight() - 4.5).abs() < 1e-6);
    assert!((GgmlType::Q4_1.bits_per_weight() - 5.0).abs() < 1e-6);
    assert!((GgmlType::Q5_0.bits_per_weight() - 5.5).abs() < 1e-6);
    assert!((GgmlType::Q5_1.bits_per_weight() - 6.0).abs() < 1e-6);
    assert!((GgmlType::Iq4Nl.bits_per_weight() - 4.5).abs() < 1e-6);
    assert!((GgmlType::Bf16.bits_per_weight() - 16.0).abs() < 1e-6);
}

/// A type this build does not decode is refused, and only the types it does
/// decode are accepted. The range is the whole `GGML_TYPE_COUNT` of ggml, so a
/// type that is added here without a decoder cannot slip in unnoticed.
#[test]
fn only_the_types_this_build_decodes_are_accepted() {
    for id in 0..44u32 {
        let accepted = GgmlType::from_id(id).is_ok();
        let expected = SUPPORTED.iter().any(|(known, _, _, _)| *known == id);
        assert_eq!(accepted, expected, "ggml type {id}");
    }
}

#[test]
fn byte_len_rejects_misaligned_counts() {
    assert_eq!(byte_len(12, 256).unwrap(), 144);
    assert_eq!(byte_len(0, 32).unwrap(), 128);
    assert_eq!(byte_len(23, 512).unwrap(), 272);
    assert_eq!(byte_len(13, 256).unwrap(), 176);
    assert_eq!(byte_len(11, 256).unwrap(), 110);
    assert_eq!(byte_len(10, 256).unwrap(), 84);
    assert_eq!(byte_len(8, 32).unwrap(), 34);
    assert_eq!(byte_len(30, 7).unwrap(), 14);
    assert_eq!(byte_len(30, 1).unwrap(), 2);
    assert!(byte_len(12, 100).is_err());
    assert!(byte_len(8, 33).is_err());
}
