//! Every decoder is checked against vectors produced by ggml's own NumPy
//! implementation (`gguf-py/gguf/quants.py`), which shares nothing with this
//! crate. The vectors are committed under `tests/data`, so these tests need
//! neither Python nor a network; `tools/verify/quant_golden.py` regenerates
//! them.

use std::fs;
use std::path::Path;

use quant::{dequantize, GgmlType};

/// The file of every type that is not a plain float, with the ggml id the file
/// declares. `F32` and `F16` have no vector: their decoders are a byte copy and
/// a half-to-float conversion, which the unit tests in `dequant.rs` cover.
const GOLDENS: &[(&str, u32)] = &[
    ("q4_0", 2),
    ("q4_1", 3),
    ("q5_0", 6),
    ("q5_1", 7),
    ("q8_0", 8),
    ("q2_k", 10),
    ("q3_k", 11),
    ("q4_k", 12),
    ("q5_k", 13),
    ("q6_k", 14),
    ("iq3_xxs", 18),
    ("iq4_nl", 20),
    ("iq3_s", 21),
    ("iq4_xs", 23),
    ("bf16", 30),
];

struct Vector {
    ty: GgmlType,
    src: Vec<u8>,
    want: Vec<f32>,
}

fn unhex(text: &str) -> Vec<u8> {
    let digits: Vec<u8> = text
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .map(|b| match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            other => panic!("not a hex digit: {}", other as char),
        })
        .collect();
    assert_eq!(digits.len() % 2, 0, "an odd number of hex digits");
    digits.chunks_exact(2).map(|pair| pair[0] * 16 + pair[1]).collect()
}

fn read(name: &str) -> Vector {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("data")
        .join(format!("{name}.golden"));
    let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));

    let mut id: Option<u32> = None;
    let mut src: Option<Vec<u8>> = None;
    let mut want: Option<Vec<u8>> = None;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (key, value) = line
            .split_once(' ')
            .unwrap_or_else(|| panic!("{}: not a `key value` line: {line:?}", path.display()));
        match key {
            "type" => id = Some(value.parse().expect("a type id")),
            "blocks" => {}
            "src" => src = Some(unhex(value)),
            "want" => want = Some(unhex(value)),
            other => panic!("{}: unknown key {other:?}", path.display()),
        }
    }

    let id = id.unwrap_or_else(|| panic!("{}: no type id", path.display()));
    let src = src.unwrap_or_else(|| panic!("{}: no src", path.display()));
    let raw = want.unwrap_or_else(|| panic!("{}: no want", path.display()));
    let want: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    Vector { ty: GgmlType::from_id(id).expect("a type this build decodes"), src, want }
}

/// The largest difference allowed between this crate and the oracle.
///
/// Both compute in f32, but the order of the operations is not the same, so a
/// value can land one unit in the last place away. A wrong byte, a wrong
/// offset or a wrong block is never that small: the smallest real difference
/// this layout can produce is a whole quantisation step.
const TOLERANCE: f32 = 1e-5;

#[test]
fn every_decoder_reads_the_bytes_ggml_reads() {
    for (name, id) in GOLDENS {
        let vector = read(name);
        assert_eq!(vector.ty.id(), *id, "{name}: the file declares another id");

        let mut got = vec![0.0f32; vector.want.len()];
        dequantize(vector.ty, &vector.src, &mut got)
            .unwrap_or_else(|e| panic!("{name}: {e}"));

        assert_eq!(got.len(), vector.want.len(), "{name}: value count");
        for (at, (got, want)) in got.iter().zip(vector.want.iter()).enumerate() {
            let allowed = TOLERANCE * want.abs().max(1.0);
            assert!(
                (got - want).abs() <= allowed,
                "{name}: value {at} is {got}, and ggml decodes {want}"
            );
        }
    }
}

/// A type that is decoded without a vector is a type nobody checked against
/// ggml. The directory and the list have to agree in both directions.
#[test]
fn every_vector_is_listed_and_every_listed_vector_is_there() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("data");
    let mut on_disk: Vec<String> = fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .map(|entry| entry.expect("a directory entry").file_name().to_string_lossy().into_owned())
        .filter(|name| name.ends_with(".golden"))
        .map(|name| name.trim_end_matches(".golden").to_string())
        .collect();
    on_disk.sort();

    let mut listed: Vec<String> = GOLDENS.iter().map(|(name, _)| (*name).to_string()).collect();
    listed.sort();

    assert_eq!(on_disk, listed, "the golden files and the list disagree");
}

/// The vectors cover the types the crate decodes: nothing is decodable that
/// has no vector, apart from the two plain float types.
#[test]
fn every_decoded_type_has_a_vector() {
    let mut with_vector: Vec<u32> = GOLDENS.iter().map(|(_, id)| *id).collect();
    with_vector.push(0);
    with_vector.push(1);
    for id in 0..44u32 {
        if GgmlType::from_id(id).is_ok() {
            assert!(
                with_vector.contains(&id),
                "ggml type {id} is decoded but has no golden vector"
            );
        }
    }
}
