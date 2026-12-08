//! The rotary convention an architecture uses, and the scaling a model asks for.
//!
//! The convention is not something the tensors of a model can say: llama.cpp
//! decides it from the architecture, and a build that guesses produces wrong
//! tokens silently. These tests hold the table to the architectures that
//! matter, to the ones whose convention depends on the metadata, and to the
//! scaling this build does and does not implement.

use gguf::Value;
use model::rotary::{
    known_architectures, read_scaling, rotary_for, Rotary, RotaryConvention, Scaling,
};

/// The architectures whose convention is the one this build implements must be
/// named exactly as the files name them.
#[test]
fn the_architectures_this_build_runs_are_the_ones_the_table_says() {
    for arch in ["qwen3", "qwen3moe", "qwen2", "qwen2moe", "gpt-oss", "olmoe"] {
        assert_eq!(
            rotary_for(arch, false),
            Rotary::Fixed(RotaryConvention::NeoX),
            "{arch} rotates the pairs offset by half the rotary width"
        );
    }
    for arch in ["llama", "deepseek2", "granitemoe", "ernie4_5-moe", "mistral3"] {
        assert_eq!(
            rotary_for(arch, false),
            Rotary::Fixed(RotaryConvention::Norm),
            "{arch} rotates consecutive pairs"
        );
    }
}

/// The conventions this build does not implement are named, so that a refusal
/// can say which one a model needs.
#[test]
fn the_conventions_this_build_does_not_run_are_named() {
    assert_eq!(
        rotary_for("qwen4exp", false),
        Rotary::Fixed(RotaryConvention::ImRope)
    );
    assert_eq!(
        rotary_for("qwen2vl", false),
        Rotary::Fixed(RotaryConvention::MRope)
    );
    assert_eq!(rotary_for("mamba", false), Rotary::Fixed(RotaryConvention::None));
    assert!(!RotaryConvention::ImRope.implemented());
    assert!(!RotaryConvention::MRope.implemented());
    assert!(!RotaryConvention::None.implemented());
    assert!(RotaryConvention::Norm.implemented());
    assert!(RotaryConvention::NeoX.implemented());
}

/// Five architectures decide their convention from the multi-modal sections of
/// the file, exactly as llama.cpp does: sections zero and one both positive
/// mean the multi-modal convention.
#[test]
fn the_architectures_that_depend_on_the_sections_follow_them() {
    let cases = [
        ("bailingmoe3", RotaryConvention::Norm, RotaryConvention::MRope),
        ("glm4", RotaryConvention::Norm, RotaryConvention::MRope),
        ("glm4moe", RotaryConvention::NeoX, RotaryConvention::MRope),
        ("hunyuan_vl", RotaryConvention::NeoX, RotaryConvention::MRope),
        ("hy_v4_flash", RotaryConvention::Norm, RotaryConvention::ImRope),
    ];
    for (arch, text_only, multimodal) in cases {
        assert_eq!(
            rotary_for(arch, false),
            Rotary::Fixed(text_only),
            "{arch} without multi-modal sections"
        );
        assert_eq!(
            rotary_for(arch, true),
            Rotary::Fixed(multimodal),
            "{arch} with multi-modal sections"
        );
    }
}

/// One architecture decides its convention from facts this build does not
/// read, so it is never guessed.
#[test]
fn an_architecture_this_build_cannot_decide_is_said_so() {
    match rotary_for("dflash", false) {
        Rotary::Undecidable { why } => {
            assert!(!why.is_empty(), "the reason is not empty");
        }
        other => panic!("dflash is undecidable, got {other:?}"),
    }
    match rotary_for("dflash", true) {
        Rotary::Undecidable { .. } => {}
        other => panic!("dflash stays undecidable with sections, got {other:?}"),
    }
}

/// An architecture this build has never heard of is refused rather than
/// rotated one way or the other.
#[test]
fn an_architecture_this_build_does_not_know_is_not_guessed() {
    assert_eq!(rotary_for("definitely-not-an-architecture", false), Rotary::UnknownArchitecture);
    assert_eq!(rotary_for("", false), Rotary::UnknownArchitecture);
}

/// Every architecture is in one table and one only, so the convention of an
/// architecture cannot depend on which table is searched first.
#[test]
fn every_architecture_is_in_exactly_one_table() {
    let mut seen = std::collections::BTreeSet::new();
    for arch in known_architectures() {
        assert!(seen.insert(arch), "{arch} is listed twice");
        assert_ne!(arch, "(unknown)", "the placeholder is not an architecture");
        assert_ne!(
            rotary_for(arch, false),
            Rotary::UnknownArchitecture,
            "{arch} is known"
        );
    }
    assert!(
        seen.len() > 150,
        "the table holds the architectures llama.cpp names, got {}",
        seen.len()
    );
}

/// The names llama.cpp uses are matched exactly: a near miss is not an
/// architecture.
#[test]
fn architecture_names_are_matched_exactly() {
    assert_eq!(rotary_for("Qwen3", false), Rotary::UnknownArchitecture);
    assert_eq!(rotary_for("qwen3 ", false), Rotary::UnknownArchitecture);
    assert_eq!(rotary_for("granite-moe", false), Rotary::UnknownArchitecture);
    assert_eq!(
        rotary_for("granitemoe", false),
        Rotary::Fixed(RotaryConvention::Norm)
    );
}

fn metadata_of(keys: &[(&str, Value)]) -> gguf::Metadata {
    let bytes = testutil::gguf_bytes(keys, &[]);
    let dir = Box::leak(Box::new(tempfile::tempdir().unwrap()));
    let path = dir.path().join("meta.gguf");
    std::fs::write(&path, bytes).unwrap();
    gguf::GgufModel::open(&path).unwrap().metadata().clone()
}

fn scaling_of(arch: &str, keys: &[(&str, Value)]) -> Scaling {
    let mut all: Vec<(&str, Value)> = vec![("general.architecture", Value::String(arch.to_owned()))];
    all.extend_from_slice(keys);
    read_scaling(&metadata_of(&all), arch)
}

/// A model that asks for nothing gets the identity, which is what the kernels
/// are written against.
#[test]
fn a_model_that_asks_for_no_scaling_gets_the_identity() {
    match scaling_of("qwen3", &[]) {
        Scaling::Plain(s) => {
            assert_eq!(s.freq_scale, 1.0);
            assert_eq!(s.mscale, 1.0);
        }
        other => panic!("no scaling keys is plain, got {other:?}"),
    }
}

/// llama.cpp reads a factor of zero as "unset", and a factor of one as no
/// scaling at all. Neither may be refused.
#[test]
fn a_factor_of_zero_or_one_scales_nothing() {
    for factor in [0.0f32, 1.0] {
        match scaling_of(
            "qwen3",
            &[("qwen3.rope.scaling.factor", Value::F32(factor))],
        ) {
            Scaling::Plain(s) => assert_eq!(s.freq_scale, 1.0, "factor {factor}"),
            other => panic!("factor {factor} is plain, got {other:?}"),
        }
    }
}

/// Linear scaling is the reciprocal of the factor: a model that stretches its
/// context by four rotates four times slower.
#[test]
fn linear_scaling_is_the_reciprocal_of_the_factor() {
    match scaling_of(
        "llama",
        &[
            ("llama.rope.scaling.type", Value::String("linear".into())),
            ("llama.rope.scaling.factor", Value::F32(4.0)),
        ],
    ) {
        Scaling::Plain(s) => assert_eq!(s.freq_scale, 0.25),
        other => panic!("linear scaling is implemented, got {other:?}"),
    }
    // The old key name is still read by llama.cpp, so it is read here.
    match scaling_of("llama", &[("llama.rope.scale_linear", Value::F32(2.0))]) {
        Scaling::Plain(s) => assert_eq!(s.freq_scale, 0.5),
        other => panic!("the legacy key is read, got {other:?}"),
    }
    // The new key wins over the old one.
    match scaling_of(
        "llama",
        &[
            ("llama.rope.scaling.factor", Value::F32(2.0)),
            ("llama.rope.scale_linear", Value::F32(8.0)),
        ],
    ) {
        Scaling::Plain(s) => assert_eq!(s.freq_scale, 0.5),
        other => panic!("the new key wins, got {other:?}"),
    }
}

/// The attention factor scales the sine and cosine of every pair.
#[test]
fn the_attention_factor_becomes_the_magnitude_scale() {
    match scaling_of(
        "llama",
        &[("llama.rope.scaling.attn_factor", Value::F32(1.5))],
    ) {
        Scaling::Plain(s) => {
            assert_eq!(s.mscale, 1.5);
            assert_eq!(s.freq_scale, 1.0);
        }
        other => panic!("the attention factor is implemented, got {other:?}"),
    }
}

/// YaRN and LongRoPE change the frequencies in ways this build does not
/// implement, so a model that asks for them is refused by name.
#[test]
fn yarn_and_longrope_are_refused_by_name() {
    for kind in ["yarn", "longrope"] {
        match scaling_of(
            "qwen3",
            &[("qwen3.rope.scaling.type", Value::String(kind.into()))],
        ) {
            Scaling::Unsupported(reason) => assert!(
                reason.contains(kind),
                "the refusal names {kind}: {reason}"
            ),
            other => panic!("{kind} is not implemented, got {other:?}"),
        }
    }
}

/// A scaling type llama.cpp does not know is refused rather than treated as
/// linear.
#[test]
fn an_unknown_scaling_type_is_refused() {
    match scaling_of(
        "qwen3",
        &[("qwen3.rope.scaling.type", Value::String("banana".into()))],
    ) {
        Scaling::Unsupported(reason) => {
            assert!(reason.contains("banana"), "the refusal names it: {reason}")
        }
        other => panic!("an unknown type is refused, got {other:?}"),
    }
}

/// A file that carries the keys of YaRN is applying YaRN whatever its type
/// says, because llama.cpp passes the extension factor to the kernel.
#[test]
fn the_keys_of_yarn_are_refused_whatever_the_type_says() {
    for key in [
        "qwen3.rope.scaling.yarn_ext_factor",
        "qwen3.rope.scaling.yarn_attn_factor",
        "qwen3.rope.scaling.yarn_beta_fast",
        "qwen3.rope.scaling.yarn_beta_slow",
        "qwen3.rope.scaling.yarn_log_multiplier",
        "qwen3.rope.scaling.original_context_length",
        "qwen3.rope.scaling.alpha",
    ] {
        match scaling_of(
            "qwen3",
            &[
                ("qwen3.rope.scaling.type", Value::String("none".into())),
                (key, Value::F32(2.0)),
            ],
        ) {
            Scaling::Unsupported(reason) => assert!(
                reason.contains(key),
                "the refusal names {key}: {reason}"
            ),
            other => panic!("{key} is not implemented, got {other:?}"),
        }
    }
}

/// A factor that is not a number cannot be scaled by.
#[test]
fn a_factor_that_is_not_a_number_is_refused() {
    match scaling_of("qwen3", &[("qwen3.rope.scaling.factor", Value::F32(f32::NAN))]) {
        Scaling::Unsupported(reason) => assert!(!reason.is_empty()),
        other => panic!("a NaN factor is refused, got {other:?}"),
    }
    match scaling_of("qwen3", &[("qwen3.rope.scaling.factor", Value::String("4".into()))]) {
        Scaling::Unsupported(reason) => assert!(!reason.is_empty()),
        other => panic!("a factor that is not a number is refused, got {other:?}"),
    }
}
