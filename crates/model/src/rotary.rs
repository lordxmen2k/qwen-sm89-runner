//! The rotary convention an architecture uses, and the scaling a model asks
//! for.
//!
//! Which pairs of a head are rotated, and how, is not something the tensors of
//! a model can say: llama.cpp decides it from the name of the architecture
//! (`llama_model_rope_type`), and a build that guesses produces wrong tokens
//! without any error to show for it.  This module holds that table, names the
//! conventions this build does not implement, and reads the frequency and
//! magnitude scaling out of the metadata of a model.
//!
//! The table is the one of llama.cpp at the commit the reference sources were
//! read from, architecture by architecture, and nothing here is inferred from
//! a name: an architecture this build has never heard of is refused rather than
//! rotated one way or the other.

use gguf::{Metadata, Value};

/// How an architecture rotates the query and key vectors of a head.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RotaryConvention {
    /// Consecutive pairs: element `2i` is rotated with element `2i + 1`.
    Norm,
    /// Half-split pairs: element `i` is rotated with element `i + n_rot / 2`.
    NeoX,
    /// Interleaved multi-modal RoPE: the pairs are half-split and the position
    /// of each section of the head comes from a different axis.
    ImRope,
    /// Multi-modal RoPE: the pairs are half-split and the position of each
    /// section of the head comes from a different axis.
    MRope,
    /// The architecture applies no rotary embedding at all.
    None,
}

impl RotaryConvention {
    /// The name of the convention, as a refusal or a note names it.
    pub fn label(self) -> &'static str {
        match self {
            RotaryConvention::Norm => "normal",
            RotaryConvention::NeoX => "NeoX",
            RotaryConvention::ImRope => "IMROPE",
            RotaryConvention::MRope => "MROPE",
            RotaryConvention::None => "none",
        }
    }

    /// Whether this build implements the convention.
    ///
    /// The two conventions this build implements are the ones a text-only
    /// model can ask for; the multi-modal ones need positions per axis, and
    /// `None` means the model does not rotate at all.
    pub fn implemented(self) -> bool {
        matches!(self, RotaryConvention::Norm | RotaryConvention::NeoX)
    }

    /// Whether this build implements the convention for a text token.
    ///
    /// A text token carries the position of the sequence on the first three
    /// axes and zero on the fourth, so a convention that takes the position of
    /// each section from its own axis is a convention this build can follow
    /// for text: the sections of the first three axes rotate by the position
    /// of the token and the fourth does not rotate at all.  That is a
    /// different set from [`implemented`](Self::implemented), and a build
    /// that mixed the two up would rotate a model the wrong way with nothing
    /// to show for it, so the two are kept apart by a test.
    pub fn implemented_for_text(self) -> bool {
        matches!(
            self,
            RotaryConvention::Norm | RotaryConvention::NeoX | RotaryConvention::ImRope
        )
    }
}

/// What this build can say about the rotary convention of an architecture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Rotary {
    /// The architecture always uses this convention.
    Fixed(RotaryConvention),
    /// The architecture is one llama.cpp does not name, so nothing can be said
    /// about how it rotates.
    UnknownArchitecture,
    /// The convention depends on facts of the model that this build does not
    /// read, so it is never guessed.
    Undecidable {
        /// Why the convention could not be settled.
        why: &'static str,
    },
}

impl Rotary {
    /// The convention, when it is one this build can name.
    pub fn convention(&self) -> Option<RotaryConvention> {
        match self {
            Rotary::Fixed(convention) => Some(*convention),
            _ => None,
        }
    }
}

/// The architectures that rotate consecutive pairs.
const NORM_ARCHS: &[&str] = &[
    "arcee",
    "arctic",
    "baichuan",
    "bailingmoe",
    "chameleon",
    "chatglm",
    "cohere2",
    "cohere2moe",
    "command-r",
    "deci",
    "deepseek",
    "deepseek2",
    "deepseek2-ocr",
    "deepseek32",
    "deepseek4",
    "deepseek41",
    "dots3note",
    "eagle3",
    "ergo",
    "ernie4_5",
    "ernie4_5-moe",
    "glm-dsa",
    "granite",
    "granite_swa",
    "granitehybrid",
    "granitemoe",
    "graniteswitch",
    "hy_v4",
    "internlm2",
    "limite",
    "llada",
    "llama",
    "llama-embed",
    "llama4",
    "maincoder",
    "minicpm",
    "mistral-large4",
    "mistral3",
    "mistral4",
    "moshi",
    "muse-glimmer",
    "muse-spark",
    "nanbeige",
    "neo-bert",
    "olmo",
    "plm",
    "pockettts",
    "smollm3",
    "tiny-voca",
    "xing4_0",
    "xverse",
    "zonos3",
];

/// The architectures that rotate the pairs offset by half the rotary width.
const NEOX_ARCHS: &[&str] = &[
    "afmoe",
    "apertus",
    "bailingmoe2",
    "beam",
    "bert",
    "bitnet",
    "clover_moe",
    "codeshell",
    "cogvlm",
    "dbrx",
    "domynedge",
    "dots1",
    "dream",
    "eurobert",
    "exaone",
    "exaone-moe",
    "exaone4",
    "falcon",
    "falcon-h1",
    "flint",
    "gemma",
    "gemma-embedding",
    "gemma-embedding2",
    "gemma2",
    "gemma3",
    "gemma3n",
    "gemma4",
    "gemma4-assistant",
    "gpt-oss",
    "gptneox",
    "grok",
    "grovemoe",
    "hrm_text",
    "hunyuan-dense",
    "hunyuan-moe",
    "hy_v3",
    "jais2",
    "jina-bert-v3",
    "k2-horizon",
    "kolibri1",
    "laguna",
    "lfm2",
    "lfm2moe",
    "lfm3",
    "llada-moe",
    "maion-coder",
    "maple",
    "mellum",
    "mimo2",
    "minicpm3",
    "minicpm5_moe",
    "minimax-01",
    "minimax-m2",
    "minimax-m3",
    "modern-bert",
    "nemotron",
    "nomic-bert",
    "nomic-bert-moe",
    "olmo2",
    "olmoe",
    "openelm",
    "orion",
    "pangu-embedded",
    "phi2",
    "phi3",
    "phimoe",
    "plamo",
    "plamo2",
    "plamo3",
    "qwen",
    "qwen2",
    "qwen2moe",
    "qwen3",
    "qwen3moe",
    "qwen3next",
    "ricursive",
    "rnd1",
    "seed_oss",
    "smallthinker",
    "spark2_5",
    "stablelm",
    "starcoder2",
    "step35",
    "talkie",
    "vllm-decision2",
    "zaya1",
];

/// The architectures that rotate with interleaved multi-modal positions.
const IMROPE_ARCHS: &[&str] = &[
    "clef",
    "clef-omni",
    "qwen35",
    "qwen35moe",
    "qwen3tts",
    "qwen3vl",
    "qwen3vlmoe",
    "qwen4exp",
];

/// The architectures that rotate with multi-modal positions.
const MROPE_ARCHS: &[&str] = &["paddleocr", "qwen2vl", "sensenova_u1"];

/// The architectures that apply no rotary embedding.
const NONE_ARCHS: &[&str] = &[
    "arwkv7",
    "bloom",
    "clip",
    "glm5-next",
    "gpt2",
    "gptj",
    "inkling2",
    "inkling2_loop",
    "jais",
    "jamba",
    "jina-bert-v2",
    "kimi-k3",
    "kimi-k31",
    "kimi-linear",
    "kokoro",
    "mamba",
    "mamba2",
    "metis16",
    "mpt",
    "nemotron_h",
    "nemotron_h_moe",
    "raon1",
    "refact",
    "rwkv6",
    "rwkv6qwen2",
    "rwkv7",
    "starcoder",
    "t5",
    "t5encoder",
    "wavtokenizer-dec",
];

/// An architecture whose convention depends on the multi-modal sections of the
/// file: the convention of the text-only file and the one of the multi-modal
/// file.
const MROPE_DEPENDENT_ARCHS: &[(&str, RotaryConvention, RotaryConvention)] = &[
    (
        "bailingmoe3",
        RotaryConvention::Norm,
        RotaryConvention::MRope,
    ),
    ("glm4", RotaryConvention::Norm, RotaryConvention::MRope),
    ("glm4moe", RotaryConvention::NeoX, RotaryConvention::MRope),
    (
        "hunyuan_vl",
        RotaryConvention::NeoX,
        RotaryConvention::MRope,
    ),
    (
        "hy_v4_flash",
        RotaryConvention::Norm,
        RotaryConvention::ImRope,
    ),
];

/// The rotary convention of an architecture.
///
/// `uses_mrope` says whether the file carries multi-modal sections, which is
/// what decides the convention of the architectures in
/// [`MROPE_DEPENDENT_ARCHS`]: llama.cpp asks for sections zero and one to be
/// both positive.
pub fn rotary_for(arch: &str, uses_mrope: bool) -> Rotary {
    if let Some((_, text_only, multimodal)) = MROPE_DEPENDENT_ARCHS
        .iter()
        .find(|(name, _, _)| *name == arch)
    {
        return Rotary::Fixed(if uses_mrope { *multimodal } else { *text_only });
    }
    if arch == "dflash" {
        return Rotary::Undecidable {
            why: "its convention depends on the draft backbone, which this build does not read",
        };
    }
    for (table, convention) in [
        (NORM_ARCHS, RotaryConvention::Norm),
        (NEOX_ARCHS, RotaryConvention::NeoX),
        (IMROPE_ARCHS, RotaryConvention::ImRope),
        (MROPE_ARCHS, RotaryConvention::MRope),
        (NONE_ARCHS, RotaryConvention::None),
    ] {
        if table.contains(&arch) {
            return Rotary::Fixed(convention);
        }
    }
    Rotary::UnknownArchitecture
}

/// Every architecture this build knows the convention of, sorted.
pub fn known_architectures() -> Vec<&'static str> {
    let mut all: Vec<&'static str> = Vec::new();
    all.extend(NORM_ARCHS.iter().copied());
    all.extend(NEOX_ARCHS.iter().copied());
    all.extend(IMROPE_ARCHS.iter().copied());
    all.extend(MROPE_ARCHS.iter().copied());
    all.extend(NONE_ARCHS.iter().copied());
    all.extend(MROPE_DEPENDENT_ARCHS.iter().map(|(name, _, _)| *name));
    all.push("dflash");
    all.sort_unstable();
    all
}

/// The multi-modal sections of a model, as llama.cpp reads them.
///
/// `Ok(None)` is a file without the key, which is a text-only file.  `Err` is a
/// key this build cannot read, which is never treated as absent.
pub fn read_sections(md: &Metadata, arch: &str) -> Result<Option<[i64; 4]>, String> {
    let key = format!("{arch}.rope.dimension_sections");
    let items = match md.get(key.as_str()) {
        None => return Ok(None),
        Some(Value::Array(items)) => items,
        Some(_) => {
            return Err(format!(
                "the metadata key {key} is not an array of four integers"
            ))
        }
    };
    if items.len() != 4 {
        return Err(format!(
            "the metadata key {key} holds {} values, not four",
            items.len()
        ));
    }
    let mut sections = [0i64; 4];
    for (slot, item) in sections.iter_mut().zip(items.iter()) {
        *slot = match item {
            Value::I8(v) => i64::from(*v),
            Value::I16(v) => i64::from(*v),
            Value::I32(v) => i64::from(*v),
            Value::I64(v) => *v,
            Value::U8(v) => i64::from(*v),
            Value::U16(v) => i64::from(*v),
            Value::U32(v) => i64::from(*v),
            Value::U64(v) => i64::try_from(*v).map_err(|_| {
                format!("the metadata key {key} holds a value that does not fit in an i64")
            })?,
            _ => {
                return Err(format!(
                    "the metadata key {key} holds a value that is not an integer"
                ))
            }
        };
    }
    Ok(Some(sections))
}

/// Whether the sections of a model make it a multi-modal one.
pub fn sections_use_mrope(sections: &[i64; 4]) -> bool {
    sections[0] > 0 && sections[1] > 0
}

/// The scaling a model applies to its rotary frequencies.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RopeScaling {
    /// The factor every angle is multiplied by: the reciprocal of the factor
    /// the file states, so that a model that stretches its context by four
    /// rotates four times slower.
    pub freq_scale: f32,
    /// The factor the sine and cosine of every pair are multiplied by.
    pub mscale: f32,
}

impl RopeScaling {
    /// No scaling at all, which is what a model that states nothing asks for.
    pub fn identity() -> RopeScaling {
        RopeScaling {
            freq_scale: 1.0,
            mscale: 1.0,
        }
    }
}

/// What a model asks for in its rotary scaling.
#[derive(Debug, Clone, PartialEq)]
pub enum Scaling {
    /// Scaling this build implements.
    Plain(RopeScaling),
    /// Scaling this build does not implement, and the reason.
    Unsupported(String),
}

/// Reads a number out of the metadata, refusing anything that is not one.
pub(crate) fn number(md: &Metadata, key: &str) -> Result<Option<f32>, String> {
    match md.get(key) {
        None => Ok(None),
        Some(Value::F32(v)) => {
            if v.is_finite() {
                Ok(Some(*v))
            } else {
                Err(format!("the metadata key {key} is not a finite number"))
            }
        }
        Some(Value::F64(v)) => {
            if v.is_finite() {
                Ok(Some(*v as f32))
            } else {
                Err(format!("the metadata key {key} is not a finite number"))
            }
        }
        Some(_) => Err(format!("the metadata key {key} is not a number")),
    }
}

/// Reads the rotary scaling of a model.
///
/// The rules are llama.cpp's: the type defaults to `linear`, a factor of zero
/// means the key was not set, the factor is the reciprocal of the frequency
/// scale, and the keys of YaRN are passed to the kernel whatever the type says.
pub fn read_scaling(md: &Metadata, arch: &str) -> Scaling {
    let key = |suffix: &str| format!("{arch}.{suffix}");

    // The keys of YaRN and LongRoPE change the frequencies in ways this build
    // does not implement, and llama.cpp hands them to the kernel whatever the
    // type of the file says, so their presence is the refusal.
    for suffix in [
        "rope.scaling.yarn_ext_factor",
        "rope.scaling.yarn_attn_factor",
        "rope.scaling.yarn_beta_fast",
        "rope.scaling.yarn_beta_slow",
        "rope.scaling.yarn_log_multiplier",
        "rope.scaling.original_context_length",
        "rope.scaling.alpha",
    ] {
        if md.get(key(suffix).as_str()).is_some() {
            return Scaling::Unsupported(format!(
                "the model carries {arch}.{suffix}, and this build does not implement yarn or \
                 longrope scaling"
            ));
        }
    }

    let scaling_type = match md.get(key("rope.scaling.type").as_str()) {
        None => "linear",
        Some(Value::String(s)) => s.as_str(),
        Some(_) => {
            return Scaling::Unsupported(format!(
                "the metadata key {arch}.rope.scaling.type is not a string"
            ))
        }
    };
    match scaling_type {
        "none" | "linear" => {}
        "yarn" | "longrope" => {
            return Scaling::Unsupported(format!(
                "the model scales its rotary frequencies with {scaling_type}, and this build does \
                 not implement {scaling_type} scaling"
            ))
        }
        other => {
            return Scaling::Unsupported(format!(
                "the metadata key {arch}.rope.scaling.type is {other}, which is not a scaling \
                 llama.cpp knows"
            ))
        }
    }

    let factor = match number(md, &key("rope.scaling.factor")) {
        Ok(value) => value,
        Err(why) => return Scaling::Unsupported(why),
    };
    let factor = match factor {
        Some(value) => Some(value),
        None => match number(md, &key("rope.scale_linear")) {
            Ok(value) => value,
            Err(why) => return Scaling::Unsupported(why),
        },
    };
    // llama.cpp reads a factor of zero as "the key was not set", and a factor
    // of one scales nothing.
    let freq_scale = match factor {
        None => 1.0,
        Some(0.0) => 1.0,
        Some(value) => 1.0 / value,
    };

    let mscale = match number(md, &key("rope.scaling.attn_factor")) {
        Ok(value) => value.unwrap_or(1.0),
        Err(why) => return Scaling::Unsupported(why),
    };

    Scaling::Plain(RopeScaling { freq_scale, mscale })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The conventions this build implements and the ones it implements for a
    /// text token alone are different sets, and the difference is the whole
    /// point of the second: a multi-modal convention needs the position of
    /// every axis, and a text token has only the position of the sequence.
    #[test]
    fn imrope_is_implemented_for_text_tokens_and_not_in_general() {
        assert!(!RotaryConvention::ImRope.implemented());
        assert!(RotaryConvention::ImRope.implemented_for_text());
    }

    /// A convention this build does not implement for text is not smuggled in
    /// by the text predicate, and neither is the absence of a convention.
    #[test]
    fn the_text_predicate_adds_imrope_and_nothing_else() {
        for convention in [
            RotaryConvention::Norm,
            RotaryConvention::NeoX,
            RotaryConvention::ImRope,
            RotaryConvention::MRope,
            RotaryConvention::None,
        ] {
            let expected = convention.implemented() || convention == RotaryConvention::ImRope;
            assert_eq!(
                convention.implemented_for_text(),
                expected,
                "{} is named wrongly",
                convention.label()
            );
        }
    }

    /// The architecture of the model this build was asked to run rotates with
    /// interleaved multi-modal positions, whatever the sections of the file
    /// say: a build that read the sections as the convention would rotate it
    /// the wrong way.
    #[test]
    fn qwen4exp_rotates_with_imrope_whatever_the_sections_say() {
        assert_eq!(
            rotary_for("qwen4exp", false),
            Rotary::Fixed(RotaryConvention::ImRope)
        );
        assert_eq!(
            rotary_for("qwen4exp", true),
            Rotary::Fixed(RotaryConvention::ImRope)
        );
    }
}
