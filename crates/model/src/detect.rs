//! Detects what kind of model a GGUF file holds.
//!
//! The detector reads the metadata and, when the metadata is silent, the
//! tensor names of a GGUF file.  It reports three things:
//!
//! * the architecture, from `general.architecture`, together with the facts
//!   that hang off it (layer count, embedding length, head counts, vocabulary
//!   size, and the quantisation that covers most of the weights),
//! * the kind of model: dense, a mixture of experts, a hybrid that mixes
//!   attention with another kind of block, or unknown,
//! * whether this build can run it, and why not when it cannot.
//!
//! The detector never guesses.  A value it cannot read is reported as
//! unknown rather than filled in, and a disagreement between the metadata and
//! the tensor names is reported as a contradiction rather than resolved
//! silently.  Nothing here needs a GPU or the network.

use std::collections::BTreeMap;
use std::path::Path;

use gguf::{GgufFile, GgufModel, Metadata, TensorInfo, Value};
use quant::GgmlType;

/// The kind of model the detector found.
///
/// The counts are `Option` because a model may say what it is without saying
/// how many of something it has.  A missing count is never invented.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelKind {
    /// Every layer is the same attention-plus-feed-forward block.
    Dense,
    /// Each layer routes tokens to a few of many expert feed-forward blocks.
    MixtureOfExperts {
        /// How many experts the model has, when the metadata or the expert
        /// tensor shapes say so.
        expert_count: Option<u32>,
        /// How many experts a token is routed to, when the metadata says so.
        experts_used: Option<u32>,
    },
    /// The model mixes attention layers with layers of another kind.
    Hybrid {
        /// The other kind of block, as the metadata or the tensor names name
        /// it, for example `ssm`.
        other_block_kind: String,
        /// How many layers use attention, when the model says.
        attention_blocks: Option<u32>,
        /// How many layers use the other kind, when the model says.
        other_blocks: Option<u32>,
        /// The expert layout, when the hybrid model is also a mixture of
        /// experts.
        experts: Option<ExpertCounts>,
    },
    /// Nothing identified the model.
    Unknown,
}

impl ModelKind {
    /// A phrase saying what kind of model this is.
    ///
    /// The phrase never invents a count: a number that could not be read is
    /// said to be unreadable rather than filled in.
    pub fn phrase(&self) -> String {
        kind_phrase(self)
    }
}

/// How many experts a model has, and how many it uses per token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertCounts {
    /// The number of experts, when it could be read.
    pub expert_count: Option<u32>,
    /// The number of experts used per token, when it could be read.
    pub experts_used: Option<u32>,
}

/// The facts that hang off the architecture.
///
/// Every field is optional: a field is `None` when the metadata did not
/// carry it, and is never filled in from a guess.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ModelFacts {
    /// `<arch>.block_count`.
    pub layer_count: Option<u32>,
    /// `<arch>.embedding_length`.
    pub embedding_length: Option<u32>,
    /// `<arch>.feed_forward_length`.
    pub feed_forward_length: Option<u32>,
    /// `<arch>.attention.head_count`.
    pub head_count: Option<u32>,
    /// `<arch>.attention.head_count_kv`.
    pub head_count_kv: Option<u32>,
    /// `<arch>.attention.key_length`.
    pub key_length: Option<u32>,
    /// `<arch>.attention.value_length`.
    pub value_length: Option<u32>,
    /// `<arch>.vocab_size`, or the width of the token embedding matrix when
    /// the metadata does not say.
    pub vocab_size: Option<u32>,
    /// How many layers carry experts.
    pub expert_blocks: Option<u32>,
    /// The quantisation that covers most of the weights, by weight count.
    pub dominant_quantisation: Option<String>,
    /// The share of the weights that the dominant quantisation covers, from
    /// 0.0 to 1.0.
    pub dominant_quantisation_share: Option<f64>,
    /// How many tensors the file holds.
    pub tensor_count: usize,
}

/// Whether this build can run a model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Support {
    /// This build can run the model.
    Supported,
    /// This build cannot run the model.  The reason says what was detected
    /// and what this build does support.
    Unsupported {
        /// A sentence naming both what was found and what this build runs.
        reason: String,
    },
}

impl Support {
    /// The reason this build cannot run the model, or `None` when it can.
    pub fn reason(&self) -> Option<&str> {
        match self {
            Support::Supported => None,
            Support::Unsupported { reason } => Some(reason),
        }
    }

    /// Whether this build can run the model.
    pub fn is_supported(&self) -> bool {
        matches!(self, Support::Supported)
    }
}

/// A disagreement between the metadata and the tensor names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Contradiction {
    /// What the disagreement is about, for example `expert count`.
    pub subject: String,
    /// What the metadata says.
    pub metadata: String,
    /// What the tensor names say.
    pub tensors: String,
}

/// Everything the detector found.
#[derive(Debug, Clone, PartialEq)]
pub struct Detection {
    /// The `general.architecture` value, verbatim, when there is one.
    pub architecture: Option<String>,
    /// The kind of model, when it could be settled.
    pub kind: ModelKind,
    /// The facts that hang off the architecture.
    pub facts: ModelFacts,
    /// Whether this build can run the model.
    pub support: Support,
    /// The metadata and the tensor names disagreeing.  When this is not
    /// empty the kind is `Unknown`: the detector does not pick a side.
    pub contradictions: Vec<Contradiction>,
    /// Anything that limited the detection, in plain English.
    pub notes: Vec<String>,
}

impl Detection {
    /// Whether this build can run the model.
    pub fn can_run(&self) -> bool {
        self.support.is_supported()
    }

    /// A sentence saying what was detected.
    pub fn describe(&self) -> String {
        let arch = self
            .architecture
            .as_deref()
            .unwrap_or("unknown architecture");
        let mut out = format!("{arch}: {}", kind_phrase(&self.kind));
        if !self.contradictions.is_empty() {
            out.push_str(" (the metadata and the tensor names disagree)");
        }
        out
    }

    /// The reason this build cannot run the model, or `None` when it can.
    pub fn refusal_reason(&self) -> Option<String> {
        self.support.reason().map(|r| r.to_owned())
    }
}

/// Detects what a parsed GGUF file holds.
///
/// The tensor list is read straight from the file header, so a model that
/// uses a tensor type this build cannot decode is still detected.
pub fn detect_file(file: &GgufFile) -> Detection {
    detect_inner(&file.metadata, Some(&file.tensors))
}

/// Detects what a model opened for inference holds.
///
/// The tensor names are read through the model's tensor list.  When that list
/// cannot be read -- some models carry a tensor type this build does not know
/// -- the detection falls back to the metadata alone and says so in its
/// notes.
pub fn detect_model(model: &GgufModel) -> Detection {
    match model.tensors() {
        Ok(tensors) => {
            let infos: Vec<TensorInfo> = tensors.into_iter().map(|t| t.info.clone()).collect();
            detect_inner(model.metadata(), Some(&infos))
        }
        Err(err) => {
            let mut detection = detect_inner(model.metadata(), None);
            detection.notes.push(format!(
                "the tensor list could not be read ({err}); the detection used the metadata alone"
            ));
            detection
        }
    }
}

/// Detects what the model at `path` holds.
///
/// Only the header of the first shard is read, and it is read through a
/// read-only memory map: the weights are never loaded.
pub fn detect_path(path: &Path) -> Result<Detection, gguf::GgufError> {
    let shard = gguf::Shard::open(path)?;
    Ok(detect_file(&shard.file))
}

/// One row of the support table.
struct SupportRule {
    /// The `general.architecture` value this row covers.
    architecture: &'static str,
    /// The kinds of this architecture this build can run.
    kinds: &'static [KindRequirement],
    /// How to name this build's support, for example `dense qwen3`.
    label: &'static str,
}

/// Which kinds of an architecture this build can run.
///
/// The variants are the vocabulary a support-table row can use.  Only the
/// kinds this build supports appear in the table today, so the unused ones
/// are here for the next row rather than dead weight.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KindRequirement {
    Dense,
    MixtureOfExperts,
    Hybrid,
}

impl KindRequirement {
    fn matches(self, kind: &ModelKind) -> bool {
        matches!(
            (self, kind),
            (KindRequirement::Dense, ModelKind::Dense)
                | (
                    KindRequirement::MixtureOfExperts,
                    ModelKind::MixtureOfExperts { .. }
                )
                | (KindRequirement::Hybrid, ModelKind::Hybrid { .. })
        )
    }
}

/// The support table.
///
/// This is the only place in the crate that names an architecture.  Teaching
/// the build a new architecture is a one-row edit: add the architecture
/// string, the kinds of it the build can run, and the phrase to use when
/// refusing something else.  Nothing else needs to change -- the detector
/// looks the architecture up in this table, and the refusal reason is built
/// from the same row, so a new architecture can never be claimed as supported
/// without a row saying so.
const SUPPORT_TABLE: &[SupportRule] = &[SupportRule {
    architecture: "qwen3",
    kinds: &[KindRequirement::Dense],
    label: "dense qwen3",
}];

/// Metadata key families that mean "this layer is not an attention layer".
///
/// A family is listed here only when it names a block kind that sits beside
/// or replaces attention.  Adding one is a one-line edit.
const NON_ATTENTION_FAMILIES: &[&str] = &[
    "ssm",
    "mamba",
    "rwkv",
    "linear_attention",
    "linear_attn",
    "recurrent",
    "gated_delta",
];

/// Tensor role prefixes that mark a layer as something other than attention.
const NON_ATTENTION_TENSOR_PREFIXES: &[&str] = &[
    "ssm",
    "mamba",
    "rwkv",
    "linear_attn",
    "recurrent",
    "gated_delta",
];

/// Tensor name fragments that mark an expert tensor.
const EXPERT_TENSOR_MARKERS: &[&str] = &["ffn_gate_exps", "ffn_down_exps", "ffn_up_exps"];

/// Tensor name fragment that marks the router of a mixture of experts.
const ROUTER_TENSOR_MARKER: &str = "ffn_gate_inp";

/// The result of reading an integer metadata value.
enum IntRead {
    /// The key is not there.
    Missing,
    /// The key holds an integer this build can use.
    Value(u32),
    /// The key holds something that is not a usable integer.
    Malformed,
}

/// Reads an integer metadata value, whatever integer type it is stored as.
fn read_int(md: &Metadata, key: &str) -> IntRead {
    match md.get(key) {
        None => IntRead::Missing,
        Some(Value::U8(v)) => IntRead::Value(*v as u32),
        Some(Value::U16(v)) => IntRead::Value(*v as u32),
        Some(Value::U32(v)) => IntRead::Value(*v),
        Some(Value::U64(v)) => {
            if *v <= u32::MAX as u64 {
                IntRead::Value(*v as u32)
            } else {
                IntRead::Malformed
            }
        }
        Some(Value::I8(v)) => {
            if *v >= 0 {
                IntRead::Value(*v as u32)
            } else {
                IntRead::Malformed
            }
        }
        Some(Value::I16(v)) => {
            if *v >= 0 {
                IntRead::Value(*v as u32)
            } else {
                IntRead::Malformed
            }
        }
        Some(Value::I32(v)) => {
            if *v >= 0 {
                IntRead::Value(*v as u32)
            } else {
                IntRead::Malformed
            }
        }
        Some(Value::I64(v)) => {
            if *v >= 0 && *v <= u32::MAX as i64 {
                IntRead::Value(*v as u32)
            } else {
                IntRead::Malformed
            }
        }
        Some(_) => IntRead::Malformed,
    }
}

/// Reads an integer metadata value, noting when the key is malformed.
fn read_count(md: &Metadata, key: &str, notes: &mut Vec<String>) -> Option<u32> {
    match read_int(md, key) {
        IntRead::Missing => None,
        IntRead::Value(v) => Some(v),
        IntRead::Malformed => {
            notes.push(format!("the metadata key {key} is not a usable integer"));
            None
        }
    }
}

/// The architecture named by the metadata.
fn read_architecture(md: &Metadata, notes: &mut Vec<String>) -> Option<String> {
    match md.get("general.architecture") {
        None => {
            notes.push("the metadata has no general.architecture key".to_owned());
            None
        }
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                notes.push("general.architecture is empty".to_owned());
                None
            } else {
                Some(trimmed.to_owned())
            }
        }
        Some(_) => {
            notes.push("general.architecture is not a string".to_owned());
            None
        }
    }
}

/// The tensor names that show expert tensors, and what they say.
struct ExpertEvidence {
    /// An expert tensor is present.
    present: bool,
    /// The number of experts the expert tensor shapes say.
    count_from_tensors: Option<u32>,
    /// How many layers carry experts.
    blocks: Option<u32>,
    /// The expert tensors are shaped for more than one number of experts, so
    /// the count could not be settled from the shapes.
    shapes_disagree: bool,
}

/// Reads the expert evidence out of the tensor names.
fn read_expert_tensors(tensors: &[TensorInfo]) -> ExpertEvidence {
    let mut present = false;
    let mut counts: BTreeMap<u32, usize> = BTreeMap::new();
    let mut blocks: Vec<u32> = Vec::new();

    for t in tensors {
        let is_expert = EXPERT_TENSOR_MARKERS.iter().any(|m| t.name.contains(m));
        if !is_expert {
            continue;
        }
        present = true;
        if let Some(dims) = t.dims.last() {
            if *dims > 0 && *dims <= u32::MAX as u64 {
                *counts.entry(*dims as u32).or_insert(0) += 1;
            }
        }
        if let Some(block) = block_index(&t.name) {
            if !blocks.contains(&block) {
                blocks.push(block);
            }
        }
    }

    // The expert tensors must agree; a single number is only reported when
    // they all say the same one.
    let count_from_tensors = match counts.len() {
        0 => None,
        1 => counts.keys().next().copied(),
        _ => None,
    };

    ExpertEvidence {
        present,
        count_from_tensors,
        blocks: if blocks.is_empty() {
            None
        } else {
            Some(blocks.len() as u32)
        },
        shapes_disagree: counts.len() > 1,
    }
}

/// The block index of a tensor name such as `blk.12.ffn_gate_exps.weight`.
fn block_index(name: &str) -> Option<u32> {
    let mut parts = name.split('.');
    if parts.next()? != "blk" {
        return None;
    }
    parts.next()?.parse::<u32>().ok()
}

/// The role of a tensor: the part of its name that says what it does.
fn tensor_role(name: &str) -> &str {
    let mut parts = name.split('.');
    if parts.next() == Some("blk") {
        parts.next();
        if let Some(role) = parts.next() {
            return role;
        }
    }
    name.split('.').next().unwrap_or(name)
}

/// What the tensor names say about the blocks of the model.
struct BlockEvidence {
    /// Layers that carry something other than attention.
    other_blocks: u32,
    /// Layers that carry attention and nothing else.
    attention_blocks: u32,
    /// The other kind of block, as the tensor names name it.
    other_block_kind: Option<String>,
    /// Whether any attention tensor is present at all.
    has_attention: bool,
}

/// Reads the block layout out of the tensor names.
fn read_block_tensors(tensors: &[TensorInfo]) -> BlockEvidence {
    let mut other: Vec<u32> = Vec::new();
    let mut attention: Vec<u32> = Vec::new();
    let mut has_attention = false;
    let mut kind: Option<String> = None;

    for t in tensors {
        let role = tensor_role(&t.name);
        let is_other = NON_ATTENTION_TENSOR_PREFIXES
            .iter()
            .any(|p| role.starts_with(p));
        let is_attention = role.starts_with("attn");
        if is_attention {
            has_attention = true;
        }
        if !is_other && !is_attention {
            continue;
        }
        let block = match block_index(&t.name) {
            Some(b) => b,
            None => continue,
        };
        if is_other {
            if !other.contains(&block) {
                other.push(block);
            }
            if kind.is_none() {
                let prefix = NON_ATTENTION_TENSOR_PREFIXES
                    .iter()
                    .find(|p| role.starts_with(*p))
                    .copied()
                    .unwrap_or("other");
                kind = Some(prefix.to_owned());
            }
        } else if !other.contains(&block) && !attention.contains(&block) {
            attention.push(block);
        }
    }

    // A layer that carries both kinds counts as the other kind.
    let attention_blocks = attention.iter().filter(|b| !other.contains(b)).count() as u32;

    BlockEvidence {
        other_blocks: other.len() as u32,
        attention_blocks,
        other_block_kind: kind,
        has_attention,
    }
}

/// The metadata key families the architecture uses.
fn read_families(md: &Metadata, arch: &str) -> Vec<String> {
    let prefix = format!("{arch}.");
    let mut families: Vec<String> = Vec::new();
    for key in md.keys() {
        let rest = match key.strip_prefix(prefix.as_str()) {
            Some(r) => r,
            None => continue,
        };
        let family = rest.split('.').next().unwrap_or(rest);
        if family.is_empty() {
            continue;
        }
        if !families.iter().any(|f| f == family) {
            families.push(family.to_owned());
        }
    }
    families
}

/// Whether the metadata names attention blocks for this architecture.
fn has_attention_metadata(md: &Metadata, arch: &str) -> bool {
    let prefix = format!("{arch}.attention.");
    md.keys().any(|k| k.starts_with(prefix.as_str()))
}

/// The per-layer recurrent flags a model may carry, if it carries them.
fn read_recurrent_layers(md: &Metadata, arch: &str) -> Option<Vec<bool>> {
    let key = format!("{arch}.attention.recurrent_layers");
    let array = match md.get(key.as_str()) {
        Some(Value::Array(items)) => items,
        _ => return None,
    };
    let mut flags = Vec::with_capacity(array.len());
    for item in array {
        match item {
            Value::Bool(b) => flags.push(*b),
            _ => return None,
        }
    }
    Some(flags)
}

/// The quantisation that covers most of the weights, and its share.
fn read_dominant_quantisation(tensors: &[TensorInfo]) -> (Option<String>, Option<f64>) {
    let mut by_type: BTreeMap<u32, u64> = BTreeMap::new();
    let mut total: u64 = 0;
    for t in tensors {
        let elements = t.dims.iter().copied().product::<u64>();
        total = total.saturating_add(elements);
        *by_type.entry(t.ggml_type).or_insert(0) = by_type
            .get(&t.ggml_type)
            .copied()
            .unwrap_or(0)
            .saturating_add(elements);
    }
    if total == 0 {
        return (None, None);
    }
    let best = by_type.into_iter().max_by_key(|(_, elements)| *elements);
    match best {
        None => (None, None),
        Some((id, elements)) => {
            let share = elements as f64 / total as f64;
            (Some(ggml_type_name(id)), Some(share))
        }
    }
}

/// The name of a ggml tensor type.
///
/// The types this build decodes are named by the quantisation crate, so a type
/// it learns tomorrow is named there and nowhere else. The other types of ggml
/// are named here, because a refusal that says `IQ4_NL` tells the reader what
/// the file holds and a refusal that says `ggml type 20` does not.
///
/// The ids are the ids of `enum ggml_type` itself and are never guessed: a
/// name that belongs to another id tells the reader a type the file does not
/// hold. An id with no name here is reported as it is, which is true even when
/// it is less pretty.
fn ggml_type_name(id: u32) -> String {
    if let Ok(ty) = GgmlType::from_id(id) {
        return match ty {
            GgmlType::F32 => "F32".to_owned(),
            GgmlType::F16 => "F16".to_owned(),
            GgmlType::Q4_0 => "Q4_0".to_owned(),
            GgmlType::Q4_1 => "Q4_1".to_owned(),
            GgmlType::Q5_0 => "Q5_0".to_owned(),
            GgmlType::Q5_1 => "Q5_1".to_owned(),
            GgmlType::Q8_0 => "Q8_0".to_owned(),
            GgmlType::Q2K => "Q2_K".to_owned(),
            GgmlType::Q3K => "Q3_K".to_owned(),
            GgmlType::Q4K => "Q4_K".to_owned(),
            GgmlType::Q5K => "Q5_K".to_owned(),
            GgmlType::Q6K => "Q6_K".to_owned(),
            GgmlType::Iq4Nl => "IQ4_NL".to_owned(),
            GgmlType::Iq4Xs => "IQ4_XS".to_owned(),
            GgmlType::Bf16 => "BF16".to_owned(),
        };
    }
    match id {
        0 => "F32".to_owned(),
        1 => "F16".to_owned(),
        2 => "Q4_0".to_owned(),
        3 => "Q4_1".to_owned(),
        6 => "Q5_0".to_owned(),
        7 => "Q5_1".to_owned(),
        8 => "Q8_0".to_owned(),
        9 => "Q8_1".to_owned(),
        10 => "Q2_K".to_owned(),
        11 => "Q3_K".to_owned(),
        12 => "Q4_K".to_owned(),
        13 => "Q5_K".to_owned(),
        14 => "Q6_K".to_owned(),
        15 => "Q8_K".to_owned(),
        16 => "IQ2_XXS".to_owned(),
        17 => "IQ2_XS".to_owned(),
        18 => "IQ3_XXS".to_owned(),
        19 => "IQ1_S".to_owned(),
        20 => "IQ4_NL".to_owned(),
        21 => "IQ3_S".to_owned(),
        22 => "IQ2_S".to_owned(),
        23 => "IQ4_XS".to_owned(),
        // The integers and the double of ggml sit between the quantisations of
        // the first block and the two that came after them.
        24 => "I8".to_owned(),
        25 => "I16".to_owned(),
        26 => "I32".to_owned(),
        27 => "I64".to_owned(),
        28 => "F64".to_owned(),
        29 => "IQ1_M".to_owned(),
        30 => "BF16".to_owned(),
        34 => "TQ1_0".to_owned(),
        35 => "TQ2_0".to_owned(),
        39 => "MXFP4".to_owned(),
        40 => "NVFP4".to_owned(),
        other => format!("ggml type {other}"),
    }
}

/// The tensor types of a file this build cannot decode, as one phrase.
///
/// A model is mapped tensor by tensor before anything is planned, so one type
/// this build does not know stops the load. The detector says which type it is
/// here instead of leaving the load to fail later with an id nobody can read.
fn undecodable_types(tensors: &[TensorInfo]) -> Option<String> {
    let mut ids: Vec<u32> = tensors
        .iter()
        .map(|tensor| tensor.ggml_type)
        .filter(|id| GgmlType::from_id(*id).is_err())
        .collect();
    ids.sort_unstable();
    ids.dedup();
    if ids.is_empty() {
        return None;
    }
    Some(
        ids.iter()
            .map(|id| ggml_type_name(*id))
            .collect::<Vec<String>>()
            .join(", "),
    )
}

/// What this build decodes, as one phrase.
///
/// The list is read from the quantisation crate itself, so teaching the build
/// a new type is a change there and nowhere else.
fn decodable_label() -> String {
    let mut names: Vec<String> = Vec::new();
    for id in 0..64u32 {
        if GgmlType::from_id(id).is_ok() {
            names.push(ggml_type_name(id));
        }
    }
    match names.split_last() {
        None => "nothing".to_owned(),
        Some((last, head)) if head.is_empty() => last.clone(),
        Some((last, head)) => format!("{} and {last}", head.join(", ")),
    }
}

/// The whole detection.
fn detect_inner(md: &Metadata, tensors: Option<&[TensorInfo]>) -> Detection {
    let mut notes: Vec<String> = Vec::new();
    let mut contradictions: Vec<Contradiction> = Vec::new();

    let architecture = read_architecture(md, &mut notes);

    // The facts that hang off the architecture.
    let mut facts = ModelFacts::default();
    if let Some(arch) = architecture.as_deref() {
        let key = |suffix: &str| format!("{arch}.{suffix}");
        facts.layer_count = read_count(md, &key("block_count"), &mut notes);
        facts.embedding_length = read_count(md, &key("embedding_length"), &mut notes);
        facts.feed_forward_length = read_count(md, &key("feed_forward_length"), &mut notes);
        facts.head_count = read_count(md, &key("attention.head_count"), &mut notes);
        facts.head_count_kv = read_count(md, &key("attention.head_count_kv"), &mut notes);
        facts.key_length = read_count(md, &key("attention.key_length"), &mut notes);
        facts.value_length = read_count(md, &key("attention.value_length"), &mut notes);
        facts.vocab_size = read_count(md, &key("vocab_size"), &mut notes);
    }

    let expert_evidence = match tensors {
        Some(list) => read_expert_tensors(list),
        None => ExpertEvidence {
            present: false,
            count_from_tensors: None,
            blocks: None,
            shapes_disagree: false,
        },
    };
    let block_evidence = match tensors {
        Some(list) => read_block_tensors(list),
        None => BlockEvidence {
            other_blocks: 0,
            attention_blocks: 0,
            other_block_kind: None,
            has_attention: false,
        },
    };

    if let Some(list) = tensors {
        facts.tensor_count = list.len();
        let (dominant, share) = read_dominant_quantisation(list);
        facts.dominant_quantisation = dominant;
        facts.dominant_quantisation_share = share;
        if facts.vocab_size.is_none() {
            facts.vocab_size = list
                .iter()
                .find(|t| t.name == "token_embd.weight")
                .and_then(|t| t.dims.get(1).copied())
                .filter(|v| *v > 0 && *v <= u32::MAX as u64)
                .map(|v| v as u32);
        }
    }
    facts.expert_blocks = expert_evidence.blocks;
    if expert_evidence.shapes_disagree {
        notes.push(
            "the expert tensors are shaped for more than one number of experts, so the count \
             could not be settled from the tensor shapes"
                .to_owned(),
        );
    }

    // The expert metadata keys.
    let (meta_expert_count, meta_experts_used) = match architecture.as_deref() {
        Some(arch) => {
            let key = |suffix: &str| format!("{arch}.{suffix}");
            (
                read_count(md, &key("expert_count"), &mut notes),
                read_count(md, &key("expert_used_count"), &mut notes),
            )
        }
        None => (None, None),
    };
    let meta_names_experts = match architecture.as_deref() {
        Some(arch) => {
            let key = |suffix: &str| format!("{arch}.{suffix}");
            md.get(key("expert_count").as_str()).is_some()
                || md.get(key("expert_used_count").as_str()).is_some()
        }
        None => false,
    };
    let router_present = tensors
        .map(|list| list.iter().any(|t| t.name.contains(ROUTER_TENSOR_MARKER)))
        .unwrap_or(false);
    let tensors_name_experts = expert_evidence.present || router_present;

    // Does the metadata agree with the tensor names about the experts?
    //
    // The architecture-scoped metadata can only be read when the architecture
    // is known.  Without it there is nothing to compare against, so no
    // contradiction is claimed.
    match (tensors, architecture.as_deref()) {
        (Some(_list), Some(_arch)) => {
            if meta_names_experts && !tensors_name_experts {
                contradictions.push(Contradiction {
                    subject: "mixture of experts".to_owned(),
                    metadata: "the metadata describes a mixture-of-experts model".to_owned(),
                    tensors: "the file holds no expert tensors".to_owned(),
                });
            } else if !meta_names_experts && tensors_name_experts {
                contradictions.push(Contradiction {
                    subject: "mixture of experts".to_owned(),
                    metadata: "the metadata names no expert_count or expert_used_count key"
                        .to_owned(),
                    tensors: "the tensor names show expert tensors such as ffn_gate_exps"
                        .to_owned(),
                });
            } else if meta_names_experts && tensors_name_experts {
                if let (Some(meta), Some(from_tensors)) =
                    (meta_expert_count, expert_evidence.count_from_tensors)
                {
                    if meta != from_tensors {
                        contradictions.push(Contradiction {
                            subject: "expert count".to_owned(),
                            metadata: format!("the metadata says {meta} experts"),
                            tensors: format!(
                                "the expert tensors are shaped for {from_tensors} experts"
                            ),
                        });
                    }
                }
            }
        }
        (Some(_list), None) => notes.push(
            "the architecture is unknown, so the architecture-scoped metadata could not be \
             compared with the tensor names"
                .to_owned(),
        ),
        (None, _) => {}
    }

    // The block layout.
    let families = match architecture.as_deref() {
        Some(arch) => read_families(md, arch),
        None => Vec::new(),
    };
    let meta_family = families
        .iter()
        .find(|f| NON_ATTENTION_FAMILIES.contains(&f.as_str()))
        .cloned();
    let attention_metadata = match architecture.as_deref() {
        Some(arch) => has_attention_metadata(md, arch),
        None => false,
    };
    let recurrent_layers = match architecture.as_deref() {
        Some(arch) => read_recurrent_layers(md, arch),
        None => None,
    };
    let has_attention = attention_metadata || block_evidence.has_attention;

    // A hybrid is only reported when the evidence is unambiguous: either the
    // metadata names a non-attention block family beside attention, or the
    // tensor names show some layers with a non-attention block and other
    // layers with attention only.
    let hybrid_by_metadata = meta_family.is_some() && has_attention;
    let hybrid_by_tensors = block_evidence.other_blocks > 0 && block_evidence.attention_blocks > 0;
    let is_hybrid = hybrid_by_metadata || hybrid_by_tensors;

    let (attention_blocks, other_blocks) = match recurrent_layers {
        Some(flags) => {
            let other = flags.iter().filter(|f| **f).count() as u32;
            let attention = flags.iter().filter(|f| !**f).count() as u32;
            (Some(attention), Some(other))
        }
        None => {
            if is_hybrid {
                (
                    Some(block_evidence.attention_blocks),
                    Some(block_evidence.other_blocks),
                )
            } else {
                (None, None)
            }
        }
    };

    // The expert counts: the metadata first, the tensor shapes second.
    let expert_count = meta_expert_count.or(expert_evidence.count_from_tensors);
    let experts_used = meta_experts_used;
    let expert_counts = ExpertCounts {
        expert_count,
        experts_used,
    };

    // The kind.
    let kind = if !contradictions.is_empty() {
        // The metadata and the tensor names disagree: do not pick a side.
        ModelKind::Unknown
    } else if is_hybrid {
        let other_block_kind = meta_family
            .clone()
            .or_else(|| block_evidence.other_block_kind.clone())
            .unwrap_or_else(|| "non-attention".to_owned());
        ModelKind::Hybrid {
            other_block_kind,
            attention_blocks,
            other_blocks,
            experts: if meta_names_experts || tensors_name_experts {
                Some(expert_counts)
            } else {
                None
            },
        }
    } else if meta_names_experts || tensors_name_experts {
        ModelKind::MixtureOfExperts {
            expert_count,
            experts_used,
        }
    } else if architecture.is_some() && has_attention {
        // "Dense" says that there are no experts, which is an absence.  That
        // absence can only be checked when the architecture is known, because
        // the expert keys live under the architecture namespace.
        ModelKind::Dense
    } else {
        ModelKind::Unknown
    };

    if matches!(kind, ModelKind::Unknown) && contradictions.is_empty() {
        notes.push(if architecture.is_some() {
            "the metadata names no attention keys and the tensor names show no attention \
             tensors, so the kind was not settled"
                .to_owned()
        } else {
            "the architecture could not be identified, so the kind was not settled".to_owned()
        });
    }

    let support = support_for(architecture.as_deref(), &kind, &contradictions);
    // An architecture this build runs is not enough: every tensor of a model is
    // mapped before anything is planned, so a single type this build cannot
    // decode stops the load. The refusal belongs here, where the type can be
    // named, and not in the middle of a load.
    let support = match (support, tensors) {
        (Support::Supported, Some(tensors)) => match undecodable_types(tensors) {
            Some(types) => Support::Unsupported {
                reason: format!(
                    "this is {} whose tensors use {}, which this build cannot decode; \
                     it decodes {}",
                    kind_phrase(&kind),
                    types,
                    decodable_label()
                ),
            },
            None => Support::Supported,
        },
        (support, _) => support,
    };

    Detection {
        architecture,
        kind,
        facts,
        support,
        contradictions,
        notes,
    }
}

/// Looks the architecture up in the support table.
fn support_for(
    architecture: Option<&str>,
    kind: &ModelKind,
    contradictions: &[Contradiction],
) -> Support {
    let label = supported_label();
    let architecture = match architecture {
        Some(a) => a,
        None => {
            let what = match kind {
                ModelKind::Unknown => {
                    "this is a model whose architecture could not be identified from the metadata"
                        .to_owned()
                }
                other => format!(
                    "this is {} whose architecture could not be identified from the metadata",
                    kind_phrase(other)
                ),
            };
            return Support::Unsupported {
                reason: format!("{what}; this build runs {label} only"),
            };
        }
    };

    let row = SUPPORT_TABLE
        .iter()
        .find(|r| r.architecture.eq_ignore_ascii_case(architecture));

    let kind_supported = match row {
        Some(row) => row.kinds.iter().any(|k| k.matches(kind)),
        None => false,
    };
    if kind_supported {
        return Support::Supported;
    }

    let what = if contradictions.is_empty() {
        format!(
            "this is {} with architecture {}",
            kind_phrase(kind),
            architecture
        )
    } else {
        let mut parts = Vec::with_capacity(contradictions.len());
        for c in contradictions {
            parts.push(format!("{}: {} but {}", c.subject, c.metadata, c.tensors));
        }
        format!(
            "the metadata and the tensor names disagree about the {}",
            parts.join("; ")
        )
    };

    Support::Unsupported {
        reason: format!("{what}; this build runs {label} only"),
    }
}

/// How to name what this build supports.
fn supported_label() -> String {
    let labels: Vec<&str> = SUPPORT_TABLE.iter().map(|r| r.label).collect();
    match labels.len() {
        0 => "nothing".to_owned(),
        1 => labels[0].to_owned(),
        _ => {
            let (last, head) = labels.split_last().unwrap_or((&"", &[]));
            format!("{} and {}", head.join(", "), last)
        }
    }
}

/// A phrase saying what kind of model this is.
fn kind_phrase(kind: &ModelKind) -> String {
    match kind {
        ModelKind::Dense => "a dense model".to_owned(),
        ModelKind::MixtureOfExperts {
            expert_count,
            experts_used,
        } => format!(
            "a mixture-of-experts model ({})",
            expert_phrase(*expert_count, *experts_used)
        ),
        ModelKind::Hybrid {
            other_block_kind,
            attention_blocks,
            other_blocks,
            experts,
        } => {
            let mut out = match (attention_blocks, other_blocks) {
                (Some(a), Some(o)) => format!(
                    "a hybrid model mixing {a} attention layers with {o} {other_block_kind} layers"
                ),
                _ => {
                    format!("a hybrid model mixing attention layers with {other_block_kind} layers")
                }
            };
            if let Some(e) = experts {
                out.push_str(&format!(
                    ", and a mixture-of-experts model ({})",
                    expert_phrase(e.expert_count, e.experts_used)
                ));
            }
            out
        }
        ModelKind::Unknown => "a model whose kind could not be settled".to_owned(),
    }
}

/// A phrase saying how many experts a model has.
///
/// A count that could not be read is said to be unreadable rather than filled
/// in, so a reader never takes a guess for a fact.
pub fn expert_phrase(count: Option<u32>, used: Option<u32>) -> String {
    match (count, used) {
        (Some(c), Some(u)) => format!("{c} experts, {u} used per token"),
        (Some(c), None) => format!("{c} experts, an unstated number used per token"),
        (None, Some(u)) => format!("an unstated number of experts, {u} used per token"),
        (None, None) => "the number of experts could not be read".to_owned(),
    }
}
