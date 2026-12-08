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
//! What this build can run is decided by the roles the tensors of a model
//! carry, and not by the name of its architecture.  A model is runnable
//! when its blocks are attention plus a feed-forward that is either dense or
//! a mixture of experts; a model that carries anything else is refused with
//! every component it carries that this build does not run, named one by
//! one, and with the structure that is short of what this build runs.
//!
//! The detector never guesses.  A value it cannot read is reported as
//! unknown rather than filled in, and a disagreement between the metadata and
//! the tensor names is reported as a contradiction rather than resolved
//! silently.  Nothing here needs a GPU or the network.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use gguf::{GgufFile, GgufModel, Metadata, TensorFault, TensorInfo, Value};
use quant::GgmlType;

use crate::behaviour::behaviour_problems;
use crate::rotary::{
    read_scaling, read_sections, rotary_for, sections_use_mrope, Rotary, RotaryConvention, Scaling,
};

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
    /// `<arch>.context_length`: the context the model was trained for.
    pub context_length: Option<u32>,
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
    /// This build cannot run the model.  The reason says what was detected,
    /// which components of it this build does not run, what is short of what
    /// this build runs, and what this build runs.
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

/// One component of a model that this build does not run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnsupportedComponent {
    /// The tensor role, as the file names it, e.g. `ssm_conv1d` or `hc_attn_up`.
    pub role: String,
    /// How many blocks carry it.
    pub blocks: usize,
    /// One tensor name that carries it, verbatim.
    pub example: String,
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
    /// The components of the model that this build does not run, sorted by
    /// role.  Empty when the model is supported.
    pub unsupported_components: Vec<UnsupportedComponent>,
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

    /// The components of the model that this build does not run.
    ///
    /// The list is sorted by role, so a reader of the refusal and a reader
    /// of this list see the same components in the same order.
    pub fn unsupported_components(&self) -> &[UnsupportedComponent] {
        &self.unsupported_components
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

    /// How many layers of the model keep a key and value cache.
    ///
    /// A hybrid model says which of its layers are attention layers, and only
    /// those keep a cache: the layers of another kind keep a state of their
    /// own.  Every layer of a dense or a mixture-of-experts model is an
    /// attention layer.  `None` when the count could not be read.
    pub fn attention_layers(&self) -> Option<u32> {
        match &self.kind {
            ModelKind::Hybrid {
                attention_blocks, ..
            } => *attention_blocks,
            ModelKind::Dense | ModelKind::MixtureOfExperts { .. } => self.facts.layer_count,
            ModelKind::Unknown => None,
        }
    }

    /// The bytes one token of key and value cache costs in this model.
    ///
    /// It is the attention layers, times the key and value heads, times the
    /// width of a key plus the width of a value, times the two bytes of a half.
    /// That is the arithmetic of the planner and of the engine, which keeps the
    /// cache in half precision and refuses a model whose key and value widths
    /// differ.  `None` when any of those numbers could not be read: a cost is
    /// never a guess.
    pub fn kv_bytes_per_token(&self) -> Option<u64> {
        let layers = u64::from(self.attention_layers()?);
        let heads = u64::from(self.facts.head_count_kv?);
        let keys = u64::from(self.facts.key_length?);
        let values = u64::from(self.facts.value_length?);
        Some(layers * heads * (keys + values) * KV_ELEMENT_BYTES)
    }
}

/// The bytes one element of the key and value cache takes.
///
/// The engine keeps the cache in half precision, so this is two.
pub const KV_ELEMENT_BYTES: u64 = 2;

/// Whether the vocabulary of a model holds the tokens that open and close a
/// thought.
///
/// A model whose vocabulary holds `<think>` and `</think>` spends tokens on
/// its reasoning before it answers, and those tokens count against the budget
/// of a reply.  `None` when the file carries no vocabulary: the file says
/// nothing about it, and nothing is assumed.
pub fn has_think_tokens(md: &Metadata) -> Option<bool> {
    let tokens = md.array("tokenizer.ggml.tokens").ok()?;
    let holds = |needle: &str| {
        tokens
            .iter()
            .any(|token| matches!(token, Value::String(text) if text == needle))
    };
    Some(holds("<think>") && holds("</think>"))
}

/// Detects what a parsed GGUF file holds.
///
/// The tensor list is read straight from the file header, so a model that
/// uses a tensor type this build cannot decode is still detected.
pub fn detect_file(file: &GgufFile) -> Detection {
    detect_inner(&file.metadata, Some(&file.tensors), &[])
}

/// Detects what a model opened for inference holds.
///
/// The tensor headers are read straight from every shard the model was opened
/// with, whatever the type of each tensor is, so a model that holds a
/// quantisation this build does not decode is still read, its roles are still
/// checked, and the refusal names the quantisation. The data of each tensor is
/// measured against the file it sits in, so a file that was cut short is said
/// so rather than called whole.
///
/// The role check is complete only when every shard of the model has been
/// read: a shard can carry a role the first shard does not, and a model whose
/// later shard holds one is not a model this build runs. `detect_path` reads
/// the first shard alone.
pub fn detect_model(model: &GgufModel) -> Detection {
    let infos: Vec<TensorInfo> = model.tensor_infos().into_iter().cloned().collect();
    let faults: Vec<String> = model
        .unreadable_tensors()
        .into_iter()
        .map(|(info, fault)| fault_clause(info, fault))
        .collect();
    detect_inner(model.metadata(), Some(&infos), &faults)
}

/// The clause that says why the data of one tensor cannot be read.
fn fault_clause(info: &TensorInfo, fault: TensorFault) -> String {
    match fault {
        TensorFault::Truncated {
            offset,
            len,
            file_len,
        } => format!(
            "the file ends before the tensor {} does: the tensor starts at byte {offset} and is \
             {len} bytes long, and the file holds {file_len} bytes",
            info.name
        ),
        TensorFault::NotBlockAligned { count, block } => format!(
            "the tensor {} holds {count} elements, which is not a multiple of the block of {block} \
             of its type, so its length cannot be said",
            info.name
        ),
    }
}

/// Detects what the model at `path` holds.
///
/// Only the header of the first shard is read, and it is read through a
/// read-only memory map: the weights are never loaded.  The role check is
/// therefore only complete when the model is a single shard: a later shard
/// can carry a role the first shard does not, and this cannot see it.
pub fn detect_path(path: &Path) -> Result<Detection, gguf::GgufError> {
    let shard = gguf::Shard::open(path)?;
    Ok(detect_file(&shard.file))
}

/// What a tensor role is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RoleGroup {
    /// A tensor of the whole model rather than of a block.
    Global,
    /// The attention of a block.
    Attention,
    /// The dense feed-forward of a block.
    DenseFeedForward,
    /// The mixture-of-experts feed-forward of a block.
    Experts,
    /// The mixer that collapses and scatters the parallel residual streams of
    /// a hyper-connection block.
    HyperConnection,
    /// The gated delta net that mixes tokens on a linear layer.
    LinearAttention,
    /// The indexer that picks the cells a sparse attention attends to.
    Indexer,
    /// The n-gram embedding one layer of a model may carry.
    Ple,
}

impl RoleGroup {
    /// The word the "what this build runs" clause uses for this group.
    ///
    /// The label is the only place the group is named in prose, so the
    /// clause and the table cannot drift apart: a test holds the two
    /// together.
    fn label(self) -> &'static str {
        match self {
            RoleGroup::Global => "global",
            RoleGroup::Attention => "attention",
            RoleGroup::DenseFeedForward => "dense",
            RoleGroup::Experts => "mixture-of-experts",
            RoleGroup::HyperConnection => "hyper-connection",
            RoleGroup::LinearAttention => "linear",
            RoleGroup::Indexer => "indexer",
            RoleGroup::Ple => "n-gram",
        }
    }
}

/// Every group of a block, which is what the clause has to name.
#[cfg(test)]
const BLOCK_GROUPS: &[RoleGroup] = &[
    RoleGroup::Attention,
    RoleGroup::DenseFeedForward,
    RoleGroup::Experts,
    RoleGroup::HyperConnection,
    RoleGroup::LinearAttention,
    RoleGroup::Indexer,
    RoleGroup::Ple,
];

/// One tensor role this build runs.
struct SupportedRole {
    /// The role, as a tensor names it: `attn_q`, `ffn_gate_exps`.
    role: &'static str,
    /// What the role is for.
    group: RoleGroup,
    /// Whether a block of this build must carry the role.
    ///
    /// A block needs its attention, and a feed-forward that is either dense
    /// or a mixture of experts.  The roles that are not required -- the
    /// query and key norms of an attention block, the shared expert of a
    /// mixture-of-experts block -- are run when the model carries them and
    /// are never asked for.
    required: bool,
}

/// The tensor roles this build runs.
///
/// This is the one table of roles in the crate.  The gate reads it, the
/// refusal names what a model carries that is not in it, and a reader who
/// wants to know what this build can run reads it here.  A role that is
/// not in this table is a component this build does not run, whatever the
/// architecture of the model calls it: `ssm_*` of a gated delta net, `hc_*`
/// of a hyper-connection, `indexer.*` of a sparse attention, a bias, and
/// every name this build has never heard of.
const SUPPORTED_ROLES: &[SupportedRole] = &[
    // The tensors of the whole model.
    SupportedRole {
        role: "token_embd",
        group: RoleGroup::Global,
        required: false,
    },
    SupportedRole {
        role: "output_norm",
        group: RoleGroup::Global,
        required: false,
    },
    SupportedRole {
        role: "output",
        group: RoleGroup::Global,
        required: false,
    },
    // The attention of a block.
    SupportedRole {
        role: "attn_norm",
        group: RoleGroup::Attention,
        required: true,
    },
    SupportedRole {
        role: "attn_q",
        group: RoleGroup::Attention,
        required: true,
    },
    SupportedRole {
        role: "attn_k",
        group: RoleGroup::Attention,
        required: true,
    },
    SupportedRole {
        role: "attn_v",
        group: RoleGroup::Attention,
        required: true,
    },
    SupportedRole {
        role: "attn_output",
        group: RoleGroup::Attention,
        required: true,
    },
    SupportedRole {
        role: "attn_q_norm",
        group: RoleGroup::Attention,
        required: false,
    },
    SupportedRole {
        role: "attn_k_norm",
        group: RoleGroup::Attention,
        required: false,
    },
    // The dense feed-forward of a block.
    SupportedRole {
        role: "ffn_norm",
        group: RoleGroup::DenseFeedForward,
        required: false,
    },
    SupportedRole {
        role: "ffn_gate",
        group: RoleGroup::DenseFeedForward,
        required: true,
    },
    SupportedRole {
        role: "ffn_up",
        group: RoleGroup::DenseFeedForward,
        required: true,
    },
    SupportedRole {
        role: "ffn_down",
        group: RoleGroup::DenseFeedForward,
        required: true,
    },
    // The mixture-of-experts feed-forward of a block.
    SupportedRole {
        role: "ffn_gate_inp",
        group: RoleGroup::Experts,
        required: true,
    },
    SupportedRole {
        role: "ffn_gate_exps",
        group: RoleGroup::Experts,
        required: true,
    },
    SupportedRole {
        role: "ffn_up_exps",
        group: RoleGroup::Experts,
        required: true,
    },
    SupportedRole {
        role: "ffn_down_exps",
        group: RoleGroup::Experts,
        required: true,
    },
    SupportedRole {
        role: "ffn_gate_inp_shexp",
        group: RoleGroup::Experts,
        required: false,
    },
    SupportedRole {
        role: "ffn_gate_shexp",
        group: RoleGroup::Experts,
        required: false,
    },
    SupportedRole {
        role: "ffn_up_shexp",
        group: RoleGroup::Experts,
        required: false,
    },
    SupportedRole {
        role: "ffn_down_shexp",
        group: RoleGroup::Experts,
        required: false,
    },
    // The hyper-connection mixers of a block, which stand in place of the layer
    // norms a classic block carries.
    SupportedRole {
        role: "hc_attn_norm",
        group: RoleGroup::HyperConnection,
        required: true,
    },
    SupportedRole {
        role: "hc_attn_up",
        group: RoleGroup::HyperConnection,
        required: true,
    },
    SupportedRole {
        role: "hc_attn_down_inject",
        group: RoleGroup::HyperConnection,
        required: true,
    },
    SupportedRole {
        role: "hc_ffn_norm",
        group: RoleGroup::HyperConnection,
        required: true,
    },
    SupportedRole {
        role: "hc_ffn_up",
        group: RoleGroup::HyperConnection,
        required: true,
    },
    SupportedRole {
        role: "hc_ffn_down_inject",
        group: RoleGroup::HyperConnection,
        required: true,
    },
    // The head mixer of a hyper-connection model, which is its output norm.
    SupportedRole {
        role: "output_hc_norm",
        group: RoleGroup::Global,
        required: false,
    },
    SupportedRole {
        role: "output_hc_down",
        group: RoleGroup::Global,
        required: false,
    },
    SupportedRole {
        role: "output_hc_up",
        group: RoleGroup::Global,
        required: false,
    },
    // The gated delta net of a linear layer.
    SupportedRole {
        role: "attn_qkv_gate",
        group: RoleGroup::LinearAttention,
        required: true,
    },
    SupportedRole {
        role: "ssm_beta_alpha",
        group: RoleGroup::LinearAttention,
        required: true,
    },
    SupportedRole {
        role: "ssm_conv1d",
        group: RoleGroup::LinearAttention,
        required: true,
    },
    SupportedRole {
        role: "ssm_out",
        group: RoleGroup::LinearAttention,
        required: true,
    },
    SupportedRole {
        role: "ssm_norm",
        group: RoleGroup::LinearAttention,
        required: true,
    },
    SupportedRole {
        role: "ssm_a",
        group: RoleGroup::LinearAttention,
        required: true,
    },
    SupportedRole {
        role: "ssm_dt",
        group: RoleGroup::LinearAttention,
        required: true,
    },
    // The indexer of a sparse attention layer.
    SupportedRole {
        role: "indexer.q_proj",
        group: RoleGroup::Indexer,
        required: true,
    },
    SupportedRole {
        role: "indexer.k_proj",
        group: RoleGroup::Indexer,
        required: true,
    },
    SupportedRole {
        role: "indexer.q_norm",
        group: RoleGroup::Indexer,
        required: true,
    },
    SupportedRole {
        role: "indexer.k_norm",
        group: RoleGroup::Indexer,
        required: true,
    },
    // The n-gram embedding of the one layer that carries it, and the table it
    // reads out of.
    SupportedRole {
        role: "ple_key",
        group: RoleGroup::Ple,
        required: true,
    },
    SupportedRole {
        role: "ple_value",
        group: RoleGroup::Ple,
        required: true,
    },
    SupportedRole {
        role: "ple_conv1d",
        group: RoleGroup::Ple,
        required: true,
    },
    SupportedRole {
        role: "ple_norm_key",
        group: RoleGroup::Ple,
        required: true,
    },
    SupportedRole {
        role: "ple_norm_query",
        group: RoleGroup::Ple,
        required: true,
    },
    SupportedRole {
        role: "ple_norm_conv",
        group: RoleGroup::Ple,
        required: true,
    },
    SupportedRole {
        role: "per_layer_token_embd",
        group: RoleGroup::Global,
        required: false,
    },
];

/// The roles whose tensor name does not end in `.weight`.
///
/// A gated delta net stores the decay of its heads and the bias of its time
/// step under names of their own, and both are tensors this build runs.
const BARE_ROLES: &[(&str, &str)] = &[("ssm_a", "ssm_a"), ("ssm_dt", "ssm_dt.bias")];

/// The roles every trunk block of a qwen4exp model carries, whatever mixes its
/// tokens.
const QWEN4EXP_BLOCK_ROLES: &[&str] = &[
    "hc_attn_norm",
    "hc_attn_up",
    "hc_attn_down_inject",
    "hc_ffn_norm",
    "hc_ffn_up",
    "hc_ffn_down_inject",
];

/// The roles of a qwen4exp block that mixes its tokens with a sparse attention.
const QWEN4EXP_FULL_ROLES: &[&str] = &[
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_q_norm",
    "attn_k_norm",
    "attn_output",
    "indexer.q_proj",
    "indexer.k_proj",
    "indexer.q_norm",
    "indexer.k_norm",
];

/// The roles of a qwen4exp block that mixes its tokens with a gated delta net.
const QWEN4EXP_LINEAR_ROLES: &[&str] = &[
    "attn_qkv_gate",
    "ssm_beta_alpha",
    "ssm_conv1d",
    "ssm_out",
    "ssm_norm",
    "ssm_a",
    "ssm_dt",
];

/// Whether an architecture is one this build runs through a path of its own.
fn is_qwen4exp(arch: Option<&str>) -> bool {
    arch == Some(crate::qwen4exp::ARCH)
}

/// How many blocks of the file a forward pass reads.
///
/// A qwen4exp file declares the blocks of its multi-token-prediction head as
/// blocks of the model, and a forward pass reads the trunk alone: the head is
/// speculative decoding, and a model that carries one is still a model this
/// build runs.
fn trunk_blocks(md: &Metadata, arch: Option<&str>, block_count: usize) -> usize {
    if !is_qwen4exp(arch) {
        return block_count;
    }
    let nextn = md
        .get(&format!("{}.nextn_predict_layers", crate::qwen4exp::ARCH))
        .and_then(count_value)
        .unwrap_or(0);
    block_count.saturating_sub(nextn)
}

/// How many blocks of the file a forward pass reads.
///
/// `usize::MAX` when the metadata does not say how many blocks the model has:
/// every block the file names is then a block of the trunk.
fn trunk_of(md: &Metadata, arch: Option<&str>) -> usize {
    match arch
        .and_then(|a| md.get(&format!("{a}.block_count")))
        .and_then(count_value)
    {
        Some(count) => trunk_blocks(md, arch, count),
        None => usize::MAX,
    }
}

/// The roles a block is short of, when the block is a qwen4exp one.
fn qwen4exp_missing(roles: Option<&BTreeSet<String>>) -> Vec<&'static str> {
    let has = |role: &str| roles.is_some_and(|set| set.contains(role));
    let mut missing: Vec<&'static str> = QWEN4EXP_BLOCK_ROLES
        .iter()
        .filter(|role| !has(role))
        .copied()
        .collect();
    let full = QWEN4EXP_FULL_ROLES.iter().all(|role| has(role));
    let linear = QWEN4EXP_LINEAR_ROLES.iter().all(|role| has(role));
    if !full && !linear {
        // A block that mixes its tokens neither way is short of both: say so
        // with the roles of one of them, and not with forty names.
        missing.extend(
            QWEN4EXP_LINEAR_ROLES
                .iter()
                .filter(|role| !has(role))
                .copied(),
        );
    }
    missing
}

/// What this build runs, as one clause.
///
/// The clause is the one place the build says what it runs, so a reader
/// cannot read two different stories from two places.  Its words are the
/// labels of the block groups of [`SUPPORTED_ROLES`], and a test holds the
/// two together: a group this build gains makes the test fail until the
/// clause names it.
const RUNS_CLAUSE: &str =
    "models whose blocks are attention plus a dense or a mixture-of-experts feed-forward, and \
     qwen4exp blocks whose hyper-connection mixers feed a mixture-of-experts feed-forward and \
     whose token mixer is attention or linear, with an indexer on the attention layers and an \
     n-gram embedding on the layer that carries one";

/// What this build does to the queries and keys of such a model, as one clause.
const ROTARY_CLAUSE: &str =
    "it rotates their queries and keys with the normal, the NeoX or the interleaved multi-modal \
     convention, the last for text tokens alone, and scales the rotation linearly at most";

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

/// The count a metadata value holds, whatever integer type it is stored as.
///
/// A value that is not an integer, or one that does not fit, is no count at
/// all: the caller is told nothing rather than told a wrong number.
fn count_value(value: &Value) -> Option<usize> {
    match value {
        Value::U8(v) => Some(usize::from(*v)),
        Value::U16(v) => Some(usize::from(*v)),
        Value::U32(v) => Some(*v as usize),
        Value::U64(v) => usize::try_from(*v).ok(),
        Value::I8(v) => usize::try_from(*v).ok(),
        Value::I16(v) => usize::try_from(*v).ok(),
        Value::I32(v) => usize::try_from(*v).ok(),
        Value::I64(v) => usize::try_from(*v).ok(),
        _ => None,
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

/// The role segment of a tensor name: the part of its name that says what it
/// does, taken from the name of a block tensor.
fn tensor_role_segment(name: &str) -> &str {
    let mut parts = name.split('.');
    if parts.next() == Some("blk") {
        parts.next();
        if let Some(role) = parts.next() {
            return role;
        }
    }
    name.split('.').next().unwrap_or(name)
}

/// What a tensor is to this build.
enum TensorComponent {
    /// A role this build runs.
    Supported(String),
    /// A component this build does not run, named as the file names it.
    Unsupported(String),
}

/// The group of a role, when this build runs it.
fn role_group(role: &str) -> Option<RoleGroup> {
    SUPPORTED_ROLES
        .iter()
        .find(|r| r.role == role)
        .map(|r| r.group)
}

/// Whether a role belongs to the shape of a qwen4exp block.
///
/// These roles are in the table because a qwen4exp model needs them, and this
/// build runs them in a model of that architecture alone: a file of another
/// architecture that carries `hc_attn_up` or `per_layer_token_embd` is not a
/// model this build knows how to run, and saying that it is would be a refusal
/// that never comes.
fn is_qwen4exp_role(role: &str, group: RoleGroup) -> bool {
    matches!(
        group,
        RoleGroup::HyperConnection
            | RoleGroup::LinearAttention
            | RoleGroup::Indexer
            | RoleGroup::Ple
    ) || matches!(
        role,
        "output_hc_norm" | "output_hc_down" | "output_hc_up" | "per_layer_token_embd"
    )
}

/// The role of a tensor, and whether this build runs it.
///
/// A block tensor is named `blk.<i>.<role>.weight` and a global tensor is
/// named `<role>.weight`; the role is the part in between.  A name that does
/// not have that shape -- a bias, a name with two parts in it, a name this
/// build has never heard of -- keeps the whole of itself as its role, and
/// such a role is not one this build runs.
///
/// `qwen4exp` says whether the file is a model of that architecture: the roles
/// of a qwen4exp block are run in a model of that architecture alone.
fn tensor_component(name: &str, qwen4exp: bool) -> TensorComponent {
    let mut parts = name.split('.');
    if parts.next() == Some("blk") {
        let index = parts.next().and_then(|i| i.parse::<u32>().ok());
        let rest: Vec<&str> = parts.collect();
        if index.is_some() && !rest.is_empty() {
            let rest = rest.join(".");
            // A role is named by its tensor: `<role>.weight` for almost all of
            // them, and the two names of [`BARE_ROLES`] for the ones a gated
            // delta net stores under a name of their own.
            let role = match rest.strip_suffix(".weight") {
                Some(role) => role,
                None => match BARE_ROLES.iter().find(|(_, bare)| *bare == rest) {
                    Some((role, _)) => *role,
                    None => return TensorComponent::Unsupported(rest),
                },
            };
            let runs = matches!(role_group(role), Some(group)
                if group != RoleGroup::Global
                    && (qwen4exp || !is_qwen4exp_role(role, group)));
            return if runs {
                TensorComponent::Supported(role.to_owned())
            } else {
                TensorComponent::Unsupported(role.to_owned())
            };
        }
        return TensorComponent::Unsupported(name.to_owned());
    }
    let role = name.strip_suffix(".weight").unwrap_or(name);
    let runs = name.ends_with(".weight")
        && role_group(role) == Some(RoleGroup::Global)
        && (qwen4exp || !is_qwen4exp_role(role, RoleGroup::Global));
    if runs {
        TensorComponent::Supported(role.to_owned())
    } else {
        TensorComponent::Unsupported(role.to_owned())
    }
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
///
/// Only the blocks of the trunk are counted: the blocks of a prediction head
/// are not blocks a forward pass reads, and counting them would report a
/// number of attention layers the model does not have.
fn read_block_tensors(tensors: &[TensorInfo], trunk: usize) -> BlockEvidence {
    let mut other: Vec<u32> = Vec::new();
    let mut attention: Vec<u32> = Vec::new();
    let mut has_attention = false;
    let mut kind: Option<String> = None;

    for t in tensors {
        let role = tensor_role_segment(&t.name);
        let is_other = NON_ATTENTION_TENSOR_PREFIXES
            .iter()
            .any(|p| role.starts_with(p));
        // A gated delta net names its merged projection `attn_qkv_gate`, and
        // the role table is what says that this is a linear layer and not an
        // attention one.
        let is_attention =
            role.starts_with("attn") && role_group(role) != Some(RoleGroup::LinearAttention);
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
        if (block as usize) >= trunk {
            continue;
        }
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
            GgmlType::Iq3Xxs => "IQ3_XXS".to_owned(),
            GgmlType::Iq3S => "IQ3_S".to_owned(),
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
        Some((last, [])) => last.clone(),
        Some((last, head)) => format!("{} and {last}", head.join(", ")),
    }
}

/// The whole detection.
///
/// `faults` are the tensors whose data the file cannot hold, as clauses: the
/// detection of a file read through a model says them, and the detection of a
/// header read on its own has none to say.
fn detect_inner(md: &Metadata, tensors: Option<&[TensorInfo]>, faults: &[String]) -> Detection {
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
        facts.context_length = read_count(md, &key("context_length"), &mut notes);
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
    let trunk = trunk_of(md, architecture.as_deref());
    let block_evidence = match tensors {
        Some(list) => read_block_tensors(list, trunk),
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
        Some(arch) => read_recurrent_layers(md, arch).map(|mut flags| {
            // The flags of a prediction head are not the flags of a layer a
            // forward pass reads.  The flags of any other architecture are
            // left as the file states them: the flags say how many layers
            // there are, and the metadata of a block count is not a reason to
            // cut them short.
            if is_qwen4exp(architecture.as_deref()) {
                flags.truncate(trunk);
            }
            flags
        }),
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

    // The gate: the roles the tensors carry, and the structure of the
    // blocks.  An architecture this build runs is not enough, and an
    // architecture this build does not name is not a reason to refuse one:
    // every tensor of a model is mapped before anything is planned, so a
    // single type this build cannot decode stops the load.  The refusal
    // belongs here, where the type can be named, and not in the middle of a
    // load.
    let gate = role_gate(md, architecture.as_deref(), tensors);
    let undecodable = tensors.and_then(undecodable_types);
    let support = support_for(
        architecture.as_deref(),
        &kind,
        &contradictions,
        &gate,
        undecodable.as_deref(),
        faults,
    );

    Detection {
        architecture,
        kind,
        facts,
        support,
        unsupported_components: gate.components,
        contradictions,
        notes,
    }
}

/// What the role gate found.
struct RoleGate {
    /// The components of the model this build does not run, sorted by role.
    components: Vec<UnsupportedComponent>,
    /// The problems of the model, in the order they were found: what its
    /// blocks are short of, and what this build cannot do with its rotary
    /// embedding.
    problems: Vec<String>,
}

/// The evidence one unsupported role carries.
struct ComponentEvidence {
    /// The blocks that carry the role.
    blocks: BTreeSet<u32>,
    /// One tensor name that carries it.
    example: String,
}

/// Checks the roles of the tensors of a model against the roles this build
/// runs.
///
/// The check is complete only when every shard of the model has been read: a
/// shard can carry a role the first shard does not, and a gate that saw only
/// the first shard would call such a model runnable.
fn role_gate(
    md: &Metadata,
    architecture: Option<&str>,
    tensors: Option<&[TensorInfo]>,
) -> RoleGate {
    let mut components: BTreeMap<String, ComponentEvidence> = BTreeMap::new();
    let mut block_roles: BTreeMap<u32, BTreeSet<String>> = BTreeMap::new();
    let mut problems: Vec<String> = Vec::new();

    // A block beyond the trunk is not a block a forward pass reads, so what it
    // carries is neither a role this build runs nor a reason to refuse it.
    let trunk = trunk_of(md, architecture);

    match tensors {
        Some(list) => {
            let qwen4exp = is_qwen4exp(architecture);
            for t in list {
                let block = block_index(&t.name);
                if block.is_some_and(|b| (b as usize) >= trunk) {
                    continue;
                }
                match tensor_component(&t.name, qwen4exp) {
                    TensorComponent::Supported(role) => {
                        if let Some(block) = block {
                            block_roles.entry(block).or_default().insert(role);
                        }
                    }
                    TensorComponent::Unsupported(role) => {
                        let evidence =
                            components.entry(role).or_insert_with(|| ComponentEvidence {
                                blocks: BTreeSet::new(),
                                example: t.name.clone(),
                            });
                        if let Some(block) = block {
                            evidence.blocks.insert(block);
                        }
                    }
                }
            }
        }
        None => problems.push(
            "the tensor list could not be read, so the roles of the model could not be checked"
                .to_owned(),
        ),
    }

    if let Some(arch) = architecture {
        // The metadata this build reads under the architecture namespace.
        let key = |suffix: &str| format!("{arch}.{suffix}");
        let block_count = required_count(md, &key("block_count"), &mut problems);
        required_count(md, &key("embedding_length"), &mut problems);
        required_count(md, &key("attention.head_count"), &mut problems);
        required_count(md, &key("attention.head_count_kv"), &mut problems);
        required_number(md, &key("attention.layer_norm_rms_epsilon"), &mut problems);

        // Every block the metadata says the model has must be a block this
        // build runs.  The blocks that are short of the same thing are said
        // together, so that a model of forty blocks does not print forty
        // clauses.
        if let Some(count) = block_count {
            let qwen4exp = is_qwen4exp(architecture);
            let mut short: Vec<(Vec<&str>, Vec<u32>)> = Vec::new();
            let mut without_feed_forward: Vec<u32> = Vec::new();
            // The blocks of a prediction head are not blocks a forward pass
            // reads, so they are not asked for anything.
            for index in 0..(count as usize).min(trunk) as u32 {
                let roles = block_roles.get(&index);
                // A qwen4exp block is short of the roles of its own shape; a
                // block of any other architecture is short of the attention
                // roles of a classic block.
                let missing: Vec<&str> = if qwen4exp {
                    qwen4exp_missing(roles)
                } else {
                    SUPPORTED_ROLES
                        .iter()
                        .filter(|r| r.group == RoleGroup::Attention && r.required)
                        .filter(|r| !roles.is_some_and(|s| s.contains(r.role)))
                        .map(|r| r.role)
                        .collect()
                };
                if !missing.is_empty() {
                    match short.iter_mut().find(|(set, _)| *set == missing) {
                        Some((_, blocks)) => blocks.push(index),
                        None => short.push((missing, vec![index])),
                    }
                }
                if !group_is_satisfied(roles, RoleGroup::DenseFeedForward)
                    && !group_is_satisfied(roles, RoleGroup::Experts)
                {
                    without_feed_forward.push(index);
                }
            }

            // The roles a qwen4exp block is short of are not all attention
            // roles, so the clause does not call them that.
            let group_word = if qwen4exp {
                "block"
            } else {
                RoleGroup::Attention.label()
            };
            for (missing, blocks) in short {
                let tensors = if missing.len() == 1 {
                    format!("the {group_word} tensor {}", missing[0])
                } else {
                    format!("the {group_word} tensors {}", missing.join(", "))
                };
                problems.push(block_clause(
                    &blocks,
                    &format!("is missing {tensors}"),
                    &format!("are missing {tensors}"),
                ));
            }
            if !without_feed_forward.is_empty() {
                problems.push(block_clause(
                    &without_feed_forward,
                    &format!(
                        "has no {} or {} feed-forward",
                        RoleGroup::DenseFeedForward.label(),
                        RoleGroup::Experts.label()
                    ),
                    &format!(
                        "have no {} or {} feed-forward",
                        RoleGroup::DenseFeedForward.label(),
                        RoleGroup::Experts.label()
                    ),
                ));
            }
        }
    }

    let components = components
        .into_iter()
        .map(|(role, evidence)| UnsupportedComponent {
            role,
            blocks: evidence.blocks.len(),
            example: evidence.example,
        })
        .collect();

    problems.extend(rotary_problems(md, architecture));
    if let Some(arch) = architecture {
        problems.extend(behaviour_problems(md, arch));
    }

    RoleGate {
        components,
        problems,
    }
}

/// The problems this build has with the rotary embedding of a model.
///
/// Which pairs of a head are rotated, and how, is decided by the architecture
/// and not by the tensors, so a model whose blocks are all implemented can
/// still be one this build cannot run: rotating it the wrong way would give
/// wrong tokens and no error.  The same is true of the scaling a model asks
/// for.  Everything this build cannot do is said here, by name.
fn rotary_problems(md: &Metadata, architecture: Option<&str>) -> Vec<String> {
    let mut problems: Vec<String> = Vec::new();
    let Some(arch) = architecture else {
        return problems;
    };

    let uses_mrope = match read_sections(md, arch) {
        Ok(None) => false,
        Ok(Some(sections)) => sections_use_mrope(&sections),
        Err(why) => {
            problems.push(why);
            false
        }
    };

    // IMROPE is implemented for a text token, and a qwen4exp file is a text
    // model: a text token carries the position of the sequence on the first
    // three axes and zero on the fourth, which is a rotation this build
    // follows section by section.
    let text_token = is_qwen4exp(architecture);

    match rotary_for(arch, uses_mrope) {
        Rotary::Fixed(convention) if convention.implemented() => {}
        Rotary::Fixed(convention) if text_token && convention.implemented_for_text() => {}
        Rotary::Fixed(RotaryConvention::None) => problems.push(format!(
            "the architecture {arch} applies no rotary embedding, and this build rotates the \
             queries and keys of every attention block"
        )),
        Rotary::Fixed(convention) => problems.push(format!(
            "the architecture {arch} rotates its queries and keys with {}, which this build does \
             not implement",
            convention.label()
        )),
        Rotary::UnknownArchitecture => problems.push(format!(
            "the rotary convention of the architecture {arch} is not one this build knows, so \
             this build cannot rotate its queries and keys the way the model does"
        )),
        Rotary::Undecidable { why } => problems.push(format!(
            "the rotary convention of the architecture {arch} cannot be settled: {why}"
        )),
    }

    if let Scaling::Unsupported(reason) = read_scaling(md, arch) {
        problems.push(reason);
    }

    problems
}

/// Whether a block carries every role its group requires.
fn group_is_satisfied(roles: Option<&BTreeSet<String>>, group: RoleGroup) -> bool {
    SUPPORTED_ROLES
        .iter()
        .filter(|r| r.group == group && r.required)
        .all(|r| roles.is_some_and(|s| s.contains(r.role)))
}

/// A clause naming the blocks that are short of something.
///
/// One block is named by its index.  Several are named by their number and
/// by the first of them, so that the reader is told how many there are and
/// can find the rest, without a model of forty blocks printing forty
/// clauses.
fn block_clause(blocks: &[u32], one: &str, many: &str) -> String {
    match blocks {
        [block] => format!("block {block} {one}"),
        many_blocks => format!(
            "{} blocks {many} ({})",
            many_blocks.len(),
            block_list(many_blocks)
        ),
    }
}

/// The blocks of a clause, named one by one up to a limit.
///
/// The number of the blocks that are left out is said, so that the reader
/// knows how many there are that the clause does not name.
fn block_list(blocks: &[u32]) -> String {
    const SHOWN: usize = 8;
    if blocks.len() <= SHOWN {
        return blocks
            .iter()
            .map(|b| b.to_string())
            .collect::<Vec<String>>()
            .join(", ");
    }
    let head: Vec<String> = blocks[..SHOWN].iter().map(|b| b.to_string()).collect();
    format!("{} and {} more", head.join(", "), blocks.len() - SHOWN)
}

/// Reads a metadata key that must hold a count, naming it when it does not.
fn required_count(md: &Metadata, key: &str, problems: &mut Vec<String>) -> Option<u32> {
    match read_int(md, key) {
        IntRead::Value(value) => Some(value),
        IntRead::Missing => {
            problems.push(format!("the metadata has no {key} key"));
            None
        }
        IntRead::Malformed => {
            problems.push(format!("the metadata key {key} is not a usable integer"));
            None
        }
    }
}

/// Reads a metadata key that must hold a number, naming it when it does not.
fn required_number(md: &Metadata, key: &str, problems: &mut Vec<String>) -> Option<f32> {
    match md.get(key) {
        None => {
            problems.push(format!("the metadata has no {key} key"));
            None
        }
        Some(Value::F32(value)) => Some(*value),
        Some(Value::F64(value)) => Some(*value as f32),
        Some(_) => {
            problems.push(format!("the metadata key {key} is not a number"));
            None
        }
    }
}

/// The components this build does not run, as one phrase.
fn component_phrase(components: &[UnsupportedComponent]) -> String {
    components
        .iter()
        .map(|c| {
            let blocks = if c.blocks == 1 {
                "1 block".to_owned()
            } else {
                format!("{} blocks", c.blocks)
            };
            format!("{} ({}, e.g. {})", c.role, blocks, c.example)
        })
        .collect::<Vec<String>>()
        .join(", ")
}

/// Decides whether this build can run a model, from the roles it carries.
///
/// The gate is the role table and not the name of the architecture: a model
/// is runnable when its tensors are the ones this build implements, whatever
/// the model calls itself.  A model that is refused is told what it is, what
/// of it this build does not run, what is short of what this build runs, and
/// what this build runs.
fn support_for(
    architecture: Option<&str>,
    kind: &ModelKind,
    contradictions: &[Contradiction],
    gate: &RoleGate,
    undecodable: Option<&str>,
    faults: &[String],
) -> Support {
    let refused = architecture.is_none()
        || undecodable.is_some()
        || !contradictions.is_empty()
        || !gate.components.is_empty()
        || !gate.problems.is_empty()
        || !faults.is_empty();
    if !refused {
        return Support::Supported;
    }

    let mut clauses: Vec<String> = Vec::new();
    if let Some(types) = undecodable {
        // The wording of this refusal is the one the build has always used
        // for a tensor type it cannot decode: the type stops the load
        // before anything else matters.
        clauses.push(format!(
            "this is {} whose tensors use {}, which this build cannot decode; it decodes {}",
            kind_phrase(kind),
            types,
            decodable_label()
        ));
    } else if architecture.is_none() {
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
        clauses.push(what);
    } else if !contradictions.is_empty() {
        let mut parts = Vec::with_capacity(contradictions.len());
        for c in contradictions {
            parts.push(format!("{}: {} but {}", c.subject, c.metadata, c.tensors));
        }
        clauses.push(format!(
            "the metadata and the tensor names disagree about the {}",
            parts.join("; ")
        ));
    } else if let Some(arch) = architecture {
        clauses.push(format!(
            "this is {} with architecture {}",
            kind_phrase(kind),
            arch
        ));
    }

    if !gate.components.is_empty() {
        clauses.push(format!(
            "this build does not run: {}",
            component_phrase(&gate.components)
        ));
    }
    clauses.extend(gate.problems.iter().cloned());
    clauses.extend(faults.iter().cloned());
    clauses.push(format!("it runs {RUNS_CLAUSE}"));
    clauses.push(ROTARY_CLAUSE.to_owned());

    Support::Unsupported {
        reason: clauses.join("; "),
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The clause that says what this build runs must name every kind of
    /// block the role table holds: the table says what the build runs, and
    /// the clause says the same thing to the reader, and the two cannot
    /// drift apart while this test holds them together.
    ///
    /// The global tensors are not named in the clause: the clause is about
    /// the blocks of a model.
    #[test]
    fn the_runs_clause_names_every_kind_of_block_this_build_runs() {
        for group in BLOCK_GROUPS {
            assert!(
                RUNS_CLAUSE.contains(group.label()),
                "the clause does not name the {} of a block: {RUNS_CLAUSE}",
                group.label()
            );
        }
    }

    /// A role is in the table once: two rows with the same role would make
    /// the gate depend on the order of the table.
    #[test]
    fn every_role_is_in_the_table_once() {
        let mut roles: Vec<&str> = SUPPORTED_ROLES.iter().map(|r| r.role).collect();
        roles.sort_unstable();
        let count = roles.len();
        roles.dedup();
        assert_eq!(roles.len(), count, "a role is in the table twice");
    }

    /// The clause that says what this build does to the queries and keys of a
    /// model names every convention this build implements, and none that it
    /// does not: a convention this build gains makes this test fail until the
    /// clause names it.
    #[test]
    fn the_rotary_clause_names_every_convention_this_build_implements() {
        for convention in [
            RotaryConvention::Norm,
            RotaryConvention::NeoX,
            RotaryConvention::ImRope,
            RotaryConvention::MRope,
            RotaryConvention::None,
        ] {
            let named = ROTARY_CLAUSE.contains(convention.label());
            assert_eq!(
                named,
                convention.implemented(),
                "the clause names {} ({named}) but the build implements it ({})",
                convention.label(),
                convention.implemented()
            );
        }
    }

    /// A convention this build implements for a text token alone has to be
    /// said to be for text: a clause that named it as implemented in general
    /// would tell a reader that this build rotates a multi-modal model, which
    /// it does not.
    #[test]
    fn a_convention_implemented_for_text_alone_is_said_to_be_for_text() {
        for convention in [
            RotaryConvention::Norm,
            RotaryConvention::NeoX,
            RotaryConvention::ImRope,
            RotaryConvention::MRope,
            RotaryConvention::None,
        ] {
            if convention.implemented_for_text() && !convention.implemented() {
                assert!(
                    ROTARY_CLAUSE.contains("text"),
                    "the clause names {} without saying it is for text tokens: {ROTARY_CLAUSE}",
                    convention.label()
                );
            }
        }
    }
}
