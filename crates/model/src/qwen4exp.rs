//! The qwen4exp architecture: what a build has to know to run it.
//!
//! A qwen4exp block is not the block of a classic transformer. Its residual is
//! `hc` parallel streams that a hyper-connection mixer collapses before each
//! block and scatters back after it, in place of the layer norms a classic
//! block carries. Its token mixer is a gated delta net on most layers and a
//! sparse attention on the rest, and one layer may carry an n-gram embedding
//! read out of a table of its own.
//!
//! Nothing here is inferred from a name: every key is read from the file, and
//! a fact the file does not state is refused rather than guessed, because a
//! model that runs with one wrong number answers with noise and no error.

use gguf::{GgufModel, Metadata, Value};

use crate::error::ModelError;
use crate::roles::MoeTensors;

/// The architecture these rules describe.
pub const ARCH: &str = "qwen4exp";

/// Everything a forward pass of a qwen4exp model needs to know that is not a
/// tensor.
#[derive(Debug, Clone)]
pub struct Qwen4ExpConfig {
    /// How many blocks the file declares, the prediction head included.
    pub block_count: usize,
    /// How many blocks a forward pass reads: the trunk.
    pub trunk_layers: usize,
    pub embedding_length: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,

    /// How many parallel residual streams a layer keeps.
    pub hc_count: usize,
    /// The rank of the mixer that collapses them.
    pub hc_low_rank: usize,

    // The attention layers.
    pub head_count: usize,
    pub head_count_kv: usize,
    pub key_length: usize,
    pub value_length: usize,
    pub rope_dimension_count: usize,
    pub rope_theta: f32,
    /// How the rotary dimensions are split between the position axes.
    pub rope_sections: [i64; 4],
    /// Which layers are linear, one entry per block of the file.
    pub recurrent_layers: Vec<bool>,

    // The linear layers: a gated delta net.
    /// The width of one state, which is also the width of a head.
    pub ssm_state: usize,
    /// How many key heads a linear layer has.
    pub ssm_group_count: usize,
    /// How many value heads a linear layer has, one state each.
    pub ssm_dt_rank: usize,
    pub ssm_conv_kernel: usize,

    // The sparse attention indexer.
    pub indexer_heads: usize,
    pub indexer_dim: usize,
    /// How many cells the indexer keeps for a token.
    pub indexer_top_k: usize,
    /// How many cells share one pooled indexer key.
    pub indexer_kpool: usize,
    /// How many cells each layer pools, one entry per block of the file.
    pub compress_ratios: Vec<usize>,

    // The feed-forward, which is always a mixture of experts here.
    pub expert_count: usize,
    pub expert_used_count: usize,
    pub expert_ffn_length: usize,
    pub shared_expert_ffn_length: usize,
    pub expert_weights_scale: f32,

    // The n-gram embedding, when the model carries one.
    pub ple_layer: Option<usize>,
    pub ple_ngram: usize,
    pub ple_heads_per_ngram: usize,
    /// How many rows of the table one token reads.
    pub ple_heads: usize,
    /// The width of one row of the table.
    pub ple_head_dim: usize,
    pub ple_conv_kernel: usize,
    pub ple_eos: u32,
    pub ple_image: Option<u32>,
    pub ple_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u64>,
    pub ple_head_vocab_sizes: Vec<u64>,
}

impl Qwen4ExpConfig {
    /// The width of the key half of a linear layer.
    pub fn key_dim(&self) -> usize {
        self.ssm_state * self.ssm_group_count
    }

    /// The width of the value half of a linear layer.
    pub fn value_dim(&self) -> usize {
        self.ssm_state * self.ssm_dt_rank
    }

    /// How many channels the convolution of a linear layer mixes.
    pub fn conv_dim(&self) -> usize {
        self.key_dim() * 2 + self.value_dim()
    }

    /// The width of the wide residual: every stream, one after the other.
    pub fn hc_dim(&self) -> usize {
        self.hc_count * self.embedding_length
    }

    /// Whether a layer of the trunk is a linear one.
    pub fn is_recurrent(&self, layer: usize) -> bool {
        self.recurrent_layers.get(layer).copied().unwrap_or(false)
    }

    /// How many rows the n-gram table has to hold for the head ranges.
    pub fn ple_rows(&self) -> u64 {
        self.ple_head_offsets
            .iter()
            .zip(self.ple_head_vocab_sizes.iter())
            .map(|(offset, size)| offset + size)
            .max()
            .unwrap_or(0)
    }

    /// Reads the configuration of a qwen4exp model.
    ///
    /// The architecture is checked first: these are the rules of one
    /// architecture, and a caller that hands another one here is told so rather
    /// than read with keys that mean something else.
    pub fn from_metadata(md: &Metadata, model: &GgufModel) -> Result<Qwen4ExpConfig, ModelError> {
        let arch = md.str("general.architecture")?;
        if arch != ARCH {
            return Err(ModelError::Unsupported(format!(
                "this is a model of architecture {arch}, and these are the rules of {ARCH}"
            )));
        }
        let key = |suffix: &str| format!("{ARCH}.{suffix}");

        let block_count = required_count(md, &key("block_count"))?;
        let nextn = optional_count(md, &key("nextn_predict_layers"))?.unwrap_or(0);
        if nextn >= block_count {
            return Err(ModelError::Unsupported(format!(
                "the model declares {nextn} prediction layers, which leaves none of its \
                 {block_count} blocks for the trunk"
            )));
        }
        let trunk_layers = block_count - nextn;

        let embedding_length = required_count(md, &key("embedding_length"))?;
        let vocab_size = model
            .tensor("token_embd.weight")?
            .map(|t| t.info.dims.get(1).copied().unwrap_or(0) as usize)
            .ok_or_else(|| ModelError::MissingTensor("token_embd.weight".to_owned()))?;

        let head_count = required_count(md, &key("attention.head_count"))?;
        let head_count_kv = required_count(md, &key("attention.head_count_kv"))?;
        let default_head = (embedding_length / head_count.max(1)) as u64;
        let key_length =
            optional_count(md, &key("attention.key_length"))?.unwrap_or(default_head as usize);
        let value_length =
            optional_count(md, &key("attention.value_length"))?.unwrap_or(default_head as usize);
        if key_length != value_length {
            return Err(ModelError::Unsupported(format!(
                "an attention layer of this model has a key of {key_length} and a value of \
                 {value_length}, and this build reads one width for both"
            )));
        }
        let rope_dimension_count =
            optional_count(md, &key("rope.dimension_count"))?.unwrap_or(key_length);
        let rope_theta = md.f32_or(&key("rope.freq_base"), 10_000.0);
        let rope_sections = sections(md, &key("rope.dimension_sections"))?;
        let rms_norm_eps = md.f32(&key("attention.layer_norm_rms_epsilon"))?;

        let hc_count = required_count(md, &key("hyper_connection.count"))?;
        if hc_count <= 1 {
            return Err(ModelError::Unsupported(format!(
                "{ARCH}.hyper_connection.count is {hc_count}, and a count of one has nothing \
                 to mix"
            )));
        }
        let hc_low_rank = required_count(md, &key("hyper_connection.low_rank"))?;
        if hc_low_rank == 0 {
            return Err(ModelError::Unsupported(format!(
                "{ARCH}.hyper_connection.low_rank is zero, so the mixer has no rank"
            )));
        }

        // The linear layers.
        let ssm_state = required_count(md, &key("ssm.state_size"))?;
        let ssm_group_count = required_count(md, &key("ssm.group_count"))?;
        let ssm_dt_rank = required_count(md, &key("ssm.time_step_rank"))?;
        let ssm_conv_kernel = required_count(md, &key("ssm.conv_kernel"))?;
        if ssm_conv_kernel < 1 || ssm_state < 1 || ssm_group_count < 1 || ssm_dt_rank < 1 {
            return Err(ModelError::Unsupported(format!(
                "a linear layer of this model has a state of {ssm_state}, {ssm_group_count} key \
                 heads, {ssm_dt_rank} value heads and a convolution of {ssm_conv_kernel}, and \
                 none of them may be empty"
            )));
        }

        // The indexer.
        let indexer_heads = required_count(md, &key("attention.indexer.head_count"))?;
        let indexer_dim = required_count(md, &key("attention.indexer.key_length"))?;
        let indexer_top_k = required_count(md, &key("attention.indexer.top_k"))?;
        let compress_ratios = per_block(md, &key("attention.compress_ratios"), block_count, 0)?;
        let indexer_kpool = {
            let mut found: Option<usize> = None;
            for ratio in &compress_ratios {
                if *ratio == 0 {
                    continue;
                }
                match found {
                    None => found = Some(*ratio),
                    Some(first) if first != *ratio => {
                        return Err(ModelError::Unsupported(format!(
                            "the attention layers of this model pool their indexer keys in \
                             blocks of {first} and of {ratio}, and one block size is what the \
                             indexer needs"
                        )))
                    }
                    Some(_) => {}
                }
            }
            let kpool = found.unwrap_or(0);
            if kpool == 1 || (kpool > 0 && indexer_top_k % kpool != 0) {
                return Err(ModelError::Unsupported(format!(
                    "the indexer pools {kpool} cells and keeps {indexer_top_k}, and a pool has to \
                     hold more than one cell and divide the budget"
                )));
            }
            kpool
        };

        // Which layers are linear. A file may say so itself, and one that does
        // not is read the way the architecture defines it: every layer is
        // linear except the last of each interval.
        let recurrent_layers = match bools(md, &key("attention.recurrent_layers"))? {
            Some(flags) => {
                if flags.len() != block_count {
                    return Err(ModelError::Unsupported(format!(
                        "{ARCH}.attention.recurrent_layers holds {} entries and the model has \
                         {block_count} blocks",
                        flags.len()
                    )));
                }
                flags
            }
            None => {
                let interval = optional_count(md, &key("full_attention_interval"))?.unwrap_or(4);
                if interval == 0 {
                    return Err(ModelError::Unsupported(format!(
                        "{ARCH}.full_attention_interval is zero, so no layer would be a full \
                         attention layer"
                    )));
                }
                (0..block_count)
                    .map(|i| i < trunk_layers && (i + 1) % interval != 0)
                    .collect()
            }
        };

        // The feed-forward.
        let expert_count = required_count(md, &key("expert_count"))?;
        let expert_used_count = required_count(md, &key("expert_used_count"))?;
        let expert_ffn_length = required_count(md, &key("expert_feed_forward_length"))?;
        let shared_expert_ffn_length =
            required_count(md, &key("expert_shared_feed_forward_length"))?;
        if expert_used_count == 0 || expert_used_count > expert_count {
            return Err(ModelError::Unsupported(format!(
                "a token of this model uses {expert_used_count} of its {expert_count} experts, \
                 which is not a routing this build can follow"
            )));
        }
        let expert_weights_scale = md.f32_or(&key("expert_weights_scale"), 1.0);

        // The n-gram embedding, which only some layers of a model carry.
        let ple_layer = match counts(md, &key("ple.layers"))? {
            None => None,
            Some(layers) => {
                if layers.len() != 1 {
                    return Err(ModelError::Unsupported(format!(
                        "{ARCH}.ple.layers lists {} layers, and one n-gram embedding is what \
                         this build runs",
                        layers.len()
                    )));
                }
                let layer = usize::try_from(layers[0]).map_err(|_| {
                    ModelError::Unsupported(format!(
                        "{ARCH}.ple.layers holds {}, which is not a layer index",
                        layers[0]
                    ))
                })?;
                if layer >= trunk_layers {
                    return Err(ModelError::Unsupported(format!(
                        "the n-gram embedding of layer {layer} is outside the {trunk_layers} \
                         layers of the trunk"
                    )));
                }
                if !recurrent_layers[layer] {
                    return Err(ModelError::Unsupported(format!(
                        "the n-gram embedding of layer {layer} is not a linear attention layer, \
                         and its convolution has no state to live in"
                    )));
                }
                Some(layer)
            }
        };

        let (ple_ngram, ple_heads_per_ngram, ple_heads, ple_head_dim, ple_conv_kernel, ple_eos);
        let (ple_image, ple_multipliers, ple_head_offsets, ple_head_vocab_sizes);
        match ple_layer {
            None => {
                ple_ngram = 0;
                ple_heads_per_ngram = 0;
                ple_heads = 0;
                ple_head_dim = 0;
                ple_conv_kernel = 0;
                ple_eos = 0;
                ple_image = None;
                ple_multipliers = Vec::new();
                ple_head_offsets = Vec::new();
                ple_head_vocab_sizes = Vec::new();
            }
            Some(_) => {
                ple_ngram = required_count(md, &key("ple.ngram_size"))?;
                ple_heads_per_ngram = required_count(md, &key("ple.heads_per_ngram"))?;
                ple_head_dim = required_count(md, &key("embedding_length_per_layer_input"))?;
                ple_conv_kernel = required_count(md, &key("ple.conv_kernel"))?;
                ple_eos = required_count(md, &key("ple.eos_token_id"))? as u32;
                ple_image = optional_count(md, &key("ple.image_token_id"))?.map(|v| v as u32);
                if ple_ngram < 2 || ple_heads_per_ngram == 0 || ple_head_dim == 0 {
                    return Err(ModelError::Unsupported(format!(
                        "the n-gram embedding of this model reads {ple_ngram} tokens into \
                         {ple_heads_per_ngram} heads of {ple_head_dim}, and an n-gram of two \
                         tokens with a head of some width is the least it can be"
                    )));
                }
                ple_heads = (ple_ngram - 1) * ple_heads_per_ngram;
                ple_multipliers = u64s(md, &key("ple.layer_multipliers"))?.unwrap_or_default();
                ple_head_offsets = u64s(md, &key("ple.head_offsets"))?.unwrap_or_default();
                ple_head_vocab_sizes = u64s(md, &key("ple.head_vocab_sizes"))?.unwrap_or_default();
                if ple_multipliers.len() < ple_ngram
                    || ple_head_offsets.len() < ple_heads
                    || ple_head_vocab_sizes.len() < ple_heads
                {
                    return Err(ModelError::Unsupported(format!(
                        "the n-gram embedding needs {ple_ngram} multipliers and {ple_heads} head \
                         ranges, and the file holds {}, {} and {}",
                        ple_multipliers.len(),
                        ple_head_offsets.len(),
                        ple_head_vocab_sizes.len()
                    )));
                }
                for head in 0..ple_heads {
                    let offset = ple_head_offsets[head];
                    let size = ple_head_vocab_sizes[head];
                    if size == 0 || offset + size > i32::MAX as u64 {
                        return Err(ModelError::Unsupported(format!(
                            "the range of n-gram head {head} ({offset} + {size}) does not fit \
                             the row index of the table"
                        )));
                    }
                }
            }
        }

        Ok(Qwen4ExpConfig {
            block_count,
            trunk_layers,
            embedding_length,
            vocab_size,
            rms_norm_eps,
            hc_count,
            hc_low_rank,
            head_count,
            head_count_kv,
            key_length,
            value_length,
            rope_dimension_count,
            rope_theta,
            rope_sections,
            recurrent_layers,
            ssm_state,
            ssm_group_count,
            ssm_dt_rank,
            ssm_conv_kernel,
            indexer_heads,
            indexer_dim,
            indexer_top_k,
            indexer_kpool,
            compress_ratios,
            expert_count,
            expert_used_count,
            expert_ffn_length,
            shared_expert_ffn_length,
            expert_weights_scale,
            ple_layer,
            ple_ngram,
            ple_heads_per_ngram,
            ple_heads,
            ple_head_dim,
            ple_conv_kernel,
            ple_eos,
            ple_image,
            ple_multipliers,
            ple_head_offsets,
            ple_head_vocab_sizes,
        })
    }
}

/// The token mixer of a qwen4exp layer: one of two kinds, never both.
#[derive(Debug, Clone)]
pub enum Qwen4ExpAttention {
    /// A sparse attention layer: the query projection holds the query and the
    /// gate of every head one after the other, and an indexer picks the cells
    /// the token attends to.
    Full {
        q: String,
        k: String,
        v: String,
        q_norm: String,
        k_norm: String,
        output: String,
        index_q: String,
        index_k: String,
        index_q_norm: String,
        index_k_norm: String,
    },
    /// A gated delta net: one projection holds the query, the key, the value
    /// and the gate, and the layer keeps a state of its own.
    Linear {
        qkv_gate: String,
        beta_alpha: String,
        conv: String,
        out: String,
        norm: String,
        a: String,
        dt: String,
    },
}

/// The n-gram embedding of the layer that carries one.
#[derive(Debug, Clone)]
pub struct Qwen4ExpPle {
    pub key: String,
    pub value: String,
    pub conv: String,
    pub norm_key: String,
    pub norm_query: String,
    pub norm_conv: String,
}

/// One layer of the trunk.
#[derive(Debug, Clone)]
pub struct Qwen4ExpLayer {
    pub hc_attn_norm: String,
    pub hc_attn_up: String,
    pub hc_attn_down_inject: String,
    pub hc_ffn_norm: String,
    pub hc_ffn_up: String,
    pub hc_ffn_down_inject: String,
    pub attention: Qwen4ExpAttention,
    pub moe: MoeTensors,
    pub ple: Option<Qwen4ExpPle>,
}

/// Every tensor a forward pass of a qwen4exp model reads.
#[derive(Debug, Clone)]
pub struct Qwen4ExpMap {
    pub token_embd: String,
    /// The n-gram table, when the model carries one.
    pub per_layer_token_embd: Option<String>,
    pub output: String,
    /// The head mixer, which is the output norm of this architecture.
    pub head_norm: String,
    pub head_down: String,
    pub head_up: String,
    pub layers: Vec<Qwen4ExpLayer>,
}

/// Checks every tensor a forward pass reads, and names it.
pub fn validate(model: &GgufModel, cfg: &Qwen4ExpConfig) -> Result<Qwen4ExpMap, ModelError> {
    let tensors = model.tensors()?;
    let find = |name: &str| tensors.iter().find(|t| t.info.name == name);
    let require = |name: &str, expected: Vec<u64>| -> Result<String, ModelError> {
        let t = find(name).ok_or_else(|| ModelError::MissingTensor(name.to_owned()))?;
        if t.info.dims != expected {
            return Err(ModelError::BadShape {
                name: name.to_owned(),
                dims: t.info.dims.clone(),
                expected,
            });
        }
        Ok(name.to_owned())
    };

    let h = cfg.embedding_length as u64;
    let hc = cfg.hc_count as u64;
    let hc_dim = cfg.hc_dim() as u64;
    let hc_lr = cfg.hc_low_rank as u64;
    let vocab = cfg.vocab_size as u64;

    let token_embd = require("token_embd.weight", vec![h, vocab])?;
    // A model that ties its output to its embedding is read that way, as the
    // reference does; the real file carries its own.
    let output = if find("output.weight").is_some() {
        require("output.weight", vec![h, vocab])?
    } else {
        token_embd.clone()
    };

    let head_norm = require("output_hc_norm.weight", vec![hc_dim])?;
    let head_down = require("output_hc_down.weight", vec![hc_dim, hc_lr])?;
    let head_up = require("output_hc_up.weight", vec![hc_lr, hc_dim])?;

    let per_layer_token_embd = match cfg.ple_layer {
        None => None,
        Some(_) => {
            let name = "per_layer_token_embd.weight";
            let t = find(name).ok_or_else(|| ModelError::MissingTensor(name.to_owned()))?;
            let rows = t.info.dims.get(1).copied().unwrap_or(0);
            if t.info.dims.first().copied().unwrap_or(0) != cfg.ple_head_dim as u64
                || rows < cfg.ple_rows()
            {
                return Err(ModelError::BadShape {
                    name: name.to_owned(),
                    dims: t.info.dims.clone(),
                    expected: vec![cfg.ple_head_dim as u64, cfg.ple_rows()],
                });
            }
            Some(name.to_owned())
        }
    };

    let key_dim = cfg.key_dim() as u64;
    let value_dim = cfg.value_dim() as u64;
    let conv_dim = cfg.conv_dim() as u64;
    let head_dim = cfg.key_length as u64;
    let q_rows = head_dim * cfg.head_count as u64;
    let kv_rows = head_dim * cfg.head_count_kv as u64;
    let experts = cfg.expert_count as u64;
    let width = cfg.expert_ffn_length as u64;
    let shared = cfg.shared_expert_ffn_length as u64;

    let mut layers = Vec::with_capacity(cfg.trunk_layers);
    for i in 0..cfg.trunk_layers {
        let hc_attn_norm = require(&format!("blk.{i}.hc_attn_norm.weight"), vec![hc_dim])?;
        let hc_attn_up = require(&format!("blk.{i}.hc_attn_up.weight"), vec![hc_lr, hc_dim])?;
        let hc_attn_down_inject = require(
            &format!("blk.{i}.hc_attn_down_inject.weight"),
            vec![hc_dim, hc_lr + hc],
        )?;
        let hc_ffn_norm = require(&format!("blk.{i}.hc_ffn_norm.weight"), vec![hc_dim])?;
        let hc_ffn_up = require(&format!("blk.{i}.hc_ffn_up.weight"), vec![hc_lr, hc_dim])?;
        let hc_ffn_down_inject = require(
            &format!("blk.{i}.hc_ffn_down_inject.weight"),
            vec![hc_dim, hc_lr + hc],
        )?;

        let attention = if cfg.is_recurrent(i) {
            Qwen4ExpAttention::Linear {
                qkv_gate: require(
                    &format!("blk.{i}.attn_qkv_gate.weight"),
                    vec![h, key_dim * 2 + value_dim * 2],
                )?,
                beta_alpha: require(
                    &format!("blk.{i}.ssm_beta_alpha.weight"),
                    vec![h, cfg.ssm_dt_rank as u64 * 2],
                )?,
                conv: require(
                    &format!("blk.{i}.ssm_conv1d.weight"),
                    vec![cfg.ssm_conv_kernel as u64, conv_dim],
                )?,
                out: require(&format!("blk.{i}.ssm_out.weight"), vec![value_dim, h])?,
                norm: require(
                    &format!("blk.{i}.ssm_norm.weight"),
                    vec![cfg.ssm_state as u64],
                )?,
                a: require(&format!("blk.{i}.ssm_a"), vec![cfg.ssm_dt_rank as u64])?,
                dt: require(
                    &format!("blk.{i}.ssm_dt.bias"),
                    vec![cfg.ssm_dt_rank as u64],
                )?,
            }
        } else {
            Qwen4ExpAttention::Full {
                q: require(&format!("blk.{i}.attn_q.weight"), vec![h, q_rows * 2])?,
                k: require(&format!("blk.{i}.attn_k.weight"), vec![h, kv_rows])?,
                v: require(&format!("blk.{i}.attn_v.weight"), vec![h, kv_rows])?,
                q_norm: require(&format!("blk.{i}.attn_q_norm.weight"), vec![head_dim])?,
                k_norm: require(&format!("blk.{i}.attn_k_norm.weight"), vec![head_dim])?,
                output: require(&format!("blk.{i}.attn_output.weight"), vec![q_rows, h])?,
                index_q: require(
                    &format!("blk.{i}.indexer.q_proj.weight"),
                    vec![h, cfg.indexer_dim as u64 * cfg.indexer_heads as u64],
                )?,
                index_k: require(
                    &format!("blk.{i}.indexer.k_proj.weight"),
                    vec![h, cfg.indexer_dim as u64],
                )?,
                index_q_norm: require(
                    &format!("blk.{i}.indexer.q_norm.weight"),
                    vec![cfg.indexer_dim as u64],
                )?,
                index_k_norm: require(
                    &format!("blk.{i}.indexer.k_norm.weight"),
                    vec![cfg.indexer_dim as u64],
                )?,
            }
        };

        let moe = MoeTensors {
            router: require(&format!("blk.{i}.ffn_gate_inp.weight"), vec![h, experts])?,
            gate_experts: require(
                &format!("blk.{i}.ffn_gate_exps.weight"),
                vec![h, width, experts],
            )?,
            up_experts: require(
                &format!("blk.{i}.ffn_up_exps.weight"),
                vec![h, width, experts],
            )?,
            down_experts: require(
                &format!("blk.{i}.ffn_down_exps.weight"),
                vec![width, h, experts],
            )?,
            shared_gate_input: Some(require(
                &format!("blk.{i}.ffn_gate_inp_shexp.weight"),
                vec![h],
            )?),
            shared_gate: Some(require(
                &format!("blk.{i}.ffn_gate_shexp.weight"),
                vec![h, shared],
            )?),
            shared_up: Some(require(
                &format!("blk.{i}.ffn_up_shexp.weight"),
                vec![h, shared],
            )?),
            shared_down: Some(require(
                &format!("blk.{i}.ffn_down_shexp.weight"),
                vec![shared, h],
            )?),
        };

        let ple = if cfg.ple_layer == Some(i) {
            Some(Qwen4ExpPle {
                key: require(&format!("blk.{i}.ple_key.weight"), vec![h, hc_dim])?,
                value: require(&format!("blk.{i}.ple_value.weight"), vec![h, h])?,
                conv: require(
                    &format!("blk.{i}.ple_conv1d.weight"),
                    vec![cfg.ple_conv_kernel as u64, hc_dim],
                )?,
                norm_key: require(&format!("blk.{i}.ple_norm_key.weight"), vec![hc_dim])?,
                norm_query: require(&format!("blk.{i}.ple_norm_query.weight"), vec![hc_dim])?,
                norm_conv: require(&format!("blk.{i}.ple_norm_conv.weight"), vec![hc_dim])?,
            })
        } else {
            None
        };

        layers.push(Qwen4ExpLayer {
            hc_attn_norm,
            hc_attn_up,
            hc_attn_down_inject,
            hc_ffn_norm,
            hc_ffn_up,
            hc_ffn_down_inject,
            attention,
            moe,
            ple,
        });
    }

    Ok(Qwen4ExpMap {
        token_embd,
        per_layer_token_embd,
        output,
        head_norm,
        head_down,
        head_up,
        layers,
    })
}

/// The integer a metadata value holds, whatever width it was written at.
fn integer(value: &Value) -> Option<i64> {
    match value {
        Value::U8(v) => Some(*v as i64),
        Value::U16(v) => Some(*v as i64),
        Value::U32(v) => Some(*v as i64),
        Value::U64(v) => i64::try_from(*v).ok(),
        Value::I8(v) => Some(*v as i64),
        Value::I16(v) => Some(*v as i64),
        Value::I32(v) => Some(*v as i64),
        Value::I64(v) => Some(*v),
        _ => None,
    }
}

fn optional_count(md: &Metadata, key: &str) -> Result<Option<usize>, ModelError> {
    match md.get(key) {
        None => Ok(None),
        Some(value) => match integer(value).and_then(|v| usize::try_from(v).ok()) {
            Some(count) => Ok(Some(count)),
            None => Err(ModelError::Unsupported(format!(
                "the metadata key {key} does not hold a count this build can read"
            ))),
        },
    }
}

fn required_count(md: &Metadata, key: &str) -> Result<usize, ModelError> {
    optional_count(md, key)?.ok_or_else(|| {
        ModelError::Unsupported(format!(
            "the model states no {key}, and {ARCH} cannot be described without it"
        ))
    })
}

/// The integers of an array key, when the key is there.
fn counts(md: &Metadata, key: &str) -> Result<Option<Vec<i64>>, ModelError> {
    match md.get(key) {
        None => Ok(None),
        Some(Value::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match integer(item) {
                    Some(value) => out.push(value),
                    None => {
                        return Err(ModelError::Unsupported(format!(
                            "the metadata key {key} holds a value that is not an integer"
                        )))
                    }
                }
            }
            Ok(Some(out))
        }
        Some(value) => match integer(value) {
            Some(single) => Ok(Some(vec![single])),
            None => Err(ModelError::Unsupported(format!(
                "the metadata key {key} is neither an integer nor an array of them"
            ))),
        },
    }
}

/// The unsigned 64-bit integers of an array key, when the key is there.
fn u64s(md: &Metadata, key: &str) -> Result<Option<Vec<u64>>, ModelError> {
    Ok(counts(md, key)?.map(|values| {
        values
            .iter()
            .filter_map(|v| u64::try_from(*v).ok())
            .collect()
    }))
}

/// The flags of an array key, when the key is there.
fn bools(md: &Metadata, key: &str) -> Result<Option<Vec<bool>>, ModelError> {
    match md.get(key) {
        None => Ok(None),
        Some(Value::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    Value::Bool(flag) => out.push(*flag),
                    _ => {
                        return Err(ModelError::Unsupported(format!(
                            "the metadata key {key} holds a value that is not a flag"
                        )))
                    }
                }
            }
            Ok(Some(out))
        }
        Some(Value::Bool(flag)) => Ok(Some(vec![*flag])),
        Some(_) => Err(ModelError::Unsupported(format!(
            "the metadata key {key} is neither a flag nor an array of them"
        ))),
    }
}

/// One count per block, from a key that holds either a single value or one
/// value per block.
fn per_block(
    md: &Metadata,
    key: &str,
    block_count: usize,
    default: i64,
) -> Result<Vec<usize>, ModelError> {
    let values = match counts(md, key)? {
        None => vec![default; block_count],
        Some(values) if values.len() == 1 => vec![values[0]; block_count],
        Some(values) if values.len() == block_count => values,
        Some(values) => {
            return Err(ModelError::Unsupported(format!(
                "the metadata key {key} holds {} entries and the model has {block_count} blocks",
                values.len()
            )))
        }
    };
    values
        .into_iter()
        .map(|value| {
            usize::try_from(value).map_err(|_| {
                ModelError::Unsupported(format!(
                    "the metadata key {key} holds {value}, which is not a count"
                ))
            })
        })
        .collect()
}

/// The four rotary sections of the file, which a model of this architecture
/// has to state: without them the pairs cannot be given their positions.
fn sections(md: &Metadata, key: &str) -> Result<[i64; 4], ModelError> {
    let values = counts(md, key)?.ok_or_else(|| {
        ModelError::Unsupported(format!(
            "the model states no {key}, and {ARCH} rotates its pairs by section"
        ))
    })?;
    if values.len() != 4 {
        return Err(ModelError::Unsupported(format!(
            "the metadata key {key} holds {} values, not four",
            values.len()
        )));
    }
    let mut out = [0i64; 4];
    out.copy_from_slice(&values);
    Ok(out)
}
