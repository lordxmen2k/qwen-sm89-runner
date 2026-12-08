use gguf::GgufModel;
use quant::GgmlType;

use crate::config::ArchConfig;
use crate::error::ModelError;

/// The tensors of a layer whose feed-forward is a mixture of experts.
#[derive(Debug, Clone)]
pub struct MoeTensors {
    /// `blk.<i>.ffn_gate_inp.weight`, shape [h, expert_count]: the router.
    pub router: String,
    /// `blk.<i>.ffn_gate_exps.weight`, shape [h, expert_ffn, expert_count].
    pub gate_experts: String,
    /// `blk.<i>.ffn_up_exps.weight`, shape [h, expert_ffn, expert_count].
    pub up_experts: String,
    /// `blk.<i>.ffn_down_exps.weight`, shape [expert_ffn, h, expert_count].
    pub down_experts: String,
    /// `blk.<i>.ffn_gate_inp_shexp.weight`, shape [h]. `None` when the model
    /// has no shared expert.
    pub shared_gate_input: Option<String>,
    /// `blk.<i>.ffn_gate_shexp.weight`, shape [h, shared_ffn].
    pub shared_gate: Option<String>,
    /// `blk.<i>.ffn_up_shexp.weight`, shape [h, shared_ffn].
    pub shared_up: Option<String>,
    /// `blk.<i>.ffn_down_shexp.weight`, shape [shared_ffn, h].
    pub shared_down: Option<String>,
}

#[derive(Debug, Clone)]
pub struct LayerTensors {
    pub attn_norm: String,
    pub attn_q: String,
    pub attn_k: String,
    pub attn_v: String,
    pub attn_q_norm: Option<String>,
    pub attn_k_norm: Option<String>,
    pub attn_output: String,
    pub ffn_norm: String,
    /// The dense feed-forward, when this layer has one.
    pub ffn_gate: Option<String>,
    pub ffn_up: Option<String>,
    pub ffn_down: Option<String>,
    /// The mixture-of-experts feed-forward, when this layer has one.
    ///
    /// A layer has one feed-forward or the other, never both.
    pub moe: Option<MoeTensors>,
}

#[derive(Debug, Clone)]
pub struct LayerMap {
    pub token_embd: String,
    pub output_norm: String,
    pub output: Option<String>,
    pub layers: Vec<LayerTensors>,
}

pub fn validate(model: &GgufModel, cfg: &ArchConfig) -> Result<LayerMap, ModelError> {
    let tensors = model.tensors()?;
    let find = |name: &str| tensors.iter().find(|t| t.info.name == name);

    for t in &tensors {
        if GgmlType::from_id(t.info.ggml_type).is_err() {
            return Err(ModelError::UnsupportedQuant {
                name: t.info.name.clone(),
                ty: t.info.ggml_type,
            });
        }
        if t.info.name.ends_with(".bias") {
            return Err(ModelError::UnexpectedBias(t.info.name.clone()));
        }
    }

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
    let f = cfg.feed_forward_length as u64;
    let q_dim = (cfg.head_count * cfg.key_length) as u64;
    let kv_dim = (cfg.head_count_kv * cfg.key_length) as u64;
    let hd = cfg.key_length as u64;

    let token_embd = require("token_embd.weight", vec![h, cfg.vocab_size as u64])?;
    let output_norm = require("output_norm.weight", vec![h])?;
    let output = if cfg.tied_output {
        None
    } else {
        Some(require("output.weight", vec![h, cfg.vocab_size as u64])?)
    };

    let mut layers = Vec::with_capacity(cfg.block_count);
    for i in 0..cfg.block_count {
        let attn_norm = require(&format!("blk.{i}.attn_norm.weight"), vec![h])?;
        let attn_q = require(&format!("blk.{i}.attn_q.weight"), vec![h, q_dim])?;
        let attn_k = require(&format!("blk.{i}.attn_k.weight"), vec![h, kv_dim])?;
        let attn_v = require(&format!("blk.{i}.attn_v.weight"), vec![h, kv_dim])?;
        let attn_q_norm = if cfg.has_qk_norm {
            Some(require(&format!("blk.{i}.attn_q_norm.weight"), vec![hd])?)
        } else {
            None
        };
        let attn_k_norm = if cfg.has_qk_norm {
            Some(require(&format!("blk.{i}.attn_k_norm.weight"), vec![hd])?)
        } else {
            None
        };
        let attn_output = require(&format!("blk.{i}.attn_output.weight"), vec![q_dim, h])?;
        let ffn_norm = require(&format!("blk.{i}.ffn_norm.weight"), vec![h])?;

        let dense_gate = format!("blk.{i}.ffn_gate.weight");
        let (ffn_gate, ffn_up, ffn_down, moe) = if find(&dense_gate).is_some() {
            if f == 0 {
                return Err(ModelError::Unsupported(format!(
                    "layer {i} has a dense feed-forward but the metadata states no \
                     {}.feed_forward_length, so its width cannot be checked",
                    cfg.arch
                )));
            }
            (
                Some(require(&dense_gate, vec![h, f])?),
                Some(require(&format!("blk.{i}.ffn_up.weight"), vec![h, f])?),
                Some(require(&format!("blk.{i}.ffn_down.weight"), vec![f, h])?),
                None,
            )
        } else if find(&format!("blk.{i}.ffn_gate_exps.weight")).is_some() {
            let moe = validate_moe_layer(&tensors, &require, cfg, i, h)?;
            (None, None, None, Some(moe))
        } else {
            return Err(ModelError::Unsupported(format!(
                "layer {i} has neither a dense feed-forward (ffn_gate, ffn_up, ffn_down) nor a \
                 mixture-of-experts feed-forward (ffn_gate_exps, ffn_up_exps, ffn_down_exps)"
            )));
        };

        layers.push(LayerTensors {
            attn_norm,
            attn_q,
            attn_k,
            attn_v,
            attn_q_norm,
            attn_k_norm,
            attn_output,
            ffn_norm,
            ffn_gate,
            ffn_up,
            ffn_down,
            moe,
        });
    }

    Ok(LayerMap {
        token_embd,
        output_norm,
        output,
        layers,
    })
}

/// The expert tensors of one layer, checked against the metadata.
fn validate_moe_layer(
    tensors: &[gguf::TensorRef<'_>],
    require: &impl Fn(&str, Vec<u64>) -> Result<String, ModelError>,
    cfg: &ArchConfig,
    i: usize,
    h: u64,
) -> Result<MoeTensors, ModelError> {
    let experts = cfg.expert_count.ok_or_else(|| {
        ModelError::Unsupported(format!(
            "layer {i} has expert tensors but the metadata states no {}.expert_count, so the \
             experts cannot be checked",
            cfg.arch
        ))
    })? as u64;
    let width = cfg.expert_ffn_length.ok_or_else(|| {
        ModelError::Unsupported(format!(
            "layer {i} has expert tensors but the metadata states no \
             {}.expert_feed_forward_length, so the experts cannot be checked",
            cfg.arch
        ))
    })? as u64;

    let router = require(
        &format!("blk.{i}.ffn_gate_inp.weight"),
        vec![h, experts],
    )?;
    let gate_experts = require(
        &format!("blk.{i}.ffn_gate_exps.weight"),
        vec![h, width, experts],
    )?;
    let up_experts = require(
        &format!("blk.{i}.ffn_up_exps.weight"),
        vec![h, width, experts],
    )?;
    let down_experts = require(
        &format!("blk.{i}.ffn_down_exps.weight"),
        vec![width, h, experts],
    )?;

    let shared_gate_input_name = format!("blk.{i}.ffn_gate_inp_shexp.weight");
    let has_shared = tensors
        .iter()
        .any(|t| t.info.name == shared_gate_input_name);
    let (shared_gate_input, shared_gate, shared_up, shared_down) = if has_shared {
        let shared = cfg.shared_expert_ffn_length.ok_or_else(|| {
            ModelError::Unsupported(format!(
                "layer {i} has a shared expert but the metadata states no \
                 {}.expert_shared_feed_forward_length, so its width cannot be checked",
                cfg.arch
            ))
        })? as u64;
        (
            Some(require(&shared_gate_input_name, vec![h])?),
            Some(require(
                &format!("blk.{i}.ffn_gate_shexp.weight"),
                vec![h, shared],
            )?),
            Some(require(
                &format!("blk.{i}.ffn_up_shexp.weight"),
                vec![h, shared],
            )?),
            Some(require(
                &format!("blk.{i}.ffn_down_shexp.weight"),
                vec![shared, h],
            )?),
        )
    } else {
        (None, None, None, None)
    };

    Ok(MoeTensors {
        router,
        gate_experts,
        up_experts,
        down_experts,
        shared_gate_input,
        shared_gate,
        shared_up,
        shared_down,
    })
}
