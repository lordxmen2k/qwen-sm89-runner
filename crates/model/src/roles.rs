use gguf::GgufModel;
use quant::GgmlType;

use crate::config::ArchConfig;
use crate::error::ModelError;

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
    pub ffn_gate: String,
    pub ffn_up: String,
    pub ffn_down: String,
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
        layers.push(LayerTensors {
            attn_norm: require(&format!("blk.{i}.attn_norm.weight"), vec![h])?,
            attn_q: require(&format!("blk.{i}.attn_q.weight"), vec![h, q_dim])?,
            attn_k: require(&format!("blk.{i}.attn_k.weight"), vec![h, kv_dim])?,
            attn_v: require(&format!("blk.{i}.attn_v.weight"), vec![h, kv_dim])?,
            attn_q_norm: if cfg.has_qk_norm {
                Some(require(&format!("blk.{i}.attn_q_norm.weight"), vec![hd])?)
            } else {
                None
            },
            attn_k_norm: if cfg.has_qk_norm {
                Some(require(&format!("blk.{i}.attn_k_norm.weight"), vec![hd])?)
            } else {
                None
            },
            attn_output: require(&format!("blk.{i}.attn_output.weight"), vec![q_dim, h])?,
            ffn_norm: require(&format!("blk.{i}.ffn_norm.weight"), vec![h])?,
            ffn_gate: require(&format!("blk.{i}.ffn_gate.weight"), vec![h, f])?,
            ffn_up: require(&format!("blk.{i}.ffn_up.weight"), vec![h, f])?,
            ffn_down: require(&format!("blk.{i}.ffn_down.weight"), vec![f, h])?,
        });
    }

    Ok(LayerMap { token_embd, output_norm, output, layers })
}
