use gguf::{GgufModel, Metadata};

use crate::error::ModelError;

#[derive(Debug, Clone)]
pub struct ArchConfig {
    pub arch: String,
    pub block_count: usize,
    pub embedding_length: usize,
    pub feed_forward_length: usize,
    pub head_count: usize,
    pub head_count_kv: usize,
    pub key_length: usize,
    pub value_length: usize,
    pub rope_dimension_count: usize,
    /// RoPE frequency base. Qwen3 GGUFs set qwen3.rope.freq_base to 1e6;
    /// the 1e4 default only applies to models that omit the key.
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub vocab_size: usize,
    pub has_qk_norm: bool,
    pub tied_output: bool,
}

impl ArchConfig {
    pub fn from_metadata(md: &Metadata, model: &GgufModel) -> Result<ArchConfig, ModelError> {
        let arch = md.str("general.architecture")?.to_owned();
        if arch != "qwen3" {
            return Err(ModelError::UnsupportedArch(arch));
        }
        let p = |suffix: &str| format!("qwen3.{suffix}");

        let block_count = md.u32(&p("block_count"))? as usize;
        let embedding_length = md.u32(&p("embedding_length"))? as usize;
        let feed_forward_length = md.u32(&p("feed_forward_length"))? as usize;
        let head_count = md.u32(&p("attention.head_count"))? as usize;
        let head_count_kv = md.u32(&p("attention.head_count_kv"))? as usize;

        let default_head_dim = (embedding_length / head_count) as u32;
        let key_length = md.u32_or(&p("attention.key_length"), default_head_dim) as usize;
        let value_length = md.u32_or(&p("attention.value_length"), default_head_dim) as usize;
        let rope_dimension_count =
            md.u32_or(&p("rope.dimension_count"), key_length as u32) as usize;
        let rms_norm_eps = md.f32(&p("attention.layer_norm_rms_epsilon"))?;
        let rope_theta = md.f32_or(&p("rope.freq_base"), 10_000.0);

        let vocab_size = model
            .tensor("token_embd.weight")?
            .map(|t| t.info.dims[1] as usize)
            .ok_or_else(|| ModelError::MissingTensor("token_embd.weight".into()))?;

        let has_qk_norm = model.tensor("blk.0.attn_q_norm.weight")?.is_some();
        let tied_output = model.tensor("output.weight")?.is_none();

        Ok(ArchConfig {
            arch,
            block_count,
            embedding_length,
            feed_forward_length,
            head_count,
            head_count_kv,
            key_length,
            value_length,
            rope_dimension_count,
            rope_theta,
            rms_norm_eps,
            vocab_size,
            has_qk_norm,
            tied_output,
        })
    }
}
