use gguf::{GgufModel, Metadata};

use crate::detect::{detect_model, Detection};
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
    /// The configuration of a model this build can run.
    ///
    /// The architecture is not compared with a string here. The detector's
    /// support table decides what this build runs, and a model it does not run
    /// is refused with the reason the detector gives: what the model is, and
    /// what this build runs. Teaching the build a new architecture is a row of
    /// that table, not an edit here.
    pub fn from_metadata(md: &Metadata, model: &GgufModel) -> Result<ArchConfig, ModelError> {
        let detection = detect_model(model);
        ArchConfig::from_detected(md, model, &detection)
    }

    /// The configuration of a model that was already detected.
    ///
    /// A caller that took the detection itself — because it reports what it
    /// found — hands it here, so the model is detected once and the gate stays
    /// the support table.
    pub fn from_detected(
        md: &Metadata,
        model: &GgufModel,
        detection: &Detection,
    ) -> Result<ArchConfig, ModelError> {
        if let Some(reason) = detection.refusal_reason() {
            return Err(ModelError::Unsupported(reason));
        }
        let arch = match detection.architecture.as_deref() {
            Some(arch) => arch.to_owned(),
            None => {
                return Err(ModelError::Unsupported(
                    "the architecture of the model could not be identified, so this build \
                     cannot run it"
                        .to_owned(),
                ))
            }
        };
        // The keys of an architecture live under its own namespace, so a model
        // of another architecture is read the same way.
        let p = |suffix: &str| format!("{arch}.{suffix}");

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
