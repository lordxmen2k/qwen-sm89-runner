use gguf::{GgufError, GgufModel, Metadata, Value};

use crate::detect::{detect_model, Detection};
use crate::error::ModelError;
use crate::rotary::{
    read_scaling, read_sections, rotary_for, sections_use_mrope, Rotary, RotaryConvention, Scaling,
};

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
    /// Which pairs of a head the architecture rotates: the normal convention
    /// pairs consecutive elements, the NeoX one pairs elements half the rotary
    /// width apart. The architecture decides it, not the tensors.
    pub rotary: RotaryConvention,
    /// The factor every rotary angle is multiplied by; 1.0 when the model asks
    /// for no scaling.
    pub rope_freq_scale: f32,
    /// The factor the sine and cosine of every pair are multiplied by; 1.0
    /// when the model asks for none.
    pub rope_mscale: f32,
    pub rms_norm_eps: f32,
    pub vocab_size: usize,
    pub has_qk_norm: bool,
    pub tied_output: bool,
    /// How many experts the model has, when the metadata names them.
    ///
    /// A dense model has none, and the field stays `None`.
    pub expert_count: Option<usize>,
    /// How many experts a token is routed to, when the metadata names it.
    pub expert_used_count: Option<usize>,
    /// How wide the feed-forward of one expert is, when the metadata names
    /// it.
    pub expert_ffn_length: Option<usize>,
    /// How wide the feed-forward of the shared expert is, when the metadata
    /// names it.
    pub shared_expert_ffn_length: Option<usize>,
    /// The scale llama.cpp multiplies the routing weights by; 1.0 when the
    /// model states none.
    pub expert_weights_scale: f32,
    /// Whether a layer carries the shared expert's input gate.
    pub shared_expert_gate: bool,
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
        // A qwen4exp model is not described by this configuration: its blocks
        // carry hyper-connection mixers, a gated delta net, an indexer and an
        // n-gram embedding, and none of them is a field here.  Its own
        // configuration and tensor map are read through `Qwen4ExpConfig`, and a
        // caller that wants to run one reads them there.  The refusal says
        // that, and not that its rotary convention is unknown -- a refusal
        // that names the wrong thing sends the reader after the wrong fix.
        if detection.architecture.as_deref() == Some(crate::qwen4exp::ARCH) {
            return Err(ModelError::Unsupported(
                "the architecture qwen4exp is not described by the configuration of a classic \
                 transformer: its blocks carry hyper-connection mixers, a gated delta net, an \
                 indexer and an n-gram embedding, and its own configuration is read through \
                 Qwen4ExpConfig"
                    .to_owned(),
            ));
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
        // A mixture-of-experts model may state no plain feed-forward width at
        // all -- its experts carry their own -- so an absent key is zero here
        // and `validate` refuses a dense layer that has no width to check.
        let feed_forward_length = md.u32_or(&p("feed_forward_length"), 0) as usize;
        let head_count = md.u32(&p("attention.head_count"))? as usize;
        let head_count_kv = md.u32(&p("attention.head_count_kv"))? as usize;

        let default_head_dim = (embedding_length / head_count) as u32;
        let key_length = md.u32_or(&p("attention.key_length"), default_head_dim) as usize;
        let value_length = md.u32_or(&p("attention.value_length"), default_head_dim) as usize;
        let rope_dimension_count =
            md.u32_or(&p("rope.dimension_count"), key_length as u32) as usize;
        let rms_norm_eps = md.f32(&p("attention.layer_norm_rms_epsilon"))?;
        let rope_theta = md.f32_or(&p("rope.freq_base"), 10_000.0);

        // The rotary convention is the architecture's, and the scaling is the
        // model's.  The detection has already refused what this build cannot
        // do; this reads the values the engine will use, and refuses again
        // rather than guess, so a caller cannot reach an engine that rotates a
        // model the wrong way.
        let uses_mrope = match read_sections(md, &arch) {
            Ok(None) => false,
            Ok(Some(sections)) => sections_use_mrope(&sections),
            Err(why) => return Err(ModelError::Unsupported(why)),
        };
        let rotary = match rotary_for(&arch, uses_mrope) {
            Rotary::Fixed(convention) if convention.implemented() => convention,
            Rotary::Fixed(convention) => {
                return Err(ModelError::Unsupported(format!(
                    "the architecture {arch} rotates its queries and keys with {}, which this \
                     build does not implement",
                    convention.label()
                )))
            }
            Rotary::UnknownArchitecture => {
                return Err(ModelError::Unsupported(format!(
                    "the rotary convention of the architecture {arch} is not one this build knows"
                )))
            }
            Rotary::Undecidable { why } => {
                return Err(ModelError::Unsupported(format!(
                    "the rotary convention of the architecture {arch} cannot be settled: {why}"
                )))
            }
        };
        let (rope_freq_scale, rope_mscale) = match read_scaling(md, &arch) {
            Scaling::Plain(scaling) => (scaling.freq_scale, scaling.mscale),
            Scaling::Unsupported(reason) => return Err(ModelError::Unsupported(reason)),
        };

        let vocab_size = model
            .tensor("token_embd.weight")?
            .map(|t| t.info.dims[1] as usize)
            .ok_or_else(|| ModelError::MissingTensor("token_embd.weight".into()))?;

        let has_qk_norm = model.tensor("blk.0.attn_q_norm.weight")?.is_some();
        let tied_output = model.tensor("output.weight")?.is_none();

        // The experts of a mixture-of-experts model.  A dense model names
        // none of them, and then every one of these stays empty.
        let expert_count = read_usize(md, &p("expert_count"))?;
        let expert_used_count = read_usize(md, &p("expert_used_count"))?;
        let expert_ffn_length = read_expert_ffn_length(md, &p("expert_feed_forward_length"))?;
        let shared_expert_ffn_length =
            read_usize(md, &p("expert_shared_feed_forward_length"))?;
        // The scale the routing weights carry, when the model states one.
        let expert_weights_scale = md.f32_or(&p("expert_weights_scale"), 1.0);
        // The shared expert is there when a layer carries its input gate.
        let shared_expert_gate = model
            .tensors()?
            .iter()
            .any(|t| t.info.name.ends_with(".ffn_gate_inp_shexp.weight"));

        let cfg = ArchConfig {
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
            rotary,
            rope_freq_scale,
            rope_mscale,
            rms_norm_eps,
            vocab_size,
            has_qk_norm,
            tied_output,
            expert_count,
            expert_used_count,
            expert_ffn_length,
            shared_expert_ffn_length,
            expert_weights_scale,
            shared_expert_gate,
        };
        cfg.check_expert_facts()?;
        Ok(cfg)
    }

    /// Checks the expert facts against each other.
    ///
    /// A count that cannot be true is refused: a model this build cannot
    /// describe is a model it does not run.  A model with no experts has
    /// nothing to check.
    pub(crate) fn check_expert_facts(&self) -> Result<(), ModelError> {
        if let Some(experts) = self.expert_count {
            if experts < 1 {
                return Err(ModelError::Unsupported(format!(
                    "{}.expert_count is {experts}, and a model needs at least one expert",
                    self.arch
                )));
            }
        }
        if let Some(used) = self.expert_used_count {
            if used < 1 {
                return Err(ModelError::Unsupported(format!(
                    "{}.expert_used_count is {used}, and every token of a \
                     mixture-of-experts model is routed to at least one expert",
                    self.arch
                )));
            }
            if let Some(experts) = self.expert_count {
                if used > experts {
                    return Err(ModelError::Unsupported(format!(
                        "{}.expert_used_count is {used}, but the model has only {experts} \
                         experts ({}.expert_count)",
                        self.arch, self.arch
                    )));
                }
            }
        }
        if let Some(width) = self.expert_ffn_length {
            if width < 1 {
                return Err(ModelError::Unsupported(format!(
                    "{}.expert_feed_forward_length is {width}, and the feed-forward of an \
                     expert is at least one wide",
                    self.arch
                )));
            }
        }
        if let Some(width) = self.shared_expert_ffn_length {
            if width < 1 {
                return Err(ModelError::Unsupported(format!(
                    "{}.expert_shared_feed_forward_length is {width}, and the feed-forward \
                     of the shared expert is at least one wide",
                    self.arch
                )));
            }
        }
        Ok(())
    }
}

/// Reads an optional count from the metadata.
///
/// A value that is not an integer is refused: the metadata says something
/// this build cannot read, and a count it cannot read is never guessed.
fn read_usize(md: &Metadata, key: &str) -> Result<Option<usize>, ModelError> {
    match md.get(key) {
        None => Ok(None),
        Some(value) => match integer(value) {
            Some(count) => Ok(Some(count)),
            None => Err(ModelError::Metadata(GgufError::WrongType(key.to_owned()))),
        },
    }
}

/// Reads how wide the feed-forward of one expert is.
///
/// The key holds either one width for every expert or one width per layer;
/// llama.cpp accepts both.  An array is read only when every layer says the
/// same width, because one number is what the configuration carries: an
/// array of widths that disagree is a model this build cannot describe.
fn read_expert_ffn_length(md: &Metadata, key: &str) -> Result<Option<usize>, ModelError> {
    let Some(value) = md.get(key) else {
        return Ok(None);
    };
    let Value::Array(items) = value else {
        return match integer(value) {
            Some(width) => Ok(Some(width)),
            None => Err(ModelError::Metadata(GgufError::WrongType(key.to_owned()))),
        };
    };
    let mut widths = Vec::with_capacity(items.len());
    for item in items {
        match integer(item) {
            Some(width) => widths.push(width),
            None => return Err(ModelError::Metadata(GgufError::WrongType(key.to_owned()))),
        }
    }
    let Some(&first) = widths.first() else {
        // An array with nothing in it names no width at all.
        return Ok(None);
    };
    if widths.iter().all(|w| *w == first) {
        return Ok(Some(first));
    }
    Err(ModelError::Unsupported(format!(
        "the metadata key {key} holds one width per layer and they disagree ({}), so this \
         build cannot tell how wide an expert is",
        widths
            .iter()
            .map(|w| w.to_string())
            .collect::<Vec<String>>()
            .join(", ")
    )))
}

/// The integer a metadata value holds, when it holds one.
fn integer(value: &Value) -> Option<usize> {
    match value {
        Value::U8(v) => Some(*v as usize),
        Value::U16(v) => Some(*v as usize),
        Value::U32(v) => Some(*v as usize),
        Value::U64(v) => usize::try_from(*v).ok(),
        Value::I8(v) => usize::try_from(*v).ok(),
        Value::I16(v) => usize::try_from(*v).ok(),
        Value::I32(v) => usize::try_from(*v).ok(),
        Value::I64(v) => usize::try_from(*v).ok(),
        _ => None,
    }
}
