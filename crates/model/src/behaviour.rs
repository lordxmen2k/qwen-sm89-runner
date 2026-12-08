//! The attention and output behaviours a model asks for that this build does
//! not implement.
//!
//! The role gate answers "are these the tensors this build implements" and the
//! rotary gate answers "does this build rotate them the way the architecture
//! does".  This module answers the third question: does the model ask for
//! something this build does not do to the attention scores, the values, the
//! logits or the positions?
//!
//! Every one of these is a behaviour a model states in its metadata and this
//! build would otherwise ignore, which gives wrong tokens and no error.  Each
//! is refused by name, with the key that asked for it.

use gguf::{Metadata, Value};

use crate::rotary::number;

/// Reads an unsigned count out of the metadata.
fn read_u32(md: &Metadata, key: &str) -> Result<Option<u32>, String> {
    let value = match md.get(key) {
        None => return Ok(None),
        Some(value) => value,
    };
    let count = match value {
        Value::U8(v) => u32::from(*v),
        Value::U16(v) => u32::from(*v),
        Value::U32(v) => *v,
        Value::U64(v) => u32::try_from(*v)
            .map_err(|_| format!("the metadata key {key} does not fit in a u32"))?,
        Value::I8(v) if *v >= 0 => u32::from(*v as u8),
        Value::I16(v) if *v >= 0 => u32::from(*v as u16),
        Value::I32(v) if *v >= 0 => *v as u32,
        Value::I64(v) if *v >= 0 && *v <= i64::from(u32::MAX) => *v as u32,
        _ => return Err(format!("the metadata key {key} is not a usable count")),
    };
    Ok(Some(count))
}

/// The behaviours of a model this build does not implement, named one by one.
pub fn behaviour_problems(md: &Metadata, arch: &str) -> Vec<String> {
    let key = |suffix: &str| format!("{arch}.{suffix}");
    let mut problems: Vec<String> = Vec::new();

    // Sliding-window attention: this build attends over the whole history.
    match read_u32(md, &key("attention.sliding_window")) {
        Ok(Some(window)) if window > 0 => problems.push(format!(
            "the model attends over a sliding window of {window} positions ({arch}.attention.\
             sliding_window), and this build attends over the whole history"
        )),
        Ok(_) => {}
        Err(why) => problems.push(why),
    }

    // Per-layer rotary embedding: some layers of such a model are not rotated.
    if md.get(key("attention.rope_pattern").as_str()).is_some() {
        problems.push(format!(
            "the model rotates its queries and keys per layer ({arch}.attention.rope_pattern), \
             and this build rotates every layer"
        ));
    }

    // Softcapping: the logits, the attention scores and the routing scores.
    for (suffix, what) in [
        ("final_logit_softcapping", "its logits"),
        ("final_logit_sigmoid_capping", "its logits"),
        ("attn_logit_softcapping", "its attention scores"),
        ("router_logit_softcapping", "its routing scores"),
    ] {
        match number(md, &key(suffix)) {
            Ok(Some(cap)) if cap > 0.0 => problems.push(format!(
                "the model caps {what} at {cap} ({arch}.{suffix}), and this build does not cap \
                 them"
            )),
            Ok(_) => {}
            Err(why) => problems.push(why),
        }
    }

    // The attention scale: this build divides the scores by the square root of
    // the key length, and says so when the model asks for another scale.
    match number(md, &key("attention.scale")) {
        Ok(Some(scale)) => {
            let key_length = read_u32(md, &key("attention.key_length"))
                .ok()
                .flatten()
                .or_else(|| {
                    let embedding = read_u32(md, &key("embedding_length")).ok().flatten()?;
                    let heads = read_u32(md, &key("attention.head_count")).ok().flatten()?;
                    (heads > 0).then(|| embedding / heads)
                });
            match key_length {
                Some(length) if length > 0 => {
                    let ours = 1.0 / (length as f32).sqrt();
                    if (scale - ours).abs() > 1e-4 * ours.max(1.0) {
                        problems.push(format!(
                            "the model scales its attention scores by {scale} ({arch}.attention.\
                             scale), and this build scales them by 1/sqrt({length}) = {ours}"
                        ));
                    }
                }
                _ => problems.push(format!(
                    "the model states {arch}.attention.scale and the width of a key could not \
                     be read, so this build cannot tell whether its scale is the one it uses"
                )),
            }
        }
        Ok(None) => {}
        Err(why) => problems.push(why),
    }

    // The scales of the values and of the attention output.
    for suffix in ["attention.value_scale", "attention.output_scale"] {
        match number(md, &key(suffix)) {
            Ok(Some(scale)) if scale != 1.0 => problems.push(format!(
                "the model scales its attention by {scale} ({arch}.{suffix}), and this build \
                 applies no such scale"
            )),
            Ok(_) => {}
            Err(why) => problems.push(why),
        }
    }

    // A model that is not causal: this build decodes one token at a time.
    if let Some(Value::Bool(false)) = md.get(key("attention.causal").as_str()) {
        problems.push(format!(
            "the model states that its attention is not causal ({arch}.attention.causal), and \
             this build decodes causally"
        ));
    }

    // Relative position buckets: a bias this build does not add.
    if md.get(key("attention.relative_buckets_count").as_str()).is_some() {
        problems.push(format!(
            "the model biases its attention with relative position buckets ({arch}.attention.\
             relative_buckets_count), and this build adds no such bias"
        ));
    }

    problems
}
