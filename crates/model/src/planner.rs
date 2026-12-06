use gguf::GgufModel;
use quant::byte_len;

use crate::config::ArchConfig;
use crate::error::ModelError;

const CONTEXT_ALLOWANCE: usize = 512 * 1024 * 1024;
const MIN_RESERVE: usize = 256 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct MemoryPlan {
    pub weights_bytes: usize,
    pub kv_bytes: usize,
    pub activation_bytes: usize,
    pub context_allowance_bytes: usize,
    pub reserve_bytes: usize,
    pub total_bytes: usize,
    pub fits: bool,
    pub max_ctx_that_fits: Option<usize>,
}

pub fn plan(
    model: &GgufModel,
    cfg: &ArchConfig,
    ctx: usize,
    available_vram: usize,
) -> Result<MemoryPlan, ModelError> {
    let weights_bytes = model
        .tensors()?
        .iter()
        .map(|t| byte_len(t.info.ggml_type, t.info.element_count()).unwrap_or(0))
        .sum::<usize>();

    let per_token_kv =
        cfg.block_count * cfg.head_count_kv * (cfg.key_length + cfg.value_length) * 2;
    let kv_bytes = ctx * per_token_kv;

    let widest = cfg
        .embedding_length
        .max(cfg.feed_forward_length)
        .max(cfg.vocab_size);
    let activation_bytes = (cfg.vocab_size + 4 * widest) * 4;

    let reserve_bytes = MIN_RESERVE.max(available_vram / 20);
    let fixed = weights_bytes + activation_bytes + CONTEXT_ALLOWANCE + reserve_bytes;
    let total_bytes = fixed + kv_bytes;
    let fits = total_bytes <= available_vram;

    let max_ctx_that_fits = if fixed > available_vram {
        None
    } else {
        Some((available_vram - fixed) / per_token_kv.max(1))
    };

    Ok(MemoryPlan {
        weights_bytes,
        kv_bytes,
        activation_bytes,
        context_allowance_bytes: CONTEXT_ALLOWANCE,
        reserve_bytes,
        total_bytes,
        fits,
        max_ctx_that_fits,
    })
}
