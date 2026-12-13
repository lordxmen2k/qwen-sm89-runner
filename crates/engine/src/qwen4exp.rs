//! The blocks of a qwen4exp model: the hyper-connection mixer that stands in
//! place of a layer norm, and the two token mixers it feeds.
//!
//! Everything here is written against [`kernels::Backend`] and nothing else, so
//! it runs on the CPU reference and on the device with the same code.  The
//! formulas are transcribed from the reference implementation of the
//! architecture and are pinned by tests that compute their expected values
//! independently of this module.

use kernels::Backend;
use quant::GgmlType;

use crate::EngineError;

/// The tensors one hyper-connection mixer reads.
///
/// A model that carries a merged down projection stores the low-rank rows and
/// the injection rows in one tensor, which is the shape every qwen4exp layer
/// has: `down_inject` holds `low_rank + hc` rows of `hc_dim` columns, the
/// low-rank rows first.
pub struct HcMixTensors {
    /// The norm weights, `hc_dim` floats, one per element of the wide residual.
    pub norm: String,
    /// The merged down projection and injection, `low_rank + hc` rows.
    pub down_inject: String,
    /// The up projection, `hc_dim` rows of `low_rank` columns.
    pub up: String,
}

/// The buffers one hyper-connection mixer needs, allocated once for a model.
///
/// Every step reads one buffer and writes another: the trait takes its input
/// and its output as separate borrows, so a step that is written in place
/// would not compile, and a step that is written through a temporary would
/// hide which buffer holds what.
pub struct HcMixScratch<B: Backend> {
    /// The normalised wide residual, `hc_dim` floats.
    pub normed: B::Buf,
    /// The merged projection as it comes out of the weights, `low_rank + hc`.
    pub merged: B::Buf,
    /// The merged projection scaled by `1 / hc`, `low_rank + hc`.
    pub merged_scaled: B::Buf,
    /// The low-rank rows alone, `low_rank` floats.
    pub low: B::Buf,
    /// The low-rank rows after the silu, `low_rank` floats.
    pub low_activated: B::Buf,
    /// The injection rows alone, `hc` floats.
    pub inject: B::Buf,
    /// The gate over the wide residual, `hc_dim` floats.
    pub gate: B::Buf,
    /// The gated wide residual, `hc_dim` floats.
    pub gated: B::Buf,
    /// The collapsed stream, `n_embd` floats.
    pub mixed: B::Buf,
    /// The scatter weights of the combine, `hc` floats.
    pub weights: B::Buf,
    /// The scatter weights after the doubling, `hc` floats.
    pub weights_scaled: B::Buf,
}

impl<B: Backend> HcMixScratch<B> {
    /// Allocates the buffers of one mixer for a model of these widths.
    pub fn new(
        backend: &B,
        hc: usize,
        n_embd: usize,
        low_rank: usize,
    ) -> Result<HcMixScratch<B>, EngineError> {
        let hc_dim = hc * n_embd;
        let merged = low_rank + hc;
        Ok(HcMixScratch {
            normed: backend.alloc(hc_dim * 4)?,
            merged: backend.alloc(merged * 4)?,
            merged_scaled: backend.alloc(merged * 4)?,
            low: backend.alloc(low_rank.max(1) * 4)?,
            low_activated: backend.alloc(low_rank.max(1) * 4)?,
            inject: backend.alloc(hc * 4)?,
            gate: backend.alloc(hc_dim * 4)?,
            gated: backend.alloc(hc_dim * 4)?,
            mixed: backend.alloc(n_embd * 4)?,
            weights: backend.alloc(hc * 4)?,
            weights_scaled: backend.alloc(hc * 4)?,
        })
    }
}

/// One hyper-connection mix: the collapse of the parallel residual streams
/// into the one stream a block reads, and the weights that scatter the block
/// output back.
///
/// The order is the reference's, and it is the part that is easy to get subtly
/// wrong:
///
/// 1. every stream is normalised on its own and scaled with its own weights;
/// 2. one projection produces the low-rank rows and the injection rows
///    together, and both are scaled by `1 / hc`;
/// 3. the low-rank rows go through a silu, and nothing else does;
/// 4. the gate is the up projection of those low-rank rows;
/// 5. the gate is a **sigmoid**, and it multiplies the normalised residual;
/// 6. the streams are collapsed by their mean.
///
/// The injection rows are the **last** `hc` rows of the merged projection and
/// the low-rank rows are the first `low_rank`; a build that split them the
/// other way round would produce plausible numbers and wrong tokens.
#[allow(clippy::too_many_arguments)]
pub fn hc_mix<B: Backend>(
    backend: &B,
    x: &B::Buf,
    norm: &B::Buf,
    down_inject: &B::Buf,
    down_inject_ty: GgmlType,
    up: &B::Buf,
    up_ty: GgmlType,
    scratch: &mut HcMixScratch<B>,
    hc: usize,
    n_embd: usize,
    low_rank: usize,
    eps: f32,
) -> Result<(), EngineError> {
    let hc_dim = hc * n_embd;

    // 1. every stream on its own.
    backend.rmsnorm_grouped(x, norm, hc, n_embd, eps, &mut scratch.normed)?;

    // 2. one projection for both halves, scaled by 1/hc.
    backend.gemv(
        down_inject_ty,
        down_inject,
        low_rank + hc,
        hc_dim,
        &scratch.normed,
        &mut scratch.merged,
    )?;

    // The scale, the split of the two halves and the silu of the low-rank rows,
    // in one launch. The low-rank rows are the first `low_rank`, the injection
    // the last `hc`.
    backend.mix_split_silu(
        &scratch.merged,
        1.0 / hc as f32,
        low_rank,
        hc,
        &mut scratch.low_activated,
        &mut scratch.inject,
    )?;

    // 4. the gate over the whole wide residual.
    backend.gemv(
        up_ty,
        up,
        hc_dim,
        low_rank,
        &scratch.low_activated,
        &mut scratch.gate,
    )?;

    // 5. a sigmoid gate, not a silu gate, and 6. the mean of the streams: one
    // launch, with the additions in the order the two kernels used.
    backend.mix_gate_mean(
        &scratch.normed,
        &scratch.gate,
        hc,
        n_embd,
        &mut scratch.mixed,
    )?;

    Ok(())
}

/// The scatter of a block output back into the parallel residual streams.
///
/// The injection rows become weights centred on one -- `2 * sigmoid(inject)`
/// -- so a zero injection is a plain residual add and the block output lands
/// in every stream scaled by its own weight.
pub fn hc_combine<B: Backend>(
    backend: &B,
    residual: &mut B::Buf,
    block: &B::Buf,
    inject: &B::Buf,
    scratch: &mut HcMixScratch<B>,
    hc: usize,
    n_embd: usize,
) -> Result<(), EngineError> {
    backend.sigmoid(inject, hc, &mut scratch.weights)?;
    backend.scale(2.0, &scratch.weights, hc, &mut scratch.weights_scaled)?;
    backend.stream_axpy(residual, block, &scratch.weights_scaled, hc, n_embd)?;
    Ok(())
}

/// The scatter of a block output back into the parallel residual streams, for
/// every row of a window at once.
///
/// `residual` holds `rows` wide residuals of `hc * n_embd` floats, `block`
/// holds `rows` rows of `n_embd` floats and `inject` holds `rows` rows of `hc`
/// floats. `weights` and `weights_scaled` are the two buffers of `rows * hc`
/// floats the scatter works through, which the caller keeps for as long as it
/// reads windows of this shape. The arithmetic of an element is the arithmetic
/// of [`hc_combine`] on its own row, so a window of rows and a row at a time
/// agree to the last bit.
#[allow(clippy::too_many_arguments)]
pub fn hc_combine_rows<B: Backend>(
    backend: &B,
    residual: &mut B::Buf,
    block: &B::Buf,
    inject: &B::Buf,
    weights: &mut B::Buf,
    weights_scaled: &mut B::Buf,
    rows: usize,
    hc: usize,
    n_embd: usize,
) -> Result<(), EngineError> {
    backend.sigmoid(inject, rows * hc, weights)?;
    backend.scale(2.0, weights, rows * hc, weights_scaled)?;
    backend.stream_axpy_rows(residual, block, weights_scaled, rows, hc, n_embd)?;
    Ok(())
}
