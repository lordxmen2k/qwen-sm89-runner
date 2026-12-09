//! The feed-forward of a mixture-of-experts layer, as one step both engines
//! call.
//!
//! The router turns the hidden state into one score per expert, the routing
//! picks the experts a token uses and the weight each carries, and only those
//! experts are moved onto the device. The device keeps the experts it has been
//! given for as long as its budget allows, so an expert a later token routes to
//! again is not uploaded twice. The shared expert, when the model has one, runs
//! for every token and its output is scaled by the sigmoid of its own gate.
//!
//! The function reads the input activation from `x` and leaves the whole
//! feed-forward in `out`; the caller adds it to its own residual.

use gguf::GgufModel;
use kernels::Backend;
use model::MoeTensors;

use crate::error::EngineError;
use crate::expert_cache::ExpertCache;
use crate::residency::Residency;
use crate::{expert_layout, expert_slice, f32_bytes, host_bytes, WeightIndex};

/// The sizes of one mixture-of-experts layer.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MoeShape {
    /// How many experts the layer has.
    pub experts: usize,
    /// How many of them a token uses.
    pub used: usize,
    /// How wide the feed-forward of one expert is.
    pub width: usize,
    /// The width of the hidden state the layer reads and writes.
    pub hidden: usize,
    /// How wide the feed-forward of the shared expert is.
    pub shared_width: usize,
}

/// The buffers one mixture-of-experts layer needs, allocated once for a model.
pub(crate) struct MoeScratch<B: Backend> {
    /// One score per expert, from the router.
    pub router: B::Buf,
    /// The gate projection of the shared expert.
    pub gate: B::Buf,
    /// The SwiGLU of the shared expert.
    pub gate_tmp: B::Buf,
    /// The up projection of the shared expert.
    pub up: B::Buf,
    /// The output of the shared expert.
    pub expert_out: B::Buf,
    /// One value: the gate of the shared expert.
    pub scalar: B::Buf,
    /// The output of the shared expert, scaled by its gate.
    pub proj: B::Buf,
    /// The gate projection of every routed expert, one after the other.
    pub moe_gate: B::Buf,
    /// The up projection of every routed expert.
    pub moe_up: B::Buf,
    /// The SwiGLU of every routed expert.
    pub moe_tmp: B::Buf,
    /// The down projection of every routed expert.
    pub moe_down: B::Buf,
    /// The routing weight of every routed expert.
    pub moe_weights: B::Buf,
}

impl<B: Backend> MoeScratch<B> {
    /// Allocates the buffers of one layer of these sizes.
    pub(crate) fn new(backend: &B, shape: &MoeShape) -> Result<MoeScratch<B>, EngineError> {
        let used = shape.used.max(1);
        let width = shape.width.max(1);
        let hidden = shape.hidden.max(1);
        let shared = shape.shared_width.max(1);
        Ok(MoeScratch {
            router: backend.alloc(shape.experts.max(1) * 4)?,
            gate: backend.alloc(shared * 4)?,
            gate_tmp: backend.alloc(shared * 4)?,
            up: backend.alloc(shared * 4)?,
            expert_out: backend.alloc(hidden * 4)?,
            scalar: backend.alloc(4)?,
            proj: backend.alloc(hidden * 4)?,
            // The routed experts of a layer are computed together, so their
            // activations sit one after the other.
            moe_gate: backend.alloc(used * width * 4)?,
            moe_up: backend.alloc(used * width * 4)?,
            moe_tmp: backend.alloc(used * width * 4)?,
            moe_down: backend.alloc(used * hidden * 4)?,
            moe_weights: backend.alloc(used * 4)?,
        })
    }
}

/// The feed-forward of one mixture-of-experts layer.
///
/// `x` holds `shape.hidden` floats and `out` receives `shape.hidden` floats.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_forward<B: Backend>(
    backend: &B,
    model: &GgufModel,
    index: &WeightIndex,
    residency: &mut Residency<B>,
    cache: &mut ExpertCache<B>,
    layer: usize,
    moe: &MoeTensors,
    shape: &MoeShape,
    weights_scale: f32,
    x: &B::Buf,
    out: &mut B::Buf,
    scratch: &mut MoeScratch<B>,
) -> Result<(), EngineError> {
    if shape.experts == 0 || shape.used == 0 || shape.width == 0 {
        return Err(EngineError::UnsupportedShape(format!(
            "a mixture-of-experts layer needs an expert count, a number of experts used and an \
             expert width, and this model states {} experts, {} used and {} wide",
            shape.experts, shape.used, shape.width
        )));
    }
    let h = shape.hidden;

    // The router: one score per expert.
    {
        let meta = index.get(&moe.router)?;
        let host = host_bytes(model, index, &moe.router)?;
        let buf = residency.take(backend, &moe.router, host)?;
        backend.gemv(
            meta.ty,
            buf,
            meta.rows,
            meta.cols,
            x,
            &mut scratch.router,
        )?;
    }
    let mut raw = vec![0u8; shape.experts * 4];
    backend.download(&scratch.router, &mut raw)?;
    let scores: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let route = crate::moe::route(&scores, shape.used, weights_scale);
    let used_count = route.experts.len();

    // The experts a token routes to. The weights of a layer are far too large
    // to hold for a model that does not fit, and only a few of them are ever
    // used, so each expert the routing picks is copied from the file straight
    // into a slot of the slab the device keeps.
    let gate_meta = index.get(&moe.gate_experts)?;
    let up_meta = index.get(&moe.up_experts)?;
    let down_meta = index.get(&moe.down_experts)?;
    let layout = expert_layout(&gate_meta, &up_meta, &down_meta, moe)?;
    let gate_bytes = gate_meta.expert_bytes()?;
    let up_bytes = up_meta.expert_bytes()?;
    let down_bytes = down_meta.expert_bytes()?;

    let gate_host = host_bytes(model, index, &moe.gate_experts)?;
    let up_host = host_bytes(model, index, &moe.up_experts)?;
    let down_host = host_bytes(model, index, &moe.down_experts)?;

    let mut gate_offsets: Vec<u64> = Vec::with_capacity(used_count);
    let mut up_offsets: Vec<u64> = Vec::with_capacity(used_count);
    let mut down_offsets: Vec<u64> = Vec::with_capacity(used_count);
    for expert in route.experts.iter() {
        let gate = expert_slice(gate_host, *expert, gate_bytes, &moe.gate_experts)?;
        let up = expert_slice(up_host, *expert, up_bytes, &moe.up_experts)?;
        let down = expert_slice(down_host, *expert, down_bytes, &moe.down_experts)?;

        let slot = cache.take(backend, layer, *expert, layout.total, |buf, at| {
            backend.upload_at(buf, at + layout.gate, gate)?;
            backend.upload_at(buf, at + layout.up, up)?;
            backend.upload_at(buf, at + layout.down, down)?;
            Ok(())
        })?;
        gate_offsets.push((slot + layout.gate) as u64);
        up_offsets.push((slot + layout.up) as u64);
        down_offsets.push((slot + layout.down) as u64);
    }
    let slab = cache.slab().ok_or_else(|| {
        EngineError::MissingTensor("the slab of the experts is not there".to_string())
    })?;
    backend.upload(
        &mut scratch.moe_weights,
        &f32_bytes(&route.weights[..used_count]),
    )?;

    // The gate and the up projection are both computed from the one activation
    // of the token, so every expert reads the same vector. The down projection
    // is computed from the SwiGLU output of each expert, so each of them reads
    // its own: that is what the stride says.
    backend.gemv_gather(
        gate_meta.ty,
        slab,
        &gate_offsets,
        shape.width,
        h,
        used_count,
        0,
        x,
        &mut scratch.moe_gate,
    )?;
    backend.gemv_gather(
        up_meta.ty,
        slab,
        &up_offsets,
        shape.width,
        h,
        used_count,
        0,
        x,
        &mut scratch.moe_up,
    )?;
    backend.silu_mul(
        &scratch.moe_gate,
        &scratch.moe_up,
        used_count * shape.width,
        &mut scratch.moe_tmp,
    )?;
    backend.gemv_gather(
        down_meta.ty,
        slab,
        &down_offsets,
        h,
        shape.width,
        used_count,
        shape.width,
        &scratch.moe_tmp,
        &mut scratch.moe_down,
    )?;
    backend.weighted_sum(
        &scratch.moe_down,
        &scratch.moe_weights,
        h,
        used_count,
        out,
    )?;
    let accumulated = used_count > 0;

    // The shared expert, when the model has one, runs for every token.
    if let (Some(gate_input), Some(gate), Some(up), Some(down)) = (
        &moe.shared_gate_input,
        &moe.shared_gate,
        &moe.shared_up,
        &moe.shared_down,
    ) {
        let shared_width = index.get(gate)?.rows;
        {
            let meta = index.get(gate_input)?;
            let host = host_bytes(model, index, gate_input)?;
            let buf = residency.take(backend, gate_input, host)?;
            backend.gemv(meta.ty, buf, 1, h, x, &mut scratch.scalar)?;
        }
        let mut raw = [0u8; 4];
        backend.download(&scratch.scalar, &mut raw)?;
        let gate_value = f32::from_le_bytes(raw);
        let gate_scale = 1.0 / (1.0 + (-gate_value).exp());

        {
            let meta = index.get(gate)?;
            let host = host_bytes(model, index, gate)?;
            let buf = residency.take(backend, gate, host)?;
            backend.gemv(meta.ty, buf, meta.rows, meta.cols, x, &mut scratch.gate)?;
        }
        {
            let meta = index.get(up)?;
            let host = host_bytes(model, index, up)?;
            let buf = residency.take(backend, up, host)?;
            backend.gemv(meta.ty, buf, meta.rows, meta.cols, x, &mut scratch.up)?;
        }
        backend.silu_mul(
            &scratch.gate,
            &scratch.up,
            shared_width,
            &mut scratch.gate_tmp,
        )?;
        {
            let meta = index.get(down)?;
            let host = host_bytes(model, index, down)?;
            let buf = residency.take(backend, down, host)?;
            backend.gemv(
                meta.ty,
                buf,
                meta.rows,
                meta.cols,
                &scratch.gate_tmp,
                &mut scratch.expert_out,
            )?;
        }
        backend.scale(gate_scale, &scratch.expert_out, h, &mut scratch.proj)?;
        if accumulated {
            backend.axpy(1.0, &scratch.proj, out, h)?;
        } else {
            backend.scale(1.0, &scratch.proj, h, out)?;
        }
    } else if !accumulated {
        // No expert ran and there is no shared expert: the layer adds nothing,
        // and the buffer must hold zeros rather than whatever the previous
        // layer left in it.
        backend.scale(0.0, x, h, out)?;
    }

    Ok(())
}
