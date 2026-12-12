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
    /// Where the gate projection of every routed expert lies in the slab.
    ///
    /// The three lists are kept in buffers that never move, because a sequence
    /// of launches that was recorded once reads them again when it replays:
    /// a list that were allocated afresh would leave the recording reading
    /// memory that has been freed.
    pub gate_offsets: Vec<u64>,
    /// Where the up projection of every routed expert lies in the slab.
    pub up_offsets: Vec<u64>,
    /// Where the down projection of every routed expert lies in the slab.
    pub down_offsets: Vec<u64>,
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
            gate_offsets: vec![0u64; used],
            up_offsets: vec![0u64; used],
            down_offsets: vec![0u64; used],
        })
    }
}

/// The shapes a mixture-of-experts layer has to state to be computed at all.
fn check_shape(shape: &MoeShape) -> Result<(), EngineError> {
    if shape.experts == 0 || shape.used == 0 || shape.width == 0 {
        return Err(EngineError::UnsupportedShape(format!(
            "a mixture-of-experts layer needs an expert count, a number of experts used and an \
             expert width, and this model states {} experts, {} used and {} wide",
            shape.experts, shape.used, shape.width
        )));
    }
    Ok(())
}

/// The router of one mixture-of-experts layer: one score per expert, left on
/// the device.
///
/// Nothing here waits for the device or asks it for memory once the weights
/// are resident, so this is the part of a layer a recorded sequence of
/// launches can hold.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_router<B: Backend>(
    backend: &B,
    model: &GgufModel,
    index: &WeightIndex,
    residency: &mut Residency<B>,
    moe: &MoeTensors,
    shape: &MoeShape,
    x: &B::Buf,
    scratch: &mut MoeScratch<B>,
) -> Result<(), EngineError> {
    check_shape(shape)?;
    let meta = index.get(&moe.router)?;
    let host = host_bytes(model, index, &moe.router)?;
    let buf = residency.take(backend, &moe.router, host)?;
    backend.gemv(meta.ty, buf, meta.rows, meta.cols, x, &mut scratch.router)?;
    Ok(())
}

/// Puts the weights of the shared expert of one layer on the device, and says
/// whether all of them are there afterwards.
///
/// [`moe_compute`] asks for them again, and asking for a tensor the device
/// holds moves nothing. Asking for one it does not hold allocates and copies,
/// and neither is something a recorded sequence of launches can hold: an
/// allocation is refused while a stream is recording, and a copy from memory
/// that is released when the call returns would be read again after it has been
/// freed. So this runs before a recording starts, and the recording itself only
/// ever launches.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_prepare<B: Backend>(
    backend: &B,
    model: &GgufModel,
    index: &WeightIndex,
    residency: &mut Residency<B>,
    moe: &MoeTensors,
) -> Result<bool, EngineError> {
    let mut names = Vec::new();
    for name in [
        &moe.shared_gate_input,
        &moe.shared_gate,
        &moe.shared_up,
        &moe.shared_down,
    ]
    .into_iter()
    .flatten()
    {
        let host = host_bytes(model, index, name)?;
        residency.take(backend, name, host)?;
        names.push(name.as_str());
    }
    Ok(names.iter().all(|name| residency.holds(name)))
}

/// The routing of one token, and the experts it routes to on the device.
///
/// Returns the routing, so a caller that keeps a record of what a run read
/// knows which experts this token used. The three lists of offsets are
/// filled in place, in buffers that never move, so a sequence of launches that
/// was recorded once reads the offsets of this token and not the ones of the
/// token it was recorded on.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_fetch<B: Backend>(
    backend: &B,
    model: &GgufModel,
    index: &WeightIndex,
    cache: &mut ExpertCache<B>,
    layer: usize,
    moe: &MoeTensors,
    shape: &MoeShape,
    weights_scale: f32,
    scratch: &mut MoeScratch<B>,
) -> Result<crate::moe::Route, EngineError> {
    let mut raw = vec![0u8; shape.experts * 4];
    {
        let _site = kernels::DownloadScope::new("moe.router");
        backend.download(&scratch.router, &mut raw)?;
    }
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

    // The lists are written in place and keep the length they were allocated
    // with. A list that grew would move, and a sequence of launches that was
    // recorded once reads the memory the list had when it was recorded, so a
    // routing that asks for more experts than the layer has slots for is
    // refused rather than silently moving the memory a recording points at.
    if used_count > scratch.gate_offsets.len() {
        return Err(EngineError::UnsupportedShape(format!(
            "the routing of layer {layer} picked {used_count} experts and the layer was built for {}",
            scratch.gate_offsets.len()
        )));
    }
    for (at, expert) in route.experts.iter().enumerate() {
        let gate = expert_slice(gate_host, *expert, gate_bytes, &moe.gate_experts)?;
        let up = expert_slice(up_host, *expert, up_bytes, &moe.up_experts)?;
        let down = expert_slice(down_host, *expert, down_bytes, &moe.down_experts)?;

        let slot = cache.take(backend, layer, *expert, layout.total, |buf, at| {
            backend.upload_at(buf, at + layout.gate, gate)?;
            backend.upload_at(buf, at + layout.up, up)?;
            backend.upload_at(buf, at + layout.down, down)?;
            Ok(())
        })?;
        scratch.gate_offsets[at] = (slot + layout.gate) as u64;
        scratch.up_offsets[at] = (slot + layout.up) as u64;
        scratch.down_offsets[at] = (slot + layout.down) as u64;
    }
    // The weights are copied into the buffer the scratch already holds, so the
    // buffer keeps its address.
    backend.upload_into(
        &mut scratch.moe_weights,
        &f32_bytes(&route.weights[..used_count]),
    )?;
    Ok(route)
}

/// The experts every token of a run routes to, layer by layer.
///
/// A mixture-of-experts layer reads a token through a few of its experts, and
/// which experts a run needs decides how much of the file has to cross the bus.
/// This is the record of that: for every layer, the experts of every token, in
/// the order the tokens came. A layer that is not a mixture of experts records
/// nothing, so a model whose layers differ holds one list per layer that routed.
///
/// Nothing is recorded unless a caller asks for it, and asking for it changes
/// no answer: the record is kept beside the forward pass, not inside it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ExpertUse {
    /// For every layer, the experts of every token, strongest first.
    layers: Vec<Vec<Vec<usize>>>,
}

impl ExpertUse {
    /// A record with nothing in it.
    pub fn new() -> ExpertUse {
        ExpertUse::default()
    }

    /// Writes down the experts one token of one layer routed to.
    pub fn record(&mut self, layer: usize, experts: &[usize]) {
        if self.layers.len() <= layer {
            self.layers.resize(layer + 1, Vec::new());
        }
        self.layers[layer].push(experts.to_vec());
    }

    /// Forgets everything that was written down.
    pub fn clear(&mut self) {
        self.layers.clear();
    }

    /// How many layers recorded at least one token.
    pub fn layers(&self) -> usize {
        self.layers
            .iter()
            .filter(|tokens| !tokens.is_empty())
            .count()
    }

    /// The experts every token of one layer routed to, in order. A layer that
    /// never routed, or a layer beyond the ones that did, holds nothing.
    pub fn layer(&self, layer: usize) -> &[Vec<usize>] {
        self.layers.get(layer).map(Vec::as_slice).unwrap_or(&[])
    }

    /// How many tokens the longest layer recorded.
    pub fn tokens(&self) -> usize {
        self.layers.iter().map(Vec::len).max().unwrap_or(0)
    }

    /// How many expert reads a run makes one token at a time, and how many
    /// distinct experts it reads, when the tokens are taken `window` at a time.
    ///
    /// A path that reads a window of tokens together needs every expert of the
    /// window once, where a path that reads one token at a time needs each of
    /// them once per token that chose it. The two numbers say how much that is
    /// worth: their quotient is the factor by which the window reads fewer
    /// experts. A window of zero is read as one token, which is the path that
    /// reads one token at a time, so the two numbers are then the same.
    pub fn window_reads(&self, window: usize) -> (usize, usize) {
        let window = window.max(1);
        let mut reads = 0usize;
        let mut distinct = 0usize;
        for tokens in &self.layers {
            for chunk in tokens.chunks(window) {
                let mut seen = std::collections::BTreeSet::new();
                for experts in chunk {
                    reads += experts.len();
                    seen.extend(experts.iter().copied());
                }
                distinct += seen.len();
            }
        }
        (reads, distinct)
    }

    /// The experts a whole layer reads over the run, and how many times they
    /// were read: how large the working set of that layer is, and how often it
    /// is asked for.
    pub fn layer_working_set(&self, layer: usize) -> (usize, usize) {
        let tokens = self.layer(layer);
        let mut seen = std::collections::BTreeSet::new();
        let mut reads = 0usize;
        for experts in tokens {
            reads += experts.len();
            seen.extend(experts.iter().copied());
        }
        (seen.len(), reads)
    }
}

/// The feed-forward of the experts one token routed to.
///
/// `x` holds `shape.hidden` floats and `out` receives `shape.hidden` floats.
/// The offsets of the experts are the ones [`moe_fetch`] left in the scratch.
/// Nothing here waits for the device or asks it for memory once the weights
/// are resident, so this is the other part of a layer a recorded sequence of
/// launches can hold.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_compute<B: Backend>(
    backend: &B,
    model: &GgufModel,
    index: &WeightIndex,
    residency: &mut Residency<B>,
    cache: &ExpertCache<B>,
    moe: &MoeTensors,
    shape: &MoeShape,
    used_count: usize,
    x: &B::Buf,
    out: &mut B::Buf,
    scratch: &mut MoeScratch<B>,
) -> Result<(), EngineError> {
    let h = shape.hidden;
    let gate_meta = index.get(&moe.gate_experts)?;
    let up_meta = index.get(&moe.up_experts)?;
    let down_meta = index.get(&moe.down_experts)?;
    let slab = cache.slab().ok_or_else(|| {
        EngineError::MissingTensor("the slab of the experts is not there".to_string())
    })?;

    // The gate and the up projection are both computed from the one activation
    // of the token, so every expert reads the same vector. The down projection
    // is computed from the SwiGLU output of each expert, so each of them reads
    // its own: that is what the stride says.
    backend.gemv_gather(
        gate_meta.ty,
        slab,
        &scratch.gate_offsets[..used_count],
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
        &scratch.up_offsets[..used_count],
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
        &scratch.down_offsets[..used_count],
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
        // The gate of the shared expert is one value the device already holds.
        // It stays there: the kernel that scales the output takes the sigmoid
        // of that value on the device, so the layer does not wait for every
        // kernel before it to finish just to read four bytes back.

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
        backend.sigmoid_scale(&scratch.scalar, &scratch.expert_out, h, &mut scratch.proj)?;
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
