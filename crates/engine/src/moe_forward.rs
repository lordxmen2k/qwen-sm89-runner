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

use std::collections::HashMap;

use gguf::GgufModel;
use kernels::Backend;
use model::MoeTensors;

use crate::error::EngineError;
use crate::expert_cache::ExpertCache;
use crate::moe::Route;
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

/// The pairs of a token and an expert, for a window of tokens.
///
/// A layer that reads several tokens at once asks the device for the gate, the
/// up and the down projection of every expert against every token routed to it.
/// The device names a pair by the row of the activation and of the answer it
/// belongs to, so every pair has a slot of its own: a token that uses two
/// experts has two slots, and the activation of the token is copied into each.
/// The slots are given out token by token, so the pairs of a token are one after
/// the other; the groups are by expert, so the pairs of an expert are one after
/// the other too.
#[derive(Debug, Clone, PartialEq)]
pub struct WindowPairs {
    /// The experts the window reads, each once, in the order they were met.
    pub experts: Vec<usize>,
    /// Where the pairs of every expert start in `slots`; one entry more than
    /// `experts`, the first of them zero.
    pub starts: Vec<u32>,
    /// The slot of every pair, grouped by expert.
    pub slots: Vec<u32>,
    /// For every slot, the token it belongs to.
    pub token_of: Vec<u32>,
    /// For every slot, the weight the router gave that expert for that token.
    pub weight_of: Vec<f32>,
    /// For every token, the first slot of its pairs. A token that routes
    /// nowhere starts where the next one does.
    pub first_of: Vec<u32>,
    /// For every token, how many pairs it has.
    pub count_of: Vec<u32>,
}

/// The pairs of the routings of a window of tokens.
///
/// The order of the experts is the order they were met, and the order of the
/// pairs inside a group is the order of the slots, so the same routings always
/// give the same pairs: a window that read its experts in another order would
/// give the same answers, and a reader of this list would not be able to tell
/// one run from the next.
pub fn window_pairs(routes: &[Route]) -> WindowPairs {
    let mut token_of: Vec<u32> = Vec::new();
    let mut weight_of: Vec<f32> = Vec::new();
    let mut expert_of: Vec<usize> = Vec::new();
    let mut first_of: Vec<u32> = Vec::with_capacity(routes.len());
    let mut count_of: Vec<u32> = Vec::with_capacity(routes.len());
    for (token, route) in routes.iter().enumerate() {
        first_of.push(token_of.len() as u32);
        count_of.push(route.experts.len() as u32);
        for (expert, weight) in route.experts.iter().zip(route.weights.iter()) {
            token_of.push(token as u32);
            weight_of.push(*weight);
            expert_of.push(*expert);
        }
    }

    let mut experts: Vec<usize> = Vec::new();
    let mut groups: Vec<Vec<u32>> = Vec::new();
    let mut place: HashMap<usize, usize> = HashMap::new();
    for (slot, expert) in expert_of.iter().enumerate() {
        let at = *place.entry(*expert).or_insert_with(|| {
            experts.push(*expert);
            groups.push(Vec::new());
            experts.len() - 1
        });
        groups[at].push(slot as u32);
    }

    let mut starts: Vec<u32> = Vec::with_capacity(experts.len() + 1);
    let mut slots: Vec<u32> = Vec::with_capacity(token_of.len());
    starts.push(0);
    for group in &groups {
        slots.extend_from_slice(group);
        starts.push(slots.len() as u32);
    }

    WindowPairs {
        experts,
        starts,
        slots,
        token_of,
        weight_of,
        first_of,
        count_of,
    }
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
            // The fill runs only when the device does not hold the expert, so
            // the scope names exactly the bytes a miss moved onto the card.
            let _site = kernels::UploadScope::new("experts");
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
    {
        let _site = kernels::UploadScope::new("moe.route");
        backend.upload_into(
            &mut scratch.moe_weights,
            &f32_bytes(&route.weights[..used_count]),
        )?;
    }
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
    moe_shared(
        backend, model, index, residency, moe, shape, x, out, accumulated, scratch,
    )
}

/// The shared expert of one layer, when the model has one: it runs for every
/// token, and its output is scaled by the sigmoid of its own gate.
///
/// `x` holds `shape.hidden` floats and `out` receives `shape.hidden` floats.
/// `accumulated` says whether the routed experts already wrote something into
/// `out`, which is what decides whether the shared expert adds to it or
/// replaces it. A layer with no shared expert leaves `out` alone, and zeroes it
/// when nothing else wrote it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_shared<B: Backend>(
    backend: &B,
    model: &GgufModel,
    index: &WeightIndex,
    residency: &mut Residency<B>,
    moe: &MoeTensors,
    shape: &MoeShape,
    x: &B::Buf,
    out: &mut B::Buf,
    accumulated: bool,
    scratch: &mut MoeScratch<B>,
) -> Result<(), EngineError> {
    let h = shape.hidden;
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

/// Whether the layer carries a shared expert.
pub(crate) fn moe_has_shared(moe: &MoeTensors) -> bool {
    moe.shared_gate_input.is_some()
        && moe.shared_gate.is_some()
        && moe.shared_up.is_some()
        && moe.shared_down.is_some()
}

/// The shared expert of one layer for every token of a window.
///
/// The four projections read the weights of the shared expert once for the
/// window instead of once for every token of it, and the gate of every token
/// scales the row of that token. The arithmetic of a row is the arithmetic of
/// [`moe_shared`] on one token, so a window and a token at a time agree to the
/// last bit.
///
/// `x` holds `tokens * shape.hidden` floats and `out` holds as many, to which
/// the function adds what the shared expert wrote. A
/// layer with no shared expert writes nothing.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_shared_window<B: Backend>(
    backend: &B,
    model: &GgufModel,
    index: &WeightIndex,
    residency: &mut Residency<B>,
    moe: &MoeTensors,
    shape: &MoeShape,
    tokens: usize,
    x: &B::Buf,
    out: &mut B::Buf,
    scratch: &mut WindowMoeScratch<B>,
) -> Result<(), EngineError> {
    let h = shape.hidden;
    let (Some(gate_input), Some(gate), Some(up), Some(down)) = (
        &moe.shared_gate_input,
        &moe.shared_gate,
        &moe.shared_up,
        &moe.shared_down,
    ) else {
        return Ok(());
    };
    let shared_width = index.get(gate)?.rows;
    {
        let meta = index.get(gate_input)?;
        let host = host_bytes(model, index, gate_input)?;
        let buf = residency.take(backend, gate_input, host)?;
        backend.gemm(
            meta.ty,
            buf,
            meta.rows,
            meta.cols,
            tokens,
            x,
            &mut scratch.shared_scalars,
        )?;
    }
    {
        let meta = index.get(gate)?;
        let host = host_bytes(model, index, gate)?;
        let buf = residency.take(backend, gate, host)?;
        backend.gemm(
            meta.ty,
            buf,
            meta.rows,
            meta.cols,
            tokens,
            x,
            &mut scratch.shared_gate,
        )?;
    }
    {
        let meta = index.get(up)?;
        let host = host_bytes(model, index, up)?;
        let buf = residency.take(backend, up, host)?;
        backend.gemm(
            meta.ty,
            buf,
            meta.rows,
            meta.cols,
            tokens,
            x,
            &mut scratch.shared_up,
        )?;
    }
    backend.silu_mul(
        &scratch.shared_gate,
        &scratch.shared_up,
        tokens * shared_width,
        &mut scratch.shared_tmp,
    )?;
    {
        let meta = index.get(down)?;
        let host = host_bytes(model, index, down)?;
        let buf = residency.take(backend, down, host)?;
        backend.gemm(
            meta.ty,
            buf,
            meta.rows,
            meta.cols,
            tokens,
            &scratch.shared_tmp,
            &mut scratch.shared_down,
        )?;
    }
    backend.sigmoid_scale_rows(
        &scratch.shared_scalars,
        &scratch.shared_down,
        tokens,
        h,
        &mut scratch.shared_out,
    )?;
    // The caller hands over the answer of the routed experts, which the shared
    // expert adds to for every token of the window at once.
    backend.axpy(1.0, &scratch.shared_out, out, tokens * h)?;
    Ok(())
}

/// The buffers a mixture-of-experts layer needs to read a window of tokens.
///
/// A window reads every expert its tokens route to once, so the buffers hold
/// one row per pair of a token and an expert rather than one row per expert of
/// a single token.
pub(crate) struct WindowMoeScratch<B: Backend> {
    /// The gate projection of every pair.
    pub gate: B::Buf,
    /// The up projection of every pair.
    pub up: B::Buf,
    /// The SwiGLU of every pair.
    pub tmp: B::Buf,
    /// The down projection of every pair.
    pub down: B::Buf,
    /// The routing weight of every pair, in the order of the slots.
    pub weights: B::Buf,
    /// For every pair, grouped by expert, the token whose activation it reads.
    pub token_rows: Vec<u32>,
    /// For every token of the window, the first pair it owns.
    pub first_of: B::Buf,
    /// For every token of the window, how many pairs it owns.
    pub count_of: B::Buf,
    /// The gate of the shared expert for every token of the window.
    pub shared_scalars: B::Buf,
    /// The gate projection of the shared expert for every token.
    pub shared_gate: B::Buf,
    /// The up projection of the shared expert for every token.
    pub shared_up: B::Buf,
    /// The SwiGLU of the shared expert for every token.
    pub shared_tmp: B::Buf,
    /// The down projection of the shared expert for every token.
    pub shared_down: B::Buf,
    /// What the shared expert wrote for every token, scaled by its own gate.
    pub shared_out: B::Buf,
    /// Where the gate projection of every expert of the window lies in the slab.
    pub gate_offsets: Vec<u64>,
    /// Where the up projection of every expert of the window lies in the slab.
    pub up_offsets: Vec<u64>,
    /// Where the down projection of every expert of the window lies in the slab.
    pub down_offsets: Vec<u64>,
}

impl<B: Backend> WindowMoeScratch<B> {
    /// Allocates the buffers of a window of `tokens` tokens of this shape.
    pub(crate) fn new(
        backend: &B,
        shape: &MoeShape,
        tokens: usize,
    ) -> Result<WindowMoeScratch<B>, EngineError> {
        let used = shape.used.max(1);
        let width = shape.width.max(1);
        let hidden = shape.hidden.max(1);
        let pairs = tokens.max(1).saturating_mul(used);
        let shared = shape.shared_width.max(1);
        let rows = tokens.max(1);
        Ok(WindowMoeScratch {
            gate: backend.alloc(pairs * width * 4)?,
            up: backend.alloc(pairs * width * 4)?,
            tmp: backend.alloc(pairs * width * 4)?,
            down: backend.alloc(pairs * hidden * 4)?,
            weights: backend.alloc(pairs * 4)?,
            token_rows: vec![0u32; pairs],
            first_of: backend.alloc(rows * 4)?,
            count_of: backend.alloc(rows * 4)?,
            shared_scalars: backend.alloc(rows * 4)?,
            shared_gate: backend.alloc(rows * shared * 4)?,
            shared_up: backend.alloc(rows * shared * 4)?,
            shared_tmp: backend.alloc(rows * shared * 4)?,
            shared_down: backend.alloc(rows * hidden * 4)?,
            shared_out: backend.alloc(rows * hidden * 4)?,
            gate_offsets: vec![0u64; pairs],
            up_offsets: vec![0u64; pairs],
            down_offsets: vec![0u64; pairs],
        })
    }
}

/// The router of one layer for every token of a window: `tokens` rows of one
/// score per expert, left on the device.
///
/// The weights are read once for the whole window instead of once for every
/// token of it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_window_router<B: Backend>(
    backend: &B,
    model: &GgufModel,
    index: &WeightIndex,
    residency: &mut Residency<B>,
    moe: &MoeTensors,
    shape: &MoeShape,
    tokens: usize,
    x: &B::Buf,
    out: &mut B::Buf,
) -> Result<(), EngineError> {
    check_shape(shape)?;
    let meta = index.get(&moe.router)?;
    let host = host_bytes(model, index, &moe.router)?;
    let buf = residency.take(backend, &moe.router, host)?;
    backend.gemm(meta.ty, buf, meta.rows, meta.cols, tokens, x, out)?;
    Ok(())
}

/// The routing of every token of a window, from the scores the router left on
/// the device.
///
/// `scores` holds `rows` rows of `shape.experts` scores and the first `tokens`
/// of them are routed: a window whose last chunk is shorter than the buffer it
/// was given reads the whole buffer and keeps the rows it needs.
pub(crate) fn moe_window_routes<B: Backend>(
    backend: &B,
    shape: &MoeShape,
    weights_scale: f32,
    tokens: usize,
    rows: usize,
    scores: &B::Buf,
) -> Result<Vec<Route>, EngineError> {
    check_shape(shape)?;
    let rows = rows.max(tokens);
    let mut raw = vec![0u8; rows * shape.experts * 4];
    {
        let _site = kernels::DownloadScope::new("moe.router");
        backend.download(scores, &mut raw)?;
    }
    let floats: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok(floats
        .chunks_exact(shape.experts)
        .take(tokens)
        .map(|row| crate::moe::route(row, shape.used, weights_scale))
        .collect())
}

/// Puts on the device every expert a window of tokens routes to, once each.
///
/// The routing of a token picks a few experts of a layer, and the tokens of a
/// window pick the same experts again and again: reading the window together
/// asks the device for each of them once, where reading the tokens one at a
/// time asks for each of them once for every token that chose it. That is the
/// whole of what a window saves in a mixture-of-experts layer.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_window_fetch<B: Backend>(
    backend: &B,
    model: &GgufModel,
    index: &WeightIndex,
    cache: &mut ExpertCache<B>,
    layer: usize,
    moe: &MoeTensors,
    pairs: &WindowPairs,
    scratch: &mut WindowMoeScratch<B>,
) -> Result<(), EngineError> {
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

    if pairs.experts.len() > scratch.gate_offsets.len() {
        return Err(EngineError::UnsupportedShape(format!(
            "the window of layer {layer} routed to {} experts and the layer was built for {}",
            pairs.experts.len(),
            scratch.gate_offsets.len()
        )));
    }
    for (at, expert) in pairs.experts.iter().enumerate() {
        let gate = expert_slice(gate_host, *expert, gate_bytes, &moe.gate_experts)?;
        let up = expert_slice(up_host, *expert, up_bytes, &moe.up_experts)?;
        let down = expert_slice(down_host, *expert, down_bytes, &moe.down_experts)?;

        let slot = cache.take(backend, layer, *expert, layout.total, |buf, at| {
            // The fill runs only when the device does not hold the expert, so
            // the scope names exactly the bytes a miss moved onto the card.
            let _site = kernels::UploadScope::new("experts");
            backend.upload_at(buf, at + layout.gate, gate)?;
            backend.upload_at(buf, at + layout.up, up)?;
            backend.upload_at(buf, at + layout.down, down)?;
            Ok(())
        })?;
        scratch.gate_offsets[at] = (slot + layout.gate) as u64;
        scratch.up_offsets[at] = (slot + layout.up) as u64;
        scratch.down_offsets[at] = (slot + layout.down) as u64;
    }
    // The weight of every pair, in the order of the slots. An upload writes the
    // whole buffer, and the buffer is larger than the pairs of a last chunk
    // that is shorter than the window, so the list is padded to its size.
    let mut weights = pairs.weight_of.clone();
    weights.resize(scratch.gate_offsets.len(), 0.0);
    {
        let _site = kernels::UploadScope::new("moe.route");
        backend.upload_into(&mut scratch.weights, &f32_bytes(&weights))?;
    }
    Ok(())
}

/// The feed-forward of the experts a window of tokens routed to.
///
/// `x` holds `shape.hidden` floats per token and `out` receives `shape.hidden`
/// floats per token. Every expert of the window is read once for all the tokens
/// routed to it, so a row of the answer is the same sum, in the same order, as
/// the gathered product of a single token.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moe_window_compute<B: Backend>(
    backend: &B,
    index: &WeightIndex,
    cache: &ExpertCache<B>,
    moe: &MoeTensors,
    shape: &MoeShape,
    pairs: &WindowPairs,
    tokens: usize,
    x: &B::Buf,
    out: &mut B::Buf,
    scratch: &mut WindowMoeScratch<B>,
) -> Result<(), EngineError> {
    let h = shape.hidden;
    let gate_meta = index.get(&moe.gate_experts)?;
    let up_meta = index.get(&moe.up_experts)?;
    let down_meta = index.get(&moe.down_experts)?;
    let slab = cache.slab().ok_or_else(|| {
        EngineError::MissingTensor("the slab of the experts is not there".to_string())
    })?;

    let count = pairs.experts.len();
    let used = pairs.token_of.len();

    // A pair reads the activation of its token and writes a row of its own, so
    // the two row lists are different: the activation is not copied into a row
    // per pair, and the token that uses two experts is one row of `x` and two
    // rows of `y`. The gate and the up projection read the activation of the
    // token; the down projection reads the SwiGLU of the pair, whose rows are
    // the slots.
    scratch.token_rows.clear();
    scratch.token_rows.extend(
        pairs
            .slots
            .iter()
            .map(|slot| pairs.token_of[*slot as usize]),
    );
    backend.gemm_gather_pairs(
        gate_meta.ty,
        slab,
        &scratch.gate_offsets[..count],
        shape.width,
        h,
        count,
        &pairs.starts,
        &scratch.token_rows,
        &pairs.slots,
        x,
        &mut scratch.gate,
    )?;
    backend.gemm_gather_pairs(
        up_meta.ty,
        slab,
        &scratch.up_offsets[..count],
        shape.width,
        h,
        count,
        &pairs.starts,
        &scratch.token_rows,
        &pairs.slots,
        x,
        &mut scratch.up,
    )?;
    backend.silu_mul(
        &scratch.gate,
        &scratch.up,
        used * shape.width,
        &mut scratch.tmp,
    )?;
    backend.gemm_gather_pairs(
        down_meta.ty,
        slab,
        &scratch.down_offsets[..count],
        h,
        shape.width,
        count,
        &pairs.starts,
        &pairs.slots,
        &pairs.slots,
        &scratch.tmp,
        &mut scratch.down,
    )?;

    // The answer of a token is the weighted sum of the pairs of that token, and
    // the whole window is one launch: the lists a token owns are named on the
    // host and copied by the kernel call, so nothing is gathered for a token
    // before it is summed.
    backend.weighted_sum_rows(
        &scratch.down,
        &scratch.weights,
        &pairs.first_of,
        &pairs.count_of,
        &mut scratch.first_of,
        &mut scratch.count_of,
        tokens,
        h,
        out,
    )?;
    Ok(())
}
