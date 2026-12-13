pub mod error;
pub mod expert_cache;
pub mod graph_plan;
pub mod moe;
pub mod moe_forward;
pub mod qwen4exp;
pub mod qwen4exp_model;
pub mod residency;
pub mod sample;
pub mod sparse_attention;

pub use error::EngineError;
pub use expert_cache::ExpertCache;
pub use sample::{sample_greedy, sample_top_k_top_p, Rng};

use std::collections::HashMap;

use gguf::GgufModel;
use kernels::{Backend, KvDType, RopeParams};
use model::{ArchConfig, LayerMap, LayerTensors, MoeTensors, RotaryConvention};
use quant::GgmlType;

use crate::expert_cache::ExpertCache as Experts;
use crate::residency::Residency;

/// Where one tensor of a model lives, and what it is.
#[derive(Debug, Clone, Copy)]
struct TensorMeta {
    ty: GgmlType,
    rows: usize,
    cols: usize,
    /// The third dimension, for a tensor that stacks one matrix per expert.
    experts: usize,
    bytes: usize,
    shard: usize,
    start: usize,
}

impl TensorMeta {
    /// The bytes of one expert of a tensor that stacks experts.
    fn expert_bytes(&self) -> Result<usize, EngineError> {
        let elements = (self.cols as u64) * (self.rows as u64);
        let per = quant::byte_len(self.ty.id(), elements)?;
        if per * self.experts != self.bytes {
            return Err(EngineError::UnsupportedShape(format!(
                "a tensor of {} bytes does not divide into {} experts of {} bytes",
                self.bytes, self.experts, per
            )));
        }
        Ok(per)
    }
}

/// Every tensor of a model, by name.
///
/// The engine opens the model itself, so the bytes of a tensor are read from
/// the memory map of its shard when the tensor is needed instead of being
/// copied into the engine when it is built.
struct WeightIndex {
    tensors: HashMap<String, TensorMeta>,
}

impl WeightIndex {
    fn build(model: &GgufModel) -> Result<WeightIndex, EngineError> {
        let mut tensors = HashMap::new();
        for (shard_index, shard) in model.shards().iter().enumerate() {
            for info in &shard.file.tensors {
                let ty = GgmlType::from_id(info.ggml_type).map_err(|_| {
                    EngineError::UnsupportedQuant {
                        name: info.name.clone(),
                        ty: info.ggml_type,
                    }
                })?;
                let bytes = quant::byte_len(info.ggml_type, info.element_count())?;
                let cols = info.dims.first().copied().unwrap_or(1) as usize;
                let rows = info.dims.get(1).copied().unwrap_or(1) as usize;
                let experts = info.dims.get(2).copied().unwrap_or(1) as usize;
                tensors.insert(
                    info.name.clone(),
                    TensorMeta {
                        ty,
                        rows,
                        cols,
                        experts,
                        bytes,
                        shard: shard_index,
                        start: (shard.data_start + info.offset) as usize,
                    },
                );
            }
        }
        Ok(WeightIndex { tensors })
    }

    fn get(&self, name: &str) -> Result<TensorMeta, EngineError> {
        self.tensors
            .get(name)
            .copied()
            .ok_or_else(|| EngineError::MissingTensor(name.to_owned()))
    }
}

/// The bytes of a tensor, in the memory map of the shard that holds it.
fn host_bytes<'s>(
    model: &'s GgufModel,
    index: &WeightIndex,
    name: &str,
) -> Result<&'s [u8], EngineError> {
    let meta = index.get(name)?;
    let shard = model
        .shards()
        .get(meta.shard)
        .ok_or_else(|| EngineError::MissingTensor(name.to_owned()))?;
    shard
        .bytes()
        .get(meta.start..meta.start + meta.bytes)
        .ok_or_else(|| EngineError::MissingTensor(name.to_owned()))
}

/// The bytes of one block of a weight type.
fn block_bytes(ty: GgmlType) -> usize {
    ty.type_size()
}

/// The block of a type, once the bytes of one expert are known to be a whole
/// number of them.
///
/// An expert that is not a whole number of blocks cannot be read by a kernel
/// that walks blocks, whatever offset it is given, so the model is refused by
/// name here rather than somewhere inside a launch.
fn whole_blocks(ty: GgmlType, expert_bytes: usize, name: &str) -> Result<usize, EngineError> {
    let block = block_bytes(ty);
    if !expert_bytes.is_multiple_of(block) {
        return Err(EngineError::UnsupportedShape(format!(
            "one expert of {name} is {expert_bytes} bytes, which is not a whole number of the \
             {block}-byte blocks of its type"
        )));
    }
    Ok(block)
}

/// The smallest multiple of `alignment` that is not below `value`.
fn align_up(value: usize, alignment: usize) -> usize {
    if alignment == 0 {
        return value;
    }
    value.div_ceil(alignment) * alignment
}

/// Where the three projections of one expert sit inside the device buffer that
/// holds it.
///
/// A model may hold its three expert tensors in three different quantisations
/// -- a real mixture-of-experts model does -- and a kernel reads a group from a
/// whole number of its own blocks, so each group starts at an offset that is a
/// multiple of the block of the type it holds, and the gaps between them are
/// padding.
#[derive(Debug, Clone, Copy)]
struct ExpertLayout {
    /// The gate projection starts the buffer, so its own block needs no
    /// alignment.
    gate: usize,
    up: usize,
    down: usize,
    /// The bytes of the buffer that holds one expert of this layer.
    total: usize,
}

/// The bytes of one expert of a tensor that stacks experts.
fn expert_slice<'s>(
    host: &'s [u8],
    expert: usize,
    bytes: usize,
    name: &str,
) -> Result<&'s [u8], EngineError> {
    let at = expert * bytes;
    host.get(at..at + bytes)
        .ok_or_else(|| EngineError::UnsupportedShape(format!("expert {expert} is outside {name}")))
}

/// The bytes of a list of f32 values, as the device reads them.
fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The layout of one expert of a mixture-of-experts layer.
fn expert_layout(
    gate: &TensorMeta,
    up: &TensorMeta,
    down: &TensorMeta,
    moe: &MoeTensors,
) -> Result<ExpertLayout, EngineError> {
    let gate_bytes = gate.expert_bytes()?;
    let up_bytes = up.expert_bytes()?;
    let down_bytes = down.expert_bytes()?;
    whole_blocks(gate.ty, gate_bytes, &moe.gate_experts)?;
    let up_block = whole_blocks(up.ty, up_bytes, &moe.up_experts)?;
    let down_block = whole_blocks(down.ty, down_bytes, &moe.down_experts)?;
    let up_at = align_up(gate_bytes, up_block);
    let down_at = align_up(up_at + up_bytes, down_block);
    Ok(ExpertLayout {
        gate: 0,
        up: up_at,
        down: down_at,
        total: down_at + down_bytes,
    })
}

/// The least common multiple of two block sizes.
///
/// A slot of the slab of experts is read by one kernel per projection, and
/// each kernel reads whole blocks of its own type, so a slot has to start on a
/// boundary every type of the layout agrees on. A real model mixes types --
/// the down projection of a Q4_K_M model is Q6_K -- and 144 and 210 do not
/// divide each other.
fn lcm(a: usize, b: usize) -> usize {
    if a == 0 || b == 0 {
        return 0;
    }
    let (mut x, mut y) = (a, b);
    while y != 0 {
        let rest = x % y;
        x = y;
        y = rest;
    }
    a / x * b
}

/// Splits the budget of a device between the weights that stream and the
/// experts that stay.
///
/// The weights that are not experts are used by every token, so a device that
/// can hold all of them holds them: they are uploaded once and never again. A
/// device that cannot holds what one token needs at a time -- the embedding, the
/// output head and two layers, the one being computed and the one being moved
/// in -- and the rest of the budget is left to the experts.
///
/// The experts are never left less than the experts one token routes to: a
/// forward pass takes a slot for every routed expert before it computes any of
/// them, so a slab that holds fewer would have one expert's weights overwritten
/// by the next and answer with the wrong numbers.
fn split_budget(
    total: usize,
    map: &LayerMap,
    index: &WeightIndex,
    slot_bytes: usize,
    used: usize,
) -> Result<(usize, Option<usize>), EngineError> {
    if map.layers.iter().all(|layer| layer.moe.is_none()) {
        return Ok((total, None));
    }

    let mut fixed = 0usize;
    for name in [
        Some(&map.token_embd),
        Some(&map.output_norm),
        map.output.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        fixed = fixed.saturating_add(index.get(name)?.bytes);
    }

    let mut heaviest = 0usize;
    let mut all = fixed;
    for layer in &map.layers {
        let mut bytes = 0usize;
        for name in layer_tensors(layer) {
            bytes = bytes.saturating_add(index.get(&name)?.bytes);
        }
        heaviest = heaviest.max(bytes);
        all = all.saturating_add(bytes);
    }

    let working = if all <= total {
        all
    } else {
        fixed.saturating_add(heaviest.saturating_mul(2))
    };
    let experts_needed = slot_bytes.saturating_mul(used);
    let weights = total.min(working).min(total.saturating_sub(experts_needed));
    Ok((weights, Some(total - weights)))
}

/// The tensors of one layer that a forward pass moves onto the device one at a
/// time.
///
/// The expert tensors are not here: a mixture-of-experts layer moves only the
/// experts a token uses, so the whole tensor never has to fit.
fn layer_tensors(layer: &LayerTensors) -> Vec<String> {
    let mut names = vec![
        layer.attn_norm.clone(),
        layer.attn_q.clone(),
        layer.attn_k.clone(),
        layer.attn_v.clone(),
        layer.attn_output.clone(),
        layer.ffn_norm.clone(),
    ];
    for name in [
        &layer.attn_q_norm,
        &layer.attn_k_norm,
        &layer.ffn_gate,
        &layer.ffn_up,
        &layer.ffn_down,
    ]
    .into_iter()
    .flatten()
    {
        names.push(name.clone());
    }
    if let Some(moe) = &layer.moe {
        names.push(moe.router.clone());
        for name in [
            &moe.shared_gate_input,
            &moe.shared_gate,
            &moe.shared_up,
            &moe.shared_down,
        ]
        .into_iter()
        .flatten()
        {
            names.push(name.clone());
        }
    }
    names
}

/// The tensors a forward pass moves onto the device one at a time.
fn streamed_tensors(map: &LayerMap) -> Vec<String> {
    let mut names = vec![map.token_embd.clone(), map.output_norm.clone()];
    if let Some(output) = &map.output {
        names.push(output.clone());
    }
    for layer in &map.layers {
        names.extend(layer_tensors(layer));
    }
    names
}

struct Scratch<B: Backend> {
    x: B::Buf,
    x_tmp: B::Buf,
    xb: B::Buf,
    q: B::Buf,
    k: B::Buf,
    v: B::Buf,
    attn: B::Buf,
    proj: B::Buf,
    gate: B::Buf,
    gate_tmp: B::Buf,
    up: B::Buf,
    ffn_out: B::Buf,
    logits: B::Buf,
    /// One score per expert, from the router.
    router: B::Buf,
    /// The output of one expert, or of the shared expert.
    expert_out: B::Buf,
    /// One value: the gate of the shared expert.
    scalar: B::Buf,
    /// The gate projection of every routed expert, one after the other.
    moe_gate: B::Buf,
    /// The up projection of every routed expert.
    moe_up: B::Buf,
    /// The SwiGLU of every routed expert.
    moe_tmp: B::Buf,
    /// The down projection of every routed expert.
    moe_down: B::Buf,
    /// The routing weight of every routed expert.
    moe_weights: B::Buf,
}

/// The buffers a window of tokens is computed in.
///
/// A prompt is read in windows of at most [`kernels::GEMM_MAX_BATCH`] tokens:
/// the projections of a layer are computed for the whole window at once, so the
/// weights of the layer are read once for the window instead of once for every
/// token of it.
struct Window<B: Backend> {
    /// The residual stream of every token of the window.
    x: B::Buf,
    /// The normalised stream of every token.
    xb: B::Buf,
    /// A second stream, so an addition never writes what it reads.
    x_tmp: B::Buf,
    q: B::Buf,
    k: B::Buf,
    v: B::Buf,
    attn: B::Buf,
    proj: B::Buf,
    gate: B::Buf,
    up: B::Buf,
    gate_tmp: B::Buf,
    ffn_out: B::Buf,
}

/// What a device may hold of a model.
enum Budget {
    /// Everything the model needs.
    Unbounded,
    /// This many bytes of weights and experts together, split by the engine.
    Total(usize),
    /// What the weights that stream may take, and what the experts may take.
    Split {
        weights: Option<usize>,
        experts: Option<usize>,
    },
}

pub struct Engine<B: Backend> {
    backend: B,
    model: GgufModel,
    index: WeightIndex,
    cfg: ArchConfig,
    map: LayerMap,
    residency: Residency<B>,
    experts: Experts<B>,
    k_cache: Vec<B::Buf>,
    v_cache: Vec<B::Buf>,
    ctx: usize,
    scratch: Scratch<B>,
    /// The buffers of a window of tokens, made when a prompt is first read.
    window: Option<Window<B>>,
}

impl<B: Backend> Engine<B> {
    /// An engine that keeps every weight it touches on the device.
    ///
    /// The engine opens the model again for itself, so the weights it reads
    /// do not depend on the caller keeping its own mapping alive.
    pub fn new(
        backend: B,
        model: &GgufModel,
        cfg: &ArchConfig,
        map: &LayerMap,
        ctx: usize,
    ) -> Result<Engine<B>, EngineError> {
        Engine::build(backend, model, cfg, map, ctx, Budget::Unbounded)
    }

    /// An engine that may hold `weight_budget_bytes` of weights and experts on
    /// the device and streams the rest from the file.
    ///
    /// A model larger than the budget runs, slowly: the weights of a layer are
    /// moved onto the device while the layer is computed and given back when
    /// the next layer needs the room. The answers are the same either way.
    ///
    /// The budget is the budget of the whole device. A mixture-of-experts model
    /// spends it on the weights every token uses first and on the experts the
    /// tokens route to with what is left, so an expert that has been used stays
    /// on the device until the room is needed for another.
    pub fn with_weight_budget(
        backend: B,
        model: &GgufModel,
        cfg: &ArchConfig,
        map: &LayerMap,
        ctx: usize,
        weight_budget_bytes: usize,
    ) -> Result<Engine<B>, EngineError> {
        Engine::build(
            backend,
            model,
            cfg,
            map,
            ctx,
            Budget::Total(weight_budget_bytes),
        )
    }

    /// An engine with a budget for the weights that stream and a budget for the
    /// experts, stated apart.
    ///
    /// `None` is no budget: the device keeps everything it is given of that
    /// kind.
    pub fn with_budgets(
        backend: B,
        model: &GgufModel,
        cfg: &ArchConfig,
        map: &LayerMap,
        ctx: usize,
        weights: Option<usize>,
        experts: Option<usize>,
    ) -> Result<Engine<B>, EngineError> {
        Engine::build(
            backend,
            model,
            cfg,
            map,
            ctx,
            Budget::Split { weights, experts },
        )
    }

    fn build(
        backend: B,
        model: &GgufModel,
        cfg: &ArchConfig,
        map: &LayerMap,
        ctx: usize,
        budget: Budget,
    ) -> Result<Engine<B>, EngineError> {
        if cfg.key_length != cfg.value_length {
            return Err(EngineError::UnsupportedShape(
                "slice 1 requires key_length == value_length".into(),
            ));
        }

        let model = model.reopen().map_err(|source| EngineError::Open {
            path: "the model".to_owned(),
            source,
        })?;
        let index = WeightIndex::build(&model)?;

        // How large one expert of a layer is, and how large all of them are
        // together. The largest expert is also the size of a slot of the slab
        // the experts live in, and every expert of the model is what a cache
        // without a budget has to hold.
        let mut slot_bytes = 0usize;
        let mut all_expert_bytes = 0usize;
        for layer in &map.layers {
            let Some(moe) = &layer.moe else {
                continue;
            };
            let gate_meta = index.get(&moe.gate_experts)?;
            let up_meta = index.get(&moe.up_experts)?;
            let down_meta = index.get(&moe.down_experts)?;
            let layout = expert_layout(&gate_meta, &up_meta, &down_meta, moe)?;
            // A slot holds one expert of this layer and starts on a boundary
            // every projection of it can be read from.
            let slot = align_up(
                layout.total,
                lcm(
                    lcm(gate_meta.ty.type_size(), up_meta.ty.type_size()),
                    down_meta.ty.type_size(),
                ),
            );
            slot_bytes = slot_bytes.max(slot);
            all_expert_bytes =
                all_expert_bytes.saturating_add(slot.saturating_mul(cfg.expert_count.unwrap_or(0)));
        }

        let (weight_budget, expert_budget) = match budget {
            Budget::Unbounded => (None, None),
            Budget::Total(total) => {
                let (weights, experts) = split_budget(
                    total,
                    map,
                    &index,
                    slot_bytes,
                    cfg.expert_used_count.unwrap_or(0),
                )?;
                (Some(weights), experts)
            }
            Budget::Split { weights, experts } => (weights, experts),
        };

        // A budget that cannot hold the largest weight a forward pass streams
        // can never work, and the user is told at load rather than at the first
        // token. The expert tensors are left out: only the experts a token
        // routes to are moved onto the device, and those are checked here on
        // their own.
        if let Some(budget) = weight_budget {
            let mut worst: Option<(String, usize)> = None;
            for name in streamed_tensors(map) {
                let meta = index.get(&name)?;
                if meta.bytes > budget && worst.as_ref().is_none_or(|(_, b)| meta.bytes > *b) {
                    worst = Some((name, meta.bytes));
                }
            }
            if let Some((name, bytes)) = worst {
                return Err(EngineError::WeightTooLarge {
                    name,
                    bytes,
                    budget,
                });
            }
        }

        // The experts one token routes to all have to be on the device at once:
        // a forward pass takes a slot for each of them before it computes any of
        // them, and a slab that holds fewer would have the weights of one
        // overwritten by the next. So a budget that holds fewer slots than a
        // token routes to is refused here, by name, instead of answering with
        // the wrong numbers.
        if let Some(budget) = expert_budget {
            for (i, layer) in map.layers.iter().enumerate() {
                let Some(moe) = &layer.moe else {
                    continue;
                };
                let gate_meta = index.get(&moe.gate_experts)?;
                let up_meta = index.get(&moe.up_experts)?;
                let down_meta = index.get(&moe.down_experts)?;
                let layout = expert_layout(&gate_meta, &up_meta, &down_meta, moe)?;
                let slot = align_up(
                    layout.total,
                    lcm(
                        lcm(gate_meta.ty.type_size(), up_meta.ty.type_size()),
                        down_meta.ty.type_size(),
                    ),
                );
                if slot > budget {
                    return Err(EngineError::WeightTooLarge {
                        name: format!("one expert of layer {i}"),
                        bytes: slot,
                        budget,
                    });
                }
            }

            let used = cfg.expert_used_count.unwrap_or(0);
            let needed = slot_bytes.saturating_mul(used);
            if needed > budget {
                return Err(EngineError::WeightTooLarge {
                    name: format!("the {used} experts one token routes to"),
                    bytes: needed,
                    budget,
                });
            }
        }

        let kv_elems = ctx * cfg.head_count_kv * cfg.key_length;
        let mut k_cache = Vec::with_capacity(cfg.block_count);
        let mut v_cache = Vec::with_capacity(cfg.block_count);
        for _ in 0..cfg.block_count {
            k_cache.push(backend.alloc(kv_elems * 2)?);
            v_cache.push(backend.alloc(kv_elems * 2)?);
        }

        let h = cfg.embedding_length;
        let q_dim = cfg.head_count * cfg.key_length;
        let kv_dim = cfg.head_count_kv * cfg.key_length;
        let f = cfg
            .feed_forward_length
            .max(cfg.expert_ffn_length.unwrap_or(0))
            .max(cfg.shared_expert_ffn_length.unwrap_or(0));
        let experts = cfg.expert_count.unwrap_or(0);
        // The routed experts of a layer are computed together. A model without
        // experts still allocates one slot, so no buffer is ever empty.
        let used = cfg.expert_used_count.unwrap_or(0).max(1);
        let expert_width = cfg.expert_ffn_length.unwrap_or(0).max(1);

        let scratch = Scratch {
            x: backend.alloc(h * 4)?,
            x_tmp: backend.alloc(h * 4)?,
            xb: backend.alloc(h * 4)?,
            q: backend.alloc(q_dim * 4)?,
            k: backend.alloc(kv_dim * 4)?,
            v: backend.alloc(kv_dim * 4)?,
            attn: backend.alloc(q_dim * 4)?,
            proj: backend.alloc(h * 4)?,
            gate: backend.alloc(f * 4)?,
            gate_tmp: backend.alloc(f * 4)?,
            up: backend.alloc(f * 4)?,
            ffn_out: backend.alloc(h * 4)?,
            logits: backend.alloc(cfg.vocab_size * 4)?,
            router: backend.alloc(experts * 4)?,
            expert_out: backend.alloc(h * 4)?,
            scalar: backend.alloc(4)?,
            // The routed experts of a layer are computed together, so their
            // activations sit one after the other: `used` blocks of `width`
            // floats for the gate, the up and the SwiGLU, and of `h` floats
            // for the down projection.
            moe_gate: backend.alloc(used * expert_width * 4)?,
            moe_up: backend.alloc(used * expert_width * 4)?,
            moe_tmp: backend.alloc(used * expert_width * 4)?,
            moe_down: backend.alloc(used * h * 4)?,
            moe_weights: backend.alloc(used * 4)?,
        };

        Ok(Engine {
            backend,
            model,
            index,
            cfg: cfg.clone(),
            map: map.clone(),
            residency: Residency::new(weight_budget),
            experts: Experts::new(expert_budget, slot_bytes, all_expert_bytes),
            k_cache,
            v_cache,
            ctx,
            scratch,
            window: None,
        })
    }

    /// Slice 1 needs no cache clearing: attention only reads positions 0..=pos and
    /// every position is written before it is read, so a new sequence simply starts at 0.
    pub fn reset(&mut self) {}

    /// The backend this engine runs on. It lets a caller ask the backend how
    /// much device memory it holds, which is what the bench reports.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// The bytes of weights the device holds right now.
    pub fn resident_bytes(&self) -> usize {
        self.residency.used()
    }

    /// How many tensors the device holds right now.
    pub fn resident_tensors(&self) -> usize {
        self.residency.len()
    }

    /// The budget of weight bytes this engine was given, when it has one.
    pub fn weight_budget(&self) -> Option<usize> {
        self.residency.budget()
    }

    /// How many experts the device holds right now.
    pub fn resident_experts(&self) -> usize {
        self.experts.len()
    }

    /// The bytes of experts the device holds right now.
    pub fn resident_expert_bytes(&self) -> usize {
        self.experts.used()
    }

    /// The budget of expert bytes this engine was given, when it has one.
    pub fn expert_budget(&self) -> Option<usize> {
        self.experts.budget()
    }

    /// What the device measured since it last forgot its counters, or `None`
    /// when the device does not measure.
    ///
    /// The counters are taken by the backend, so a caller that wants the
    /// numbers of one run calls [`Engine::reset_stats`] before it.
    pub fn stats(&self) -> Option<kernels::BackendStats> {
        self.backend.stats()
    }

    /// Forgets the counters of the device, so a measurement starts from zero.
    pub fn reset_stats(&self) {
        self.backend.reset_stats();
    }

    pub fn forward(&mut self, token: u32, pos: usize) -> Result<Vec<f32>, EngineError> {
        if pos >= self.ctx {
            return Err(EngineError::ContextExceeded { pos, ctx: self.ctx });
        }
        let cfg = self.cfg.clone();
        let eps = cfg.rms_norm_eps;
        let h = cfg.embedding_length;
        let f = cfg.feed_forward_length;

        let emb_name = self.map.token_embd.clone();
        let emb = self.index.get(&emb_name)?;
        if token as usize >= emb.rows {
            return Err(EngineError::UnsupportedShape(format!(
                "token {token} is outside the vocabulary of {} entries",
                emb.rows
            )));
        }
        {
            let host = host_bytes(&self.model, &self.index, &emb_name)?;
            let buf = self.residency.take(&self.backend, &emb_name, host)?;
            self.backend.gather_row(
                emb.ty,
                buf,
                emb.rows,
                emb.cols,
                token as usize,
                &mut self.scratch.x,
            )?;
        }

        for i in 0..cfg.block_count {
            let lt = self.map.layers[i].clone();

            {
                let host = host_bytes(&self.model, &self.index, &lt.attn_norm)?;
                let buf = self.residency.take(&self.backend, &lt.attn_norm, host)?;
                self.backend
                    .rmsnorm(&self.scratch.x, buf, h, eps, &mut self.scratch.xb)?;
            }

            {
                let meta = self.index.get(&lt.attn_q)?;
                let host = host_bytes(&self.model, &self.index, &lt.attn_q)?;
                let buf = self.residency.take(&self.backend, &lt.attn_q, host)?;
                self.backend.gemv(
                    meta.ty,
                    buf,
                    meta.rows,
                    meta.cols,
                    &self.scratch.xb,
                    &mut self.scratch.q,
                )?;
            }

            {
                let meta = self.index.get(&lt.attn_k)?;
                let host = host_bytes(&self.model, &self.index, &lt.attn_k)?;
                let buf = self.residency.take(&self.backend, &lt.attn_k, host)?;
                self.backend.gemv(
                    meta.ty,
                    buf,
                    meta.rows,
                    meta.cols,
                    &self.scratch.xb,
                    &mut self.scratch.k,
                )?;
            }

            {
                let meta = self.index.get(&lt.attn_v)?;
                let host = host_bytes(&self.model, &self.index, &lt.attn_v)?;
                let buf = self.residency.take(&self.backend, &lt.attn_v, host)?;
                self.backend.gemv(
                    meta.ty,
                    buf,
                    meta.rows,
                    meta.cols,
                    &self.scratch.xb,
                    &mut self.scratch.v,
                )?;
            }

            if let Some(name) = &lt.attn_q_norm {
                let host = host_bytes(&self.model, &self.index, name)?;
                let buf = self.residency.take(&self.backend, name, host)?;
                self.backend.rmsnorm_heads(
                    &mut self.scratch.q,
                    buf,
                    cfg.head_count,
                    cfg.key_length,
                    eps,
                )?;
            }
            if let Some(name) = &lt.attn_k_norm {
                let host = host_bytes(&self.model, &self.index, name)?;
                let buf = self.residency.take(&self.backend, name, host)?;
                self.backend.rmsnorm_heads(
                    &mut self.scratch.k,
                    buf,
                    cfg.head_count_kv,
                    cfg.key_length,
                    eps,
                )?;
            }

            // The architecture decides which pairs of a head are rotated, so
            // the engine asks for the convention the configuration carries
            // rather than assuming one.
            for (buf, heads) in [
                (&mut self.scratch.q, cfg.head_count),
                (&mut self.scratch.k, cfg.head_count_kv),
            ] {
                let params = RopeParams {
                    heads,
                    head_dim: cfg.key_length,
                    rope_dim: cfg.rope_dimension_count,
                    pos,
                    base: cfg.rope_theta,
                    freq_scale: cfg.rope_freq_scale,
                    mscale: cfg.rope_mscale,
                };
                match cfg.rotary {
                    RotaryConvention::Norm => self.backend.rope_norm(buf, params)?,
                    RotaryConvention::NeoX => self.backend.rope_neox(buf, params)?,
                    other => {
                        return Err(EngineError::Unsupported(format!(
                            "this build does not implement the {} rotary convention",
                            other.label()
                        )))
                    }
                }
            }

            self.backend.kv_write(
                &mut self.k_cache[i],
                &mut self.v_cache[i],
                &self.scratch.k,
                &self.scratch.v,
                cfg.head_count_kv,
                cfg.key_length,
                cfg.value_length,
                pos,
            )?;

            self.backend.attention_decode(
                &self.scratch.q,
                &self.k_cache[i],
                &self.v_cache[i],
                KvDType::F16,
                cfg.head_count,
                cfg.head_count_kv,
                cfg.key_length,
                pos,
                &mut self.scratch.attn,
            )?;

            {
                let meta = self.index.get(&lt.attn_output)?;
                let host = host_bytes(&self.model, &self.index, &lt.attn_output)?;
                let buf = self.residency.take(&self.backend, &lt.attn_output, host)?;
                self.backend.gemv(
                    meta.ty,
                    buf,
                    meta.rows,
                    meta.cols,
                    &self.scratch.attn,
                    &mut self.scratch.proj,
                )?;
            }

            self.backend.add(
                &self.scratch.x,
                &self.scratch.proj,
                h,
                &mut self.scratch.x_tmp,
            )?;
            std::mem::swap(&mut self.scratch.x, &mut self.scratch.x_tmp);

            {
                let host = host_bytes(&self.model, &self.index, &lt.ffn_norm)?;
                let buf = self.residency.take(&self.backend, &lt.ffn_norm, host)?;
                self.backend
                    .rmsnorm(&self.scratch.x, buf, h, eps, &mut self.scratch.xb)?;
            }

            match (&lt.moe, &lt.ffn_gate, &lt.ffn_up, &lt.ffn_down) {
                (Some(moe), None, None, None) => {
                    self.moe_layer(i, moe, h)?;
                }
                (None, Some(gate), Some(up), Some(down)) => {
                    {
                        let meta = self.index.get(gate)?;
                        let host = host_bytes(&self.model, &self.index, gate)?;
                        let buf = self.residency.take(&self.backend, gate, host)?;
                        self.backend.gemv(
                            meta.ty,
                            buf,
                            meta.rows,
                            meta.cols,
                            &self.scratch.xb,
                            &mut self.scratch.gate,
                        )?;
                    }
                    {
                        let meta = self.index.get(up)?;
                        let host = host_bytes(&self.model, &self.index, up)?;
                        let buf = self.residency.take(&self.backend, up, host)?;
                        self.backend.gemv(
                            meta.ty,
                            buf,
                            meta.rows,
                            meta.cols,
                            &self.scratch.xb,
                            &mut self.scratch.up,
                        )?;
                    }
                    self.backend.silu_mul(
                        &self.scratch.gate,
                        &self.scratch.up,
                        f,
                        &mut self.scratch.gate_tmp,
                    )?;
                    {
                        let meta = self.index.get(down)?;
                        let host = host_bytes(&self.model, &self.index, down)?;
                        let buf = self.residency.take(&self.backend, down, host)?;
                        self.backend.gemv(
                            meta.ty,
                            buf,
                            meta.rows,
                            meta.cols,
                            &self.scratch.gate_tmp,
                            &mut self.scratch.ffn_out,
                        )?;
                    }
                }
                _ => {
                    return Err(EngineError::UnsupportedShape(format!(
                        "layer {i} has a feed-forward that is neither dense nor a mixture of \
                         experts"
                    )))
                }
            }

            self.backend.add(
                &self.scratch.x,
                &self.scratch.ffn_out,
                h,
                &mut self.scratch.x_tmp,
            )?;
            std::mem::swap(&mut self.scratch.x, &mut self.scratch.x_tmp);
        }

        {
            let host = host_bytes(&self.model, &self.index, &self.map.output_norm)?;
            let buf = self
                .residency
                .take(&self.backend, &self.map.output_norm, host)?;
            self.backend
                .rmsnorm(&self.scratch.x, buf, h, eps, &mut self.scratch.xb)?;
        }

        let head_name = self
            .map
            .output
            .clone()
            .unwrap_or_else(|| self.map.token_embd.clone());
        {
            let meta = self.index.get(&head_name)?;
            let host = host_bytes(&self.model, &self.index, &head_name)?;
            let buf = self.residency.take(&self.backend, &head_name, host)?;
            self.backend.gemv(
                meta.ty,
                buf,
                meta.rows,
                meta.cols,
                &self.scratch.xb,
                &mut self.scratch.logits,
            )?;
        }

        self.backend.sync()?;

        let mut raw = vec![0u8; cfg.vocab_size * 4];
        self.backend.download(&self.scratch.logits, &mut raw)?;
        Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// The prompt read as windows of tokens, starting at position `start`.
    ///
    /// The answer is the logits of the last token, the values the same prompt
    /// gives when it is read one token at a time: a row of a batched projection
    /// is the sum of the row of the projection of one vector, in the same
    /// order, and every operation that is not a projection is run for each
    /// token at its own position.
    ///
    /// The weights of a layer are read once for a window instead of once for
    /// every token of it, which is what a prompt costs: a projection reads
    /// every byte of its weights to multiply it by one activation, and a window
    /// multiplies each of them by all of its activations.
    ///
    /// A model whose feed-forward is a mixture of experts is read one token at
    /// a time, because the experts a token routes to are fetched for that token
    /// alone.
    pub fn forward_prompt(
        &mut self,
        tokens: &[u32],
        start: usize,
    ) -> Result<Vec<f32>, EngineError> {
        if tokens.is_empty() {
            return Err(EngineError::EmptyPrompt);
        }
        let last = start + tokens.len() - 1;
        if last >= self.ctx {
            return Err(EngineError::ContextExceeded {
                pos: last,
                ctx: self.ctx,
            });
        }
        if self.map.layers.iter().any(|layer| layer.moe.is_some()) {
            let mut logits = Vec::new();
            for (offset, token) in tokens.iter().enumerate() {
                logits = self.forward(*token, start + offset)?;
            }
            return Ok(logits);
        }

        let cfg = self.cfg.clone();
        let h = cfg.embedding_length;
        let q_dim = cfg.head_count * cfg.key_length;
        let kv_dim = cfg.head_count_kv * cfg.key_length;
        let f = cfg.feed_forward_length;
        let most = kernels::GEMM_MAX_BATCH;
        if self.window.is_none() {
            let backend = &self.backend;
            self.window = Some(Window {
                x: backend.alloc(most * h * 4)?,
                xb: backend.alloc(most * h * 4)?,
                x_tmp: backend.alloc(most * h * 4)?,
                q: backend.alloc(most * q_dim * 4)?,
                k: backend.alloc(most * kv_dim * 4)?,
                v: backend.alloc(most * kv_dim * 4)?,
                attn: backend.alloc(most * q_dim * 4)?,
                proj: backend.alloc(most * h * 4)?,
                gate: backend.alloc(most * f * 4)?,
                up: backend.alloc(most * f * 4)?,
                gate_tmp: backend.alloc(most * f * 4)?,
                ffn_out: backend.alloc(most * h * 4)?,
            });
        }

        let mut done = 0usize;
        let mut count = 0usize;
        while done < tokens.len() {
            count = (tokens.len() - done).min(most);
            let pos0 = start + done;
            self.window_embed(&tokens[done..done + count])?;
            for i in 0..cfg.block_count {
                self.window_layer(i, count, pos0)?;
            }
            done += count;
        }

        // Only the last token of the last window is asked for its logits: every
        // token before it left its row in the cache and its stream in the
        // window, which is all the next token needs.
        {
            let window = self
                .window
                .as_mut()
                .expect("the window is made before the first token of a prompt");
            self.backend
                .copy_range(&window.x, (count - 1) * h, &mut self.scratch.x, 0, h)?;
        }
        {
            let host = host_bytes(&self.model, &self.index, &self.map.output_norm)?;
            let buf = self
                .residency
                .take(&self.backend, &self.map.output_norm, host)?;
            self.backend.rmsnorm(
                &self.scratch.x,
                buf,
                h,
                cfg.rms_norm_eps,
                &mut self.scratch.xb,
            )?;
        }
        let head_name = self
            .map
            .output
            .clone()
            .unwrap_or_else(|| self.map.token_embd.clone());
        {
            let meta = self.index.get(&head_name)?;
            let host = host_bytes(&self.model, &self.index, &head_name)?;
            let buf = self.residency.take(&self.backend, &head_name, host)?;
            self.backend.gemv(
                meta.ty,
                buf,
                meta.rows,
                meta.cols,
                &self.scratch.xb,
                &mut self.scratch.logits,
            )?;
        }

        self.backend.sync()?;

        let mut raw = vec![0u8; cfg.vocab_size * 4];
        self.backend.download(&self.scratch.logits, &mut raw)?;
        Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// The rows of the embedding of the tokens of a window, one after the other,
    /// in the stream of the window.
    fn window_embed(&mut self, tokens: &[u32]) -> Result<(), EngineError> {
        let emb_name = self.map.token_embd.clone();
        let emb = self.index.get(&emb_name)?;
        let host = host_bytes(&self.model, &self.index, &emb_name)?;
        let buf = self.residency.take(&self.backend, &emb_name, host)?;
        let window = self
            .window
            .as_mut()
            .expect("the window is made before the first token of a prompt");
        for (t, token) in tokens.iter().enumerate() {
            if *token as usize >= emb.rows {
                return Err(EngineError::UnsupportedShape(format!(
                    "token {token} is outside the vocabulary of {} entries",
                    emb.rows
                )));
            }
            self.backend.gather_row(
                emb.ty,
                buf,
                emb.rows,
                emb.cols,
                *token as usize,
                &mut self.scratch.x,
            )?;
            self.backend
                .copy_range(&self.scratch.x, 0, &mut window.x, t * emb.cols, emb.cols)?;
        }
        Ok(())
    }

    /// One layer of a window of `count` tokens that start at position `pos0`.
    ///
    /// Every projection of the layer is computed for the whole window at once,
    /// so its weights are read once; what is not a projection -- the norm of a
    /// vector, the rotation of a token, the row it writes in the cache and the
    /// attention it reads from it -- is run for each token at its own position.
    fn window_layer(&mut self, i: usize, count: usize, pos0: usize) -> Result<(), EngineError> {
        let cfg = self.cfg.clone();
        let eps = cfg.rms_norm_eps;
        let h = cfg.embedding_length;
        let f = cfg.feed_forward_length;
        let q_dim = cfg.head_count * cfg.key_length;
        let kv_dim = cfg.head_count_kv * cfg.key_length;
        let lt = self.map.layers[i].clone();
        let window = self
            .window
            .as_mut()
            .expect("the window is made before the first token of a prompt");

        // The norm of the stream, one vector at a time: a norm is a reduction
        // over one vector, so it is not a projection and cannot be batched.
        {
            let host = host_bytes(&self.model, &self.index, &lt.attn_norm)?;
            let buf = self.residency.take(&self.backend, &lt.attn_norm, host)?;
            for t in 0..count {
                self.backend
                    .copy_range(&window.x, t * h, &mut self.scratch.x, 0, h)?;
                self.backend
                    .rmsnorm(&self.scratch.x, buf, h, eps, &mut self.scratch.xb)?;
                self.backend
                    .copy_range(&self.scratch.xb, 0, &mut window.xb, t * h, h)?;
            }
        }

        // The three projections of the attention: one launch each for the
        // window, so the weights are read once for all of its tokens.
        {
            let meta = self.index.get(&lt.attn_q)?;
            let host = host_bytes(&self.model, &self.index, &lt.attn_q)?;
            let buf = self.residency.take(&self.backend, &lt.attn_q, host)?;
            self.backend.gemm(
                meta.ty,
                buf,
                meta.rows,
                meta.cols,
                count,
                &window.xb,
                &mut window.q,
            )?;
        }
        {
            let meta = self.index.get(&lt.attn_k)?;
            let host = host_bytes(&self.model, &self.index, &lt.attn_k)?;
            let buf = self.residency.take(&self.backend, &lt.attn_k, host)?;
            self.backend.gemm(
                meta.ty,
                buf,
                meta.rows,
                meta.cols,
                count,
                &window.xb,
                &mut window.k,
            )?;
        }
        {
            let meta = self.index.get(&lt.attn_v)?;
            let host = host_bytes(&self.model, &self.index, &lt.attn_v)?;
            let buf = self.residency.take(&self.backend, &lt.attn_v, host)?;
            self.backend.gemm(
                meta.ty,
                buf,
                meta.rows,
                meta.cols,
                count,
                &window.xb,
                &mut window.v,
            )?;
        }

        // The norm of the heads: the same weight for every head of every token,
        // so the whole window is one launch.
        if let Some(name) = &lt.attn_q_norm {
            let host = host_bytes(&self.model, &self.index, name)?;
            let buf = self.residency.take(&self.backend, name, host)?;
            self.backend.rmsnorm_heads(
                &mut window.q,
                buf,
                count * cfg.head_count,
                cfg.key_length,
                eps,
            )?;
        }
        if let Some(name) = &lt.attn_k_norm {
            let host = host_bytes(&self.model, &self.index, name)?;
            let buf = self.residency.take(&self.backend, name, host)?;
            self.backend.rmsnorm_heads(
                &mut window.k,
                buf,
                count * cfg.head_count_kv,
                cfg.key_length,
                eps,
            )?;
        }

        // The rotation of a token, the row it writes in the cache and the
        // attention it reads from it: one token at a time, at its own position.
        for t in 0..count {
            let pos = pos0 + t;
            self.backend
                .copy_range(&window.q, t * q_dim, &mut self.scratch.q, 0, q_dim)?;
            self.backend
                .copy_range(&window.k, t * kv_dim, &mut self.scratch.k, 0, kv_dim)?;
            self.backend
                .copy_range(&window.v, t * kv_dim, &mut self.scratch.v, 0, kv_dim)?;
            for (buf, heads) in [
                (&mut self.scratch.q, cfg.head_count),
                (&mut self.scratch.k, cfg.head_count_kv),
            ] {
                let params = RopeParams {
                    heads,
                    head_dim: cfg.key_length,
                    rope_dim: cfg.rope_dimension_count,
                    pos,
                    base: cfg.rope_theta,
                    freq_scale: cfg.rope_freq_scale,
                    mscale: cfg.rope_mscale,
                };
                match cfg.rotary {
                    RotaryConvention::Norm => self.backend.rope_norm(buf, params)?,
                    RotaryConvention::NeoX => self.backend.rope_neox(buf, params)?,
                    other => {
                        return Err(EngineError::Unsupported(format!(
                            "this build does not implement the {} rotary convention",
                            other.label()
                        )))
                    }
                }
            }
            self.backend.kv_write(
                &mut self.k_cache[i],
                &mut self.v_cache[i],
                &self.scratch.k,
                &self.scratch.v,
                cfg.head_count_kv,
                cfg.key_length,
                cfg.value_length,
                pos,
            )?;
            self.backend.attention_decode(
                &self.scratch.q,
                &self.k_cache[i],
                &self.v_cache[i],
                KvDType::F16,
                cfg.head_count,
                cfg.head_count_kv,
                cfg.key_length,
                pos,
                &mut self.scratch.attn,
            )?;
            self.backend
                .copy_range(&self.scratch.attn, 0, &mut window.attn, t * q_dim, q_dim)?;
        }

        // The projection of the attention output, for the window.
        {
            let meta = self.index.get(&lt.attn_output)?;
            let host = host_bytes(&self.model, &self.index, &lt.attn_output)?;
            let buf = self.residency.take(&self.backend, &lt.attn_output, host)?;
            self.backend.gemm(
                meta.ty,
                buf,
                meta.rows,
                meta.cols,
                count,
                &window.attn,
                &mut window.proj,
            )?;
        }
        // An addition is element-wise, so the residual of the whole window is
        // one launch.
        self.backend
            .add(&window.x, &window.proj, count * h, &mut window.x_tmp)?;
        std::mem::swap(&mut window.x, &mut window.x_tmp);

        // The norm of the feed-forward input, one vector at a time.
        {
            let host = host_bytes(&self.model, &self.index, &lt.ffn_norm)?;
            let buf = self.residency.take(&self.backend, &lt.ffn_norm, host)?;
            for t in 0..count {
                self.backend
                    .copy_range(&window.x, t * h, &mut self.scratch.x, 0, h)?;
                self.backend
                    .rmsnorm(&self.scratch.x, buf, h, eps, &mut self.scratch.xb)?;
                self.backend
                    .copy_range(&self.scratch.xb, 0, &mut window.xb, t * h, h)?;
            }
        }

        // The dense feed-forward of the window. A layer of experts never comes
        // here: such a prompt is read one token at a time.
        let (gate, up, down) = match (&lt.ffn_gate, &lt.ffn_up, &lt.ffn_down) {
            (Some(gate), Some(up), Some(down)) => (gate.clone(), up.clone(), down.clone()),
            _ => {
                return Err(EngineError::UnsupportedShape(format!(
                    "layer {i} has a feed-forward that is neither dense nor a mixture of experts"
                )))
            }
        };
        {
            let meta = self.index.get(&gate)?;
            let host = host_bytes(&self.model, &self.index, &gate)?;
            let buf = self.residency.take(&self.backend, &gate, host)?;
            self.backend.gemm(
                meta.ty,
                buf,
                meta.rows,
                meta.cols,
                count,
                &window.xb,
                &mut window.gate,
            )?;
        }
        {
            let meta = self.index.get(&up)?;
            let host = host_bytes(&self.model, &self.index, &up)?;
            let buf = self.residency.take(&self.backend, &up, host)?;
            self.backend.gemm(
                meta.ty,
                buf,
                meta.rows,
                meta.cols,
                count,
                &window.xb,
                &mut window.up,
            )?;
        }
        // The SwiGLU is element-wise, so the window is one launch.
        self.backend
            .silu_mul(&window.gate, &window.up, count * f, &mut window.gate_tmp)?;
        {
            let meta = self.index.get(&down)?;
            let host = host_bytes(&self.model, &self.index, &down)?;
            let buf = self.residency.take(&self.backend, &down, host)?;
            self.backend.gemm(
                meta.ty,
                buf,
                meta.rows,
                meta.cols,
                count,
                &window.gate_tmp,
                &mut window.ffn_out,
            )?;
        }
        self.backend
            .add(&window.x, &window.ffn_out, count * h, &mut window.x_tmp)?;
        std::mem::swap(&mut window.x, &mut window.x_tmp);
        Ok(())
    }

    /// The feed-forward of a mixture-of-experts layer.
    ///
    /// The router turns the hidden state into one score per expert, the
    /// routing picks the experts a token uses and the weight each carries, and
    /// only those experts are moved onto the device. The device keeps the
    /// experts it has been given for as long as its budget allows, so an
    /// expert a later token routes to again is not uploaded twice. The shared
    /// expert, when the model has one, runs for every token and its output is
    /// scaled by the sigmoid of its own gate.
    ///
    /// The result is left in `ffn_out`, which the caller adds to the residual.
    fn moe_layer(&mut self, layer: usize, moe: &MoeTensors, h: usize) -> Result<(), EngineError> {
        let cfg = self.cfg.clone();
        let expert_count = cfg.expert_count.unwrap_or(0);
        let used = cfg.expert_used_count.unwrap_or(0);
        let width = cfg.expert_ffn_length.unwrap_or(0);

        if expert_count == 0 || used == 0 || width == 0 {
            return Err(EngineError::UnsupportedShape(format!(
                "a mixture-of-experts layer needs an expert count, a number of experts used and \
                 an expert width, and this model states {} experts, {used} used and {width} wide",
                expert_count
            )));
        }

        // The router: one score per expert.
        {
            let meta = self.index.get(&moe.router)?;
            let host = host_bytes(&self.model, &self.index, &moe.router)?;
            let buf = self.residency.take(&self.backend, &moe.router, host)?;
            self.backend.gemv(
                meta.ty,
                buf,
                meta.rows,
                meta.cols,
                &self.scratch.xb,
                &mut self.scratch.router,
            )?;
        }
        let mut raw = vec![0u8; expert_count * 4];
        self.backend.download(&self.scratch.router, &mut raw)?;
        let scores: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let route = crate::moe::route(&scores, used, cfg.expert_weights_scale);
        let used_count = route.experts.len();

        // The experts a token routes to. The weights of a layer are far too
        // large to hold for a model that does not fit, and only a few of them
        // are ever used, so each expert the routing picks is copied from the
        // file straight into a slot of the slab the device keeps -- gathering
        // them into a staging vector on the host first would copy every byte
        // twice, and for a real model that is a gigabyte a token.
        let gate_meta = self.index.get(&moe.gate_experts)?;
        let up_meta = self.index.get(&moe.up_experts)?;
        let down_meta = self.index.get(&moe.down_experts)?;
        let layout = expert_layout(&gate_meta, &up_meta, &down_meta, moe)?;
        let gate_bytes = gate_meta.expert_bytes()?;
        let up_bytes = up_meta.expert_bytes()?;
        let down_bytes = down_meta.expert_bytes()?;

        let backend = &self.backend;
        let gate_host = host_bytes(&self.model, &self.index, &moe.gate_experts)?;
        let up_host = host_bytes(&self.model, &self.index, &moe.up_experts)?;
        let down_host = host_bytes(&self.model, &self.index, &moe.down_experts)?;

        // Nothing is in use when a layer begins: the launches that read the
        // experts of the layer before this one have run. Letting them go here
        // is also what frees the slab of a pass that stopped halfway, whose
        // experts would otherwise stay held for as long as the engine lives.
        self.experts.release();
        // Every routed expert gets its slot, and the three projections of the
        // experts are then read by one launch each: the offsets of the experts
        // in the slab are handed to a gather, which is what takes a layer from
        // a launch per expert down to a launch per projection.
        let mut gate_offsets: Vec<u64> = Vec::with_capacity(used_count);
        let mut up_offsets: Vec<u64> = Vec::with_capacity(used_count);
        let mut down_offsets: Vec<u64> = Vec::with_capacity(used_count);
        for expert in route.experts.iter() {
            let gate = expert_slice(gate_host, *expert, gate_bytes, &moe.gate_experts)?;
            let up = expert_slice(up_host, *expert, up_bytes, &moe.up_experts)?;
            let down = expert_slice(down_host, *expert, down_bytes, &moe.down_experts)?;

            let slot = self
                .experts
                .take(backend, layer, *expert, layout.total, |buf, at| {
                    // The fill runs only when the device does not hold the
                    // expert, so the scope names exactly the bytes a miss moved
                    // onto the card.
                    let _site = kernels::UploadScope::new("experts");
                    backend.upload_at(buf, at + layout.gate, gate)?;
                    backend.upload_at(buf, at + layout.up, up)?;
                    backend.upload_at(buf, at + layout.down, down)?;
                    Ok(())
                })?;
            gate_offsets.push((slot + layout.gate) as u64);
            up_offsets.push((slot + layout.up) as u64);
            down_offsets.push((slot + layout.down) as u64);
        }
        let slab = self.experts.slab().ok_or_else(|| {
            EngineError::MissingTensor("the slab of the experts is not there".to_string())
        })?;
        {
            let _site = kernels::UploadScope::new("moe.route");
            self.backend.upload(
                &mut self.scratch.moe_weights,
                &f32_bytes(&route.weights[..used_count]),
            )?;
        }

        // The gate and the up projection are both computed from the one
        // activation of the token, so every expert reads the same vector. The
        // down projection is computed from the SwiGLU output of each expert,
        // so each of them reads its own: that is what the stride says.
        self.backend.gemv_gather(
            gate_meta.ty,
            slab,
            &gate_offsets,
            width,
            h,
            used_count,
            0,
            &self.scratch.xb,
            &mut self.scratch.moe_gate,
        )?;
        self.backend.gemv_gather(
            up_meta.ty,
            slab,
            &up_offsets,
            width,
            h,
            used_count,
            0,
            &self.scratch.xb,
            &mut self.scratch.moe_up,
        )?;
        self.backend.silu_mul(
            &self.scratch.moe_gate,
            &self.scratch.moe_up,
            used_count * width,
            &mut self.scratch.moe_tmp,
        )?;
        self.backend.gemv_gather(
            down_meta.ty,
            slab,
            &down_offsets,
            h,
            width,
            used_count,
            width,
            &self.scratch.moe_tmp,
            &mut self.scratch.moe_down,
        )?;
        self.backend.weighted_sum(
            &self.scratch.moe_down,
            &self.scratch.moe_weights,
            h,
            used_count,
            &mut self.scratch.ffn_out,
        )?;
        let accumulated = true;

        // The shared expert, when the model has one, runs for every token.
        if let (Some(gate_input), Some(gate), Some(up), Some(down)) = (
            &moe.shared_gate_input,
            &moe.shared_gate,
            &moe.shared_up,
            &moe.shared_down,
        ) {
            let shared_width = self.index.get(gate)?.rows;
            {
                let meta = self.index.get(gate_input)?;
                let host = host_bytes(&self.model, &self.index, gate_input)?;
                let buf = self.residency.take(&self.backend, gate_input, host)?;
                self.backend.gemv(
                    meta.ty,
                    buf,
                    1,
                    h,
                    &self.scratch.xb,
                    &mut self.scratch.scalar,
                )?;
            }
            let mut raw = [0u8; 4];
            self.backend.download(&self.scratch.scalar, &mut raw)?;
            let gate_value = f32::from_le_bytes(raw);
            let gate_scale = 1.0 / (1.0 + (-gate_value).exp());

            {
                let meta = self.index.get(gate)?;
                let host = host_bytes(&self.model, &self.index, gate)?;
                let buf = self.residency.take(&self.backend, gate, host)?;
                self.backend.gemv(
                    meta.ty,
                    buf,
                    meta.rows,
                    meta.cols,
                    &self.scratch.xb,
                    &mut self.scratch.gate,
                )?;
            }
            {
                let meta = self.index.get(up)?;
                let host = host_bytes(&self.model, &self.index, up)?;
                let buf = self.residency.take(&self.backend, up, host)?;
                self.backend.gemv(
                    meta.ty,
                    buf,
                    meta.rows,
                    meta.cols,
                    &self.scratch.xb,
                    &mut self.scratch.up,
                )?;
            }
            self.backend.silu_mul(
                &self.scratch.gate,
                &self.scratch.up,
                shared_width,
                &mut self.scratch.gate_tmp,
            )?;
            {
                let meta = self.index.get(down)?;
                let host = host_bytes(&self.model, &self.index, down)?;
                let buf = self.residency.take(&self.backend, down, host)?;
                self.backend.gemv(
                    meta.ty,
                    buf,
                    meta.rows,
                    meta.cols,
                    &self.scratch.gate_tmp,
                    &mut self.scratch.expert_out,
                )?;
            }
            self.backend.scale(
                gate_scale,
                &self.scratch.expert_out,
                h,
                &mut self.scratch.proj,
            )?;
            if accumulated {
                self.backend
                    .axpy(1.0, &self.scratch.proj, &mut self.scratch.ffn_out, h)?;
            } else {
                self.backend
                    .scale(1.0, &self.scratch.proj, h, &mut self.scratch.ffn_out)?;
            }
        }

        if !accumulated {
            // No expert ran and there is no shared expert: the layer adds
            // nothing, and the buffer must hold zeros rather than whatever the
            // previous layer left in it.
            self.backend
                .scale(0.0, &self.scratch.xb, h, &mut self.scratch.ffn_out)?;
        }

        Ok(())
    }
}

#[cfg(test)]
mod slab_tests {
    use super::{align_up, block_bytes, whole_blocks};
    use quant::GgmlType;

    #[test]
    fn an_offset_is_rounded_up_to_a_whole_block() {
        assert_eq!(align_up(0, 34), 0, "nothing needs no room");
        assert_eq!(align_up(1, 34), 34);
        assert_eq!(align_up(34, 34), 34, "a whole block is left alone");
        assert_eq!(align_up(35, 34), 68);
        assert_eq!(
            align_up(32768, 34),
            32776,
            "the offset that broke a real model"
        );
        assert_eq!(
            align_up(7, 1),
            7,
            "a type of one byte per element aligns to itself"
        );
    }

    #[test]
    fn the_blocks_of_the_types_a_model_mixes_are_what_the_file_says() {
        assert_eq!(block_bytes(GgmlType::Q8_0), 34);
        assert_eq!(block_bytes(GgmlType::Q4K), 144);
        assert_eq!(block_bytes(GgmlType::Q6K), 210);
        assert_eq!(block_bytes(GgmlType::F32), 4);
    }

    #[test]
    fn an_expert_of_whole_blocks_is_accepted_and_one_of_halves_is_refused() {
        assert_eq!(whole_blocks(GgmlType::Q6K, 1_290_240, "down").unwrap(), 210);
        let refused = whole_blocks(GgmlType::Q6K, 1_290_245, "blk.0.ffn_down_exps.weight");
        let reason = match refused {
            Err(err) => err.to_string(),
            Ok(block) => panic!("a ragged expert was accepted as {block} bytes of blocks"),
        };
        assert!(
            reason.contains("blk.0.ffn_down_exps.weight") && reason.contains("210"),
            "the refusal has to name the tensor and the block: {reason}"
        );
    }
}
