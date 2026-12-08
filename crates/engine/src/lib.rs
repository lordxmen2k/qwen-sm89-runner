pub mod error;
pub mod moe;
pub mod residency;
pub mod sample;

pub use error::EngineError;
pub use sample::{sample_greedy, sample_top_k_top_p, Rng};

use std::collections::HashMap;

use gguf::GgufModel;
use kernels::{Backend, KvDType, RopeParams};
use model::{ArchConfig, LayerMap, MoeTensors, RotaryConvention};
use quant::GgmlType;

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

/// The tensors a forward pass moves onto the device one at a time.
///
/// The expert tensors are not here: a mixture-of-experts layer gathers only
/// the experts a token uses, so the whole tensor never has to fit.
fn streamed_tensors(map: &LayerMap) -> Vec<String> {
    let mut names = vec![map.token_embd.clone(), map.output_norm.clone()];
    if let Some(output) = &map.output {
        names.push(output.clone());
    }
    for layer in &map.layers {
        names.push(layer.attn_norm.clone());
        names.push(layer.attn_q.clone());
        names.push(layer.attn_k.clone());
        names.push(layer.attn_v.clone());
        names.push(layer.attn_output.clone());
        names.push(layer.ffn_norm.clone());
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
    /// The experts a token is routed to, gathered into one device buffer.
    slab: B::Buf,
    slab_len: usize,
    slab_host: Vec<u8>,
}

pub struct Engine<B: Backend> {
    backend: B,
    model: GgufModel,
    index: WeightIndex,
    cfg: ArchConfig,
    map: LayerMap,
    residency: Residency<B>,
    k_cache: Vec<B::Buf>,
    v_cache: Vec<B::Buf>,
    ctx: usize,
    scratch: Scratch<B>,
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
        Engine::build(backend, model, cfg, map, ctx, None)
    }

    /// An engine that may hold `weight_budget_bytes` of weights on the device
    /// and streams the rest from the file.
    ///
    /// A model larger than the budget runs, slowly: the weights of a layer are
    /// moved onto the device while the layer is computed and given back when
    /// the next layer needs the room. The answers are the same either way.
    pub fn with_weight_budget(
        backend: B,
        model: &GgufModel,
        cfg: &ArchConfig,
        map: &LayerMap,
        ctx: usize,
        weight_budget_bytes: usize,
    ) -> Result<Engine<B>, EngineError> {
        Engine::build(backend, model, cfg, map, ctx, Some(weight_budget_bytes))
    }

    fn build(
        backend: B,
        model: &GgufModel,
        cfg: &ArchConfig,
        map: &LayerMap,
        ctx: usize,
        weight_budget_bytes: Option<usize>,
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

        // A budget that cannot hold the largest weight a forward pass streams
        // can never work, and the user is told at load rather than at the first
        // token. The expert tensors are left out: only the experts a token
        // uses are gathered, and that slab is checked on its own.
        if let Some(budget) = weight_budget_bytes {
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
            if let Some(layer) = map.layers.iter().find_map(|layer| layer.moe.as_ref()) {
                let used = cfg.expert_used_count.unwrap_or(0);
                let slab = used
                    * (index.get(&layer.gate_experts)?.expert_bytes()?
                        + index.get(&layer.up_experts)?.expert_bytes()?
                        + index.get(&layer.down_experts)?.expert_bytes()?);
                if slab > budget {
                    return Err(EngineError::WeightTooLarge {
                        name: format!(
                            "the {} experts a token uses of {}",
                            used, layer.gate_experts
                        ),
                        bytes: slab,
                        budget,
                    });
                }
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
            slab: backend.alloc(0)?,
            slab_len: 0,
            slab_host: Vec::new(),
        };

        Ok(Engine {
            backend,
            model,
            index,
            cfg: cfg.clone(),
            map: map.clone(),
            residency: Residency::new(weight_budget_bytes),
            k_cache,
            v_cache,
            ctx,
            scratch,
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
                    self.moe_layer(moe, h)?;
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

    /// The feed-forward of a mixture-of-experts layer.
    ///
    /// The router turns the hidden state into one score per expert, the
    /// routing picks the experts a token uses and the weight each carries, and
    /// only those experts are moved onto the device. The shared expert, when
    /// the model has one, runs for every token and its output is scaled by the
    /// sigmoid of its own gate.
    ///
    /// The result is left in `ffn_out`, which the caller adds to the residual.
    fn moe_layer(&mut self, moe: &MoeTensors, h: usize) -> Result<(), EngineError> {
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

        // The experts a token uses, gathered into one device buffer: the
        // weights of a layer are far too large to hold for a model that does
        // not fit, and only a few of them are ever used.
        let gate_meta = self.index.get(&moe.gate_experts)?;
        let up_meta = self.index.get(&moe.up_experts)?;
        let down_meta = self.index.get(&moe.down_experts)?;
        let gate_bytes = gate_meta.expert_bytes()?;
        let up_bytes = up_meta.expert_bytes()?;
        let down_bytes = down_meta.expert_bytes()?;
        let chosen = route.experts.len();

        // The three groups of experts sit in one buffer, and a kernel reads a
        // group from a whole number of its own blocks. A model may hold its
        // three expert tensors in three different quantisations -- a real
        // mixture-of-experts model does -- so each group starts at an offset
        // that is a multiple of the block of the type it holds, and the gaps
        // between them are padding.
        // The gate group starts the buffer, so its own block needs no
        // alignment. The check is still made: an expert that is not a whole
        // number of blocks cannot be read from any offset.
        whole_blocks(gate_meta.ty, gate_bytes, &moe.gate_experts)?;
        let up_block = whole_blocks(up_meta.ty, up_bytes, &moe.up_experts)?;
        let down_block = whole_blocks(down_meta.ty, down_bytes, &moe.down_experts)?;
        let up_base = align_up(chosen * gate_bytes, up_block);
        let down_base = align_up(up_base + chosen * up_bytes, down_block);
        let slab_len = down_base + chosen * down_bytes;

        self.scratch.slab_host.clear();
        self.scratch.slab_host.reserve(slab_len);
        {
            let gate_host = host_bytes(&self.model, &self.index, &moe.gate_experts)?;
            let up_host = host_bytes(&self.model, &self.index, &moe.up_experts)?;
            let down_host = host_bytes(&self.model, &self.index, &moe.down_experts)?;
            for expert in &route.experts {
                let at = expert * gate_bytes;
                self.scratch
                    .slab_host
                    .extend_from_slice(gate_host.get(at..at + gate_bytes).ok_or_else(|| {
                        EngineError::UnsupportedShape(format!(
                            "expert {expert} is outside the gate tensor"
                        ))
                    })?);
            }
            self.scratch.slab_host.resize(up_base, 0);
            for expert in &route.experts {
                let at = expert * up_bytes;
                self.scratch
                    .slab_host
                    .extend_from_slice(up_host.get(at..at + up_bytes).ok_or_else(|| {
                        EngineError::UnsupportedShape(format!(
                            "expert {expert} is outside the up tensor"
                        ))
                    })?);
            }
            self.scratch.slab_host.resize(down_base, 0);
            for expert in &route.experts {
                let at = expert * down_bytes;
                self.scratch
                    .slab_host
                    .extend_from_slice(down_host.get(at..at + down_bytes).ok_or_else(|| {
                        EngineError::UnsupportedShape(format!(
                            "expert {expert} is outside the down tensor"
                        ))
                    })?);
            }
        }
        if self.scratch.slab_len != slab_len {
            self.scratch.slab = self.backend.alloc(slab_len)?;
            self.scratch.slab_len = slab_len;
        }
        self.backend
            .upload(&mut self.scratch.slab, &self.scratch.slab_host)?;

        let mut accumulated = false;
        for (slot, weight) in route.weights.iter().enumerate() {
            self.backend.gemv_at(
                gate_meta.ty,
                &self.scratch.slab,
                slot * gate_bytes,
                width,
                h,
                &self.scratch.xb,
                &mut self.scratch.gate,
            )?;
            self.backend.gemv_at(
                up_meta.ty,
                &self.scratch.slab,
                up_base + slot * up_bytes,
                width,
                h,
                &self.scratch.xb,
                &mut self.scratch.up,
            )?;
            self.backend.silu_mul(
                &self.scratch.gate,
                &self.scratch.up,
                width,
                &mut self.scratch.gate_tmp,
            )?;
            self.backend.gemv_at(
                down_meta.ty,
                &self.scratch.slab,
                down_base + slot * down_bytes,
                h,
                width,
                &self.scratch.gate_tmp,
                &mut self.scratch.expert_out,
            )?;
            if accumulated {
                self.backend.axpy(
                    *weight,
                    &self.scratch.expert_out,
                    &mut self.scratch.ffn_out,
                    h,
                )?;
            } else {
                self.backend.scale(
                    *weight,
                    &self.scratch.expert_out,
                    h,
                    &mut self.scratch.ffn_out,
                )?;
                accumulated = true;
            }
        }

        // The shared expert, when the model has one, runs for every token.
        if let (Some(gate_input), Some(gate), Some(up), Some(down)) = (
            &moe.shared_gate_input,
            &moe.shared_gate,
            &moe.shared_up,
            &moe.shared_down,
        ) {
            let shared_width = self
                .index
                .get(gate)?
                .rows;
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
        assert_eq!(align_up(32768, 34), 32776, "the offset that broke a real model");
        assert_eq!(align_up(7, 1), 7, "a type of one byte per element aligns to itself");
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
