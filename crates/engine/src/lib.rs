pub mod error;
pub mod sample;

pub use error::EngineError;
pub use sample::{sample_greedy, sample_top_k_top_p, Rng};

use std::collections::HashMap;

use gguf::GgufModel;
use kernels::{Backend, KvDType};
use model::{ArchConfig, LayerMap};
use quant::GgmlType;

struct Slot<B: Backend> {
    buf: B::Buf,
    ty: GgmlType,
    rows: usize,
    cols: usize,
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
}

pub struct Engine<B: Backend> {
    backend: B,
    cfg: ArchConfig,
    map: LayerMap,
    weights: HashMap<String, Slot<B>>,
    k_cache: Vec<B::Buf>,
    v_cache: Vec<B::Buf>,
    ctx: usize,
    scratch: Scratch<B>,
}

impl<B: Backend> Engine<B> {
    pub fn new(
        backend: B,
        model: &GgufModel,
        cfg: &ArchConfig,
        map: &LayerMap,
        ctx: usize,
    ) -> Result<Engine<B>, EngineError> {
        if cfg.key_length != cfg.value_length {
            return Err(EngineError::UnsupportedShape(
                "slice 1 requires key_length == value_length".into(),
            ));
        }

        let mut weights = HashMap::new();
        for t in model.tensors()? {
            let ty = GgmlType::from_id(t.info.ggml_type).map_err(|_| EngineError::UnsupportedQuant {
                name: t.info.name.clone(),
                ty: t.info.ggml_type,
            })?;
            let mut buf = backend.alloc(t.data.len())?;
            backend.upload(&mut buf, t.data)?;
            let cols = t.info.dims.first().copied().unwrap_or(1) as usize;
            let rows = t.info.dims.get(1).copied().unwrap_or(1) as usize;
            weights.insert(t.info.name.clone(), Slot { buf, ty, rows, cols });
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
        let f = cfg.feed_forward_length;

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
        };

        Ok(Engine { backend, cfg: cfg.clone(), map: map.clone(), weights, k_cache, v_cache, ctx, scratch })
    }

    /// Slice 1 needs no cache clearing: attention only reads positions 0..=pos and
    /// every position is written before it is read, so a new sequence simply starts at 0.
    pub fn reset(&mut self) {}

    /// The backend this engine runs on. It lets a caller ask the backend how
    /// much device memory it holds, which is what the bench reports.
    pub fn backend(&self) -> &B {
        &self.backend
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
        let emb = self
            .weights
            .get(&emb_name)
            .ok_or_else(|| EngineError::MissingTensor(emb_name.clone()))?;
        if token as usize >= emb.rows {
            return Err(EngineError::UnsupportedShape(format!(
                "token {token} is outside the vocabulary of {} entries",
                emb.rows
            )));
        }
        self.backend
            .gather_row(emb.ty, &emb.buf, emb.rows, emb.cols, token as usize, &mut self.scratch.x)?;

        for i in 0..cfg.block_count {
            let lt = self.map.layers[i].clone();

            let norm = self
                .weights
                .get(&lt.attn_norm)
                .ok_or_else(|| EngineError::MissingTensor(lt.attn_norm.clone()))?;
            self.backend
                .rmsnorm(&self.scratch.x, &norm.buf, h, eps, &mut self.scratch.xb)?;

            let qw = self
                .weights
                .get(&lt.attn_q)
                .ok_or_else(|| EngineError::MissingTensor(lt.attn_q.clone()))?;
            self.backend.gemv(
                qw.ty,
                &qw.buf,
                qw.rows,
                qw.cols,
                &self.scratch.xb,
                &mut self.scratch.q,
            )?;

            let kw = self
                .weights
                .get(&lt.attn_k)
                .ok_or_else(|| EngineError::MissingTensor(lt.attn_k.clone()))?;
            self.backend.gemv(
                kw.ty,
                &kw.buf,
                kw.rows,
                kw.cols,
                &self.scratch.xb,
                &mut self.scratch.k,
            )?;

            let vw = self
                .weights
                .get(&lt.attn_v)
                .ok_or_else(|| EngineError::MissingTensor(lt.attn_v.clone()))?;
            self.backend.gemv(
                vw.ty,
                &vw.buf,
                vw.rows,
                vw.cols,
                &self.scratch.xb,
                &mut self.scratch.v,
            )?;

            if let Some(name) = &lt.attn_q_norm {
                let w = self
                    .weights
                    .get(name)
                    .ok_or_else(|| EngineError::MissingTensor(name.clone()))?;
                self.backend.rmsnorm_heads(
                    &mut self.scratch.q,
                    &w.buf,
                    cfg.head_count,
                    cfg.key_length,
                    eps,
                )?;
            }
            if let Some(name) = &lt.attn_k_norm {
                let w = self
                    .weights
                    .get(name)
                    .ok_or_else(|| EngineError::MissingTensor(name.clone()))?;
                self.backend.rmsnorm_heads(
                    &mut self.scratch.k,
                    &w.buf,
                    cfg.head_count_kv,
                    cfg.key_length,
                    eps,
                )?;
            }

            self.backend.rope_neox(
                &mut self.scratch.q,
                cfg.head_count,
                cfg.key_length,
                cfg.rope_dimension_count,
                pos,
                cfg.rope_theta,
            )?;
            self.backend.rope_neox(
                &mut self.scratch.k,
                cfg.head_count_kv,
                cfg.key_length,
                cfg.rope_dimension_count,
                pos,
                cfg.rope_theta,
            )?;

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

            let ow = self
                .weights
                .get(&lt.attn_output)
                .ok_or_else(|| EngineError::MissingTensor(lt.attn_output.clone()))?;
            self.backend.gemv(
                ow.ty,
                &ow.buf,
                ow.rows,
                ow.cols,
                &self.scratch.attn,
                &mut self.scratch.proj,
            )?;

            self.backend
                .add(&self.scratch.x, &self.scratch.proj, h, &mut self.scratch.x_tmp)?;
            std::mem::swap(&mut self.scratch.x, &mut self.scratch.x_tmp);

            let fnorm = self
                .weights
                .get(&lt.ffn_norm)
                .ok_or_else(|| EngineError::MissingTensor(lt.ffn_norm.clone()))?;
            self.backend
                .rmsnorm(&self.scratch.x, &fnorm.buf, h, eps, &mut self.scratch.xb)?;

            let gw = self
                .weights
                .get(&lt.ffn_gate)
                .ok_or_else(|| EngineError::MissingTensor(lt.ffn_gate.clone()))?;
            self.backend.gemv(
                gw.ty,
                &gw.buf,
                gw.rows,
                gw.cols,
                &self.scratch.xb,
                &mut self.scratch.gate,
            )?;

            let uw = self
                .weights
                .get(&lt.ffn_up)
                .ok_or_else(|| EngineError::MissingTensor(lt.ffn_up.clone()))?;
            self.backend.gemv(
                uw.ty,
                &uw.buf,
                uw.rows,
                uw.cols,
                &self.scratch.xb,
                &mut self.scratch.up,
            )?;

            self.backend.silu_mul(
                &self.scratch.gate,
                &self.scratch.up,
                f,
                &mut self.scratch.gate_tmp,
            )?;

            let dw = self
                .weights
                .get(&lt.ffn_down)
                .ok_or_else(|| EngineError::MissingTensor(lt.ffn_down.clone()))?;
            self.backend.gemv(
                dw.ty,
                &dw.buf,
                dw.rows,
                dw.cols,
                &self.scratch.gate_tmp,
                &mut self.scratch.ffn_out,
            )?;

            self.backend
                .add(&self.scratch.x, &self.scratch.ffn_out, h, &mut self.scratch.x_tmp)?;
            std::mem::swap(&mut self.scratch.x, &mut self.scratch.x_tmp);
        }

        let onorm_name = self.map.output_norm.clone();
        let onorm = self
            .weights
            .get(&onorm_name)
            .ok_or_else(|| EngineError::MissingTensor(onorm_name.clone()))?;
        self.backend
            .rmsnorm(&self.scratch.x, &onorm.buf, h, eps, &mut self.scratch.xb)?;

        let head_name = self
            .map
            .output
            .clone()
            .unwrap_or_else(|| self.map.token_embd.clone());
        let head = self
            .weights
            .get(&head_name)
            .ok_or_else(|| EngineError::MissingTensor(head_name.clone()))?;
        self.backend.gemv(
            head.ty,
            &head.buf,
            head.rows,
            head.cols,
            &self.scratch.xb,
            &mut self.scratch.logits,
        )?;

        self.backend.sync()?;

        let mut raw = vec![0u8; cfg.vocab_size * 4];
        self.backend.download(&self.scratch.logits, &mut raw)?;
        Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }
}
