//! The forward pass of a qwen4exp model.
//!
//! A qwen4exp block is not the block of a classic transformer. Its residual is
//! `hc` parallel streams that a hyper-connection mixer collapses before each
//! block and scatters back after it, in place of the layer norms a classic block
//! carries. Its token mixer is a gated delta net on most layers and a sparse
//! attention on the rest, whose cells an indexer picks from pooled keys, and one
//! layer may carry an n-gram embedding read out of a table of its own.
//!
//! What runs where is decided by what the operations are. Every projection, the
//! mixture of experts, the hyper-connection mixer, the delta net and the
//! convolution run on the device through [`kernels::Backend`], so the same code
//! runs on the CPU reference and on the card. The sparse attention reads only
//! the cells the indexer kept, so its keys and its values stay on the host and
//! the attention itself is a loop over those cells; the n-gram embedding hashes
//! its rows on the host, because a hash of 64-bit integers is not a kernel, and
//! its table is never moved onto the device at all -- it is larger than the
//! memory of the machine.
//!
//! Every tensor is read by the name the file gives it, through the map the
//! model crate validated, so a name that is wrong is a refusal at load rather
//! than a silent read of something else.

use std::collections::BTreeMap;
use std::time::Instant;

use gguf::GgufModel;
use kernels::{Backend, RopeParams};
use model::qwen4exp::{Qwen4ExpAttention, Qwen4ExpConfig, Qwen4ExpLayer, Qwen4ExpMap, Qwen4ExpPle};

use crate::error::EngineError;
use crate::expert_cache::ExpertCache;
use crate::graph_plan::{
    layer_slot, part_of, CapturePlan, GraphPlan, BLOCK, MIX_ATTN, MIX_FFN, TAIL,
};
use crate::moe_forward::{
    moe_compute, moe_fetch, moe_has_shared, moe_prepare, moe_router, moe_shared, moe_shared_window,
    moe_window_compute, moe_window_fetch, moe_window_router, moe_window_routes, window_pairs,
    ExpertUse, MoeScratch, MoeShape, WindowMoeScratch,
};
use crate::qwen4exp::{hc_combine, hc_combine_rows, hc_mix_rows, HcMixRowsScratch, HcMixScratch};
use crate::residency::Residency;
use crate::{align_up, expert_layout, f32_bytes, host_bytes, lcm, TensorMeta, WeightIndex};

/// What a forward pass spent in each of its regions.
///
/// A region is a named stretch of a token: the embedding, a mixer, a token
/// mixer, the experts, the head. Two kinds are measured and they are kept
/// apart, because a region that mixed them would count a wait as work:
///
/// - a **device** region is measured with the device idle before it and waited
///   for after it, so its time is the work the device did and nothing else;
/// - a **host** region is measured as it runs, so its time is whatever the host
///   spent in it, including the copies and the waits it does.
///
/// Measuring a device region costs two waits, so a measured run is slower than
/// a run that is not measured. What it reports is still the time of the device
/// and of the host, apart.
#[derive(Debug, Default)]
pub struct RegionTimer {
    /// Whether the regions are measured at all.
    on: bool,
    /// How many times each region ran and the nanoseconds it took.
    times: BTreeMap<String, (u64, u64)>,
}

impl RegionTimer {
    /// Starts measuring, forgetting whatever was measured before.
    pub fn start(&mut self) {
        self.on = true;
        self.times.clear();
    }

    /// Stops measuring, forgetting whatever was measured.
    pub fn stop(&mut self) {
        self.on = false;
        self.times.clear();
    }

    /// Whether the regions are measured.
    pub fn is_on(&self) -> bool {
        self.on
    }

    /// Adds `nanos` to the region called `name`, and counts one more run of it.
    ///
    /// A timer that is off counts nothing: a region that was never measured
    /// must not appear as a region that took no time.
    pub fn add(&mut self, name: &str, nanos: u64) {
        if !self.on {
            return;
        }
        let entry = self.times.entry(name.to_owned()).or_insert((0, 0));
        entry.0 += 1;
        entry.1 += nanos;
    }

    /// Every region measured so far: its name, how many times it ran and the
    /// nanoseconds it took, longest first.
    pub fn times(&self) -> Vec<(String, u64, u64)> {
        let mut out: Vec<(String, u64, u64)> = self
            .times
            .iter()
            .map(|(name, (calls, nanos))| (name.clone(), *calls, *nanos))
            .collect();
        out.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        out
    }
}

/// The buffers one forward pass reads and writes, allocated once for a model.
struct Scratch<B: Backend> {
    /// The wide residual: every parallel stream, one after the other.
    residual: B::Buf,
    /// The collapsed stream a block reads.
    mixed: B::Buf,
    /// The output of the block that ran.
    block: B::Buf,
    /// The scatter weights of the hyper-connection combine.
    inject: B::Buf,

    /// The query, the key, the value and the gate of a linear layer, as one
    /// projection leaves them.
    qkvz: B::Buf,
    /// The beta and the alpha of a linear layer.
    ba: B::Buf,
    /// What the convolution of a linear layer writes, before the silu.
    conv_out: B::Buf,
    /// The convolved query of a linear layer, before and after its norm.
    q_lin: B::Buf,
    q_scaled: B::Buf,
    /// The convolved key, before and after its norm.
    k_lin: B::Buf,
    k_scaled: B::Buf,
    /// The convolved value.
    v_lin: B::Buf,
    /// The output of the delta rule.
    gdn_out: B::Buf,
    /// The same, after the gated norm.
    normed: B::Buf,
    /// The gate and the beta of the delta rule, one value per value head.
    gate_lin: B::Buf,
    beta: B::Buf,

    /// The query and the gate of every head of an attention layer, as one
    /// projection leaves them.
    q_full: B::Buf,
    /// The query of every head.
    q: B::Buf,
    /// The gate of every head.
    gate: B::Buf,
    /// The key and the value of every head that shares one.
    k: B::Buf,
    v: B::Buf,
    /// The output of the attention, before its gate.
    attn_out: B::Buf,

    /// The raw indexer key of a token, and the pooled key of a block of cells.
    idx_k: B::Buf,
    idx_normed: B::Buf,
    /// The indexer query of every indexer head.
    idx_q: B::Buf,
    /// One score per pool of the indexer.
    idx_score: B::Buf,

    /// The rows the n-gram embedding gathers, one after the other.
    ple_emb: B::Buf,
    /// The key of the n-gram embedding, before and after its norm.
    ple_key: B::Buf,
    ple_key_normed: B::Buf,
    /// The value of the n-gram embedding.
    ple_value: B::Buf,
    /// The normed hidden state the n-gram embedding reads.
    ple_query: B::Buf,
    /// The gate of the n-gram embedding, one value per stream.
    ple_gate: B::Buf,
    /// The gated value of the n-gram embedding, and its norm.
    ple_gated: B::Buf,
    ple_normed: B::Buf,
    /// The output of the convolution of the n-gram embedding.
    ple_conv: B::Buf,

    /// One logit per token of the vocabulary.
    logits: B::Buf,
}

/// The keys and the values of one attention layer, on the device.
///
/// The cache holds `rows` cells of `kv_heads * head_dim` floats each, and it
/// grows with the sequence instead of being taken for the whole window at
/// once: a window of 65536 cells is 2560 MiB of keys and values across the ten
/// attention layers of this model, which is more than the device has left once
/// the weights and the experts are on it, and a run that reads two thousand
/// cells has no use for the other sixty-three thousand.
struct KvCache<B: Backend> {
    keys: B::Buf,
    values: B::Buf,
    /// How many cells the two buffers hold.
    rows: usize,
}

/// How many cells a cache holds the first time it is asked for, and the least
/// it grows by afterwards.
const KV_MIN_ROWS: usize = 256;

/// How many tokens of a prompt this engine reads together.
///
/// The number is a trade the routing of the model decides: a window reads every
/// expert its tokens route to once, where a path that reads one token at a time
/// reads each of them once for every token that chose it. A larger window
/// reads fewer experts again and answers a stop later, because a stop is read
/// between two windows.
///
/// Measured on the 35B on this card, on the prompt of `hybrid_prompt_speed`,
/// which is synthetic and not text:
///
/// | tokens | window | tokens/s | expert reads |
/// |---|---|---|---|
/// | 256 | 64 | 109.9 | 10 495 |
/// | 256 | 128 | 117.5 | 7 001 |
/// | 256 | 256 | 121.4 | 4 674 |
/// | 1024 | 64 | 95.9 | 39 396 |
/// | 1024 | 256 | 107.1 | 15 623 |
/// | 1024 | 512 | 110.9 | 9 509 |
///
/// The curve is still rising at 512 but it is flattening: 64 to 256 is 11.9%
/// at 1024 tokens and 256 to 512 is 3.5%. 512 is what this engine reads by
/// default, which is also the batch llama.cpp reads a prompt with by default.
/// A caller that has to answer a stop sooner asks for a smaller window.
pub const PROMPT_WINDOW: usize = 512;

/// What a window of tokens and a single token exchange, row by row.
#[derive(Debug, Clone, Copy)]
enum Exchange {
    /// The collapsed stream a block reads.
    Mixed,
    /// The scatter weights of the hyper-connection combine.
    Inject,
    /// What a block wrote.
    Block,
}

/// The buffers a gated delta net reads a window of tokens with.
///
/// A prompt is read layer by layer rather than token by token, and the
/// recurrence of a gated delta net is a scan: a token cannot be computed before
/// the token before it. The scan runs inside one launch instead, so a window
/// needs every value the recurrence reads and writes for every token of it.
struct GdnRowsScratch<B: Backend> {
    /// The beta and the alpha of every token: `tokens` rows of `2 * v_heads`.
    ba: B::Buf,
    /// The gate of the recurrence of every token.
    gate: B::Buf,
    /// The beta of the correction of every token.
    beta: B::Buf,
    /// What the convolution writes for every token: `tokens` rows of
    /// `conv_dim` floats.
    conv_out: B::Buf,
    /// The query, the key and the value the convolution leaves.
    q_lin: B::Buf,
    k_lin: B::Buf,
    v_lin: B::Buf,
    /// The query and the key as unit vectors, which is what the recurrence
    /// reads.
    q_scaled: B::Buf,
    k_scaled: B::Buf,
    /// What the recurrence writes for every token.
    gdn_out: B::Buf,
}

impl<B: Backend> GdnRowsScratch<B> {
    fn new(
        backend: &B,
        tokens: usize,
        key_dim: usize,
        value_dim: usize,
        conv_dim: usize,
        v_heads: usize,
    ) -> Result<Self, EngineError> {
        Ok(GdnRowsScratch {
            ba: backend.alloc(tokens * 2 * v_heads * 4)?,
            gate: backend.alloc(tokens * v_heads * 4)?,
            beta: backend.alloc(tokens * v_heads * 4)?,
            conv_out: backend.alloc(tokens * conv_dim * 4)?,
            q_lin: backend.alloc(tokens * key_dim * 4)?,
            k_lin: backend.alloc(tokens * key_dim * 4)?,
            v_lin: backend.alloc(tokens * value_dim * 4)?,
            q_scaled: backend.alloc(tokens * key_dim * 4)?,
            k_scaled: backend.alloc(tokens * key_dim * 4)?,
            gdn_out: backend.alloc(tokens * value_dim * 4)?,
        })
    }
}

/// The buffers a window of tokens is read with.
///
/// A prompt is read layer by layer rather than token by token: the wide
/// residual of every token of the window is in place before a layer reads any
/// of them, which is what lets a layer work on several tokens at once.
/// The buffers a sparse attention reads the whole window with.
///
/// A token at a time reads 31 MB of weights for every token of the window and
/// asks the host for the indexer key and the indexer scores of every one of
/// them. Here the five projections of a layer are five passes over the weights
/// for the whole window, and the two downloads are two.
struct AttentionRowsScratch<B: Backend> {
    /// The raw indexer key of every token of the window.
    idx_k: B::Buf,
    /// The indexer query of every token, after its norm and its rotation.
    idx_q: B::Buf,
    /// The score of every pool for every token of the window.
    idx_score: B::Buf,
    /// How many tokens the buffers hold, which is not always the window that
    /// is being read: a download takes a whole buffer, so a caller asks for
    /// this and reads the rows of its own window from the front.
    held: usize,
    /// The most pools a context can hold, which is how wide a row of the
    /// score buffer is.
    max_pools: usize,
    /// The query projection of every token, as the projection leaves it: the
    /// query and the gate of a head one after the other.
    q_full: B::Buf,
    /// The query and the gate of every token, after the split.
    q: B::Buf,
    gate: B::Buf,
    /// The key and the value of every token, after the norm and the rotation.
    k: B::Buf,
    v: B::Buf,
    /// The answer of the attention of every token, before its gate.
    attn_out: B::Buf,
}

impl<B: Backend> AttentionRowsScratch<B> {
    /// The buffers of a window of `tokens` tokens.
    #[allow(clippy::too_many_arguments)]
    fn new(
        backend: &B,
        tokens: usize,
        heads: usize,
        head_dim: usize,
        kv_heads: usize,
        idx_dim: usize,
        idx_heads: usize,
        max_pools: usize,
    ) -> Result<Self, EngineError> {
        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let idx_q_dim = idx_dim * idx_heads;
        let score_floats = tokens * max_pools.max(1);
        Ok(Self {
            idx_k: backend.alloc(tokens * idx_dim * 4)?,
            idx_q: backend.alloc(tokens * idx_q_dim * 4)?,
            idx_score: backend.alloc(score_floats * 4)?,
            held: tokens,
            max_pools: max_pools.max(1),
            q_full: backend.alloc(tokens * 2 * q_dim * 4)?,
            q: backend.alloc(tokens * q_dim * 4)?,
            gate: backend.alloc(tokens * q_dim * 4)?,
            k: backend.alloc(tokens * kv_dim * 4)?,
            v: backend.alloc(tokens * kv_dim * 4)?,
            attn_out: backend.alloc(tokens * q_dim * 4)?,
        })
    }
}

struct Window<B: Backend> {
    /// The wide residual of every token of the window, one after the other:
    /// `tokens` rows of `hc * embedding_length` floats.
    residual: B::Buf,
    /// The collapsed stream every token's block reads: `tokens` rows of
    /// `embedding_length` floats.
    mixed: B::Buf,
    /// The scatter weights of every token: `tokens` rows of `hc` floats.
    inject: B::Buf,
    /// What the mixture-of-experts layer writes for every token.
    block: B::Buf,
    /// The query, the key, the value and the gate of every token of the window,
    /// as the projection of the layer leaves them: `tokens` rows.
    qkvz: B::Buf,
    /// The input of the output projection of a linear layer, for every token of
    /// the window: `tokens` rows.
    normed: B::Buf,
    /// One score per expert, for every token of the window.
    router: B::Buf,
    /// The scatter weights of the whole window, and the same after the
    /// doubling: `tokens * hc` floats each.
    scatter_weights: B::Buf,
    scatter_scaled: B::Buf,
    /// The buffers the two mixers of a layer read the whole window with.
    mix: HcMixRowsScratch<B>,
    /// The buffers a gated delta net reads the whole window with.
    gdn: GdnRowsScratch<B>,
    /// The buffers the mixture-of-experts layer reads the window with.
    moe: WindowMoeScratch<B>,
    /// The buffers a sparse attention reads the window with.
    attn: AttentionRowsScratch<B>,
    /// How many tokens the buffers hold.
    tokens: usize,
}

/// A cache of `rows` rows of `width` floats, all zero.
///
/// The allocation is asked for instead of taken: a context whose cache does
/// not fit the memory of the machine is an error the session reports, never a
/// process that ends because an allocation could not be made.
fn zeroed_rows(rows: usize, width: usize) -> Result<Vec<f32>, EngineError> {
    let len = rows.checked_mul(width).ok_or_else(|| {
        EngineError::UnsupportedShape(format!(
            "a cache of {rows} rows of {width} values is more than this machine can count"
        ))
    })?;
    let mut values: Vec<f32> = Vec::new();
    values.try_reserve_exact(len).map_err(|e| {
        EngineError::UnsupportedShape(format!(
            "a cache of {len} values cannot be held in the memory of this machine: {e}"
        ))
    })?;
    values.resize(len, 0.0);
    Ok(values)
}

/// The `n_top` best of the `n_pool` pools, best first.
///
/// A pool is ranked by its score, and a tie is broken by the pool itself, so
/// the order is total: the answer is the one a sort of every pool would give.
/// Only the best are wanted, so the list is partitioned and then the part that
/// is kept is sorted. At a long context that is the difference between a cost
/// that grows with the context times its logarithm and one that grows with the
/// context alone, and this runs once per attention layer for every token.
pub fn best_pools(scores: &[f32], n_pool: usize, n_top: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..n_pool).collect();
    let by_score = |left: &usize, right: &usize| {
        scores[*right]
            .total_cmp(&scores[*left])
            .then(left.cmp(right))
    };
    if n_top > 0 && n_top < n_pool {
        order.select_nth_unstable_by(n_top - 1, by_score);
    }
    order.truncate(n_top);
    order.sort_unstable_by(by_score);
    order
}

/// What preparing a sequence of launches found out.
struct Prepared {
    /// Whether everything the sequence launches with is on the device, so that
    /// it can be recorded.
    recordable: bool,
    /// The number of experts the sequence runs, which is the one part of its
    /// shape that changes from token to token.
    used: usize,
}

/// The engine of a qwen4exp model.
pub struct Qwen4ExpEngine<B: Backend> {
    backend: B,
    model: GgufModel,
    index: WeightIndex,
    cfg: Qwen4ExpConfig,
    map: Qwen4ExpMap,
    residency: Residency<B>,
    experts: ExpertCache<B>,
    ctx: usize,

    /// The convolution history of every linear layer.
    conv_state: Vec<Option<B::Buf>>,
    /// The convolution kernel of every linear layer, decoded once.
    conv_kernel: Vec<Option<B::Buf>>,
    /// The state of every linear layer, one matrix per value head.
    ssm_state: Vec<Option<B::Buf>>,
    /// The `dt` and the `a` of every linear layer, decoded once. They are the
    /// two small tensors the gate of the recurrence is computed from, and the
    /// device keeps them so the gate is computed there.
    gdn_consts: Vec<Option<(B::Buf, B::Buf)>>,
    /// The keys and the values of every attention layer, on the device: one row
    /// per cell. A layer that is not an attention layer holds nothing.
    kv: Vec<Option<KvCache<B>>>,
    /// The raw indexer key of every attention layer, one row per cell.
    raw_keys: Vec<Vec<f32>>,
    /// The pooled indexer keys of every attention layer.
    pooled: Vec<Option<B::Buf>>,
    /// How many pools every attention layer holds.
    pools: Vec<usize>,
    /// The convolution history of the n-gram embedding, oldest sample first.
    ple_history: Vec<f32>,
    /// The tokens of the sequence, which the n-gram window reads.
    tokens: Vec<u32>,

    scratch: Scratch<B>,
    /// A buffer of ones, the weight of the norm that turns a vector into a
    /// unit one.
    ones: B::Buf,
    hc: HcMixScratch<B>,
    moe: MoeScratch<B>,
    /// Which sequences of launches this engine has recorded, and whether they
    /// may still be replayed.
    graphs: GraphPlan,
    /// Which sequences of launches this engine records at all.
    capture: CapturePlan,
    /// What the regions of a forward pass cost, when they are measured.
    regions: RegionTimer,
    /// The experts every token routes to, when a caller asked for them.
    expert_use: Option<ExpertUse>,
    /// The buffers of the window a prompt is read with, asked for the first
    /// time a prompt is read.
    window: Option<Window<B>>,
    /// How many tokens of a prompt are read together.
    prompt_window: usize,
    /// How many experts the mixture-of-experts layers have asked the device
    /// for: once for every token that chose one, or once for every expert of a
    /// window that chose one.
    expert_reads: usize,
}

/// The tensors of one layer that a forward pass moves onto the device one at a
/// time.
///
/// The expert tensors are not here: a layer moves only the experts a token
/// routes to, so the whole tensor never has to fit.
fn layer_streamed_tensors(layer: &Qwen4ExpLayer) -> Vec<String> {
    let mut names = vec![
        layer.hc_attn_norm.clone(),
        layer.hc_attn_up.clone(),
        layer.hc_attn_down_inject.clone(),
        layer.hc_ffn_norm.clone(),
        layer.hc_ffn_up.clone(),
        layer.hc_ffn_down_inject.clone(),
    ];
    match &layer.attention {
        Qwen4ExpAttention::Linear {
            qkv_gate,
            beta_alpha,
            out,
            norm,
            a,
            dt,
            ..
        } => {
            // The convolution kernel is decoded once into a buffer of its own,
            // so it is not streamed with the rest.
            for name in [qkv_gate, beta_alpha, out, norm, a, dt] {
                names.push(name.clone());
            }
        }
        Qwen4ExpAttention::Full {
            q,
            k,
            v,
            q_norm,
            k_norm,
            output,
            index_q,
            index_k,
            index_q_norm,
            index_k_norm,
        } => {
            for name in [
                q,
                k,
                v,
                q_norm,
                k_norm,
                output,
                index_q,
                index_k,
                index_q_norm,
                index_k_norm,
            ] {
                names.push(name.clone());
            }
        }
    }
    names.push(layer.moe.router.clone());
    for name in [
        &layer.moe.shared_gate_input,
        &layer.moe.shared_gate,
        &layer.moe.shared_up,
        &layer.moe.shared_down,
    ]
    .into_iter()
    .flatten()
    {
        names.push(name.clone());
    }
    if let Some(ple) = &layer.ple {
        for name in [
            &ple.key,
            &ple.value,
            &ple.norm_key,
            &ple.norm_query,
            &ple.norm_conv,
        ] {
            names.push(name.clone());
        }
    }
    names
}

/// The tensors a forward pass moves onto the device one at a time.
///
/// The table of the n-gram embedding is not here: it is read row by row out of
/// the file and never reaches the device. The expert tensors are not here
/// either: only the experts a token routes to are moved.
fn streamed_tensors(map: &Qwen4ExpMap) -> Vec<String> {
    let mut names = vec![
        map.token_embd.clone(),
        map.output.clone(),
        map.head_norm.clone(),
        map.head_down.clone(),
        map.head_up.clone(),
    ];
    for layer in &map.layers {
        names.extend(layer_streamed_tensors(layer));
    }
    names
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

/// Splits the budget of a device between the weights that stream and the
/// experts that stay.
///
/// The weights that are not experts are used by every token, so a device that
/// can hold all of them holds them: they are uploaded once and never again. A
/// device that cannot holds what one token needs at a time -- the embedding, the
/// output head and the layer being computed -- and the rest of the budget is
/// left to the experts.
///
/// The experts are never left less than the experts one token routes to: a
/// forward pass takes a slot for every routed expert before it computes any of
/// them, so a slab that holds fewer would have one expert's weights overwritten
/// by the next and answer with the wrong numbers. A budget too small for that
/// is refused at load.
fn split_budget(
    total: usize,
    map: &Qwen4ExpMap,
    index: &WeightIndex,
    slot_bytes: usize,
    used: usize,
) -> Result<(usize, Option<usize>), EngineError> {
    let mut fixed = 0usize;
    for name in [
        &map.token_embd,
        &map.output,
        &map.head_norm,
        &map.head_down,
        &map.head_up,
    ] {
        // A model that ties its output to its embedding holds one tensor, not
        // two.
        if name == &map.output && name == &map.token_embd {
            continue;
        }
        fixed = fixed.saturating_add(index.get(name)?.bytes);
    }

    let mut heaviest = 0usize;
    let mut all = fixed;
    for layer in &map.layers {
        let mut bytes = 0usize;
        for name in layer_streamed_tensors(layer) {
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

impl<B: Backend> Qwen4ExpEngine<B> {
    /// An engine that keeps every weight it touches on the device.
    ///
    /// The engine opens the model again for itself, so the weights it reads do
    /// not depend on the caller keeping its own mapping alive.
    pub fn new(
        backend: B,
        model: &GgufModel,
        cfg: &Qwen4ExpConfig,
        map: &Qwen4ExpMap,
        ctx: usize,
    ) -> Result<Qwen4ExpEngine<B>, EngineError> {
        Qwen4ExpEngine::build(backend, model, cfg, map, ctx, Budget::Unbounded)
    }

    /// An engine that is given the budget of the whole device, which it splits
    /// between the weights every token uses and the experts a token routes to.
    ///
    /// A model that fits keeps every weight on the device. A model that does
    /// not runs anyway, slowly: the weights of a layer are moved onto the device
    /// while the layer is computed and given back when the next layer needs the
    /// room. The answers are the same either way.
    pub fn with_weight_budget(
        backend: B,
        model: &GgufModel,
        cfg: &Qwen4ExpConfig,
        map: &Qwen4ExpMap,
        ctx: usize,
        weight_budget_bytes: usize,
    ) -> Result<Qwen4ExpEngine<B>, EngineError> {
        Qwen4ExpEngine::build(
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
    /// kind. A model larger than the budget runs, slowly: the weights of a layer
    /// are moved onto the device while the layer is computed and given back when
    /// the next layer needs the room. The answers are the same either way.
    pub fn with_budgets(
        backend: B,
        model: &GgufModel,
        cfg: &Qwen4ExpConfig,
        map: &Qwen4ExpMap,
        ctx: usize,
        weights: Option<usize>,
        experts: Option<usize>,
    ) -> Result<Qwen4ExpEngine<B>, EngineError> {
        Qwen4ExpEngine::build(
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
        cfg: &Qwen4ExpConfig,
        map: &Qwen4ExpMap,
        ctx: usize,
        budget: Budget,
    ) -> Result<Qwen4ExpEngine<B>, EngineError> {
        let model = model.reopen().map_err(|source| EngineError::Open {
            path: "the model".to_owned(),
            source,
        })?;
        let index = WeightIndex::build(&model)?;

        // How large one expert of a layer is, and how large all of them are
        // together. A slot is read by one kernel per projection and each kernel
        // reads whole blocks of its own type, so it starts on a boundary every
        // type of the layout agrees on.
        let mut slot_bytes = 0usize;
        let mut all_expert_bytes = 0usize;
        for layer in &map.layers {
            let moe = &layer.moe;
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
            slot_bytes = slot_bytes.max(slot);
            all_expert_bytes =
                all_expert_bytes.saturating_add(slot.saturating_mul(cfg.expert_count));
        }

        let (weight_budget, expert_budget) = match budget {
            Budget::Unbounded => (None, None),
            Budget::Total(total) => {
                let (weights, experts) =
                    split_budget(total, map, &index, slot_bytes, cfg.expert_used_count)?;
                (Some(weights), experts)
            }
            Budget::Split { weights, experts } => (weights, experts),
        };

        // A budget that cannot hold the largest weight a forward pass streams
        // can never work, and the user is told at load rather than at the first
        // token.
        if let Some(budget) = weight_budget {
            for name in streamed_tensors(map) {
                let meta = index.get(&name)?;
                if meta.bytes > budget {
                    return Err(EngineError::WeightTooLarge {
                        name,
                        bytes: meta.bytes,
                        budget,
                    });
                }
            }
        }

        // One expert of every layer has to fit whatever the device may hold of
        // experts: no eviction can make room for an expert that is larger than
        // the whole budget.
        if let Some(budget) = expert_budget {
            for (i, layer) in map.layers.iter().enumerate() {
                let moe = &layer.moe;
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

            // The experts one token routes to all have to be on the device at
            // once: a forward pass takes a slot for each of them before it
            // computes any of them, and a slab that holds fewer would have the
            // weights of one overwritten by the next. So a budget that holds
            // fewer slots than a token routes to is refused here, by name,
            // instead of answering with the wrong numbers.
            let needed = slot_bytes.saturating_mul(cfg.expert_used_count);
            if needed > budget {
                return Err(EngineError::WeightTooLarge {
                    name: format!("the {} experts one token routes to", cfg.expert_used_count),
                    bytes: needed,
                    budget,
                });
            }
        }

        let h = cfg.embedding_length;
        let hc = cfg.hc_count;
        let hc_dim = cfg.hc_dim();
        let key_dim = cfg.key_dim();
        let value_dim = cfg.value_dim();
        let conv_dim = cfg.conv_dim();
        let state = cfg.ssm_state;
        let v_heads = cfg.ssm_dt_rank;
        let head_dim = cfg.key_length;
        let heads = cfg.head_count;
        let kv_heads = cfg.head_count_kv;
        let idx_dim = cfg.indexer_dim;
        let idx_heads = cfg.indexer_heads;
        let kpool = cfg.indexer_kpool.max(1);
        let max_pools = ctx / kpool + 1;
        // The cells an attention reads are handed to the device as 32-bit
        // numbers, so a window that cannot be counted in 32 bits is a window
        // the device could not be asked about. It is refused here rather than
        // truncated into a cell that is not the cell the indexer kept.
        if ctx > u32::MAX as usize {
            return Err(EngineError::UnsupportedShape(format!(
                "a window of {ctx} cells cannot be named by the 32-bit cell numbers an attention \
                 reads"
            )));
        }
        // The longest list an attention can build: the cells of the best pools
        // and the cells of the tail that is always visible. The scratch the
        // device keeps for the scores is asked for here, so no attention has to
        // allocate while it runs.
        let max_cells = ctx.max(cfg.indexer_top_k.saturating_add(kpool));
        backend.reserve_attention_cells(max_cells, heads)?;
        let ple_dim = cfg.ple_head_dim;
        let ple_heads = cfg.ple_heads;
        let trunk = cfg.trunk_layers;

        let mut conv_state = Vec::with_capacity(trunk);
        let mut conv_kernel = Vec::with_capacity(trunk);
        let mut ssm_state = Vec::with_capacity(trunk);
        let mut gdn_consts = Vec::with_capacity(trunk);
        let mut kv = Vec::with_capacity(trunk);
        let mut raw_keys = Vec::with_capacity(trunk);
        let mut pooled = Vec::with_capacity(trunk);
        let mut pools = Vec::with_capacity(trunk);
        for layer in 0..trunk {
            if cfg.is_recurrent(layer) {
                let history = cfg.ssm_conv_kernel.saturating_sub(1);
                conv_state.push(Some(backend.alloc(history * conv_dim * 4)?));
                conv_kernel.push(None);
                ssm_state.push(Some(backend.alloc(v_heads * state * state * 4)?));
                gdn_consts.push(None);
            } else {
                conv_state.push(None);
                conv_kernel.push(None);
                ssm_state.push(None);
                gdn_consts.push(None);
            }
            if cfg.is_recurrent(layer) {
                kv.push(None);
                raw_keys.push(Vec::new());
                pooled.push(None);
            } else {
                // The keys and the values are held by the device, and they are
                // asked for one cell at a time as the sequence grows, so
                // nothing is allocated here.
                kv.push(None);
                raw_keys.push(zeroed_rows(ctx, idx_dim)?);
                pooled.push(Some(backend.alloc(max_pools * idx_dim * 4)?));
            }
            pools.push(0);
        }

        let ple_history = cfg.ple_conv_kernel.saturating_sub(1) * cfg.ple_ngram * hc_dim;

        let scratch = Scratch {
            residual: backend.alloc(hc_dim * 4)?,
            mixed: backend.alloc(h * 4)?,
            block: backend.alloc(h * 4)?,
            inject: backend.alloc(hc * 4)?,
            qkvz: backend.alloc((conv_dim + value_dim) * 4)?,
            ba: backend.alloc(2 * v_heads * 4)?,
            conv_out: backend.alloc(conv_dim * 4)?,
            q_lin: backend.alloc(key_dim * 4)?,
            q_scaled: backend.alloc(key_dim * 4)?,
            k_lin: backend.alloc(key_dim * 4)?,
            k_scaled: backend.alloc(key_dim * 4)?,
            v_lin: backend.alloc(value_dim * 4)?,
            gdn_out: backend.alloc(value_dim * 4)?,
            normed: backend.alloc(value_dim * 4)?,
            gate_lin: backend.alloc(v_heads * 4)?,
            beta: backend.alloc(v_heads * 4)?,
            q_full: backend.alloc(2 * head_dim * heads * 4)?,
            q: backend.alloc(head_dim * heads * 4)?,
            gate: backend.alloc(head_dim * heads * 4)?,
            k: backend.alloc(head_dim * kv_heads * 4)?,
            v: backend.alloc(head_dim * kv_heads * 4)?,
            attn_out: backend.alloc(head_dim * heads * 4)?,
            idx_k: backend.alloc(idx_dim * 4)?,
            idx_normed: backend.alloc(idx_dim * 4)?,
            idx_q: backend.alloc(idx_dim * idx_heads * 4)?,
            idx_score: backend.alloc(max_pools * 4)?,
            ple_emb: backend.alloc(ple_dim.max(1) * ple_heads.max(1) * 4)?,
            ple_key: backend.alloc(hc_dim * 4)?,
            ple_key_normed: backend.alloc(hc_dim * 4)?,
            ple_value: backend.alloc(h * 4)?,
            ple_query: backend.alloc(hc_dim * 4)?,
            ple_gate: backend.alloc(hc.max(1) * 4)?,
            ple_gated: backend.alloc(hc_dim * 4)?,
            ple_normed: backend.alloc(hc_dim * 4)?,
            ple_conv: backend.alloc(hc_dim * 4)?,
            logits: backend.alloc(cfg.vocab_size * 4)?,
        };

        let mut ones = backend.alloc(state * 4)?;
        backend.upload(&mut ones, &f32_bytes(&vec![1.0f32; state]))?;

        let hc_scratch = HcMixScratch::new(&backend, hc, h, cfg.hc_low_rank)?;
        let moe_shape = MoeShape {
            experts: cfg.expert_count,
            used: cfg.expert_used_count,
            width: cfg.expert_ffn_length,
            hidden: h,
            shared_width: cfg.shared_expert_ffn_length,
        };
        let moe_scratch = MoeScratch::new(&backend, &moe_shape)?;

        Ok(Qwen4ExpEngine {
            backend,
            model,
            index,
            cfg: cfg.clone(),
            map: map.clone(),
            residency: Residency::new(weight_budget),
            experts: ExpertCache::new(expert_budget, slot_bytes, all_expert_bytes),
            ctx,
            conv_state,
            conv_kernel,
            ssm_state,
            gdn_consts,
            kv,
            raw_keys,
            pooled,
            pools,
            ple_history: vec![0.0; ple_history],
            tokens: Vec::new(),
            scratch,
            ones,
            hc: hc_scratch,
            moe: moe_scratch,
            graphs: GraphPlan::new(),
            capture: CapturePlan::default(),
            regions: RegionTimer::default(),
            expert_use: None,
            window: None,
            prompt_window: PROMPT_WINDOW,
            expert_reads: 0,
        })
    }

    /// Forgets the sequence: the states of the linear layers, the pooled keys
    /// of the indexer, the window of the n-gram embedding and the tokens.
    pub fn reset(&mut self) {
        let cfg = self.cfg.clone();
        // The states are cleared by replacing them, so a recording that reads
        // or writes one of them points at memory the device no longer holds.
        // Every recording goes, here, before anything is replaced.
        for slot in self.graphs.slots() {
            self.backend.forget_capture(slot);
        }
        self.graphs.clear();
        for layer in 0..cfg.trunk_layers {
            if let Some(state) = self.conv_state[layer].as_mut() {
                let history = cfg.ssm_conv_kernel.saturating_sub(1);
                let zeros = vec![0u8; history * cfg.conv_dim() * 4];
                if self.backend.upload(state, &zeros).is_err() {
                    // A buffer that cannot be cleared is not a state that can
                    // be trusted, and the next forward pass refuses to run on
                    // it rather than reading what it held.
                    self.conv_state[layer] = None;
                }
            }
            if let Some(state) = self.ssm_state[layer].as_mut() {
                let zeros = vec![0u8; cfg.ssm_dt_rank * cfg.ssm_state * cfg.ssm_state * 4];
                if self.backend.upload(state, &zeros).is_err() {
                    self.ssm_state[layer] = None;
                }
            }
            self.pools[layer] = 0;
            // The cache of the layer is given back rather than cleared: a new
            // sequence writes every cell before it reads it, so nothing of the
            // old one can be reached, and the memory is better used by the
            // weights than by cells nobody reads.
            self.kv[layer] = None;
            self.raw_keys[layer].fill(0.0);
        }
        self.ple_history.fill(0.0);
        self.tokens.clear();
    }

    /// The backend this engine runs on.
    pub fn backend(&self) -> &B {
        &self.backend
    }

    /// Which sequences of launches this engine records.
    pub fn capture_plan(&self) -> CapturePlan {
        self.capture
    }

    /// How many cells the key and value cache of a layer holds.
    ///
    /// A cache grows with the sequence, so this is not the window: it is what
    /// the device has been asked for so far. A layer that is not an attention
    /// layer, or one whose cache has been given back by [`reset`](Self::reset),
    /// holds none.
    pub fn kv_rows(&self, layer: usize) -> usize {
        self.kv
            .get(layer)
            .and_then(|cache| cache.as_ref())
            .map_or(0, |cache| cache.rows)
    }

    /// Records the sequences this plan names, and no others.
    ///
    /// A sequence the plan does not name is launched one call at a time, with
    /// the same launches in the same order, so the answers do not change. What
    /// a recording made under the old plan holds is dropped here: a plan that
    /// records less must not replay what a plan that recorded more left behind.
    pub fn set_capture_plan(&mut self, plan: CapturePlan) {
        for slot in self.graphs.slots() {
            self.backend.forget_capture(slot);
        }
        self.graphs.clear();
        self.capture = plan;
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

    /// How many experts a fetch is holding right now: the ones whose slot may
    /// not be given away, because the launches that follow read them there.
    pub fn experts_in_use(&self) -> usize {
        self.experts.in_use()
    }

    /// The budget of expert bytes this engine was given, when it has one.
    pub fn expert_budget(&self) -> Option<usize> {
        self.experts.budget()
    }

    /// How many experts the device can hold at once.
    pub fn expert_slots(&self) -> usize {
        self.experts.slots()
    }

    /// The bytes of one expert slot: the largest expert of the model.
    pub fn expert_slot_bytes(&self) -> usize {
        self.experts.slot_bytes()
    }

    /// Whether the device holds this expert of this layer right now.
    pub fn holds_expert(&self, layer: usize, expert: usize) -> bool {
        self.experts.holds(layer, expert)
    }

    /// Starts writing down the experts every token routes to, and forgets
    /// whatever was written down before. Recording changes no answer.
    pub fn record_expert_use(&mut self, on: bool) {
        self.expert_use = on.then(ExpertUse::new);
    }

    /// The experts every token routed to since recording was turned on, or
    /// `None` when nothing was recorded.
    pub fn expert_use(&self) -> Option<&ExpertUse> {
        self.expert_use.as_ref()
    }

    /// What the device measured since it last forgot its counters, or `None`
    /// when the device does not measure.
    pub fn stats(&self) -> Option<kernels::BackendStats> {
        self.backend.stats()
    }

    /// Forgets the counters of the device, so a measurement starts from zero.
    pub fn reset_stats(&self) {
        self.backend.reset_stats();
    }

    /// Measures the regions of a forward pass from now on, forgetting what was
    /// measured before; or stops measuring them.
    ///
    /// A region is a named stretch of a token. Measuring a device region costs
    /// a wait before it and a wait after it, so a measured run is slower than a
    /// run that is not measured; what it reports is the time of the device and
    /// of the host, apart.
    pub fn set_region_timing(&mut self, on: bool) {
        if on {
            self.regions.start();
        } else {
            self.regions.stop();
        }
    }

    /// Adds the time since `started` to the region called `name`.
    ///
    /// This is for a stretch of work that cannot be moved into
    /// [`Self::timed_host`] because it borrows the engine in several places at
    /// once.
    ///
    /// The device is waited for before the time is taken, as
    /// [`Self::mark_start`] waited for it before the work began: a region whose
    /// launches are still running when its clock stops would be charged to
    /// whatever waited for the device next, and that is not this region.
    fn mark(&mut self, name: &str, started: Instant) {
        if self.regions.is_on() {
            let _ = self.backend.sync();
        }
        self.regions.add(name, started.elapsed().as_nanos() as u64);
    }

    /// Starts a region that [`Self::mark`] closes.
    ///
    /// A region measured this way would otherwise be the time the host spent
    /// between two marks, and the first call in it that waits for the device
    /// would be charged with everything the stream held ahead of it: a region
    /// that downloads 128 KB reported 12.9 ms a call, which was the device
    /// finishing the work of the layer before it and not the download at all.
    /// The device is made idle first, so a region is the work of that region.
    /// A measured run is slower than a run that is not measured, and the wall
    /// time of `hybrid_prompt_speed` is the number that counts.
    fn mark_start(&self) -> Instant {
        if self.regions.is_on() {
            // A region that is being measured cannot fail to start: the wait
            // it needs is the device catching up with what was queued, and a
            // device that cannot be waited for is reported by the region that
            // queued the work.
            let _ = self.backend.sync();
        }
        Instant::now()
    }

    /// What the regions cost since the last [`Self::set_region_timing`]: the
    /// name of each, how many times it ran and the nanoseconds it took, longest
    /// first.
    pub fn region_times(&self) -> Vec<(String, u64, u64)> {
        self.regions.times()
    }

    /// How many tokens of a prompt this engine reads together.
    pub fn prompt_window(&self) -> usize {
        self.prompt_window
    }

    /// Reads a prompt `window` tokens at a time from now on.
    ///
    /// A window of one token is the path that reads a prompt one token at a
    /// time, and it is what a caller that has to answer a stop between two
    /// tokens asks for. A window of zero is read as one.
    pub fn set_prompt_window(&mut self, window: usize) {
        self.prompt_window = window.max(1);
    }

    /// How many experts the mixture-of-experts layers have asked the device for
    /// since the engine was built.
    ///
    /// A path that reads one token at a time asks for an expert once for every
    /// token that chose it; a window asks for every expert of the window once.
    pub fn expert_reads(&self) -> usize {
        self.expert_reads
    }

    /// Runs `work`, measuring it as a host region: the time it takes, whatever
    /// the host spends in it.
    fn timed_host<T>(
        &mut self,
        name: &str,
        work: impl FnOnce(&mut Self) -> Result<T, EngineError>,
    ) -> Result<T, EngineError> {
        if !self.regions.is_on() {
            return work(self);
        }
        let started = Instant::now();
        let out = work(self);
        self.regions.add(name, started.elapsed().as_nanos() as u64);
        out
    }

    /// Runs `work`, measuring it as a device region: the device is made idle
    /// before it and waited for after it, so the time is the work the device
    /// did and not the work that was queued before it.
    fn timed_device<T>(
        &mut self,
        name: &str,
        work: impl FnOnce(&mut Self) -> Result<T, EngineError>,
    ) -> Result<T, EngineError> {
        if !self.regions.is_on() {
            return work(self);
        }
        self.backend.sync()?;
        let started = Instant::now();
        let out = work(self);
        let waited = self.backend.sync();
        self.regions.add(name, started.elapsed().as_nanos() as u64);
        match out {
            Ok(value) => waited.map_err(EngineError::from).map(|_| value),
            Err(error) => Err(error),
        }
    }

    /// Makes sure every attention layer holds a cache of at least `rows` cells.
    ///
    /// A cache grows with the sequence rather than being taken for the whole
    /// window, because the window of this model is larger than the memory the
    /// device has left. It grows by doubling, so a long sequence pays a handful
    /// of allocations and not one per token, and the cells it already holds are
    /// copied into the larger buffer: a cell the indexer kept an hour of
    /// tokens ago is still a cell it can keep now.
    fn reserve_kv_rows(&mut self, rows: usize) -> Result<(), EngineError> {
        let kv_dim = self.cfg.head_count_kv * self.cfg.key_length;
        let row_bytes = kv_dim * 4;
        for layer in 0..self.cfg.trunk_layers {
            if self.cfg.is_recurrent(layer) {
                continue;
            }
            let held = self.kv[layer].as_ref().map_or(0, |cache| cache.rows);
            if held >= rows {
                continue;
            }
            let want = rows.max(held * 2).max(KV_MIN_ROWS).min(self.ctx);
            let mut keys = self.backend.alloc(want * row_bytes)?;
            let mut values = self.backend.alloc(want * row_bytes)?;
            if let Some(old) = self.kv[layer].take() {
                // The old buffers are alive until this copy is queued, so the
                // cells they hold are still there to be copied.
                self.backend
                    .copy_range(&old.keys, 0, &mut keys, 0, held * kv_dim)?;
                self.backend
                    .copy_range(&old.values, 0, &mut values, 0, held * kv_dim)?;
            }
            self.kv[layer] = Some(KvCache {
                keys,
                values,
                rows: want,
            });
        }
        Ok(())
    }

    /// The bytes of a device buffer as floats.
    fn download(&self, buf: &B::Buf, len: usize) -> Result<Vec<f32>, EngineError> {
        let mut raw = vec![0u8; len * 4];
        self.backend.download(buf, &mut raw)?;
        Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// A small tensor of the file, decoded to floats.
    fn read_f32(&self, name: &str, count: usize) -> Result<Vec<f32>, EngineError> {
        let meta = self.index.get(name)?;
        let host = host_bytes(&self.model, &self.index, name)?;
        let mut values = vec![0.0f32; count];
        quant::dequantize(meta.ty, host, &mut values)?;
        Ok(values)
    }

    /// One token through the whole model: the logits of the token after it.
    pub fn forward(&mut self, token: u32, pos: usize) -> Result<Vec<f32>, EngineError> {
        self.forward_token(token, pos)?;
        let vocab = self.cfg.vocab_size;
        self.backend.sync()?;
        let _site = kernels::DownloadScope::new("logits");
        self.download(&self.scratch.logits, vocab)
    }

    /// A whole prompt through the model, and the logits of the token after the
    /// last one.
    ///
    /// The prompt is read `prompt_window` tokens at a time. Only the logits of
    /// the last token come back to the host: a prompt is read to know what
    /// follows it, and the tokens before the last one are never sampled, so the
    /// projection of the vocabulary runs once for the whole prompt and not once
    /// for every token of it. Every token does the work `forward` does for it,
    /// so the answers are the same.
    pub fn forward_prompt(
        &mut self,
        tokens: &[u32],
        start: usize,
    ) -> Result<Vec<f32>, EngineError> {
        let Some(last) = tokens.len().checked_sub(1) else {
            return Err(EngineError::EmptyPrompt);
        };
        let last = start.saturating_add(last);
        if last >= self.ctx {
            return Err(EngineError::ContextExceeded {
                pos: last,
                ctx: self.ctx,
            });
        }
        let window = self.prompt_window.max(1);
        let mut rows_of_last = 0usize;
        for (at, chunk) in tokens.chunks(window).enumerate() {
            self.forward_window(chunk, start + at * window)?;
            rows_of_last = chunk.len();
        }
        // The head reads the wide residual of the last token, which the last
        // window left in its last row.
        self.stage_in(rows_of_last - 1)?;
        self.head()?;
        let vocab = self.cfg.vocab_size;
        self.backend.sync()?;
        let _site = kernels::DownloadScope::new("logits");
        self.download(&self.scratch.logits, vocab)
    }

    /// The layers of the trunk for several tokens at once, which leaves the
    /// wide residual of every token of the window in the window.
    ///
    /// The tokens are read layer by layer and not token by token: the residual
    /// of every token of the window is in place before a layer reads any of
    /// them, which is what lets a layer work on several tokens at once. A layer
    /// that cannot yet read several tokens reads them one at a time, through
    /// the same launches the path of a single token uses, so a window computes
    /// what the tokens compute.
    fn forward_window(&mut self, tokens: &[u32], start: usize) -> Result<(), EngineError> {
        if tokens.is_empty() {
            return Err(EngineError::EmptyPrompt);
        }
        let vocab = self.cfg.vocab_size;
        for (offset, token) in tokens.iter().enumerate() {
            if start + offset >= self.ctx {
                return Err(EngineError::ContextExceeded {
                    pos: start + offset,
                    ctx: self.ctx,
                });
            }
            if *token as usize >= vocab {
                return Err(EngineError::UnsupportedShape(format!(
                    "the token {token} is outside the vocabulary of {vocab} tokens"
                )));
            }
        }
        // The caches of the attention layers hold the cells of the window
        // before the first layer reads one.
        self.reserve_kv_rows(start + tokens.len())?;
        self.ensure_window(tokens.len())?;

        // The tokens of the window are in the sequence before the first layer
        // reads one: the n-gram embedding of a token reads the tokens before it.
        let base = self.tokens.len();
        self.tokens.extend_from_slice(tokens);

        // The embedding of every token is one row of the table, and the wide
        // residual of a token starts as `hc` identical copies of it.
        for (offset, token) in tokens.iter().enumerate() {
            self.timed_device("embed", |engine| {
                let name = engine.map.token_embd.clone();
                let meta = engine.index.get(&name)?;
                let host = host_bytes(&engine.model, &engine.index, &name)?;
                let buf = engine.residency.take(&engine.backend, &name, host)?;
                engine
                    .backend
                    .gather_row(
                        meta.ty,
                        buf,
                        meta.rows,
                        meta.cols,
                        *token as usize,
                        &mut engine.scratch.mixed,
                    )
                    .map_err(EngineError::from)
            })?;
            self.scatter_embedding(offset)?;
        }

        let layers = self.cfg.trunk_layers;
        for i in 0..layers {
            let layer = self.map.layers[i].clone();
            if tokens.len() == 1 {
                // One token is the path of a single token, recordings and all.
                self.stage_in(0)?;
                self.layer_of_token(i, &layer, start, base)?;
                self.stage_out(0)?;
                continue;
            }
            // The n-gram embedding of the layer that carries one. It is the one
            // part of a layer before the token mixer that reads the host, so it
            // runs token by token and leaves the wide residual in the window.
            if let Some(ple) = &layer.ple {
                for offset in 0..tokens.len() {
                    self.stage_in(offset)?;
                    self.timed_host("ple", |engine| engine.ple(i, ple, base + offset))?;
                    self.stage_out(offset)?;
                }
            }

            // The mixer that collapses the streams for the token mixer, for the
            // whole window: its two projections read the weights once for the
            // window instead of once a token.
            let started = self.mark_start();
            self.mix_rows(
                &layer.hc_attn_norm,
                &layer.hc_attn_down_inject,
                &layer.hc_attn_up,
                tokens.len(),
            )?;
            self.mark("mix_attn", started);

            // The token mixer of the window. A gated delta net is a scan, so it
            // runs for the whole window at once and nothing here is recorded:
            // the buffers of a window are replaced when a wider window comes,
            // and a recording that pointed into them would write memory the
            // device no longer holds. What it leaves for every token is the
            // block output, and the window scatters all of it in one launch
            // after.
            match &layer.attention {
                Qwen4ExpAttention::Linear { .. } => {
                    // Everything the layer launches with goes onto the device
                    // before the first launch of the window, and the two small
                    // tensors the recurrence reads are decoded once here. It
                    // is a region of its own because it is where the weights of
                    // a linear layer come from the file.
                    let started = self.mark_start();
                    self.linear_prepare(i, &layer)?;
                    self.mark("attention_linear:prepare", started);
                    // The two big projections of a gated delta net, once for
                    // the whole window: 26.2 MB of weights that a token at a
                    // time reads for every token of it.
                    let started = self.mark_start();
                    self.linear_window_qkvz(&layer, tokens.len())?;
                    self.mark("attention_linear:qkvz", started);
                    let started = self.mark_start();
                    self.linear_window_scan(i, &layer, tokens.len())?;
                    self.mark("attention_linear:scan", started);
                    let started = self.mark_start();
                    self.linear_window_out(&layer, tokens.len())?;
                    self.mark("attention_linear:out", started);
                }
                Qwen4ExpAttention::Full { .. } => {
                    // A sparse attention reads the host for the cells it
                    // picks, so what a token decides is still a token at a
                    // time; everything else runs once for the window.
                    let started = self.mark_start();
                    self.attention_window(i, &layer, start, tokens.len())?;
                    self.mark("attention_full", started);
                }
            }

            // The scatter of what the token mixer wrote, for the whole window.
            let started = self.mark_start();
            self.scatter_window(tokens.len())?;
            self.mark("scatter", started);

            // The mixer that collapses the streams for the experts, for the
            // whole window.
            let started = self.mark_start();
            self.mix_rows(
                &layer.hc_ffn_norm,
                &layer.hc_ffn_down_inject,
                &layer.hc_ffn_up,
                tokens.len(),
            )?;
            self.mark("mix_ffn", started);

            self.window_tail(i, &layer, tokens.len())?;
        }
        Ok(())
    }

    /// The mixer of a layer for the whole window at once.
    ///
    /// A mixer reads 3.98 MB of weights for every token it mixes — a merged
    /// projection of 260 rows and an up projection of 8192 rows — so a window
    /// of 64 tokens read them 64 times for the same answers. Here the two
    /// projections are two passes over the weights for the whole window, and a
    /// row of the answer is the answer of the mixer for that row.
    fn mix_rows(
        &mut self,
        norm: &str,
        down_inject: &str,
        up: &str,
        tokens: usize,
    ) -> Result<(), EngineError> {
        let hc = self.cfg.hc_count;
        let h = self.cfg.embedding_length;
        let low_rank = self.cfg.hc_low_rank;
        let eps = self.cfg.rms_norm_eps;

        let norm_host = host_bytes(&self.model, &self.index, norm)?;
        let down_meta: TensorMeta = self.index.get(down_inject)?;
        let down_host = host_bytes(&self.model, &self.index, down_inject)?;
        let up_meta: TensorMeta = self.index.get(up)?;
        let up_host = host_bytes(&self.model, &self.index, up)?;
        // The three tensors are read in one sequence of launches, so they have
        // to be on the device together.
        self.residency.hold_all(
            &self.backend,
            &[(norm, norm_host), (down_inject, down_host), (up, up_host)],
        )?;
        let norm_buf = self.residency.get(norm)?;
        let down_buf = self.residency.get(down_inject)?;
        let up_buf = self.residency.get(up)?;

        let window = self.window.as_mut().ok_or_else(|| {
            EngineError::MissingTensor("the window of a prompt is not there".to_owned())
        })?;
        hc_mix_rows(
            &self.backend,
            &window.residual,
            norm_buf,
            down_buf,
            down_meta.ty,
            up_buf,
            up_meta.ty,
            &mut window.mix,
            &mut window.mixed,
            &mut window.inject,
            tokens,
            hc,
            h,
            low_rank,
            eps,
        )
    }

    /// The scatter of what the token mixer wrote for every token of the window,
    /// back into the parallel residual streams of that token.
    fn scatter_window(&mut self, tokens: usize) -> Result<(), EngineError> {
        let hc = self.cfg.hc_count;
        let h = self.cfg.embedding_length;
        let window = self.window.as_mut().ok_or_else(|| {
            EngineError::MissingTensor("the window of a prompt is not there".to_owned())
        })?;
        hc_combine_rows(
            &self.backend,
            &mut window.residual,
            &window.block,
            &window.inject,
            &mut window.scatter_weights,
            &mut window.scatter_scaled,
            tokens,
            hc,
            h,
        )
    }

    /// The mixture of experts of one layer, for every token of the window, and
    /// the scatter of what they wrote back into the streams.
    ///
    /// Every expert the window routes to is read once, for all the tokens that
    /// chose it. That is what a window saves in this layer: a path that reads
    /// one token at a time asks the device for an expert once for every token
    /// that chose it.
    fn window_tail(
        &mut self,
        i: usize,
        layer: &Qwen4ExpLayer,
        tokens: usize,
    ) -> Result<(), EngineError> {
        // Nothing is in use when a tail begins: the launches that read the
        // experts of the layer before this one have run. Letting them go here
        // is also what frees the slab of a pass that stopped halfway.
        self.experts.release();
        let shape = MoeShape {
            experts: self.cfg.expert_count,
            used: self.cfg.expert_used_count,
            width: self.cfg.expert_ffn_length,
            hidden: self.cfg.embedding_length,
            shared_width: self.cfg.shared_expert_ffn_length,
        };
        let missing =
            || EngineError::MissingTensor("the window of a prompt is not there".to_owned());

        // The routing of the whole window: one launch over the weights of the
        // router, and one copy back of the scores of every token.
        let started = self.mark_start();
        {
            let window = self.window.as_mut().ok_or_else(missing)?;
            moe_window_router(
                &self.backend,
                &self.model,
                &self.index,
                &mut self.residency,
                &layer.moe,
                &shape,
                tokens,
                &window.mixed,
                &mut window.router,
            )?;
        }
        self.mark("window_tail:router", started);
        // The scores come back to the host for the choice of experts. The two
        // halves are marked apart so a reader can see how much of the routing
        // is the router and how much is the copy back.
        let started = self.mark_start();
        let routes = {
            let window = self.window.as_ref().ok_or_else(missing)?;
            moe_window_routes(
                &self.backend,
                &shape,
                self.cfg.expert_weights_scale,
                tokens,
                window.tokens,
                &window.router,
            )?
        };
        self.mark("window_tail:routes", started);
        let pairs = window_pairs(&routes);
        if let Some(record) = self.expert_use.as_mut() {
            for route in &routes {
                record.record(i, &route.experts);
            }
        }
        self.expert_reads += pairs.experts.len();

        // The experts of the window, each of them once, and the products that
        // read them: the activation of a token against every expert it routes
        // to, in one pass over the weights of that expert.
        //
        // The two halves are measured apart: the fetch is where the bytes of an
        // expert the device does not hold cross the bus, and the compute is
        // where the weights that are held are read.
        let started = self.mark_start();
        {
            let window = self.window.as_mut().ok_or_else(missing)?;
            moe_window_fetch(
                &self.backend,
                &self.model,
                &self.index,
                &mut self.experts,
                i,
                &layer.moe,
                &pairs,
                &mut window.moe,
            )?;
        }
        self.mark("window_tail:fetch", started);
        let started = self.mark_start();
        {
            let window = self.window.as_mut().ok_or_else(missing)?;
            moe_window_compute(
                &self.backend,
                &self.index,
                &self.experts,
                &layer.moe,
                &shape,
                &pairs,
                tokens,
                &window.mixed,
                &mut window.block,
                &mut window.moe,
            )?;
        }

        self.mark("window_tail:experts", started);
        // The shared expert runs for every token, and so does the scatter of
        // what the layer wrote back into the streams. A layer whose tokens all
        // routed to an expert reads its shared expert once for the whole
        // window, and the window is then scattered in one launch over the
        // streams of every token: nothing moves a token back into the buffers
        // of a single token to do it.
        let started = self.mark_start();
        let batched = moe_has_shared(&layer.moe) && pairs.count_of.iter().all(|count| *count > 0);
        if batched {
            {
                let window = self.window.as_mut().ok_or_else(missing)?;
                moe_shared_window(
                    &self.backend,
                    &self.model,
                    &self.index,
                    &mut self.residency,
                    &layer.moe,
                    &shape,
                    tokens,
                    &window.mixed,
                    &mut window.block,
                    &mut window.moe,
                )?;
            }
            self.mark("window_tail:shared", started);
            let started = self.mark_start();
            {
                let hc = self.cfg.hc_count;
                let h = self.cfg.embedding_length;
                let window = self.window.as_mut().ok_or_else(missing)?;
                hc_combine_rows(
                    &self.backend,
                    &mut window.residual,
                    &window.block,
                    &window.inject,
                    &mut window.scatter_weights,
                    &mut window.scatter_scaled,
                    tokens,
                    hc,
                    h,
                )?;
            }
            self.mark("window_tail:scatter", started);
            return Ok(());
        }
        self.mark("window_tail:shared", started);
        for offset in 0..tokens {
            let started = self.mark_start();
            self.to_scratch(Exchange::Mixed, offset)?;
            self.to_scratch(Exchange::Block, offset)?;
            self.to_scratch(Exchange::Inject, offset)?;
            let accumulated = pairs.count_of[offset] > 0;
            moe_shared(
                &self.backend,
                &self.model,
                &self.index,
                &mut self.residency,
                &layer.moe,
                &shape,
                &self.scratch.mixed,
                &mut self.scratch.block,
                accumulated,
                &mut self.moe,
            )?;
            self.stage_in(offset)?;
            self.scatter()?;
            self.mark("window_tail:stage", started);
            self.stage_out(offset)?;
        }
        Ok(())
    }

    /// Makes the window able to hold `tokens` tokens.
    ///
    /// The buffers are asked for rather than taken, and they are replaced
    /// rather than grown: nothing that was recorded points into them, because
    /// the moves between the window and the buffers of a single token are not
    /// part of any recording.
    fn ensure_window(&mut self, tokens: usize) -> Result<(), EngineError> {
        let held = self.window.as_ref().map_or(0, |window| window.tokens);
        if held >= tokens {
            return Ok(());
        }
        let hc = self.cfg.hc_count;
        let h = self.cfg.embedding_length;
        let hc_dim = hc * h;
        let shape = MoeShape {
            experts: self.cfg.expert_count,
            used: self.cfg.expert_used_count,
            width: self.cfg.expert_ffn_length,
            hidden: h,
            shared_width: self.cfg.shared_expert_ffn_length,
        };
        let moe = WindowMoeScratch::new(&self.backend, &shape, tokens)?;
        let mix = HcMixRowsScratch::new(&self.backend, tokens, hc, h, self.cfg.hc_low_rank)?;
        let gdn = GdnRowsScratch::new(
            &self.backend,
            tokens,
            self.cfg.key_dim(),
            self.cfg.value_dim(),
            self.cfg.conv_dim(),
            self.cfg.ssm_dt_rank,
        )?;
        let attn = AttentionRowsScratch::new(
            &self.backend,
            tokens,
            self.cfg.head_count,
            self.cfg.key_length,
            self.cfg.head_count_kv,
            self.cfg.indexer_dim,
            self.cfg.indexer_heads,
            self.ctx / self.cfg.indexer_kpool.max(1) + 1,
        )?;
        let window = Window {
            residual: self.backend.alloc(tokens * hc_dim * 4)?,
            mixed: self.backend.alloc(tokens * h * 4)?,
            inject: self.backend.alloc(tokens * hc * 4)?,
            block: self.backend.alloc(tokens * h * 4)?,
            qkvz: self
                .backend
                .alloc(tokens * (self.cfg.conv_dim() + self.cfg.value_dim()) * 4)?,
            normed: self.backend.alloc(tokens * self.cfg.value_dim() * 4)?,
            router: self.backend.alloc(tokens * shape.experts.max(1) * 4)?,
            scatter_weights: self.backend.alloc(tokens * hc * 4)?,
            scatter_scaled: self.backend.alloc(tokens * hc * 4)?,
            mix,
            gdn,
            moe,
            attn,
            tokens,
        };
        self.window = Some(window);
        Ok(())
    }

    /// Moves the wide residual of row `row` of the window into `scratch`.
    fn stage_in(&mut self, row: usize) -> Result<(), EngineError> {
        let hc_dim = self.cfg.hc_dim();
        let Some(window) = self.window.as_mut() else {
            return Err(EngineError::MissingTensor(
                "the window of a prompt is not there".to_owned(),
            ));
        };
        self.backend.copy_range(
            &window.residual,
            row * hc_dim,
            &mut self.scratch.residual,
            0,
            hc_dim,
        )?;
        Ok(())
    }

    /// Moves the wide residual of `scratch` into row `row` of the window.
    fn stage_out(&mut self, row: usize) -> Result<(), EngineError> {
        let hc_dim = self.cfg.hc_dim();
        let Some(window) = self.window.as_mut() else {
            return Err(EngineError::MissingTensor(
                "the window of a prompt is not there".to_owned(),
            ));
        };
        self.backend.copy_range(
            &self.scratch.residual,
            0,
            &mut window.residual,
            row * hc_dim,
            hc_dim,
        )?;
        Ok(())
    }

    /// Scatters the embedding in `scratch.mixed` into the streams of row `row`
    /// of the window.
    fn scatter_embedding(&mut self, row: usize) -> Result<(), EngineError> {
        let hc = self.cfg.hc_count;
        let h = self.cfg.embedding_length;
        let hc_dim = hc * h;
        let Some(window) = self.window.as_mut() else {
            return Err(EngineError::MissingTensor(
                "the window of a prompt is not there".to_owned(),
            ));
        };
        for stream in 0..hc {
            self.backend.copy_range(
                &self.scratch.mixed,
                0,
                &mut window.residual,
                row * hc_dim + stream * h,
                h,
            )?;
        }
        Ok(())
    }

    /// Moves row `row` of the window into the buffer a single token reads.
    fn to_scratch(&mut self, which: Exchange, row: usize) -> Result<(), EngineError> {
        let h = self.cfg.embedding_length;
        let hc = self.cfg.hc_count;
        let Some(window) = self.window.as_mut() else {
            return Err(EngineError::MissingTensor(
                "the window of a prompt is not there".to_owned(),
            ));
        };
        match which {
            Exchange::Mixed => {
                self.backend
                    .copy_range(&window.mixed, row * h, &mut self.scratch.mixed, 0, h)?
            }
            Exchange::Inject => self.backend.copy_range(
                &window.inject,
                row * hc,
                &mut self.scratch.inject,
                0,
                hc,
            )?,
            Exchange::Block => {
                self.backend
                    .copy_range(&window.block, row * h, &mut self.scratch.block, 0, h)?
            }
        }
        Ok(())
    }

    /// One token through the whole model, leaving the logits of the token
    /// after it on the device.
    fn forward_token(&mut self, token: u32, pos: usize) -> Result<(), EngineError> {
        if pos >= self.ctx {
            return Err(EngineError::ContextExceeded { pos, ctx: self.ctx });
        }
        let cfg = self.cfg.clone();
        let h = cfg.embedding_length;
        let hc = cfg.hc_count;
        if token as usize >= cfg.vocab_size {
            return Err(EngineError::UnsupportedShape(format!(
                "the token {token} is outside the vocabulary of {} tokens",
                cfg.vocab_size
            )));
        }
        self.tokens.push(token);
        // The caches of the attention layers hold the cell of this token
        // before the first layer reads one.
        self.reserve_kv_rows(pos + 1)?;

        // The embedding of the token is one row of the table.
        self.timed_device("embed", |engine| {
            let name = engine.map.token_embd.clone();
            let meta = engine.index.get(&name)?;
            let host = host_bytes(&engine.model, &engine.index, &name)?;
            let buf = engine.residency.take(&engine.backend, &name, host)?;
            engine
                .backend
                .gather_row(
                    meta.ty,
                    buf,
                    meta.rows,
                    meta.cols,
                    token as usize,
                    &mut engine.scratch.mixed,
                )
                .map_err(EngineError::from)
        })?;

        // The wide residual starts as `hc` identical copies of the embedding.
        self.timed_device("embed_scatter", |engine| {
            for stream in 0..hc {
                engine.backend.copy_range(
                    &engine.scratch.mixed,
                    0,
                    &mut engine.scratch.residual,
                    stream * h,
                    h,
                )?;
            }
            Ok(())
        })?;

        let at = self.tokens.len() - 1;
        self.trunk(pos, at)?;
        self.head()?;
        Ok(())
    }

    /// The layers of the trunk, for the token at `pos`, which is the token at
    /// place `at` of the sequence.
    ///
    /// The wide residual of the token is in `scratch.residual` when this is
    /// called and when it returns.
    fn trunk(&mut self, pos: usize, at: usize) -> Result<(), EngineError> {
        let layers = self.cfg.trunk_layers;
        for i in 0..layers {
            let layer = self.map.layers[i].clone();
            self.layer_of_token(i, &layer, pos, at)?;
        }
        Ok(())
    }

    /// One layer of the trunk, for the token at `pos`, which is the token at
    /// place `at` of the sequence.
    ///
    /// The wide residual of the token is in `scratch.residual` when this is
    /// called and when it returns, so a caller that reads several tokens
    /// together moves the residual of each of them into place around this.
    fn layer_of_token(
        &mut self,
        i: usize,
        layer: &Qwen4ExpLayer,
        pos: usize,
        at: usize,
    ) -> Result<(), EngineError> {
        self.layer_until_tail(i, layer, pos, at)?;
        self.layer_tail(i, layer)?;
        Ok(())
    }

    /// One layer of the trunk up to the mixture of experts, for the token at
    /// `pos`, which is the token at place `at` of the sequence.
    ///
    /// The wide residual of the token is in `scratch.residual` when this is
    /// called and when it returns. The collapsed stream the experts read is
    /// left in `scratch.mixed`, and the scatter weights of the experts in
    /// `scratch.inject`.
    fn layer_until_tail(
        &mut self,
        i: usize,
        layer: &Qwen4ExpLayer,
        pos: usize,
        at: usize,
    ) -> Result<(), EngineError> {
        if let Some(ple) = &layer.ple {
            self.timed_host("ple", |engine| engine.ple(i, ple, at))?;
        }

        // The mixer that collapses the streams for the token mixer, and the
        // two copies that hand its result to the block.
        self.record_or_replay(
            "mix_attn",
            layer_slot(i, MIX_ATTN),
            |engine| {
                engine.mix_prepared(
                    &layer.hc_attn_norm,
                    &layer.hc_attn_down_inject,
                    &layer.hc_attn_up,
                )
            },
            |engine, _| {
                engine.mix_and_scatter(
                    &layer.hc_attn_norm,
                    &layer.hc_attn_down_inject,
                    &layer.hc_attn_up,
                    true,
                )
            },
        )?;

        // The token mixer and the scatter of its output back into the
        // streams. A gated delta net is the same sequence of launches for
        // every token, so it is recorded with its scatter; a sparse
        // attention reads the host, so its scatter is a sequence of its own.
        match &layer.attention {
            Qwen4ExpAttention::Linear { .. } => {
                self.record_or_replay(
                    "attention_linear",
                    layer_slot(i, BLOCK),
                    |engine| {
                        engine.linear_prepare(i, &layer).map(|recordable| Prepared {
                            recordable,
                            used: 0,
                        })
                    },
                    |engine, _| {
                        engine.linear_launches(i, &layer)?;
                        engine.scatter()
                    },
                )?;
            }
            Qwen4ExpAttention::Full { .. } => {
                self.timed_host("attention_full", |engine| engine.attention(i, &layer, pos))?;
                self.record_or_replay(
                    "scatter",
                    layer_slot(i, BLOCK),
                    |_engine| {
                        Ok(Prepared {
                            recordable: true,
                            used: 0,
                        })
                    },
                    |engine, _| engine.scatter(),
                )?;
            }
        }

        // The mixer that collapses the streams for the experts.
        self.record_or_replay(
            "mix_ffn",
            layer_slot(i, MIX_FFN),
            |engine| {
                engine.mix_prepared(
                    &layer.hc_ffn_norm,
                    &layer.hc_ffn_down_inject,
                    &layer.hc_ffn_up,
                )
            },
            |engine, _| {
                engine.mix_and_scatter(
                    &layer.hc_ffn_norm,
                    &layer.hc_ffn_down_inject,
                    &layer.hc_ffn_up,
                    true,
                )
            },
        )?;

        Ok(())
    }

    /// The mixture of experts of one layer, and the scatter of its output, for
    /// the token whose collapsed stream is in `scratch.mixed`.
    ///
    /// The wide residual of the token is in `scratch.residual` when this is
    /// called and when it returns. The routing of the token and the experts it
    /// needs are asked for here, which is why this is the part of a layer a
    /// window of tokens reads together.
    fn layer_tail(&mut self, i: usize, layer: &Qwen4ExpLayer) -> Result<(), EngineError> {
        // Nothing is in use when a tail begins: the launches that read the
        // experts of the layer before this one have run. Letting them go here
        // is also what frees the slab of a pass that stopped halfway, whose
        // experts would otherwise stay held for as long as the engine lives.
        self.experts.release();
        // The experts the token routed to, and the scatter of their output.
        let shape = MoeShape {
            experts: self.cfg.expert_count,
            used: self.cfg.expert_used_count,
            width: self.cfg.expert_ffn_length,
            hidden: self.cfg.embedding_length,
            shared_width: self.cfg.shared_expert_ffn_length,
        };
        self.record_or_replay(
            "tail",
            layer_slot(i, TAIL),
            |engine| engine.tail_prepare(i, &layer, &shape),
            |engine, used| {
                engine.tail_launches(&layer, &shape, used)?;
                engine.scatter()
            },
        )?;
        Ok(())
    }

    /// The final mixer and the projection of the vocabulary, which leave the
    /// logits of the token after this one in `scratch.logits`.
    ///
    /// The wide residual of the token is read from `scratch.residual`. A prompt
    /// is read to know what follows it, and the tokens before the last one are
    /// never sampled, so a prompt runs this for its last token alone.
    fn head(&mut self) -> Result<(), EngineError> {
        // The final mixer is the output norm of this architecture: there is no
        // separate one, and the head mixer carries no injection rows.
        let head_norm = self.map.head_norm.clone();
        let head_down = self.map.head_down.clone();
        let head_up = self.map.head_up.clone();
        self.timed_device("head_mix", |engine| {
            engine.mix(&head_norm, &head_down, &head_up, false)
        })?;

        let output_name = self.map.output.clone();
        self.timed_device("head", |engine| {
            let meta = engine.index.get(&output_name)?;
            let host = host_bytes(&engine.model, &engine.index, &output_name)?;
            let buf = engine.residency.take(&engine.backend, &output_name, host)?;
            engine
                .backend
                .gemv(
                    meta.ty,
                    buf,
                    meta.rows,
                    meta.cols,
                    &engine.scratch.mixed,
                    &mut engine.scratch.logits,
                )
                .map_err(EngineError::from)
        })?;
        Ok(())
    }

    /// The hyper-connection mixer, one tensor at a time.
    ///
    /// The order is the reference's: every stream is normalised on its own and
    /// scaled with its own weights; one projection produces the low-rank rows
    /// and, when the layer has them, the injection rows, and both are scaled by
    /// `1 / hc`; the low-rank rows go through a silu and nothing else does; the
    /// gate is the up projection of those rows; the gate is a sigmoid and it
    /// multiplies the normalised residual; the streams are collapsed by their
    /// mean.
    ///
    /// The result is left in `scratch.mixed`, and the injection rows in
    /// `scratch.inject` when there are any.
    fn mix(&mut self, norm: &str, down: &str, up: &str, inject: bool) -> Result<(), EngineError> {
        self.mix_prepare(norm, down, up)?;
        self.mix_launches(norm, down, up, inject)
    }

    /// Puts on the device the three tensors a mixer launches with, and says
    /// whether all of them are there afterwards.
    ///
    /// A recording holds the addresses of what it was recorded with, and
    /// nothing can be allocated while a stream is recording, so this runs
    /// before a recording starts. A mixer whose weights do not all fit the
    /// budget at once is run without a recording rather than recorded halfway.
    fn mix_prepare(&mut self, norm: &str, down: &str, up: &str) -> Result<bool, EngineError> {
        for name in [norm, down, up] {
            let host = host_bytes(&self.model, &self.index, name)?;
            self.residency.take(&self.backend, name, host)?;
        }
        Ok([norm, down, up]
            .iter()
            .all(|name| self.residency.holds(name)))
    }

    /// What preparing a mixer found out: a mixer runs no experts, so the shape
    /// it is recorded with does not change from token to token.
    fn mix_prepared(&mut self, norm: &str, down: &str, up: &str) -> Result<Prepared, EngineError> {
        let recordable = self.mix_prepare(norm, down, up)?;
        Ok(Prepared {
            recordable,
            used: 0,
        })
    }

    /// A mixer, which leaves its result where the block reads it.
    fn mix_and_scatter(
        &mut self,
        norm: &str,
        down: &str,
        up: &str,
        inject: bool,
    ) -> Result<(), EngineError> {
        self.mix_launches(norm, down, up, inject)
    }

    /// The launches of a mixer, and nothing else: no weight is moved, no memory
    /// is asked for, and the device is never waited for, so this is what a
    /// recording can hold.
    fn mix_launches(
        &mut self,
        norm: &str,
        down: &str,
        up: &str,
        inject: bool,
    ) -> Result<(), EngineError> {
        let hc = self.cfg.hc_count;
        let h = self.cfg.embedding_length;
        let low_rank = self.cfg.hc_low_rank;
        let hc_dim = hc * h;
        let eps = self.cfg.rms_norm_eps;
        let rows = if inject { low_rank + hc } else { low_rank };

        {
            let host = host_bytes(&self.model, &self.index, norm)?;
            let buf = self.residency.take(&self.backend, norm, host)?;
            self.backend.rmsnorm_grouped(
                &self.scratch.residual,
                buf,
                hc,
                h,
                eps,
                &mut self.hc.normed,
            )?;
        }
        {
            let meta: TensorMeta = self.index.get(down)?;
            let host = host_bytes(&self.model, &self.index, down)?;
            let buf = self.residency.take(&self.backend, down, host)?;
            self.backend.gemv(
                meta.ty,
                buf,
                rows,
                hc_dim,
                &self.hc.normed,
                &mut self.hc.merged,
            )?;
            // The scale, the split of the two halves and the silu, in one
            // launch: the low-rank rows go to the gate projection and the
            // injection rows straight to where the scatter reads them.
            self.backend.mix_split_silu(
                &self.hc.merged,
                1.0 / hc as f32,
                low_rank,
                if inject { hc } else { 0 },
                &mut self.hc.low_activated,
                &mut self.scratch.inject,
            )?;
        }
        {
            let meta = self.index.get(up)?;
            let host = host_bytes(&self.model, &self.index, up)?;
            let buf = self.residency.take(&self.backend, up, host)?;
            self.backend.gemv(
                meta.ty,
                buf,
                hc_dim,
                low_rank,
                &self.hc.low_activated,
                &mut self.hc.gate,
            )?;
        }
        // The sigmoid gate and the mean of the streams, in one launch, written
        // where the block reads it.
        self.backend.mix_gate_mean(
            &self.hc.normed,
            &self.hc.gate,
            hc,
            h,
            &mut self.scratch.mixed,
        )?;
        Ok(())
    }

    /// Runs a sequence of launches, recording it the first time and replaying it
    /// after that, for as long as the recording still describes the work.
    ///
    /// `prepare` does everything a recording cannot hold: it moves the weights
    /// the sequence reads onto the device, and it says whether all of them are
    /// there. `launches` is the sequence itself, and it must not move a weight,
    /// ask for memory or wait for the device.
    fn record_or_replay(
        &mut self,
        name: &'static str,
        slot: u32,
        prepare: impl FnOnce(&mut Self) -> Result<Prepared, EngineError>,
        launches: impl FnOnce(&mut Self, usize) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        let prepared = self.timed_host(&format!("{name}:prepare"), |engine| prepare(engine))?;

        // Everything below is device work: either the launches themselves or
        // the replay of the recording that holds them. Neither asks the host
        // for a value, so the region is measured as device time.
        let device = move |engine: &mut Self| -> Result<(), EngineError> {
            if !engine.backend.supports_capture()
                || !prepared.recordable
                || !engine.capture.records(part_of(slot))
            {
                return launches(engine, prepared.used);
            }

            let generation = engine.residency.generation();
            if engine.graphs.usable(slot, generation, prepared.used)
                && engine.backend.replay(slot)?
            {
                return Ok(());
            }

            // A recording that no longer describes the work is dropped before a
            // new one is made, so a recording that fails to be made leaves
            // nothing behind on the device. Nothing runs while the stream is
            // recording: the work is done by the replay that follows.
            engine.graphs.forget(slot);
            engine.backend.forget_capture(slot);
            engine.backend.capture_begin()?;
            let recorded = launches(engine, prepared.used);
            let ended = engine.backend.capture_end(slot);
            recorded?;
            ended?;
            engine.graphs.record(slot, generation, prepared.used);
            if !engine.backend.replay(slot)? {
                return Err(EngineError::EmptyRecording(format!("slot {slot}")));
            }
            Ok(())
        };
        self.timed_device(name, device)
    }

    /// The scatter of a block output back into the parallel residual streams.
    fn scatter(&mut self) -> Result<(), EngineError> {
        let hc = self.cfg.hc_count;
        let h = self.cfg.embedding_length;
        hc_combine(
            &self.backend,
            &mut self.scratch.residual,
            &self.scratch.block,
            &self.scratch.inject,
            &mut self.hc,
            hc,
            h,
        )
    }

    /// The routing of a token and the experts it routes to, which is everything
    /// about the mixture-of-experts layer that a recording cannot hold.
    ///
    /// The experts a token routes to change from token to token, but the
    /// launches that read them do not: the weights live in one slab whose
    /// address never moves, and the offsets of the experts are host values the
    /// recording reads again when it replays.
    fn tail_prepare(
        &mut self,
        index_of_layer: usize,
        layer: &Qwen4ExpLayer,
        shape: &MoeShape,
    ) -> Result<Prepared, EngineError> {
        // The three parts of the prepare are measured apart: the router is a
        // launch, the fetch waits for the device and moves the experts the
        // token routed to, and the shared expert is a question of residency.
        self.timed_host("tail:router", |engine| {
            moe_router(
                &engine.backend,
                &engine.model,
                &engine.index,
                &mut engine.residency,
                &layer.moe,
                shape,
                &engine.scratch.mixed,
                &mut engine.moe,
            )
        })?;
        let route = self.timed_host("tail:fetch", |engine| {
            moe_fetch(
                &engine.backend,
                &engine.model,
                &engine.index,
                &mut engine.experts,
                index_of_layer,
                &layer.moe,
                shape,
                engine.cfg.expert_weights_scale,
                &mut engine.moe,
            )
        })?;
        let used = route.experts.len();
        self.expert_reads += used;
        if let Some(record) = self.expert_use.as_mut() {
            record.record(index_of_layer, &route.experts);
        }
        let recordable = self.timed_host("tail:shared", |engine| {
            let backend = &engine.backend;
            Ok(backend.supports_capture()
                && moe_prepare(
                    backend,
                    &engine.model,
                    &engine.index,
                    &mut engine.residency,
                    &layer.moe,
                )?)
        })?;
        if recordable {
            // The gathers of the layer copy their offsets into a buffer of the
            // device, and a recording that allocates while it is being made
            // replays once and then fails. So the buffer is asked for before the
            // recording starts.
            self.backend.reserve_gather_offsets(shape.used)?;
        }
        Ok(Prepared { recordable, used })
    }

    /// The launches of the mixture-of-experts layer, and nothing else.
    fn tail_launches(
        &mut self,
        layer: &Qwen4ExpLayer,
        shape: &MoeShape,
        used: usize,
    ) -> Result<(), EngineError> {
        moe_compute(
            &self.backend,
            &self.model,
            &self.index,
            &mut self.residency,
            &self.experts,
            &layer.moe,
            shape,
            used,
            &self.scratch.mixed,
            &mut self.scratch.block,
            &mut self.moe,
        )
    }

    /// Puts on the device everything a gated delta net layer launches with, and
    /// says whether all of it is there afterwards.
    ///
    /// A recording holds the addresses of what it was recorded with, and nothing
    /// can be allocated while a stream is recording, so this runs before a
    /// recording starts. A layer whose weights do not all fit the budget at
    /// once is run without a recording rather than recorded halfway.
    fn linear_prepare(
        &mut self,
        index_of_layer: usize,
        layer: &Qwen4ExpLayer,
    ) -> Result<bool, EngineError> {
        let Qwen4ExpAttention::Linear {
            qkv_gate,
            beta_alpha,
            conv,
            out,
            norm,
            a,
            dt,
        } = &layer.attention
        else {
            return Err(EngineError::UnsupportedShape(format!(
                "layer {index_of_layer} is not a linear layer"
            )));
        };
        let v_heads = self.cfg.ssm_dt_rank;
        let taps = self.cfg.ssm_conv_kernel;
        let conv_dim = self.cfg.conv_dim();

        for name in [qkv_gate, beta_alpha, norm, out] {
            let host = host_bytes(&self.model, &self.index, name)?;
            self.residency.take(&self.backend, name, host)?;
        }

        // The gate of the recurrence and the beta of the correction, from the
        // projection the file carries. `ssm_a` already holds `-exp(A_log)`, so
        // the product is the logarithm of the decay and the recurrence is given
        // the decay itself. The two small tensors the gate reads are decoded
        // once and kept on the device, and the gate itself is computed there:
        // the projection does not come back to the host for four dozen floats.
        if self.gdn_consts[index_of_layer].is_none() {
            let dt_values = self.read_f32(dt, v_heads)?;
            let a_values = self.read_f32(a, v_heads)?;
            let mut dt_buf = self.backend.alloc(v_heads * 4)?;
            self.backend.upload(&mut dt_buf, &f32_bytes(&dt_values))?;
            let mut a_buf = self.backend.alloc(v_heads * 4)?;
            self.backend.upload(&mut a_buf, &f32_bytes(&a_values))?;
            self.gdn_consts[index_of_layer] = Some((dt_buf, a_buf));
        }

        if self.conv_kernel[index_of_layer].is_none() {
            let meta = self.index.get(conv)?;
            let host = host_bytes(&self.model, &self.index, conv)?;
            // The file stores the kernel channel by channel, the taps of one
            // channel one after the other. The convolution reads it tap by tap,
            // so the two orders are exchanged once, here.
            let mut file_order = vec![0.0f32; taps * conv_dim];
            quant::dequantize(meta.ty, host, &mut file_order)?;
            let mut values = vec![0.0f32; taps * conv_dim];
            for c in 0..conv_dim {
                for t in 0..taps {
                    values[t * conv_dim + c] = file_order[c * taps + t];
                }
            }
            let mut buf = self.backend.alloc(taps * conv_dim * 4)?;
            self.backend.upload(&mut buf, &f32_bytes(&values))?;
            self.conv_kernel[index_of_layer] = Some(buf);
        }

        Ok([qkv_gate, beta_alpha, norm, out]
            .iter()
            .all(|name| self.residency.holds(name)))
    }

    /// The launches of a gated delta net layer, and nothing else: no weight is
    /// moved, no memory is asked for, and the device is never waited for, so
    /// this is what a recording can hold.
    fn linear_launches(
        &mut self,
        index_of_layer: usize,
        layer: &Qwen4ExpLayer,
    ) -> Result<(), EngineError> {
        let Qwen4ExpAttention::Linear { qkv_gate, out, .. } = &layer.attention else {
            return Err(EngineError::UnsupportedShape(format!(
                "layer {index_of_layer} is not a linear layer"
            )));
        };
        {
            let meta = self.index.get(qkv_gate)?;
            let host = host_bytes(&self.model, &self.index, qkv_gate)?;
            let buf = self.residency.take(&self.backend, qkv_gate, host)?;
            self.backend.gemv(
                meta.ty,
                buf,
                meta.rows,
                meta.cols,
                &self.scratch.mixed,
                &mut self.scratch.qkvz,
            )?;
        }
        self.linear_token_launches(index_of_layer, layer)?;
        {
            let meta = self.index.get(out)?;
            let host = host_bytes(&self.model, &self.index, out)?;
            let buf = self.residency.take(&self.backend, out, host)?;
            self.backend.gemv(
                meta.ty,
                buf,
                meta.rows,
                meta.cols,
                &self.scratch.normed,
                &mut self.scratch.block,
            )?;
        }
        Ok(())
    }

    /// The launches of a gated delta net that read one token, from the beta
    /// projection to the gated norm: what is left in `scratch.normed` is the
    /// input of the output projection.
    ///
    /// The two big projections are not here. A token reads 17.3 MB of weights
    /// for the query, the key, the value and the gate, and 8.9 MB for the
    /// output projection, so a window of tokens reads them once for the whole
    /// window instead; the beta projection is 139 KB and stays with the token.
    fn linear_token_launches(
        &mut self,
        index_of_layer: usize,
        layer: &Qwen4ExpLayer,
    ) -> Result<(), EngineError> {
        let Qwen4ExpAttention::Linear {
            beta_alpha, norm, ..
        } = &layer.attention
        else {
            return Err(EngineError::UnsupportedShape(format!(
                "layer {index_of_layer} is not a linear layer"
            )));
        };
        let state = self.cfg.ssm_state;
        let k_heads = self.cfg.ssm_group_count;
        let v_heads = self.cfg.ssm_dt_rank;
        let key_dim = self.cfg.key_dim();
        let value_dim = self.cfg.value_dim();
        let conv_dim = self.cfg.conv_dim();
        let taps = self.cfg.ssm_conv_kernel;
        let eps = self.cfg.rms_norm_eps;

        {
            let meta = self.index.get(beta_alpha)?;
            let host = host_bytes(&self.model, &self.index, beta_alpha)?;
            let buf = self.residency.take(&self.backend, beta_alpha, host)?;
            self.backend.gemv(
                meta.ty,
                buf,
                meta.rows,
                meta.cols,
                &self.scratch.mixed,
                &mut self.scratch.ba,
            )?;
        }

        // The gate of the recurrence and the beta of the correction are computed
        // on the device from the projection and the two constants the layer
        // keeps there: the projection does not come back to the host for four
        // dozen floats.
        {
            let consts = self.gdn_consts[index_of_layer].as_ref().ok_or_else(|| {
                EngineError::MissingTensor(format!("the gate constants of layer {index_of_layer}"))
            })?;
            self.backend.gdn_gate_beta(
                &self.scratch.ba,
                &consts.0,
                &consts.1,
                v_heads,
                &mut self.scratch.gate_lin,
                &mut self.scratch.beta,
            )?;
        }

        // The convolution reads the history and the new sample, and tap zero
        // belongs to the oldest sample of the window. The new sample is the
        // first `conv_dim` floats of the projection, so the convolution reads
        // them where they are.
        {
            let kernel = self.conv_kernel[index_of_layer].as_ref().ok_or_else(|| {
                EngineError::MissingTensor(format!("the convolution of layer {index_of_layer}"))
            })?;
            let history = self.conv_state[index_of_layer].as_mut().ok_or_else(|| {
                EngineError::MissingTensor(format!(
                    "the convolution state of layer {index_of_layer}"
                ))
            })?;
            self.backend.conv1d_depthwise(
                history,
                &self.scratch.qkvz,
                kernel,
                conv_dim,
                taps,
                &mut self.scratch.conv_out,
            )?;
        }
        // The silu of the convolution output, split into the query, the key and
        // the value, in one launch.
        self.backend.gdn_split_silu(
            &self.scratch.conv_out,
            key_dim,
            value_dim,
            &mut self.scratch.q_lin,
            &mut self.scratch.k_lin,
            &mut self.scratch.v_lin,
        )?;

        // The query and the key reach the recurrence as unit vectors: the norm
        // of the reference is an RMS norm over one head with the epsilon divided
        // by the width, scaled by the reciprocal of the square root of the
        // width, which is a division by the square root of the sum of the
        // squares plus the epsilon. The norm and that scale are one launch.
        let unit = 1.0 / (state as f32).sqrt();
        self.backend.rmsnorm_heads_scaled(
            &self.scratch.q_lin,
            &self.ones,
            k_heads,
            state,
            eps / state as f32,
            unit,
            &mut self.scratch.q_scaled,
        )?;
        self.backend.rmsnorm_heads_scaled(
            &self.scratch.k_lin,
            &self.ones,
            k_heads,
            state,
            eps / state as f32,
            unit,
            &mut self.scratch.k_scaled,
        )?;

        {
            let state_buf = self.ssm_state[index_of_layer].as_mut().ok_or_else(|| {
                EngineError::MissingTensor(format!("the state of layer {index_of_layer}"))
            })?;
            self.backend.gdn_delta_rule(
                &self.scratch.q_scaled,
                &self.scratch.k_scaled,
                &self.scratch.v_lin,
                &self.scratch.gate_lin,
                &self.scratch.beta,
                state_buf,
                k_heads,
                v_heads,
                state,
                &mut self.scratch.gdn_out,
            )?;
        }

        // The gated norm: a norm over one head, times the sigmoid of the gate.
        {
            let host = host_bytes(&self.model, &self.index, norm)?;
            let buf = self.residency.take(&self.backend, norm, host)?;
            self.backend
                .rmsnorm_heads(&mut self.scratch.gdn_out, buf, v_heads, state, eps)?;
        }
        // The gate of the output norm is a range of the projection the
        // convolution read the first half of, so it is read where it is.
        self.backend.sigmoid_mul_offset(
            &self.scratch.gdn_out,
            &self.scratch.qkvz,
            conv_dim,
            value_dim,
            &mut self.scratch.normed,
        )?;
        Ok(())
    }

    /// The gated delta net of a whole window of tokens, from the beta
    /// projection to the gated norm: what it leaves in `window.normed` is the
    /// input of the output projection of every token of the window.
    ///
    /// The recurrence is a scan, so it cannot be split into one launch a
    /// token; it runs inside one launch instead, with the state of a head read
    /// once and written once for the whole window. Everything around it is a
    /// token at a time only because the launches were shaped for one token, so
    /// every one of them here takes the whole window.
    fn linear_window_scan(
        &mut self,
        index_of_layer: usize,
        layer: &Qwen4ExpLayer,
        tokens: usize,
    ) -> Result<(), EngineError> {
        let Qwen4ExpAttention::Linear {
            beta_alpha, norm, ..
        } = &layer.attention
        else {
            return Err(EngineError::UnsupportedShape(format!(
                "layer {index_of_layer} is not a linear layer"
            )));
        };
        let state = self.cfg.ssm_state;
        let k_heads = self.cfg.ssm_group_count;
        let v_heads = self.cfg.ssm_dt_rank;
        let key_dim = self.cfg.key_dim();
        let value_dim = self.cfg.value_dim();
        let conv_dim = self.cfg.conv_dim();
        let taps = self.cfg.ssm_conv_kernel;
        let eps = self.cfg.rms_norm_eps;
        // The gate of the output norm is a range of the projection, which is
        // `conv_dim + value_dim` floats wide: the first `conv_dim` of them are
        // what the convolution reads.
        let qkvz_width = conv_dim + value_dim;

        // The two tensors this reads are made resident together: asking for
        // them one at a time can hand back the first one after the second one
        // gave it away, and the sequence would then read memory the device no
        // longer holds.
        {
            let hosts = [
                host_bytes(&self.model, &self.index, beta_alpha)?,
                host_bytes(&self.model, &self.index, norm)?,
            ];
            let held: Vec<(&str, &[u8])> =
                vec![(beta_alpha.as_str(), hosts[0]), (norm.as_str(), hosts[1])];
            self.residency.hold_all(&self.backend, &held)?;
        }

        {
            let meta = self.index.get(beta_alpha)?;
            let buf = self.residency.get(beta_alpha)?;
            let window = self.window.as_mut().ok_or_else(|| {
                EngineError::MissingTensor("the window of a prompt is not there".to_owned())
            })?;
            self.backend.gemm(
                meta.ty,
                buf,
                meta.rows,
                meta.cols,
                tokens,
                &window.mixed,
                &mut window.gdn.ba,
            )?;
        }

        // The gate of the recurrence and the beta of the correction of every
        // token, from the projection and the two constants the layer keeps on
        // the device.
        {
            let consts = self.gdn_consts[index_of_layer].as_ref().ok_or_else(|| {
                EngineError::MissingTensor(format!("the gate constants of layer {index_of_layer}"))
            })?;
            let window = self.window.as_mut().ok_or_else(|| {
                EngineError::MissingTensor("the window of a prompt is not there".to_owned())
            })?;
            self.backend.gdn_gate_beta_rows(
                &window.gdn.ba,
                &consts.0,
                &consts.1,
                v_heads,
                tokens,
                &mut window.gdn.gate,
                &mut window.gdn.beta,
            )?;
        }

        // The convolution reads the history and the new sample of every token,
        // and tap zero belongs to the oldest sample of the window.
        {
            let kernel = self.conv_kernel[index_of_layer].as_ref().ok_or_else(|| {
                EngineError::MissingTensor(format!("the convolution of layer {index_of_layer}"))
            })?;
            let history = self.conv_state[index_of_layer].as_mut().ok_or_else(|| {
                EngineError::MissingTensor(format!(
                    "the convolution state of layer {index_of_layer}"
                ))
            })?;
            let window = self.window.as_mut().ok_or_else(|| {
                EngineError::MissingTensor("the window of a prompt is not there".to_owned())
            })?;
            self.backend.conv1d_depthwise_rows(
                history,
                &window.qkvz,
                kernel,
                conv_dim,
                taps,
                tokens,
                qkvz_width,
                &mut window.gdn.conv_out,
            )?;
        }

        // The silu of the convolution output, split into the query, the key and
        // the value, in one launch.
        {
            let window = self.window.as_mut().ok_or_else(|| {
                EngineError::MissingTensor("the window of a prompt is not there".to_owned())
            })?;
            self.backend.gdn_split_silu_rows(
                &window.gdn.conv_out,
                key_dim,
                value_dim,
                tokens,
                &mut window.gdn.q_lin,
                &mut window.gdn.k_lin,
                &mut window.gdn.v_lin,
            )?;
        }

        // The query and the key reach the recurrence as unit vectors, which is
        // the norm and its scale in one launch each.
        let unit = 1.0 / (state as f32).sqrt();
        {
            let window = self.window.as_mut().ok_or_else(|| {
                EngineError::MissingTensor("the window of a prompt is not there".to_owned())
            })?;
            self.backend.rmsnorm_heads_scaled_rows(
                &window.gdn.q_lin,
                &self.ones,
                k_heads,
                state,
                tokens,
                eps / state as f32,
                unit,
                &mut window.gdn.q_scaled,
            )?;
        }
        {
            let window = self.window.as_mut().ok_or_else(|| {
                EngineError::MissingTensor("the window of a prompt is not there".to_owned())
            })?;
            self.backend.rmsnorm_heads_scaled_rows(
                &window.gdn.k_lin,
                &self.ones,
                k_heads,
                state,
                tokens,
                eps / state as f32,
                unit,
                &mut window.gdn.k_scaled,
            )?;
        }

        // The recurrence itself, over the whole window: a scan.
        {
            let state_buf = self.ssm_state[index_of_layer].as_mut().ok_or_else(|| {
                EngineError::MissingTensor(format!("the state of layer {index_of_layer}"))
            })?;
            let window = self.window.as_mut().ok_or_else(|| {
                EngineError::MissingTensor("the window of a prompt is not there".to_owned())
            })?;
            self.backend.gdn_delta_rule_rows(
                &window.gdn.q_scaled,
                &window.gdn.k_scaled,
                &window.gdn.v_lin,
                &window.gdn.gate,
                &window.gdn.beta,
                state_buf,
                k_heads,
                v_heads,
                state,
                tokens,
                &mut window.gdn.gdn_out,
            )?;
        }

        // The gated norm: a norm over one head of every token, times the
        // sigmoid of the gate of that token.
        {
            let buf = self.residency.get(norm)?;
            let window = self.window.as_mut().ok_or_else(|| {
                EngineError::MissingTensor("the window of a prompt is not there".to_owned())
            })?;
            self.backend.rmsnorm_heads_rows(
                &mut window.gdn.gdn_out,
                buf,
                v_heads,
                state,
                tokens,
                eps,
            )?;
        }
        {
            let window = self.window.as_mut().ok_or_else(|| {
                EngineError::MissingTensor("the window of a prompt is not there".to_owned())
            })?;
            self.backend.sigmoid_mul_offset_rows(
                &window.gdn.gdn_out,
                &window.qkvz,
                conv_dim,
                qkvz_width,
                value_dim,
                tokens,
                &mut window.normed,
            )?;
        }
        Ok(())
    }

    /// The query, the key, the value and the gate of every token of the window,
    /// in one pass over the weights.
    fn linear_window_qkvz(
        &mut self,
        layer: &Qwen4ExpLayer,
        tokens: usize,
    ) -> Result<(), EngineError> {
        let Qwen4ExpAttention::Linear { qkv_gate, .. } = &layer.attention else {
            return Err(EngineError::UnsupportedShape(
                "the window asked a linear layer for its projection".to_owned(),
            ));
        };
        let meta: TensorMeta = self.index.get(qkv_gate)?;
        let host = host_bytes(&self.model, &self.index, qkv_gate)?;
        let buf = self.residency.take(&self.backend, qkv_gate, host)?;
        let window = self.window.as_mut().ok_or_else(|| {
            EngineError::MissingTensor("the window of a prompt is not there".to_owned())
        })?;
        self.backend.gemm(
            meta.ty,
            buf,
            meta.rows,
            meta.cols,
            tokens,
            &window.mixed,
            &mut window.qkvz,
        )?;
        Ok(())
    }

    /// The output projection of every token of the window, in one pass over the
    /// weights, which leaves the block of the whole window.
    fn linear_window_out(
        &mut self,
        layer: &Qwen4ExpLayer,
        tokens: usize,
    ) -> Result<(), EngineError> {
        let Qwen4ExpAttention::Linear { out, .. } = &layer.attention else {
            return Err(EngineError::UnsupportedShape(
                "the window asked a linear layer for its output projection".to_owned(),
            ));
        };
        let meta: TensorMeta = self.index.get(out)?;
        let host = host_bytes(&self.model, &self.index, out)?;
        let buf = self.residency.take(&self.backend, out, host)?;
        let window = self.window.as_mut().ok_or_else(|| {
            EngineError::MissingTensor("the window of a prompt is not there".to_owned())
        })?;
        self.backend.gemm(
            meta.ty,
            buf,
            meta.rows,
            meta.cols,
            tokens,
            &window.normed,
            &mut window.block,
        )?;
        Ok(())
    }

    /// Pools the `kpool` cells that end at `pos`, when `pos` ends a pool: the
    /// mean of their raw indexer keys, normed and rotated, is the key of the
    /// pool. A position that does not end a pool pools nothing.
    fn pool_at(
        &mut self,
        index_of_layer: usize,
        pos: usize,
        index_k_norm: &str,
    ) -> Result<(), EngineError> {
        let kpool = self.cfg.indexer_kpool;
        if kpool <= 1 || (pos + 1) % kpool != 0 {
            return Ok(());
        }
        let started = self.mark_start();
        let idx_dim = self.cfg.indexer_dim;
        let eps = self.cfg.rms_norm_eps;
        let base = self.cfg.rope_theta;
        let sections = self.cfg.rope_sections;
        let rope_dim = self.cfg.rope_dimension_count;
        let pool = (pos + 1) / kpool - 1;
        let mut mean = vec![0.0f32; idx_dim];
        for cell in pool * kpool..(pool + 1) * kpool {
            for d in 0..idx_dim {
                mean[d] += self.raw_keys[index_of_layer][cell * idx_dim + d];
            }
        }
        for value in mean.iter_mut() {
            *value /= kpool as f32;
        }
        self.backend
            .upload(&mut self.scratch.idx_k, &f32_bytes(&mean))?;
        {
            let host = host_bytes(&self.model, &self.index, index_k_norm)?;
            let buf = self.residency.take(&self.backend, index_k_norm, host)?;
            self.backend.rmsnorm(
                &self.scratch.idx_k,
                buf,
                idx_dim,
                eps,
                &mut self.scratch.idx_normed,
            )?;
        }
        let params = RopeParams {
            heads: 1,
            head_dim: idx_dim,
            rope_dim: rope_dim.min(idx_dim),
            pos: pool * kpool,
            base,
            freq_scale: 1.0,
            mscale: 1.0,
        };
        self.backend
            .rope_imrope(&mut self.scratch.idx_normed, params, sections)?;
        {
            let pooled = self.pooled[index_of_layer].as_mut().ok_or_else(|| {
                EngineError::MissingTensor(format!("the pooled keys of layer {index_of_layer}"))
            })?;
            self.backend.copy_range(
                &self.scratch.idx_normed,
                0,
                pooled,
                pool * idx_dim,
                idx_dim,
            )?;
        }
        self.pools[index_of_layer] += 1;
        self.mark("attention_full:pool", started);
        Ok(())
    }

    /// A sparse attention layer for the whole window at once.
    ///
    /// What a token decides is still done a token at a time: the indexer picks
    /// the cells of a token, and the attention of a token reads those cells.
    /// What a token does not decide is done once for the window: the five
    /// projections of the layer, the norms and the rotations of the query, the
    /// key and the indexer query, the split of the query from its gate, the
    /// write of the cache, the scores of the indexer and the output projection.
    /// A token at a time read 31 MB of weights for every token of the window;
    /// here the window reads them once.
    fn attention_window(
        &mut self,
        index_of_layer: usize,
        layer: &Qwen4ExpLayer,
        start: usize,
        tokens: usize,
    ) -> Result<(), EngineError> {
        let Qwen4ExpAttention::Full {
            q,
            k,
            v,
            q_norm,
            k_norm,
            output,
            index_q,
            index_k,
            index_q_norm,
            index_k_norm,
        } = &layer.attention
        else {
            return Err(EngineError::UnsupportedShape(format!(
                "layer {index_of_layer} is not an attention layer"
            )));
        };
        let head_dim = self.cfg.key_length;
        let heads = self.cfg.head_count;
        let kv_heads = self.cfg.head_count_kv;
        let idx_dim = self.cfg.indexer_dim;
        let idx_heads = self.cfg.indexer_heads;
        let kpool = self.cfg.indexer_kpool;
        let eps = self.cfg.rms_norm_eps;
        let rope_dim = self.cfg.rope_dimension_count;
        let sections = self.cfg.rope_sections;
        let base = self.cfg.rope_theta;
        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let missing =
            || EngineError::MissingTensor("the window of a prompt is not there".to_owned());

        // The indexer key of every token of the window: one pass over the
        // weights and one download, where a token at a time read the weights
        // once a token and came back to the host for every one of them.
        let started = self.mark_start();
        {
            let meta = self.index.get(index_k)?;
            let host = host_bytes(&self.model, &self.index, index_k)?;
            let buf = self.residency.take(&self.backend, index_k, host)?;
            let window = self.window.as_mut().ok_or_else(missing)?;
            self.backend.gemm(
                meta.ty,
                buf,
                meta.rows,
                meta.cols,
                tokens,
                &window.mixed,
                &mut window.attn.idx_k,
            )?;
        }
        let _site = kernels::DownloadScope::new("indexer.key");
        let raw = {
            let window = self.window.as_ref().ok_or_else(missing)?;
            // A download takes the whole buffer, and the buffers of a window
            // are as long as the widest window they have held. The rows of
            // this window are the first ones.
            self.download(&window.attn.idx_k, window.attn.held * idx_dim)?
        };
        self.raw_keys[index_of_layer][start * idx_dim..(start + tokens) * idx_dim]
            .copy_from_slice(&raw[..tokens * idx_dim]);
        self.mark("attention_full:indexer_key", started);

        // The pools the window completes, in the order the tokens complete
        // them: a token reads the pools that existed when it was read, and the
        // selection below hides the pools that came after it.
        for offset in 0..tokens {
            self.pool_at(index_of_layer, start + offset, index_k_norm)?;
        }

        // The indexer query of every token: one projection, one norm and one
        // rotation for the window.
        let started = self.mark_start();
        {
            let meta = self.index.get(index_q)?;
            let host = host_bytes(&self.model, &self.index, index_q)?;
            let buf = self.residency.take(&self.backend, index_q, host)?;
            let window = self.window.as_mut().ok_or_else(missing)?;
            self.backend.gemm(
                meta.ty,
                buf,
                meta.rows,
                meta.cols,
                tokens,
                &window.mixed,
                &mut window.attn.idx_q,
            )?;
        }
        {
            let host = host_bytes(&self.model, &self.index, index_q_norm)?;
            let buf = self.residency.take(&self.backend, index_q_norm, host)?;
            let window = self.window.as_mut().ok_or_else(missing)?;
            self.backend.rmsnorm_heads_rows(
                &mut window.attn.idx_q,
                buf,
                idx_heads,
                idx_dim,
                tokens,
                eps,
            )?;
        }
        {
            let window = self.window.as_mut().ok_or_else(missing)?;
            let params = RopeParams {
                heads: idx_heads,
                head_dim: idx_dim,
                rope_dim: rope_dim.min(idx_dim),
                pos: start,
                base,
                freq_scale: 1.0,
                mscale: 1.0,
            };
            self.backend
                .rope_imrope_rows(&mut window.attn.idx_q, params, tokens, sections)?;
        }
        self.mark("attention_full:indexer_q", started);

        // The query, the key and the value of every token, and the gate that
        // goes with the query.
        let started = self.mark_start();
        {
            let meta = self.index.get(q)?;
            let host = host_bytes(&self.model, &self.index, q)?;
            let buf = self.residency.take(&self.backend, q, host)?;
            let window = self.window.as_mut().ok_or_else(missing)?;
            self.backend.gemm(
                meta.ty,
                buf,
                meta.rows,
                meta.cols,
                tokens,
                &window.mixed,
                &mut window.attn.q_full,
            )?;
        }
        {
            let meta = self.index.get(k)?;
            let host = host_bytes(&self.model, &self.index, k)?;
            let buf = self.residency.take(&self.backend, k, host)?;
            let window = self.window.as_mut().ok_or_else(missing)?;
            self.backend.gemm(
                meta.ty,
                buf,
                meta.rows,
                meta.cols,
                tokens,
                &window.mixed,
                &mut window.attn.k,
            )?;
        }
        {
            let meta = self.index.get(v)?;
            let host = host_bytes(&self.model, &self.index, v)?;
            let buf = self.residency.take(&self.backend, v, host)?;
            let window = self.window.as_mut().ok_or_else(missing)?;
            self.backend.gemm(
                meta.ty,
                buf,
                meta.rows,
                meta.cols,
                tokens,
                &window.mixed,
                &mut window.attn.v,
            )?;
        }
        {
            let window = self.window.as_mut().ok_or_else(missing)?;
            self.backend.split_q_gate_rows(
                &window.attn.q_full,
                heads,
                head_dim,
                tokens,
                &mut window.attn.q,
                &mut window.attn.gate,
            )?;
        }
        {
            let host = host_bytes(&self.model, &self.index, q_norm)?;
            let buf = self.residency.take(&self.backend, q_norm, host)?;
            let window = self.window.as_mut().ok_or_else(missing)?;
            self.backend.rmsnorm_heads_rows(
                &mut window.attn.q,
                buf,
                heads,
                head_dim,
                tokens,
                eps,
            )?;
        }
        {
            let host = host_bytes(&self.model, &self.index, k_norm)?;
            let buf = self.residency.take(&self.backend, k_norm, host)?;
            let window = self.window.as_mut().ok_or_else(missing)?;
            self.backend.rmsnorm_heads_rows(
                &mut window.attn.k,
                buf,
                kv_heads,
                head_dim,
                tokens,
                eps,
            )?;
        }
        {
            let window = self.window.as_mut().ok_or_else(missing)?;
            let q_params = RopeParams {
                heads,
                head_dim,
                rope_dim,
                pos: start,
                base,
                freq_scale: 1.0,
                mscale: 1.0,
            };
            let k_params = RopeParams {
                heads: kv_heads,
                head_dim,
                rope_dim,
                pos: start,
                base,
                freq_scale: 1.0,
                mscale: 1.0,
            };
            self.backend
                .rope_imrope_rows(&mut window.attn.q, q_params, tokens, sections)?;
            self.backend
                .rope_imrope_rows(&mut window.attn.k, k_params, tokens, sections)?;
        }
        self.mark("attention_full:projections", started);

        // The keys and the values of the window go into the cache of the layer
        // in two copies rather than two a token.
        let started = self.mark_start();
        {
            let cache = self.kv[index_of_layer].as_mut().ok_or_else(|| {
                EngineError::MissingTensor(format!("the key cache of layer {index_of_layer}"))
            })?;
            let window = self.window.as_ref().ok_or_else(missing)?;
            self.backend.copy_range(
                &window.attn.k,
                0,
                &mut cache.keys,
                start * kv_dim,
                tokens * kv_dim,
            )?;
            self.backend.copy_range(
                &window.attn.v,
                0,
                &mut cache.values,
                start * kv_dim,
                tokens * kv_dim,
            )?;
        }
        self.mark("attention_full:cache", started);

        // The scores of every token against every pool the window holds, in
        // one launch and one download. A token is scored against the pools
        // that exist at the end of the window, and the selection of the token
        // reads only the pools that existed when the token was read.
        let pools_now = self.pools[index_of_layer];
        let scores = if pools_now > 0 && kpool > 1 {
            let started = self.mark_start();
            {
                let window = self.window.as_mut().ok_or_else(missing)?;
                let pooled = self.pooled[index_of_layer].as_ref().ok_or_else(|| {
                    EngineError::MissingTensor(format!("the pooled keys of layer {index_of_layer}"))
                })?;
                self.backend.indexer_score_rows(
                    &window.attn.idx_q,
                    pooled,
                    idx_heads,
                    idx_dim,
                    pools_now,
                    tokens,
                    &mut window.attn.idx_score,
                )?;
            }
            let _site = kernels::DownloadScope::new("indexer.scores");
            let all = {
                let window = self.window.as_ref().ok_or_else(missing)?;
                // A download takes the whole buffer, which is as long as the
                // widest window it has held and as wide as the most pools a
                // context can hold. The kernel wrote its rows one after the
                // other with a stride of `pools_now`, so the first
                // `tokens * pools_now` floats are the scores.
                self.download(&window.attn.idx_score, window.attn.held * window.attn.max_pools)?
            };
            self.mark("attention_full:scores", started);
            Some(all)
        } else {
            None
        };

        // What a token decides: the cells it reads, and the attention over
        // them. The cells of the whole window are gathered here, one list after
        // the other, and the attention of every token is one launch over that
        // list: a token at a time cost a launch and two copies a token.
        let started = self.mark_start();
        let mut all_cells: Vec<u32> = Vec::new();
        let mut offsets: Vec<u32> = Vec::with_capacity(tokens + 1);
        offsets.push(0);
        for offset in 0..tokens {
            let pos = start + offset;
            let pools_at = (pos + 1) / kpool.max(1);
            if pools_at > 0 && kpool > 1 {
                let all = scores.as_ref().ok_or_else(|| {
                    EngineError::MissingTensor(format!(
                        "the indexer scores of layer {index_of_layer}"
                    ))
                })?;
                let row = &all[offset * pools_now..(offset + 1) * pools_now];
                let n_top = pools_at.min(self.cfg.indexer_top_k / kpool);
                for pool in best_pools(row, pools_at, n_top) {
                    for cell in pool * kpool..(pool + 1) * kpool {
                        all_cells.push(cell as u32);
                    }
                }
                for cell in pools_at * kpool..=pos {
                    all_cells.push(cell as u32);
                }
            } else {
                for cell in 0..=pos {
                    all_cells.push(cell as u32);
                }
            }
            offsets.push(all_cells.len() as u32);
        }

        let batched = {
            let window = self.window.as_mut().ok_or_else(missing)?;
            let cache = self.kv[index_of_layer].as_ref().ok_or_else(|| {
                EngineError::MissingTensor(format!("the key cache of layer {index_of_layer}"))
            })?;
            self.backend.attention_cells_rows(
                &window.attn.q,
                &cache.keys,
                &cache.values,
                &all_cells,
                &offsets,
                heads,
                kv_heads,
                head_dim,
                &mut window.attn.attn_out,
            )
        };
        if batched.is_err() {
            // A list too long for the shared memory of a block is refused by the
            // backend rather than read out of bounds, and a window like that is
            // answered a token at a time: the query of the token is moved to
            // the start of a buffer, and the answer is moved back.
            for offset in 0..tokens {
                let cells = &all_cells[offsets[offset] as usize..offsets[offset + 1] as usize];
                {
                    let window = self.window.as_ref().ok_or_else(missing)?;
                    self.backend.copy_range(
                        &window.attn.q,
                        offset * q_dim,
                        &mut self.scratch.q,
                        0,
                        q_dim,
                    )?;
                }
                {
                    let cache = self.kv[index_of_layer].as_ref().ok_or_else(|| {
                        EngineError::MissingTensor(format!(
                            "the key cache of layer {index_of_layer}"
                        ))
                    })?;
                    self.backend.attention_cells(
                        &self.scratch.q,
                        &cache.keys,
                        &cache.values,
                        cells,
                        heads,
                        kv_heads,
                        head_dim,
                        &mut self.scratch.attn_out,
                    )?;
                }
                {
                    let window = self.window.as_mut().ok_or_else(missing)?;
                    self.backend.copy_range(
                        &self.scratch.attn_out,
                        0,
                        &mut window.attn.attn_out,
                        offset * q_dim,
                        q_dim,
                    )?;
                }
            }
        }
        self.mark("attention_full:cells", started);

        // The gate of the attention is a sigmoid that multiplies the output
        // before the output projection, for the whole window, and the output
        // projection is one pass over its weights.
        let started = self.mark_start();
        {
            let window = self.window.as_mut().ok_or_else(missing)?;
            self.backend.sigmoid_mul_offset_rows(
                &window.attn.attn_out,
                &window.attn.gate,
                0,
                q_dim,
                q_dim,
                tokens,
                &mut window.attn.q_full,
            )?;
        }
        {
            let meta = self.index.get(output)?;
            let host = host_bytes(&self.model, &self.index, output)?;
            let buf = self.residency.take(&self.backend, output, host)?;
            let window = self.window.as_mut().ok_or_else(missing)?;
            self.backend.gemm(
                meta.ty,
                buf,
                meta.rows,
                meta.cols,
                tokens,
                &window.attn.q_full,
                &mut window.block,
            )?;
        }
        self.mark("attention_full:out", started);
        Ok(())
    }

    /// A sparse attention layer: the indexer picks the cells the token reads.
    fn attention(
        &mut self,
        index_of_layer: usize,
        layer: &Qwen4ExpLayer,
        pos: usize,
    ) -> Result<(), EngineError> {
        let Qwen4ExpAttention::Full {
            q,
            k,
            v,
            q_norm,
            k_norm,
            output,
            index_q,
            index_k,
            index_q_norm,
            index_k_norm,
        } = &layer.attention
        else {
            return Err(EngineError::UnsupportedShape(format!(
                "layer {index_of_layer} is not an attention layer"
            )));
        };
        let head_dim = self.cfg.key_length;
        let heads = self.cfg.head_count;
        let kv_heads = self.cfg.head_count_kv;
        let idx_dim = self.cfg.indexer_dim;
        let idx_heads = self.cfg.indexer_heads;
        let kpool = self.cfg.indexer_kpool;
        let eps = self.cfg.rms_norm_eps;
        let rope_dim = self.cfg.rope_dimension_count;
        let sections = self.cfg.rope_sections;
        let base = self.cfg.rope_theta;

        // The indexer reads the same block input as the projections do, and its
        // raw key is stored without a norm and without a rotation: pooling
        // comes before both.
        let started = self.mark_start();
        {
            let meta = self.index.get(index_k)?;
            let host = host_bytes(&self.model, &self.index, index_k)?;
            let buf = self.residency.take(&self.backend, index_k, host)?;
            self.backend.gemv(
                meta.ty,
                buf,
                meta.rows,
                meta.cols,
                &self.scratch.mixed,
                &mut self.scratch.idx_k,
            )?;
        }
        let _site = kernels::DownloadScope::new("indexer.key");
        let raw = self.download(&self.scratch.idx_k, idx_dim)?;
        self.raw_keys[index_of_layer][pos * idx_dim..(pos + 1) * idx_dim].copy_from_slice(&raw);
        self.mark("attention_full:indexer_key", started);

        // A pool exists once it holds all of its cells, and it is pooled when
        // its last cell arrives.
        self.pool_at(index_of_layer, pos, index_k_norm)?;

        let started = self.mark_start();
        {
            let meta = self.index.get(index_q)?;
            let host = host_bytes(&self.model, &self.index, index_q)?;
            let buf = self.residency.take(&self.backend, index_q, host)?;
            self.backend.gemv(
                meta.ty,
                buf,
                meta.rows,
                meta.cols,
                &self.scratch.mixed,
                &mut self.scratch.idx_q,
            )?;
        }
        {
            let host = host_bytes(&self.model, &self.index, index_q_norm)?;
            let buf = self.residency.take(&self.backend, index_q_norm, host)?;
            self.backend
                .rmsnorm_heads(&mut self.scratch.idx_q, buf, idx_heads, idx_dim, eps)?;
        }
        let params = RopeParams {
            heads: idx_heads,
            head_dim: idx_dim,
            rope_dim: rope_dim.min(idx_dim),
            pos,
            base,
            freq_scale: 1.0,
            mscale: 1.0,
        };
        self.backend
            .rope_imrope(&mut self.scratch.idx_q, params, sections)?;
        self.mark("attention_full:indexer_q", started);

        // The cells this token reads: the cells of the best pools, and the
        // incomplete tail, which is always visible. The device names a cell
        // with a 32-bit number, and the window was checked against that when
        // the engine was built, so a cell of this window always fits.
        let started = self.mark_start();
        let n_pool = self.pools[index_of_layer];
        let mut cells: Vec<u32> = Vec::new();
        if n_pool > 0 && kpool > 1 {
            {
                let pooled = self.pooled[index_of_layer].as_ref().ok_or_else(|| {
                    EngineError::MissingTensor(format!("the pooled keys of layer {index_of_layer}"))
                })?;
                self.backend.indexer_score(
                    &self.scratch.idx_q,
                    pooled,
                    idx_heads,
                    idx_dim,
                    n_pool,
                    &mut self.scratch.idx_score,
                )?;
            }
            let _site = kernels::DownloadScope::new("indexer.scores");
            let scores = self.download(&self.scratch.idx_score, self.ctx / kpool.max(1) + 1)?;
            let n_top = n_pool.min(self.cfg.indexer_top_k / kpool);
            for pool in best_pools(&scores, n_pool, n_top) {
                for cell in pool * kpool..(pool + 1) * kpool {
                    cells.push(cell as u32);
                }
            }
            for cell in n_pool * kpool..=pos {
                cells.push(cell as u32);
            }
        } else {
            for cell in 0..=pos {
                cells.push(cell as u32);
            }
        }

        self.mark("attention_full:scores", started);
        let started = self.mark_start();
        // The query projection holds the query and the gate of a head one after
        // the other.
        {
            let meta = self.index.get(q)?;
            let host = host_bytes(&self.model, &self.index, q)?;
            let buf = self.residency.take(&self.backend, q, host)?;
            self.backend.gemv(
                meta.ty,
                buf,
                meta.rows,
                meta.cols,
                &self.scratch.mixed,
                &mut self.scratch.q_full,
            )?;
        }
        // The query projection holds the query and the gate of a head one after
        // the other, and the attention wants them apart. One call splits every
        // head at once: the two range copies a head this used to do were
        // thirty-two launches a layer.
        self.backend.split_q_gate(
            &self.scratch.q_full,
            heads,
            head_dim,
            &mut self.scratch.q,
            &mut self.scratch.gate,
        )?;
        self.mark("attention_full:projections", started);
        let started = self.mark_start();
        {
            let meta = self.index.get(k)?;
            let host = host_bytes(&self.model, &self.index, k)?;
            let buf = self.residency.take(&self.backend, k, host)?;
            self.backend.gemv(
                meta.ty,
                buf,
                meta.rows,
                meta.cols,
                &self.scratch.mixed,
                &mut self.scratch.k,
            )?;
        }
        {
            let meta = self.index.get(v)?;
            let host = host_bytes(&self.model, &self.index, v)?;
            let buf = self.residency.take(&self.backend, v, host)?;
            self.backend.gemv(
                meta.ty,
                buf,
                meta.rows,
                meta.cols,
                &self.scratch.mixed,
                &mut self.scratch.v,
            )?;
        }
        {
            let host = host_bytes(&self.model, &self.index, q_norm)?;
            let buf = self.residency.take(&self.backend, q_norm, host)?;
            self.backend
                .rmsnorm_heads(&mut self.scratch.q, buf, heads, head_dim, eps)?;
        }
        {
            let host = host_bytes(&self.model, &self.index, k_norm)?;
            let buf = self.residency.take(&self.backend, k_norm, host)?;
            self.backend
                .rmsnorm_heads(&mut self.scratch.k, buf, kv_heads, head_dim, eps)?;
        }
        let q_params = RopeParams {
            heads,
            head_dim,
            rope_dim,
            pos,
            base,
            freq_scale: 1.0,
            mscale: 1.0,
        };
        let k_params = RopeParams {
            heads: kv_heads,
            head_dim,
            rope_dim,
            pos,
            base,
            freq_scale: 1.0,
            mscale: 1.0,
        };
        self.backend
            .rope_imrope(&mut self.scratch.q, q_params, sections)?;
        self.backend
            .rope_imrope(&mut self.scratch.k, k_params, sections)?;
        self.mark("attention_full:norm_rope", started);

        // The row of this token goes into the cache of the layer, and the
        // attention reads the cache where it is: nothing about the query, the
        // keys or the values of a token comes back to the host, and the answer
        // never leaves the device.
        let started = self.mark_start();
        let kv_dim = kv_heads * head_dim;
        {
            let cache = self.kv[index_of_layer].as_mut().ok_or_else(|| {
                EngineError::MissingTensor(format!("the key cache of layer {index_of_layer}"))
            })?;
            self.backend
                .copy_range(&self.scratch.k, 0, &mut cache.keys, pos * kv_dim, kv_dim)?;
            self.backend
                .copy_range(&self.scratch.v, 0, &mut cache.values, pos * kv_dim, kv_dim)?;
        }
        self.mark("attention_full:cache", started);
        let started = self.mark_start();
        {
            let cache = self.kv[index_of_layer].as_ref().ok_or_else(|| {
                EngineError::MissingTensor(format!("the key cache of layer {index_of_layer}"))
            })?;
            self.backend.attention_cells(
                &self.scratch.q,
                &cache.keys,
                &cache.values,
                &cells,
                heads,
                kv_heads,
                head_dim,
                &mut self.scratch.attn_out,
            )?;
        }
        self.mark("attention_full:cells", started);

        // The gate of the attention is a sigmoid, and it multiplies the output
        // before the output projection.
        let started = self.mark_start();
        self.backend.sigmoid_mul(
            &self.scratch.attn_out,
            &self.scratch.gate,
            heads * head_dim,
            &mut self.scratch.q_full,
        )?;
        {
            let meta = self.index.get(output)?;
            let host = host_bytes(&self.model, &self.index, output)?;
            let buf = self.residency.take(&self.backend, output, host)?;
            self.backend.gemv(
                meta.ty,
                buf,
                meta.rows,
                meta.cols,
                &self.scratch.q_full,
                &mut self.scratch.block,
            )?;
        }
        self.mark("attention_full:out", started);
        Ok(())
    }

    /// The n-gram embedding of the layer that carries one.
    ///
    /// `at` is the place of the token in the sequence: the tokens before it are
    /// the ones the n-gram reads, and a window of tokens holds all of them
    /// before the first layer reads one.
    fn ple(
        &mut self,
        index_of_layer: usize,
        ple: &Qwen4ExpPle,
        at: usize,
    ) -> Result<(), EngineError> {
        let hc = self.cfg.hc_count;
        let h = self.cfg.embedding_length;
        let hc_dim = hc * h;
        let ngram = self.cfg.ple_ngram;
        let per_gram = self.cfg.ple_heads_per_ngram;
        let heads = self.cfg.ple_heads;
        let dim = self.cfg.ple_head_dim;
        let eos = self.cfg.ple_eos;
        let eps = self.cfg.rms_norm_eps;

        // The window of the n-gram. An end-of-sequence token in the window
        // resets everything at or before it, and a predecessor that is not
        // there reads as one; the token's own end-of-sequence does not cut its
        // own context.
        let pos = at;
        let mut window = vec![eos as u64; ngram];
        window[0] = self.tokens[pos] as u64;
        let mut cut = false;
        for s in 1..ngram {
            let previous = if cut || s > pos {
                None
            } else {
                Some(self.tokens[pos - s])
            };
            cut = cut || previous.is_none() || previous == Some(eos);
            window[s] = match previous {
                Some(token) if !cut => token as u64,
                _ => eos as u64,
            };
        }

        let mut rows = vec![0u64; heads];
        for n in 2..=ngram {
            let mut mixed = window[0].wrapping_mul(self.cfg.ple_multipliers[0]);
            for j in 1..n {
                mixed ^= window[j].wrapping_mul(self.cfg.ple_multipliers[j]);
            }
            let base = (n - 2) * per_gram;
            for g in 0..per_gram {
                let head = base + g;
                rows[head] =
                    mixed % self.cfg.ple_head_vocab_sizes[head] + self.cfg.ple_head_offsets[head];
            }
        }

        // The rows are read out of the file: the table is larger than the
        // memory of the machine, so it never reaches the device.
        let table =
            self.map.per_layer_token_embd.clone().ok_or_else(|| {
                EngineError::MissingTensor("per_layer_token_embd.weight".to_owned())
            })?;
        let meta = self.index.get(&table)?;
        let row_bytes = quant::byte_len(meta.ty.id(), dim as u64)?;
        let mut emb = vec![0.0f32; dim * heads];
        {
            let host = host_bytes(&self.model, &self.index, &table)?;
            for (i, row) in rows.iter().enumerate() {
                let at = (*row as usize).saturating_mul(row_bytes);
                let bytes = host.get(at..at + row_bytes).ok_or_else(|| {
                    EngineError::UnsupportedShape(format!(
                        "the n-gram table has no row {row} of {dim} values"
                    ))
                })?;
                quant::dequantize(meta.ty, bytes, &mut emb[i * dim..(i + 1) * dim])?;
            }
        }
        self.backend
            .upload(&mut self.scratch.ple_emb, &f32_bytes(&emb))?;

        {
            let meta = self.index.get(&ple.key)?;
            let host = host_bytes(&self.model, &self.index, &ple.key)?;
            let buf = self.residency.take(&self.backend, &ple.key, host)?;
            self.backend.gemv(
                meta.ty,
                buf,
                meta.rows,
                meta.cols,
                &self.scratch.ple_emb,
                &mut self.scratch.ple_key,
            )?;
        }
        {
            let meta = self.index.get(&ple.value)?;
            let host = host_bytes(&self.model, &self.index, &ple.value)?;
            let buf = self.residency.take(&self.backend, &ple.value, host)?;
            self.backend.gemv(
                meta.ty,
                buf,
                meta.rows,
                meta.cols,
                &self.scratch.ple_emb,
                &mut self.scratch.ple_value,
            )?;
        }
        {
            let host = host_bytes(&self.model, &self.index, &ple.norm_key)?;
            let buf = self.residency.take(&self.backend, &ple.norm_key, host)?;
            self.backend.rmsnorm_grouped(
                &self.scratch.ple_key,
                buf,
                hc,
                h,
                eps,
                &mut self.scratch.ple_key_normed,
            )?;
        }
        {
            let host = host_bytes(&self.model, &self.index, &ple.norm_query)?;
            let buf = self.residency.take(&self.backend, &ple.norm_query, host)?;
            self.backend.rmsnorm_grouped(
                &self.scratch.residual,
                buf,
                hc,
                h,
                eps,
                &mut self.scratch.ple_query,
            )?;
        }

        // One dot product per stream, then a signed square root before the
        // sigmoid.
        let key = {
            let _site = kernels::DownloadScope::new("ple.key");
            self.download(&self.scratch.ple_key_normed, hc_dim)?
        };
        let query = {
            let _site = kernels::DownloadScope::new("ple.query");
            self.download(&self.scratch.ple_query, hc_dim)?
        };
        let mut gate = Vec::with_capacity(hc);
        for s in 0..hc {
            let mut dot = 0.0f32;
            for i in 0..h {
                dot += key[s * h + i] * query[s * h + i];
            }
            let scaled = dot / (h as f32).sqrt();
            let magnitude = scaled.abs().max(1e-6).sqrt();
            let signed = if scaled > 0.0 {
                magnitude
            } else if scaled < 0.0 {
                -magnitude
            } else {
                0.0
            };
            gate.push(1.0 / (1.0 + (-signed).exp()));
        }
        self.backend
            .upload(&mut self.scratch.ple_gate, &f32_bytes(&gate))?;

        // The value is broadcast over the streams and scaled by the gate of
        // each: a zeroed buffer plus a scatter is that product, and the whole
        // buffer is zeroed because the scatter adds to what it finds.
        self.backend.scale(
            0.0,
            &self.scratch.residual,
            hc_dim,
            &mut self.scratch.ple_gated,
        )?;
        self.backend.stream_axpy(
            &mut self.scratch.ple_gated,
            &self.scratch.ple_value,
            &self.scratch.ple_gate,
            hc,
            h,
        )?;
        {
            let host = host_bytes(&self.model, &self.index, &ple.norm_conv)?;
            let buf = self.residency.take(&self.backend, &ple.norm_conv, host)?;
            self.backend.rmsnorm_grouped(
                &self.scratch.ple_gated,
                buf,
                hc,
                h,
                eps,
                &mut self.scratch.ple_normed,
            )?;
        }

        // A causal depthwise convolution, dilated by the size of the n-gram, so
        // its history holds the last `(taps - 1) * dilation` samples.
        let normalized = {
            let _site = kernels::DownloadScope::new("ple.normed");
            self.download(&self.scratch.ple_normed, hc_dim)?
        };
        let taps = self.cfg.ple_conv_kernel;
        let dilation = ngram;
        let history = (taps - 1) * dilation;
        let kernel = self.read_f32(&ple.conv, taps * hc_dim)?;
        let mut convolved = vec![0.0f32; hc_dim];
        for c in 0..hc_dim {
            let mut acc = 0.0f32;
            for k in 0..taps {
                let back = (taps - 1 - k) * dilation;
                let sample = if back == 0 {
                    normalized[c]
                } else {
                    self.ple_history[(history - back) * hc_dim + c]
                };
                acc += kernel[c * taps + k] * sample;
            }
            convolved[c] = acc / (1.0 + (-acc).exp());
        }
        let mut next = vec![0.0f32; history * hc_dim];
        for t in 1..history {
            next[(t - 1) * hc_dim..t * hc_dim]
                .copy_from_slice(&self.ple_history[t * hc_dim..(t + 1) * hc_dim]);
        }
        if history > 0 {
            next[(history - 1) * hc_dim..].copy_from_slice(&normalized);
        }
        self.ple_history = next;
        self.backend
            .upload(&mut self.scratch.ple_conv, &f32_bytes(&convolved))?;

        // The hidden state gains the gated value and the output of the
        // convolution.
        self.backend.add(
            &self.scratch.residual,
            &self.scratch.ple_gated,
            hc_dim,
            &mut self.scratch.ple_key_normed,
        )?;
        self.backend.add(
            &self.scratch.ple_key_normed,
            &self.scratch.ple_conv,
            hc_dim,
            &mut self.scratch.residual,
        )?;
        let _ = index_of_layer;
        Ok(())
    }
}
