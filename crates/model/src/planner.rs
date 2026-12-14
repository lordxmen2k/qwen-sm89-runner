use gguf::GgufModel;
use quant::byte_len;

use crate::config::ArchConfig;
use crate::error::ModelError;
use crate::qwen4exp::{Qwen4ExpConfig, Qwen4ExpMap};

const CONTEXT_ALLOWANCE: usize = 512 * 1024 * 1024;
const MIN_RESERVE: usize = 256 * 1024 * 1024;

/// How much of the machine the product takes.
///
/// The machine this product runs on is built for AI, so it may take more than
/// a machine that is also doing other work would. It still never takes
/// everything: the operating system needs memory of its own, and a machine
/// that has none left is not a machine that runs anything.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunMode {
    /// Leaves the system a comfortable share. For a machine that is also
    /// doing other work.
    Normal,
    /// The default. Leaves the system what it needs and not much more.
    Balanced,
    /// Leaves the system its floor and takes the rest.
    Performance,
}

impl RunMode {
    /// Every mode, in the order the interface offers them.
    pub const ALL: [RunMode; 3] = [RunMode::Normal, RunMode::Balanced, RunMode::Performance];

    /// The name the settings, the trace and the interface use.
    pub fn as_str(self) -> &'static str {
        match self {
            RunMode::Normal => "normal",
            RunMode::Balanced => "balanced",
            RunMode::Performance => "performance",
        }
    }

    /// The mode a name stands for. An unknown name is not a mode.
    pub fn parse(name: &str) -> Option<RunMode> {
        RunMode::ALL
            .into_iter()
            .find(|mode| mode.as_str() == name)
    }

    /// What the operating system keeps, in bytes, for a machine whose totals
    /// are `vram_total_bytes` and `ram_total_bytes`.
    ///
    /// A share of what the machine has, never below the floor of the mode. A
    /// total that could not be measured leaves the floor, which is a policy
    /// and not a measurement. The card is left a headroom on top of that,
    /// whatever the mode asks for: on the card that was measured a token got
    /// slower once less was left free, and no mode was measured to gain
    /// anything by leaving less.
    pub fn reserve(self, vram_total_bytes: Option<u64>, ram_total_bytes: Option<u64>) -> Reserve {
        let (vram_share, vram_floor, ram_share, ram_floor) = match self {
            RunMode::Normal => (10u64, GIB, 25u64, 4 * GIB),
            RunMode::Balanced => (5, 768 * MIB, 15, 3 * GIB),
            RunMode::Performance => (2, 512 * MIB, 8, 2 * GIB),
        };
        Reserve {
            vram_bytes: reserve_bytes(vram_total_bytes, vram_share, vram_floor)
                .max(card_headroom_bytes(vram_total_bytes)),
            ram_bytes: reserve_bytes(ram_total_bytes, ram_share, ram_floor),
        }
    }
}

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;

impl std::str::FromStr for RunMode {
    type Err = ();

    fn from_str(name: &str) -> Result<RunMode, ()> {
        RunMode::parse(name).ok_or(())
    }
}

/// The larger of a share of the total and the floor, as bytes.
fn reserve_bytes(total: Option<u64>, share: u64, floor: u64) -> usize {
    let from_share = total.map(|total| total / 100 * share).unwrap_or(0);
    from_share.max(floor) as usize
}

/// The share of a card that is left free, in percent.
///
/// Measured on a 12,282 MiB card with one build and one model: a token took
/// 21.8 ms with 1,442 MiB left free (11.7% of the card), 38.3 ms with 1,307 MiB
/// (10.6%), 60.3 ms with 1,129 MiB (9.2%) and 82.2 ms with 788 MiB (6.4%).
/// What made the token slower was not established, and a later run with 861 MiB
/// free was not slow, so the share is a margin above the worst that was seen
/// and not a threshold that was proved.
const CARD_HEADROOM_SHARE: u64 = 15;

/// What a card is left when its size could not be read.
const CARD_HEADROOM_FLOOR: u64 = GIB;

/// What a card is left free, whatever the mode asks for.
fn card_headroom_bytes(vram_total_bytes: Option<u64>) -> usize {
    let share = vram_total_bytes
        .map(|total| total / 100 * CARD_HEADROOM_SHARE)
        .unwrap_or(0);
    share.max(CARD_HEADROOM_FLOOR) as usize
}

/// What the operating system keeps, as the user and the mode between them
/// decide it.
///
/// A mode is a policy: a share of what the machine has, never below the floor
/// of the mode. What the user asks for is a decision, and it replaces the
/// policy for the kind of memory it names — including nothing at all, because
/// the machine belongs to the user. A number the user asked for is kept
/// whatever the probe could read: it is a decision, not a measurement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OsReserve {
    mode: RunMode,
    vram_bytes: Option<u64>,
    ram_bytes: Option<u64>,
}

impl OsReserve {
    /// The reserve of a mode, with nothing asked for on top of it.
    pub const fn for_mode(mode: RunMode) -> OsReserve {
        OsReserve {
            mode,
            vram_bytes: None,
            ram_bytes: None,
        }
    }

    /// The mode this reserve is the policy of.
    pub fn mode(self) -> RunMode {
        self.mode
    }

    /// Whether the user asked for the card reserve.
    pub fn vram_chosen_by_user(self) -> bool {
        self.vram_bytes.is_some()
    }

    /// Whether the user asked for the system memory reserve.
    pub fn ram_chosen_by_user(self) -> bool {
        self.ram_bytes.is_some()
    }

    /// Asks for the card reserve, in bytes.
    pub fn with_vram_bytes(mut self, bytes: u64) -> OsReserve {
        self.vram_bytes = Some(bytes);
        self
    }

    /// Asks for the system memory reserve, in bytes.
    pub fn with_ram_bytes(mut self, bytes: u64) -> OsReserve {
        self.ram_bytes = Some(bytes);
        self
    }

    /// The card memory the system keeps, in bytes.
    pub fn vram_bytes(self, vram_total_bytes: Option<u64>) -> u64 {
        match self.vram_bytes {
            Some(bytes) => bytes,
            None => self.mode.reserve(vram_total_bytes, None).vram_bytes as u64,
        }
    }

    /// The system memory the system keeps, in bytes.
    pub fn ram_bytes(self, ram_total_bytes: Option<u64>) -> u64 {
        match self.ram_bytes {
            Some(bytes) => bytes,
            None => self.mode.reserve(None, ram_total_bytes).ram_bytes as u64,
        }
    }
}

/// What the operating system keeps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Reserve {
    /// Bytes of card memory the system keeps.
    pub vram_bytes: usize,
    /// Bytes of system memory the system keeps.
    pub ram_bytes: usize,
}

/// What the probe measured about the memory of the machine.
///
/// Every field is `None` when it was not measured. A field is never a guess:
/// the note prints `unknown` for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MachineMemory {
    pub vram_free_bytes: Option<u64>,
    pub vram_total_bytes: Option<u64>,
    pub ram_free_bytes: Option<u64>,
    pub ram_total_bytes: Option<u64>,
    pub disk_free_bytes: Option<u64>,
}

/// A byte count in gibibytes, or `unknown`.
fn gibibytes(bytes: Option<u64>) -> String {
    match bytes {
        Some(bytes) => format!("{} GiB", bytes / GIB),
        None => "unknown".to_string(),
    }
}

/// A byte count in mebibytes.
///
/// A reserve is a policy and not a measurement, so it always has a number; it
/// is printed in mebibytes because a reserve is often smaller than a gibibyte
/// and a gibibyte would round it away.
fn mebibytes(bytes: u64) -> String {
    format!("{} MiB", bytes / MIB)
}

/// What the system keeps, in words.
///
/// Every session says this, whether or not the model fits, so a run can be
/// explained afterwards. A reserve is a policy and not a measurement, so it
/// always has a number.
pub fn reserve_note(reserve: OsReserve, machine: &MachineMemory) -> String {
    format!(
        "mode {}, and the system keeps {} of the card and {} of system memory",
        reserve.mode().as_str(),
        mebibytes(reserve.vram_bytes(machine.vram_total_bytes)),
        mebibytes(reserve.ram_bytes(machine.ram_total_bytes)),
    )
}

/// The warning the product shows when a model needs more than the machine has.
///
/// The user decides whether to run it, so the warning says what is needed, what
/// the machine has, and that the model may not run properly. A number that was
/// not measured is printed as `unknown`, never as a number. The note also says
/// what the system was left, so a run can be explained afterwards.
pub fn overage_note(need_bytes: usize, machine: &MachineMemory, reserve: OsReserve) -> String {
    format!(
        "this model needs {} and the card has {} free, so it may not run properly; \
         the machine has {} of free system memory and {} of free disk; {}",
        gibibytes(Some(need_bytes as u64)),
        gibibytes(machine.vram_free_bytes),
        gibibytes(machine.ram_free_bytes),
        gibibytes(machine.disk_free_bytes),
        reserve_note(reserve, machine),
    )
}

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

/// The memory a qwen4exp model needs, with the cache of its engine apart.
///
/// The engine of this architecture does not keep its cache where a classic
/// engine keeps one. A sparse attention reads only the cells its indexer kept,
/// so the keys and the values are held by the device and read where the
/// projections wrote them, and what stays in system memory is the raw indexer
/// key, which the pooling reads once a pool is whole. The table of the n-gram
/// embedding is never moved at all: it is read row by row out of the mapped
/// file, because it is larger than the memory of the machine.
///
/// So this says three things: what the device has to hold, what the engine
/// keeps in system memory beside it, and how large the table is that is read
/// from the file.
#[derive(Debug, Clone)]
pub struct Qwen4ExpPlan {
    /// What the device buffers hold: the weights that can live there, the keys
    /// and the values of the attention, the pooled indexer keys and the
    /// activations.
    pub device: MemoryPlan,
    /// The bytes the engine keeps in system memory beside the device.
    pub host_bytes: usize,
    /// The bytes of the n-gram table, which is read from the file and is never
    /// held whole in memory.
    pub table_bytes: usize,
    /// The memory the device plan was measured against.
    pub available_bytes: usize,
    /// What one more token costs, as the plan computes it at this context.
    pub per_token_bytes: usize,
}

impl Qwen4ExpPlan {
    /// The plan of a backend whose buffers are system memory.
    ///
    /// The CPU reference backend keeps its buffers in system memory, so the
    /// cache of the engine sits in the memory this plan is measured against
    /// and has to be counted with everything else. A card holds neither.
    pub fn shared_memory(&self) -> MemoryPlan {
        let mut plan = self.device.clone();
        plan.kv_bytes = plan.kv_bytes.saturating_add(self.host_bytes);
        plan.total_bytes = plan.total_bytes.saturating_add(self.host_bytes);
        plan.fits = plan.total_bytes <= self.available_bytes;
        let fixed = plan.total_bytes.saturating_sub(plan.kv_bytes);
        plan.max_ctx_that_fits = if fixed > self.available_bytes {
            None
        } else {
            Some((self.available_bytes - fixed) / self.per_token_bytes.max(1))
        };
        plan
    }
}

/// The block a tensor belongs to, when its name says one.
fn block_of(name: &str) -> Option<usize> {
    let rest = name.strip_prefix("blk.")?;
    let end = rest.find('.')?;
    rest[..end].parse().ok()
}

/// The bytes of device buffers a forward pass allocates beside the weights and
/// the cache.
///
/// This mirrors what `Qwen4ExpEngine::build` allocates, and a test in the
/// engine crate holds the two together: the plan of a model is never below
/// what its engine really takes. An estimate that is too low is a plan that
/// promises room the machine has not got.
fn qwen4exp_activation_bytes(cfg: &Qwen4ExpConfig) -> usize {
    let h = cfg.embedding_length;
    let hc = cfg.hc_count;
    let hc_dim = cfg.hc_dim();
    let low_rank = cfg.hc_low_rank;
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
    let taps = cfg.ssm_conv_kernel;
    let ple_dim = cfg.ple_head_dim.max(1);
    let ple_heads = cfg.ple_heads.max(1);
    let used = cfg.expert_used_count.max(1);
    let width = cfg.expert_ffn_length.max(1);
    let shared = cfg.shared_expert_ffn_length.max(1);

    // The buffers one forward pass reads and writes.
    let scratch = hc_dim
        + 2 * h
        + hc
        + (conv_dim + value_dim)
        + 4 * v_heads
        + 3 * conv_dim
        + 4 * key_dim
        + 4 * value_dim
        + 2 * head_dim * heads
        + 2 * head_dim * heads
        + 2 * head_dim * kv_heads
        + head_dim * heads
        + 2 * idx_dim
        + idx_dim * idx_heads
        + ple_dim * ple_heads
        + 6 * hc_dim
        + h
        + hc
        + cfg.vocab_size
        + state;

    // The buffers of the hyper-connection mixer.
    let mixer = 3 * hc_dim + 2 * (low_rank + hc) + 2 * low_rank + 3 * hc + h;

    // The buffers of the mixture of experts.
    let experts = cfg.expert_count.max(1) + 3 * shared + 2 * h + 1 + 3 * used * width + used * h + used;

    // The state every linear layer keeps: the history of its convolution, the
    // kernel of that convolution once it is decoded, and one matrix per value
    // head.
    let mut states = 0usize;
    for layer in 0..cfg.trunk_layers {
        if cfg.is_recurrent(layer) {
            let per_layer = (taps.saturating_sub(1) + taps) * conv_dim + v_heads * state * state;
            states = states.saturating_add(per_layer);
        }
    }

    (scratch + mixer + experts + states) * 4
}

/// The bytes of device buffers that grow with the context: the keys and the
/// values of every attention layer, the pooled keys of its indexer, the scores
/// the indexer writes over them and the scratch the attention keeps its own
/// scores in.
///
/// A sparse attention reads only the cells its indexer kept, so the cache is
/// read where the projections wrote it: the keys and the values are buffers of
/// the device, and what stays in system memory is the raw indexer key, which
/// the pooling reads once a pool is whole.
fn qwen4exp_cache_bytes(cfg: &Qwen4ExpConfig, ctx: usize) -> usize {
    let kpool = cfg.indexer_kpool.max(1);
    let max_pools = ctx / kpool + 1;
    let mut attention_layers = 0usize;
    for layer in 0..cfg.trunk_layers {
        if !cfg.is_recurrent(layer) {
            attention_layers += 1;
        }
    }
    // One cell of keys and one cell of values, in 32 bits.
    let kv_per_cell = 2 * cfg.head_count_kv * cfg.key_length;
    // The cache grows by doubling rather than being taken for the whole window
    // at once, and the buffer it grows from is alive while its cells are copied
    // into the new one. The layers grow one at a time, so the most the device
    // ever holds is the whole cache plus the buffer of the one layer that is
    // growing, which is at most half the window.
    let growing = kv_per_cell * (ctx / 2);
    // The longest list an attention can build: the cells of the best pools and
    // the cells of the tail. The device keeps one run of scores per head.
    let max_cells = ctx.max(cfg.indexer_top_k.saturating_add(kpool));
    let attention_scratch = max_cells * (1 + cfg.head_count);
    (attention_layers * max_pools * cfg.indexer_dim
        + attention_layers * ctx * kv_per_cell
        + growing
        + max_pools
        + attention_scratch)
        * 4
}

/// The bytes the engine keeps in system memory beside the device: the raw
/// indexer keys of every attention layer, the window of the n-gram embedding
/// and the tokens that window reads.
///
/// The cache is linear in the context, so this is the fixed part plus what one
/// token costs times the context, and the two parts are the functions a caller
/// needs to know the largest window a machine can hold.
fn qwen4exp_host_bytes(cfg: &Qwen4ExpConfig, ctx: usize) -> usize {
    qwen4exp_host_fixed_bytes(cfg).saturating_add(qwen4exp_host_bytes_per_token(cfg) * ctx)
}

/// The bytes of system memory one more token of context costs a qwen4exp
/// engine.
///
/// Every attention layer keeps the raw indexer key of the token, which the
/// pooling reads once a pool is whole, and the sequence itself keeps the token,
/// which the window of the n-gram embedding reads. The keys and the values of
/// the attention are not here: they are buffers of the device. All of it is
/// 32-bit.
pub fn qwen4exp_host_bytes_per_token(cfg: &Qwen4ExpConfig) -> usize {
    let per_cell = cfg.indexer_dim;
    let mut attention_layers = 0usize;
    for layer in 0..cfg.trunk_layers {
        if !cfg.is_recurrent(layer) {
            attention_layers += 1;
        }
    }
    // The tokens are 32-bit, not floats, and there is one of them per cell.
    (attention_layers * per_cell + 1) * 4
}

/// The bytes of system memory a qwen4exp engine holds whatever the context is:
/// the window of the n-gram embedding.
pub fn qwen4exp_host_fixed_bytes(cfg: &Qwen4ExpConfig) -> usize {
    let window = if cfg.ple_layer.is_some() {
        cfg.ple_conv_kernel.saturating_sub(1) * cfg.ple_ngram * cfg.hc_dim()
    } else {
        0
    };
    window * 4
}

/// The largest context whose cache in system memory fits `budget` bytes.
///
/// The cache is linear in the context, so this is exact and not an estimate.
/// A budget that does not hold the fixed part leaves a window of no token at
/// all, which is reported as zero: a caller that has to run something runs at
/// one token, and says so.
pub fn qwen4exp_max_ctx_in_host(cfg: &Qwen4ExpConfig, budget: usize) -> usize {
    budget.saturating_sub(qwen4exp_host_fixed_bytes(cfg))
        / qwen4exp_host_bytes_per_token(cfg).max(1)
}

/// The memory a qwen4exp model needs at `ctx` on a device with `available`
/// bytes free.
///
/// The weights counted here are the ones a forward pass can move onto a
/// device: the table of the n-gram embedding is not one of them, and neither
/// are the blocks of a prediction head the forward pass does not read.
pub fn plan_qwen4exp(
    model: &GgufModel,
    cfg: &Qwen4ExpConfig,
    map: &Qwen4ExpMap,
    ctx: usize,
    available: usize,
) -> Result<Qwen4ExpPlan, ModelError> {
    let mut weights_bytes = 0usize;
    let mut table_bytes = 0usize;
    for tensor in model.tensors()? {
        let name = tensor.info.name.as_str();
        let bytes = byte_len(tensor.info.ggml_type, tensor.info.element_count()).unwrap_or(0);
        if map.per_layer_token_embd.as_deref() == Some(name) {
            table_bytes = bytes;
        } else if block_of(name).is_some_and(|block| block >= cfg.trunk_layers) {
            // A block of the prediction head is never read, so it never takes
            // room on a device.
        } else {
            weights_bytes = weights_bytes.saturating_add(bytes);
        }
    }

    let kv_bytes = qwen4exp_cache_bytes(cfg, ctx);
    let activation_bytes = qwen4exp_activation_bytes(cfg);
    let host_bytes = qwen4exp_host_bytes(cfg, ctx);

    let reserve_bytes = MIN_RESERVE.max(available / 20);
    let fixed = weights_bytes + activation_bytes + CONTEXT_ALLOWANCE + reserve_bytes;
    let total_bytes = fixed + kv_bytes;
    let fits = total_bytes <= available;
    // One more token costs what the cache costs per token at this context: the
    // pooled keys of an indexer grow with the context, so this is the rate
    // here and not a constant of the architecture.
    let per_token_bytes = kv_bytes.div_ceil(ctx.max(1));
    let max_ctx_that_fits = if fixed > available {
        None
    } else {
        Some((available - fixed) / per_token_bytes.max(1))
    };

    Ok(Qwen4ExpPlan {
        device: MemoryPlan {
            weights_bytes,
            kv_bytes,
            activation_bytes,
            context_allowance_bytes: CONTEXT_ALLOWANCE,
            reserve_bytes,
            total_bytes,
            fits,
            max_ctx_that_fits,
        },
        host_bytes,
        table_bytes,
        available_bytes: available,
        per_token_bytes,
    })
}
