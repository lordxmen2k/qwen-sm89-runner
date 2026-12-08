use gguf::GgufModel;
use quant::byte_len;

use crate::config::ArchConfig;
use crate::error::ModelError;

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
    /// and not a measurement.
    pub fn reserve(self, vram_total_bytes: Option<u64>, ram_total_bytes: Option<u64>) -> Reserve {
        let (vram_share, vram_floor, ram_share, ram_floor) = match self {
            RunMode::Normal => (10u64, GIB, 25u64, 4 * GIB),
            RunMode::Balanced => (5, 768 * MIB, 15, 3 * GIB),
            RunMode::Performance => (2, 512 * MIB, 8, 2 * GIB),
        };
        Reserve {
            vram_bytes: reserve_bytes(vram_total_bytes, vram_share, vram_floor),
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
