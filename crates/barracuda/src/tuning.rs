//! The tuning policy.
//!
//! The policy is a pure function: the candidate list is built in a fixed
//! order, every candidate carries the measurement the calibration took, and the
//! selection reads only those numbers. Nothing here touches a GPU, so the
//! whole policy is unit tested with synthetic measurements.

use model::{MemoryPlan, OsReserve};
use thiserror::Error;

use crate::hardware::Hardware;

/// The ceiling of the CUDA attention path, as recorded in the slice-1 plan
/// notes. A candidate above it is offered at the ceiling, never above it.
pub const ATTENTION_POSITION_CAP: usize = 12_288;

/// A mebibyte, for the notes that speak in mebibytes.
const MIB: usize = 1024 * 1024;

/// The context lengths the candidate list is built from.
const CONTEXT_LADDER: [usize; 6] = [512, 1024, 2048, 4096, 8192, 12_288];

/// The number of tokens the calibration decodes. Every measurement is taken on
/// the same work, so the numbers are comparable.
pub const CALIBRATION_TOKENS: usize = 16;

/// Where a configuration runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendChoice {
    /// The CUDA backend, on the local NVIDIA card.
    Cuda,
    /// The CPU reference backend. It is the oracle and it is always there.
    CpuRef,
}

impl BackendChoice {
    /// The name the trace and the interface use.
    pub fn as_str(self) -> &'static str {
        match self {
            BackendChoice::Cuda => "cuda",
            BackendChoice::CpuRef => "cpu reference",
        }
    }
}

impl std::fmt::Display for BackendChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One configuration the tuner considered.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    /// The name of the candidate, as the trace and the interface show it.
    pub name: String,
    /// Where it runs.
    pub backend: BackendChoice,
    /// The context length it runs at.
    pub ctx: usize,
    /// The memory it may use, in bytes.
    pub vram_budget_bytes: u64,
    /// Whether the plan says it fits.
    pub fits: bool,
    /// The measured decode rate, in tokens per second, when one was taken.
    pub measured_tps: Option<f64>,
    /// The memory the engine allocates beside the weights at this context: the
    /// key and value cache and the activations. It is `None` when the planner
    /// could not say.
    ///
    /// A model whose weights do not fit is read from the file whatever the
    /// context is, so this is the only cost that tells two contexts apart.
    pub fixed_bytes: Option<usize>,
}

/// The configuration the tuner chose.
#[derive(Debug, Clone, PartialEq)]
pub struct Configuration {
    pub name: String,
    pub backend: BackendChoice,
    pub ctx: usize,
    pub vram_budget_bytes: u64,
    /// Which rule produced the choice.
    pub reason: String,
}

/// Why no configuration could be chosen.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum TuningError {
    /// Nothing fits. Every candidate and its budget is carried, so the
    /// message can be printed.
    #[error("no candidate configuration fits: {}", .candidates.join(", "))]
    NothingFits { candidates: Vec<String> },
    /// There was no candidate at all.
    #[error("there is no candidate configuration to choose from")]
    NoCandidate,
}

/// The memory a backend may use, in bytes.
///
/// It is what is free on the device the backend runs on, minus what the system
/// keeps: the reserve of the mode, or what the user asked for. A device whose
/// free memory could not be measured has no budget, because a budget is never
/// a guess. A reserve larger than what is free leaves nothing.
pub fn budget(hw: &Hardware, backend: BackendChoice, reserve: OsReserve) -> usize {
    let (free, keep) = match backend {
        BackendChoice::Cuda => {
            let gpu = hw.gpus.first();
            (
                gpu.and_then(|gpu| gpu.free_vram_bytes),
                reserve.vram_bytes(gpu.and_then(|gpu| gpu.total_vram_bytes)),
            )
        }
        BackendChoice::CpuRef => (
            hw.host.free_ram_bytes,
            reserve.ram_bytes(hw.host.total_ram_bytes),
        ),
    };
    match free {
        Some(free) => usize::try_from(free.saturating_sub(keep)).unwrap_or(usize::MAX),
        None => 0,
    }
}

/// The ordered candidate list.
///
/// The CUDA backend comes first, at every context length of the ladder, and
/// the CPU reference backend follows at the same context lengths. A context
/// above [`ATTENTION_POSITION_CAP`] is produced at the ceiling. The `fits` of a
/// candidate is the answer of the planner for that context on the device the
/// candidate runs on; the budget is what [`budget`] says for that device.
pub fn candidates(
    hw: &Hardware,
    reserve: OsReserve,
    plan_for: &dyn Fn(BackendChoice, usize) -> Option<MemoryPlan>,
) -> Vec<Candidate> {
    candidates_over(hw, reserve, &CONTEXT_LADDER, plan_for)
}

/// The ordered candidate list at one context length the caller asked for.
///
/// The context the user set before the load is the context the tuner measures:
/// the candidates are the backends at that context and at no other, so a
/// measurement is never taken for a configuration the session will not run.
/// A context above [`ATTENTION_POSITION_CAP`] is offered at the ceiling.
pub fn candidates_at(
    hw: &Hardware,
    reserve: OsReserve,
    context: usize,
    plan_for: &dyn Fn(BackendChoice, usize) -> Option<MemoryPlan>,
) -> Vec<Candidate> {
    candidates_over(hw, reserve, &[context], plan_for)
}

/// The candidate list over a ladder of context lengths.
fn candidates_over(
    hw: &Hardware,
    reserve: OsReserve,
    ladder: &[usize],
    plan_for: &dyn Fn(BackendChoice, usize) -> Option<MemoryPlan>,
) -> Vec<Candidate> {
    let mut out: Vec<Candidate> = Vec::new();
    let backends: &[BackendChoice] = if hw.gpus.is_empty() {
        &[BackendChoice::CpuRef]
    } else {
        &[BackendChoice::Cuda, BackendChoice::CpuRef]
    };

    for backend in backends {
        let budget_bytes = budget(hw, *backend, reserve) as u64;
        for ctx in ladder {
            // A context above the ceiling is offered at the ceiling: a window
            // this build cannot build is not a reason to offer nothing.
            let ctx = (*ctx).clamp(1, ATTENTION_POSITION_CAP);
            let plan = plan_for(*backend, ctx);
            let fits = plan.as_ref().map(|plan| plan.fits).unwrap_or(false);
            let fixed_bytes = plan
                .as_ref()
                .map(|plan| plan.kv_bytes.saturating_add(plan.activation_bytes));
            out.push(Candidate {
                name: format!("{} ctx {ctx}", backend.as_str()),
                backend: *backend,
                ctx,
                vram_budget_bytes: budget_bytes,
                fits,
                measured_tps: None,
                fixed_bytes,
            });
        }
    }
    out
}

/// Whether the CPU reference candidates must be measured.
///
/// The CPU reference backend is the oracle: it is always there, and it is
/// slow. A measurement of it takes tens of seconds, and the calibration of
/// every context of the ladder takes minutes. It is measured only when no
/// CUDA candidate produced a measurement, because a candidate that was not
/// measured cannot be chosen, and a CUDA candidate that was measured can.
///
/// The candidates carry their own measurement, so the policy reads only what
/// was really measured.
pub fn needs_cpu_measurement(candidates: &[Candidate]) -> bool {
    !candidates.iter().any(|candidate| {
        candidate.backend == BackendChoice::Cuda
            && candidate.fits
            && candidate.measured_tps.is_some()
    })
}

/// The reason the CPU reference candidates were not measured.
///
/// The reason names the measurement that made them unnecessary, so the trace
/// says why a measurement was not taken.
pub fn cpu_skipped_reason(candidates: &[Candidate]) -> Option<String> {
    let best = candidates
        .iter()
        .filter(|candidate| {
            candidate.backend == BackendChoice::Cuda
                && candidate.fits
                && candidate.measured_tps.is_some()
        })
        .filter_map(|candidate| candidate.measured_tps)
        .fold(None::<f64>, |best, rate| match best {
            Some(current) if current >= rate => Some(current),
            _ => Some(rate),
        })?;
    Some(format!(
        "no CPU candidate was measured: a CUDA candidate fits and measured {best:.2} tok/s"
    ))
}

/// The configuration to attempt when nothing fits.
///
/// The product warns and runs anyway: asking for a model is the decision to
/// try it. The attempt is made on the fastest backend that is there, and the
/// weights are read from the file whatever the context is, so the context is
/// not what decides whether the model can be attempted.
///
/// A model whose weights are larger than the device keeps its context: the
/// context costs the key and value cache and the activations, and the weights
/// that stream would cost the same at any context. The longest context of the
/// list whose cost is at most a quarter of the budget of the device is
/// attempted, so the weights keep three quarters of the room they are read
/// into. When no context says what it costs, or none of them leaves that room,
/// the smallest context is attempted: a machine that is far short fails once
/// instead of once per candidate.
pub fn attempt_when_nothing_fits(candidates: &[Candidate]) -> Option<Configuration> {
    let on_card: Vec<&Candidate> = candidates
        .iter()
        .filter(|candidate| candidate.backend == BackendChoice::Cuda)
        .collect();
    let pool: Vec<&Candidate> = if on_card.is_empty() {
        candidates.iter().collect()
    } else {
        on_card
    };

    let longest = pool
        .iter()
        .filter(|candidate| {
            candidate.fixed_bytes.is_some_and(|fixed| {
                (fixed as u64).saturating_mul(4) <= candidate.vram_budget_bytes
            })
        })
        .max_by_key(|candidate| candidate.ctx)
        .copied();

    let (candidate, reason) = match longest {
        Some(candidate) => (
            candidate,
            "nothing fits, so this was attempted anyway at the longest context whose cache and \
             activations take at most a quarter of the device budget, which leaves the rest for \
             the weights"
                .to_string(),
        ),
        None => (
            pool.iter().min_by_key(|candidate| candidate.ctx).copied()?,
            "nothing fits, and no context leaves the weights three quarters of the device budget, \
             so this was attempted anyway at the smallest context"
                .to_string(),
        ),
    };

    Some(Configuration {
        name: candidate.name.clone(),
        backend: candidate.backend,
        ctx: candidate.ctx,
        vram_budget_bytes: candidate.vram_budget_bytes,
        reason,
    })
}

/// What a device may hold of the weights of a model that does not fit.
///
/// The budget of the device is already what is free minus what the system
/// keeps, so the reserve is not taken again here. What the engine allocates
/// beside the weights is the key and value cache and the activations, and that
/// is what is taken: the weights get the rest, and never a negative number.
pub fn weight_budget(device_budget: usize, plan: &MemoryPlan) -> usize {
    device_budget.saturating_sub(plan.kv_bytes.saturating_add(plan.activation_bytes))
}

/// The note about the weights of a model that does not fit, in words.
///
/// It says what the engine was really given, because a note that describes
/// something the engine did not do is a lie the user reads as a measurement.
/// `weights_budget` is what the engine may hold of the weights every token
/// uses and `expert_budget` what it may hold of the experts between tokens;
/// `None` is no budget at all.
pub fn weights_note(
    weights_bytes: usize,
    weights_budget: Option<usize>,
    expert_budget: Option<usize>,
) -> String {
    let all = weights_bytes / MIB;
    match (weights_budget, expert_budget) {
        (Some(weights), Some(experts)) => format!(
            "the weights of this model are {all} MiB; the device keeps up to {} MiB of the \
             weights every token uses and up to {} MiB of experts between tokens, and reads the \
             rest from the file when a token routes to it",
            weights / MIB,
            experts / MIB
        ),
        (Some(weights), None) => format!(
            "the weights of this model are {all} MiB; the device keeps up to {} MiB of them and \
             reads the rest from the file as each layer is computed",
            weights / MIB
        ),
        (None, Some(experts)) => format!(
            "the weights of this model are {all} MiB; the device keeps every weight every token \
             uses and up to {} MiB of experts between tokens, and reads the rest from the file \
             when a token routes to it",
            experts / MIB
        ),
        (None, None) => {
            format!("the weights of this model are {all} MiB and the device keeps all of them")
        }
    }
}

/// The pure selection function.
///
/// The candidate with the highest measured rate wins, among the candidates
/// that fit and that carry a measurement. Ties are broken by the order of the
/// candidate list. When no candidate carries a measurement, the first
/// candidate that fits is chosen.
pub fn choose(candidates: &[Candidate]) -> Result<Configuration, TuningError> {
    if candidates.is_empty() {
        return Err(TuningError::NoCandidate);
    }

    let fitting: Vec<&Candidate> = candidates.iter().filter(|c| c.fits).collect();
    if fitting.is_empty() {
        return Err(TuningError::NothingFits {
            candidates: candidates
                .iter()
                .map(|c| format!("{} (budget {} bytes)", c.name, c.vram_budget_bytes))
                .collect(),
        });
    }

    let mut best: Option<&Candidate> = None;
    for candidate in &fitting {
        let Some(rate) = candidate.measured_tps else {
            continue;
        };
        let better = match best {
            None => true,
            // A strictly greater rate wins, so the first of two equal rates
            // keeps the place.
            Some(current) => rate > current.measured_tps.unwrap_or(f64::NEG_INFINITY),
        };
        if better {
            best = Some(candidate);
        }
    }

    match best {
        Some(candidate) => {
            let rate = candidate.measured_tps.unwrap_or(0.0);
            Ok(Configuration {
                name: candidate.name.clone(),
                backend: candidate.backend,
                ctx: candidate.ctx,
                vram_budget_bytes: candidate.vram_budget_bytes,
                reason: format!(
                    "fastest measured: {rate:.2} tok/s over {CALIBRATION_TOKENS} calibration tokens"
                ),
            })
        }
        None => {
            let candidate = fitting[0];
            Ok(Configuration {
                name: candidate.name.clone(),
                backend: candidate.backend,
                ctx: candidate.ctx,
                vram_budget_bytes: candidate.vram_budget_bytes,
                reason: "no measurement was taken".to_string(),
            })
        }
    }
}
