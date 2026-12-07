//! The tuning policy.
//!
//! The policy is a pure function: the candidate list is built in a fixed
//! order, every candidate carries the measurement the calibration took, and the
//! selection reads only those numbers. Nothing here touches a GPU, so the
//! whole policy is unit tested with synthetic measurements.

use model::MemoryPlan;
use thiserror::Error;

use crate::hardware::Hardware;

/// The ceiling of the CUDA attention path, as recorded in the slice-1 plan
/// notes. A candidate above it is never offered.
pub const ATTENTION_POSITION_CAP: usize = 12_288;

/// The context lengths the candidate list is built from.
const CONTEXT_LADDER: [usize; 6] = [512, 1024, 2048, 4096, 8192, 12_288];

/// The smallest reserve the planner keeps, in bytes.
const MIN_RESERVE: u64 = 256 * 1024 * 1024;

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

/// The ordered candidate list.
///
/// The CUDA backend comes first, at every context length of the ladder, and
/// the CPU reference backend follows at the same context lengths. A context
/// above [`ATTENTION_POSITION_CAP`] is never produced. The `fits` of a
/// candidate is the answer of the planner for that context; the budget is the
/// free memory of the device the candidate runs on, minus the reserve the
/// planner keeps.
pub fn candidates(hw: &Hardware, plan_for: &dyn Fn(usize) -> Option<MemoryPlan>) -> Vec<Candidate> {
    let mut out: Vec<Candidate> = Vec::new();
    let backends: &[BackendChoice] = if hw.gpus.is_empty() {
        &[BackendChoice::CpuRef]
    } else {
        &[BackendChoice::Cuda, BackendChoice::CpuRef]
    };

    for backend in backends {
        let free = match backend {
            BackendChoice::Cuda => hw.gpus.first().and_then(|gpu| gpu.free_vram_bytes),
            BackendChoice::CpuRef => hw.host.free_ram_bytes,
        };
        let budget = match free {
            Some(free) => free.saturating_sub(reserve(free)),
            None => 0,
        };
        for ctx in CONTEXT_LADDER {
            if ctx > ATTENTION_POSITION_CAP {
                continue;
            }
            let ctx = ctx.min(ATTENTION_POSITION_CAP);
            let fits = plan_for(ctx).map(|plan| plan.fits).unwrap_or(false);
            out.push(Candidate {
                name: format!("{} ctx {ctx}", backend.as_str()),
                backend: *backend,
                ctx,
                vram_budget_bytes: budget,
                fits,
                measured_tps: None,
            });
        }
    }
    out
}

/// The reserve the planner keeps, in bytes: the greater of 256 MiB and a
/// twentieth of the memory that is free.
fn reserve(free: u64) -> u64 {
    (free / 20).max(MIN_RESERVE)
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
/// try it. The attempt is the candidate that needs the least memory — the
/// smallest context on the fastest backend that is there — so a machine that
/// is only a little short still gets a run, and a machine that is far short
/// fails once instead of once per candidate.
pub fn attempt_when_nothing_fits(candidates: &[Candidate]) -> Option<Configuration> {
    let candidate = candidates
        .iter()
        .find(|candidate| candidate.backend == BackendChoice::Cuda)
        .or_else(|| candidates.first())?;
    Some(Configuration {
        name: candidate.name.clone(),
        backend: candidate.backend,
        ctx: candidate.ctx,
        vram_budget_bytes: candidate.vram_budget_bytes,
        reason: "nothing fits, so this was attempted anyway at the smallest context".to_string(),
    })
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
