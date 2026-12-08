use barracuda::hardware::{GpuInfo, Hardware, HostInfo};
use barracuda::tuning::{
    attempt_when_nothing_fits, budget, candidates, choose, cpu_skipped_reason,
    needs_cpu_measurement, BackendChoice, Candidate, TuningError, ATTENTION_POSITION_CAP,
};
use model::{MemoryPlan, OsReserve, RunMode};

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;

/// A candidate of a backend.
fn on(backend: BackendChoice, fits: bool, tps: Option<f64>) -> Candidate {
    Candidate {
        name: format!("{} ctx 2048", backend.as_str()),
        backend,
        ctx: 2048,
        vram_budget_bytes: 1 << 30,
        fits,
        measured_tps: tps,
    }
}

fn c(name: &str, fits: bool, tps: Option<f64>) -> Candidate {
    Candidate {
        name: name.into(),
        backend: BackendChoice::Cuda,
        ctx: 2048,
        vram_budget_bytes: 1 << 30,
        fits,
        measured_tps: tps,
    }
}

/// A machine with one card that has 8 GiB free and a host with 16 GiB free.
fn machine() -> Hardware {
    Hardware::from_parts(
        vec![GpuInfo {
            index: 0,
            name: "card".into(),
            compute_capability: Some((8, 9)),
            total_vram_bytes: Some(12 << 30),
            free_vram_bytes: Some(8 << 30),
        }],
        HostInfo {
            logical_cores: Some(8),
            physical_cores: Some(4),
            total_ram_bytes: Some(32 << 30),
            free_ram_bytes: Some(16 << 30),
        },
    )
}

/// The reserve of the mode the product starts in.
fn balanced() -> OsReserve {
    OsReserve::for_mode(RunMode::Balanced)
}

/// The plan of a context that fits.
fn fitting_plan() -> Option<MemoryPlan> {
    Some(MemoryPlan {
        weights_bytes: 1,
        kv_bytes: 1,
        activation_bytes: 1,
        context_allowance_bytes: 1,
        reserve_bytes: 1,
        total_bytes: 1,
        fits: true,
        max_ctx_that_fits: Some(ATTENTION_POSITION_CAP),
    })
}

#[test]
fn the_fastest_measured_fitting_candidate_is_chosen() {
    let cands = vec![
        c("a", true, Some(10.0)),
        c("b", true, Some(12.0)),
        c("c", true, Some(11.0)),
    ];
    let chosen = choose(&cands).expect("a candidate is chosen");
    assert_eq!(chosen.name, "b");
}

#[test]
fn a_candidate_that_does_not_fit_is_never_chosen() {
    let cands = vec![c("a", false, Some(99.0)), c("b", true, Some(1.0))];
    let chosen = choose(&cands).expect("a candidate is chosen");
    assert_eq!(chosen.name, "b");
}

#[test]
fn nothing_fitting_is_refused_with_the_budget() {
    let cands = vec![c("a", false, Some(99.0))];
    let err = choose(&cands).unwrap_err();
    assert!(matches!(err, TuningError::NothingFits { .. }));
}

#[test]
fn a_missing_measurement_falls_back_to_the_first_fitting_candidate() {
    let cands = vec![c("a", false, None), c("b", true, None)];
    let chosen = choose(&cands).expect("a candidate is chosen");
    assert_eq!(chosen.name, "b");
}

#[test]
fn ties_are_broken_by_the_candidate_order() {
    let cands = vec![c("a", true, Some(12.0)), c("b", true, Some(12.0))];
    let chosen = choose(&cands).expect("a candidate is chosen");
    assert_eq!(chosen.name, "a");
}

#[test]
fn the_attention_cap_is_the_context_ceiling() {
    assert_eq!(ATTENTION_POSITION_CAP, 12_288);
}

#[test]
fn the_candidate_list_starts_with_the_cuda_backend() {
    let list = candidates(&machine(), balanced(), &|_, _| fitting_plan());
    assert_eq!(list.len(), 12, "six context lengths on each of the two backends");
    assert_eq!(list[0].backend, BackendChoice::Cuda);
    assert_eq!(list[0].ctx, 512);
    assert_eq!(list[5].ctx, 12_288);
    assert_eq!(list[6].backend, BackendChoice::CpuRef);
    assert_eq!(list[11].ctx, 12_288);
    assert!(
        list.iter().all(|candidate| candidate.ctx <= ATTENTION_POSITION_CAP),
        "no candidate is above the ceiling"
    );
}

#[test]
fn without_a_gpu_only_the_cpu_candidates_are_produced() {
    let hw = Hardware::from_parts(Vec::new(), HostInfo::default());
    let list = candidates(&hw, balanced(), &|_, _| fitting_plan());
    assert_eq!(list.len(), 6);
    assert!(list.iter().all(|c| c.backend == BackendChoice::CpuRef));
}

/// The budget is what is free minus what the system keeps, and each backend
/// keeps its own kind of memory: the card for CUDA, the host for the CPU
/// reference backend.
#[test]
fn the_budget_is_the_free_memory_minus_what_the_system_keeps() {
    let list = candidates(&machine(), balanced(), &|_, _| fitting_plan());
    // The card has 12 GiB in all and 8 GiB free. Balanced keeps 5% of the
    // total, which is under the floor of 768 MiB, so the floor is kept.
    assert_eq!(list[0].vram_budget_bytes, 8 * GIB - 768 * MIB);
    // The host has 32 GiB in all and 16 GiB free. Balanced keeps 15% of the
    // total, which is above the floor of 3 GiB, so the share is kept.
    assert_eq!(list[6].vram_budget_bytes, 16 * GIB - 32 * GIB / 100 * 15);
}

/// A mode that leaves the system less gives the model more.
#[test]
fn performance_leaves_the_system_less_than_normal() {
    let normal = candidates(&machine(), OsReserve::for_mode(RunMode::Normal), &|_, _| {
        fitting_plan()
    });
    let performance = candidates(
        &machine(),
        OsReserve::for_mode(RunMode::Performance),
        &|_, _| fitting_plan(),
    );
    assert!(
        performance[0].vram_budget_bytes > normal[0].vram_budget_bytes,
        "the card: {} against {}",
        performance[0].vram_budget_bytes,
        normal[0].vram_budget_bytes
    );
    assert!(
        performance[6].vram_budget_bytes > normal[6].vram_budget_bytes,
        "the host: {} against {}",
        performance[6].vram_budget_bytes,
        normal[6].vram_budget_bytes
    );
}

/// What the user asks for is what is kept.
#[test]
fn a_reserve_the_user_asked_for_is_what_is_kept() {
    let reserve = OsReserve::for_mode(RunMode::Balanced)
        .with_vram_bytes(4 * GIB)
        .with_ram_bytes(8 * GIB);
    let list = candidates(&machine(), reserve, &|_, _| fitting_plan());
    assert_eq!(list[0].vram_budget_bytes, 4 * GIB);
    assert_eq!(list[6].vram_budget_bytes, 8 * GIB);
}

#[test]
fn a_reserve_bigger_than_the_free_memory_leaves_no_budget() {
    let reserve = OsReserve::for_mode(RunMode::Balanced)
        .with_vram_bytes(64 * GIB)
        .with_ram_bytes(64 * GIB);
    let list = candidates(&machine(), reserve, &|_, _| fitting_plan());
    assert_eq!(list[0].vram_budget_bytes, 0);
    assert_eq!(list[6].vram_budget_bytes, 0);
}

#[test]
fn the_budget_of_a_machine_that_was_not_measured_is_nothing() {
    let hw = Hardware::from_parts(Vec::new(), HostInfo::default());
    assert_eq!(budget(&hw, BackendChoice::CpuRef, balanced()), 0);
    assert_eq!(budget(&hw, BackendChoice::Cuda, balanced()), 0);
}

#[test]
fn the_budget_is_the_same_number_the_candidates_carry() {
    let hw = machine();
    let list = candidates(&hw, balanced(), &|_, _| fitting_plan());
    assert_eq!(
        list[0].vram_budget_bytes,
        budget(&hw, BackendChoice::Cuda, balanced()) as u64
    );
    assert_eq!(
        list[6].vram_budget_bytes,
        budget(&hw, BackendChoice::CpuRef, balanced()) as u64
    );
}

/// A candidate is asked whether it fits against the memory of the device it
/// would run on, not against the memory of another device.
#[test]
fn the_fit_of_a_candidate_is_the_answer_for_its_own_backend() {
    let list = candidates(&machine(), balanced(), &|backend, _| {
        if backend == BackendChoice::Cuda {
            fitting_plan()
        } else {
            None
        }
    });
    assert!(
        list.iter()
            .filter(|candidate| candidate.backend == BackendChoice::Cuda)
            .all(|candidate| candidate.fits),
        "the card candidates were asked about the card"
    );
    assert!(
        list.iter()
            .filter(|candidate| candidate.backend == BackendChoice::CpuRef)
            .all(|candidate| !candidate.fits),
        "the host candidates were asked about the host"
    );
}

#[test]
fn the_fit_of_a_candidate_is_the_answer_of_the_planner() {
    let list = candidates(&machine(), balanced(), &|_, _| None);
    assert!(
        list.iter().all(|candidate| !candidate.fits),
        "a context the planner cannot plan does not fit"
    );
}

#[test]
fn the_cpu_candidates_are_not_measured_when_a_cuda_candidate_was_measured() {
    let list = vec![
        on(BackendChoice::Cuda, true, Some(9.94)),
        on(BackendChoice::CpuRef, true, None),
    ];
    assert!(
        !needs_cpu_measurement(&list),
        "a measured CUDA candidate makes the slow CPU measurement unnecessary"
    );
}

#[test]
fn the_cpu_candidates_are_measured_when_no_cuda_candidate_was_measured() {
    let list = vec![
        on(BackendChoice::Cuda, true, None),
        on(BackendChoice::Cuda, false, Some(9.94)),
        on(BackendChoice::CpuRef, true, None),
    ];
    assert!(
        needs_cpu_measurement(&list),
        "a CUDA candidate that does not fit, or that was not measured, leaves the CPU ones needed"
    );
}

#[test]
fn the_reason_of_a_skipped_measurement_names_the_measurement() {
    let list = vec![on(BackendChoice::Cuda, true, Some(9.94))];
    let reason = cpu_skipped_reason(&list).expect("the reason is there");
    assert!(reason.contains("9.94"), "the reason names the rate: {reason}");
    assert!(
        reason.contains("no CPU candidate was measured"),
        "the reason says what was not done: {reason}"
    );
}

// ---------------------------------------------------------------------
// Nothing fits: the user asked for this model, so it is attempted anyway.
// ---------------------------------------------------------------------

/// A candidate of a backend at a context, with no measurement.
fn at(backend: BackendChoice, ctx: usize) -> Candidate {
    Candidate {
        name: format!("{} ctx {ctx}", backend.as_str()),
        backend,
        ctx,
        vram_budget_bytes: 1 << 30,
        fits: false,
        measured_tps: None,
    }
}

#[test]
fn nothing_fits_attempts_the_smallest_context_of_the_fastest_backend() {
    let list = vec![
        at(BackendChoice::Cuda, 512),
        at(BackendChoice::Cuda, 2048),
        at(BackendChoice::CpuRef, 512),
    ];
    let attempt = attempt_when_nothing_fits(&list).expect("there is something to attempt");
    assert_eq!(attempt.backend, BackendChoice::Cuda);
    assert_eq!(attempt.ctx, 512, "the attempt needs the least memory it can");
    assert!(
        attempt.reason.contains("attempted"),
        "the reason says this was not a fit: {}",
        attempt.reason
    );
}

#[test]
fn a_machine_with_no_card_attempts_the_cpu_reference() {
    let list = vec![at(BackendChoice::CpuRef, 512), at(BackendChoice::CpuRef, 2048)];
    let attempt = attempt_when_nothing_fits(&list).expect("there is something to attempt");
    assert_eq!(attempt.backend, BackendChoice::CpuRef);
    assert_eq!(attempt.ctx, 512);
}

#[test]
fn there_is_nothing_to_attempt_when_there_is_no_candidate() {
    assert!(attempt_when_nothing_fits(&[]).is_none());
}
