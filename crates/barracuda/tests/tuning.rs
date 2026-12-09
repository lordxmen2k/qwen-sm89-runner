use barracuda::hardware::{GpuInfo, Hardware, HostInfo};
use barracuda::tuning::{
    attempt_when_nothing_fits, budget, candidates, candidates_at, choose, cpu_skipped_reason,
    needs_cpu_measurement, weight_budget, weights_note, BackendChoice, Candidate, HostCeiling,
    PositionCeiling, TuningError, ATTENTION_POSITION_CAP,
};
use model::{MemoryPlan, OsReserve, RunMode};

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;

/// The ceiling of an architecture whose attention runs in the CUDA attention
/// kernel, which is the ceiling the candidates of these tests are built with.
fn kernel() -> PositionCeiling {
    PositionCeiling::Kernel(ATTENTION_POSITION_CAP)
}

/// A candidate of a backend.
fn on(backend: BackendChoice, fits: bool, tps: Option<f64>) -> Candidate {
    Candidate {
        name: format!("{} ctx 2048", backend.as_str()),
        backend,
        ctx: 2048,
        vram_budget_bytes: 1 << 30,
        fits,
        measured_tps: tps,
        fixed_bytes: None,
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
        fixed_bytes: None,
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
    let list = candidates(&machine(), balanced(), kernel(), &|_, _| fitting_plan());
    assert_eq!(
        list.len(),
        12,
        "six context lengths on each of the two backends"
    );
    assert_eq!(list[0].backend, BackendChoice::Cuda);
    assert_eq!(list[0].ctx, 512);
    assert_eq!(list[5].ctx, 12_288);
    assert_eq!(list[6].backend, BackendChoice::CpuRef);
    assert_eq!(list[11].ctx, 12_288);
    assert!(
        list.iter()
            .all(|candidate| candidate.ctx <= ATTENTION_POSITION_CAP),
        "no candidate is above the ceiling"
    );
}

#[test]
fn without_a_gpu_only_the_cpu_candidates_are_produced() {
    let hw = Hardware::from_parts(Vec::new(), HostInfo::default());
    let list = candidates(&hw, balanced(), kernel(), &|_, _| fitting_plan());
    assert_eq!(list.len(), 6);
    assert!(list.iter().all(|c| c.backend == BackendChoice::CpuRef));
}

/// A context the user asked for before the load is the only context that is
/// offered: the tuner measures the backends at that context and at no other.
#[test]
fn a_context_the_caller_asked_for_is_the_only_one_offered() {
    let list = candidates_at(&machine(), balanced(), kernel(), 3000, &|_, _| fitting_plan());
    assert_eq!(list.len(), 2, "one candidate per backend: {list:?}");
    assert_eq!(list[0].backend, BackendChoice::Cuda);
    assert_eq!(list[1].backend, BackendChoice::CpuRef);
    assert!(
        list.iter().all(|candidate| candidate.ctx == 3000),
        "every candidate runs at the context that was asked for: {list:?}"
    );
    assert_eq!(list[0].name, "cuda ctx 3000");
    assert_eq!(list[1].name, "cpu reference ctx 3000");
}

/// The ceiling of the attention path is a ceiling whatever the caller asks
/// for: a longer window is offered at the ceiling, never above it and never
/// as nothing at all.
#[test]
fn a_context_above_the_ceiling_is_offered_at_the_ceiling() {
    let list = candidates_at(
        &machine(),
        balanced(),
        kernel(),
        ATTENTION_POSITION_CAP + 1,
        &|_, _| fitting_plan(),
    );
    assert_eq!(list.len(), 2, "one candidate per backend: {list:?}");
    assert!(
        list.iter()
            .all(|candidate| candidate.ctx == ATTENTION_POSITION_CAP),
        "every candidate runs at the ceiling: {list:?}"
    );
    assert!(
        list.iter()
            .all(|candidate| candidate.ctx <= ATTENTION_POSITION_CAP),
        "no candidate is above the ceiling: {list:?}"
    );
}

/// A window of zero tokens cannot hold a token, so the shortest window that
/// is offered is one token.
#[test]
fn a_context_of_zero_is_offered_at_one_token() {
    let list = candidates_at(&machine(), balanced(), kernel(), 0, &|_, _| fitting_plan());
    assert_eq!(
        list.len(),
        2,
        "one candidate per backend: a window of zero is offered, not dropped: {list:?}"
    );
    assert!(
        list.iter().all(|candidate| candidate.ctx == 1),
        "every candidate runs at one token: {list:?}"
    );
}

/// Without a card, a context that was asked for is still offered on the host.
#[test]
fn a_context_that_was_asked_for_is_offered_on_the_host_alone_without_a_card() {
    let hw = Hardware::from_parts(Vec::new(), HostInfo::default());
    let list = candidates_at(&hw, balanced(), kernel(), 4096, &|_, _| fitting_plan());
    assert_eq!(list.len(), 1);
    assert_eq!(list[0].backend, BackendChoice::CpuRef);
    assert_eq!(list[0].ctx, 4096);
}

/// The budget is what is free minus what the system keeps, and each backend
/// keeps its own kind of memory: the card for CUDA, the host for the CPU
/// reference backend.
#[test]
fn the_budget_is_the_free_memory_minus_what_the_system_keeps() {
    let list = candidates(&machine(), balanced(), kernel(), &|_, _| fitting_plan());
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
    let normal = candidates(
        &machine(),
        OsReserve::for_mode(RunMode::Normal),
        kernel(),
        &|_, _| fitting_plan(),
    );
    let performance = candidates(
        &machine(),
        OsReserve::for_mode(RunMode::Performance),
        kernel(),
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
    let list = candidates(&machine(), reserve, kernel(), &|_, _| fitting_plan());
    assert_eq!(list[0].vram_budget_bytes, 4 * GIB);
    assert_eq!(list[6].vram_budget_bytes, 8 * GIB);
}

#[test]
fn a_reserve_bigger_than_the_free_memory_leaves_no_budget() {
    let reserve = OsReserve::for_mode(RunMode::Balanced)
        .with_vram_bytes(64 * GIB)
        .with_ram_bytes(64 * GIB);
    let list = candidates(&machine(), reserve, kernel(), &|_, _| fitting_plan());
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
    let list = candidates(&hw, balanced(), kernel(), &|_, _| fitting_plan());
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
    let list = candidates(&machine(), balanced(), kernel(), &|backend, _| {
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
    let list = candidates(&machine(), balanced(), kernel(), &|_, _| None);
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
    assert!(
        reason.contains("9.94"),
        "the reason names the rate: {reason}"
    );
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
        fixed_bytes: None,
    }
}

/// A candidate whose cache and activations are known, on a device of a budget.
fn at_cost(backend: BackendChoice, ctx: usize, fixed: u64, device_budget: u64) -> Candidate {
    Candidate {
        name: format!("{} ctx {ctx}", backend.as_str()),
        backend,
        ctx,
        vram_budget_bytes: device_budget,
        fits: false,
        measured_tps: None,
        fixed_bytes: Some(fixed as usize),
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
    assert_eq!(
        attempt.ctx, 512,
        "the attempt needs the least memory it can"
    );
    assert!(
        attempt.reason.contains("attempted"),
        "the reason says this was not a fit: {}",
        attempt.reason
    );
}

#[test]
fn a_machine_with_no_card_attempts_the_cpu_reference() {
    let list = vec![
        at(BackendChoice::CpuRef, 512),
        at(BackendChoice::CpuRef, 2048),
    ];
    let attempt = attempt_when_nothing_fits(&list).expect("there is something to attempt");
    assert_eq!(attempt.backend, BackendChoice::CpuRef);
    assert_eq!(attempt.ctx, 512);
}

#[test]
fn there_is_nothing_to_attempt_when_there_is_no_candidate() {
    assert!(attempt_when_nothing_fits(&[]).is_none());
}

// ---------------------------------------------------------------------
// Nothing fits because of the weights, not because of the context.
// ---------------------------------------------------------------------

/// A model whose weights are far larger than the card keeps its context: the
/// weights are read from the file whatever the context is, so the context is
/// chosen by what it costs and not by the weights that never fit.
#[test]
fn a_model_whose_weights_do_not_fit_gets_the_longest_context_that_leaves_room_for_the_weights() {
    let list = vec![
        at_cost(BackendChoice::Cuda, 512, 64 * MIB, 8 * GIB),
        at_cost(BackendChoice::Cuda, 4096, 512 * MIB, 8 * GIB),
        at_cost(BackendChoice::Cuda, 12_288, 1536 * MIB, 8 * GIB),
    ];
    let attempt = attempt_when_nothing_fits(&list).expect("there is something to attempt");
    assert_eq!(attempt.backend, BackendChoice::Cuda);
    assert_eq!(
        attempt.ctx, 12_288,
        "a context of 1536 MiB leaves three quarters of 8 GiB to the weights"
    );
    assert!(
        attempt.reason.contains("quarter"),
        "the reason says what the context was chosen against: {}",
        attempt.reason
    );
}

/// A context that would take the room the weights need is not attempted: the
/// weights are what makes a token slow.
#[test]
fn a_context_that_would_take_the_room_of_the_weights_is_not_attempted() {
    let list = vec![
        at_cost(BackendChoice::Cuda, 512, 64 * MIB, 2 * GIB),
        at_cost(BackendChoice::Cuda, 4096, 512 * MIB, 2 * GIB),
        at_cost(BackendChoice::Cuda, 12_288, 1536 * MIB, 2 * GIB),
    ];
    let attempt = attempt_when_nothing_fits(&list).expect("there is something to attempt");
    assert_eq!(
        attempt.ctx, 4096,
        "1536 MiB is more than a quarter of 2 GiB, so the longest context is not this one"
    );
}

/// A device whose memory was not measured has no budget, so nothing can be
/// said about what a context costs and the smallest one is attempted.
#[test]
fn a_device_whose_memory_was_not_measured_attempts_the_smallest_context() {
    let list = vec![
        at_cost(BackendChoice::Cuda, 512, 64 * MIB, 0),
        at_cost(BackendChoice::Cuda, 4096, 512 * MIB, 0),
    ];
    let attempt = attempt_when_nothing_fits(&list).expect("there is something to attempt");
    assert_eq!(attempt.ctx, 512);
}

/// The cost of a context is what the engine really allocates beside the
/// weights: the cache and the activations.
#[test]
fn a_candidate_carries_what_its_context_costs_beside_the_weights() {
    let list = candidates(&machine(), balanced(), kernel(), &|_, ctx| {
        Some(MemoryPlan {
            weights_bytes: 40 * GIB as usize,
            kv_bytes: ctx * 1024,
            activation_bytes: 4 * MIB as usize,
            context_allowance_bytes: 512 * MIB as usize,
            reserve_bytes: 256 * MIB as usize,
            total_bytes: 40 * GIB as usize,
            fits: false,
            max_ctx_that_fits: None,
        })
    });
    let first = &list[0];
    assert_eq!(
        first.fixed_bytes,
        Some(512 * 1024 + 4 * MIB as usize),
        "the allowance and the reserve are not memory the engine allocates"
    );
    assert!(
        list.iter().all(|candidate| candidate.fixed_bytes.is_some()),
        "every candidate knows what its context costs"
    );
}

// ---------------------------------------------------------------------
// What the device may hold of the weights.
// ---------------------------------------------------------------------

/// The budget of the weights is what the device has once the cache and the
/// activations are taken: the reserve is already outside the budget of the
/// device, so it is not taken twice.
#[test]
fn the_weights_get_the_device_budget_minus_the_cache_and_the_activations() {
    let plan = MemoryPlan {
        weights_bytes: 40 * GIB as usize,
        kv_bytes: 384 * MIB as usize,
        activation_bytes: 8 * MIB as usize,
        context_allowance_bytes: 512 * MIB as usize,
        reserve_bytes: 256 * MIB as usize,
        total_bytes: 41 * GIB as usize,
        fits: false,
        max_ctx_that_fits: None,
    };
    assert_eq!(
        weight_budget(8 * GIB as usize, &plan),
        8 * GIB as usize - 384 * MIB as usize - 8 * MIB as usize
    );
}

/// A device that has less than the cache needs leaves nothing for the weights,
/// and never a negative number.
#[test]
fn a_device_smaller_than_its_cache_leaves_no_budget_for_the_weights() {
    let plan = MemoryPlan {
        weights_bytes: 40 * GIB as usize,
        kv_bytes: 384 * MIB as usize,
        activation_bytes: 8 * MIB as usize,
        context_allowance_bytes: 512 * MIB as usize,
        reserve_bytes: 256 * MIB as usize,
        total_bytes: 41 * GIB as usize,
        fits: false,
        max_ctx_that_fits: None,
    };
    assert_eq!(weight_budget(100 * MIB as usize, &plan), 0);
}

// ---------------------------------------------------------------------
// The note about the weights says what the engine was given.
// ---------------------------------------------------------------------

/// The note of a mixture of experts says what stays on the device and what is
/// read from the file, and never says the weights are streamed layer by layer
/// when they are not.
#[test]
fn the_note_of_a_mixture_of_experts_says_what_stays_and_what_is_read() {
    let note = weights_note(
        17 * GIB as usize,
        Some(1024 * MIB as usize),
        Some(7000 * MIB as usize),
    );
    assert!(
        note.contains("17408 MiB"),
        "the weights of the model: {note}"
    );
    assert!(
        note.contains("1024 MiB"),
        "what stays for every token: {note}"
    );
    assert!(
        note.contains("7000 MiB"),
        "what stays of the experts: {note}"
    );
    assert!(
        note.contains("experts"),
        "the note names the experts: {note}"
    );
    assert!(
        !note.contains("as each layer is computed"),
        "the experts are not streamed layer by layer: {note}"
    );
}

/// A model without experts has nothing to keep between tokens, so the note
/// says that the weights of a layer are read when that layer is computed.
#[test]
fn the_note_of_a_model_without_experts_says_that_layers_are_read_as_they_are_computed() {
    let note = weights_note(20 * GIB as usize, Some(6 * GIB as usize), None);
    assert!(
        note.contains("20480 MiB"),
        "the weights of the model: {note}"
    );
    assert!(note.contains("6144 MiB"), "what the device holds: {note}");
    assert!(!note.contains("experts"), "there are no experts: {note}");
}

/// The ceiling of a model whose cache is in system memory: one token costs
/// 45 KiB, the engine holds 1 MiB whatever the context is, and the machine has
/// 12 GiB for it.
fn host() -> HostCeiling {
    HostCeiling {
        per_token_bytes: 45 * 1024,
        fixed_bytes: MIB as usize,
        budget_bytes: 12 * GIB as usize,
    }
}

#[test]
fn the_longest_window_a_machine_can_hold_is_the_budget_minus_the_fixed_part() {
    let ceiling = host();
    let longest = (12 * GIB as usize - MIB as usize) / (45 * 1024);
    assert_eq!(ceiling.max_ctx(), longest);
    // The arithmetic is exact: a budget of exactly n tokens holds n tokens.
    let exact = HostCeiling {
        per_token_bytes: 4096,
        fixed_bytes: 1024,
        budget_bytes: 1024 + 4096 * 1000,
    };
    assert_eq!(exact.max_ctx(), 1000);
    assert_eq!(
        HostCeiling {
            budget_bytes: 1024 + 4096 * 1000 - 1,
            ..exact
        }
        .max_ctx(),
        999,
        "one byte short of a token holds the window below it"
    );
}

#[test]
fn a_window_the_machine_can_hold_is_kept_and_says_nothing() {
    let ceiling = host();
    for asked in [1usize, 4096, ceiling.max_ctx()] {
        let (runs, note) = ceiling.fit(asked);
        assert_eq!(runs, asked, "at {asked}");
        assert!(note.is_none(), "at {asked}: {note:?}");
    }
}

#[test]
fn a_window_the_machine_cannot_hold_runs_at_the_longest_it_can_and_says_what_ran() {
    let ceiling = host();
    let asked = 1_048_576;
    let (runs, note) = ceiling.fit(asked);
    assert_eq!(runs, ceiling.max_ctx());
    assert!(runs < asked);
    let note = note.expect("what ran in place of what was asked for is said");
    assert!(note.contains(&asked.to_string()), "what was asked: {note}");
    assert!(note.contains(&runs.to_string()), "what ran: {note}");
    assert!(
        note.contains("system memory"),
        "the ceiling is the memory of the machine: {note}"
    );
    // What the window would have taken, and what the machine has, are both
    // named: 1048576 tokens at 45 KiB is 46080 MiB, and the engine holds
    // 1 MiB more whatever the context is.
    assert!(note.contains("46081 MiB"), "what it needs: {note}");
    assert!(note.contains("12288 MiB"), "what the machine has: {note}");
}

#[test]
fn a_machine_that_cannot_hold_the_fixed_part_runs_at_one_token() {
    let ceiling = HostCeiling {
        per_token_bytes: 45 * 1024,
        fixed_bytes: 8 * GIB as usize,
        budget_bytes: 4 * GIB as usize,
    };
    assert_eq!(ceiling.max_ctx(), 0, "no token fits");
    let (runs, note) = ceiling.fit(1_048_576);
    assert_eq!(runs, 1, "a window of no token cannot hold a token");
    assert!(note.is_some(), "what ran is said");
}
