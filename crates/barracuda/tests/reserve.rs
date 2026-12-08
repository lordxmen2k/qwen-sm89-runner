//! What the operating system keeps is a real budget.
//!
//! A mode is a policy and a slider is a decision, and both of them change what
//! a session may use: a session that is planned against a machine which keeps
//! everything has nothing to run in, and the trace says so.

use barracuda::runtime::{BackendPolicy, Runtime};
use model::{OsReserve, RunMode};
use trace::{Event, EventKind, TraceId};

/// Waits until the trace holds an event that satisfies `done`, or gives up.
fn wait_for(rt: &Runtime, id: TraceId, done: impl Fn(&[Event]) -> bool) -> Vec<Event> {
    for _ in 0..600 {
        let events = rt.registry().events_since(id, 0);
        if done(&events) {
            return events;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    panic!("the trace never reached the expected state");
}

/// The tiny fixture with a byte-level tokenizer, on disk.
fn tiny_model(dir: &std::path::Path) -> std::path::PathBuf {
    let model = dir.join("tiny.gguf");
    std::fs::write(&model, testutil::qwen3_fixture_seeded_with_tokenizer(7)).unwrap();
    model
}

/// The text of the notes of a trace.
fn notes(events: &[Event]) -> Vec<String> {
    events
        .iter()
        .filter_map(|event| match &event.kind {
            EventKind::Note { text } => Some(text.clone()),
            _ => None,
        })
        .collect()
}

#[test]
fn a_runtime_starts_in_the_balanced_mode() {
    let rt = Runtime::new();
    assert_eq!(rt.reserve(), OsReserve::for_mode(RunMode::Balanced));
    rt.shutdown();
}

#[test]
fn a_runtime_of_a_mode_keeps_the_reserve_of_that_mode() {
    let rt = Runtime::with_mode(BackendPolicy::CpuReference, RunMode::Performance);
    assert_eq!(rt.reserve(), OsReserve::for_mode(RunMode::Performance));
    rt.shutdown();
}

#[test]
fn a_runtime_can_be_made_with_a_reserve_the_user_asked_for() {
    let asked = OsReserve::for_mode(RunMode::Normal)
        .with_vram_bytes(3 << 30)
        .with_ram_bytes(0);
    let rt = Runtime::with_reserve(BackendPolicy::CpuReference, asked);
    assert_eq!(rt.reserve(), asked);
    rt.shutdown();
}

/// The reserve can be changed while the product runs; a session takes the
/// reserve that was in force when it started, so it never reads one that
/// changed under it.
#[test]
fn the_reserve_can_be_changed_for_the_sessions_that_come_next() {
    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    let asked = OsReserve::for_mode(RunMode::Performance).with_vram_bytes(0);
    rt.set_reserve(asked);
    assert_eq!(rt.reserve(), asked);
    rt.shutdown();
}

/// Every session says what it left the system, so a run can be explained.
#[test]
fn a_session_says_what_it_left_the_system() {
    let dir = tempfile::tempdir().unwrap();
    let model = tiny_model(dir.path());

    let rt = Runtime::with_mode(BackendPolicy::CpuReference, RunMode::Performance);
    let handle = rt.load(&model.to_string_lossy());
    let events = wait_for(&rt, handle.id(), |e| {
        e.iter().any(|x| matches!(x.kind, EventKind::EngineReady { .. }))
    });

    let said = notes(&events).join("\n");
    assert!(
        said.contains("mode performance"),
        "the trace names the mode: {said}"
    );
    assert!(
        said.contains("the system keeps"),
        "the trace names what the system keeps: {said}"
    );

    rt.shutdown();
}

/// A reserve that leaves no budget is honoured: nothing fits, the trace warns
/// with the numbers of the machine, and the attempt that follows fails because
/// the device was given no room for a single weight. The reserve is a
/// decision, so the product does not quietly take what the user kept.
#[test]
fn a_reserve_that_leaves_no_budget_makes_nothing_fit() {
    let dir = tempfile::tempdir().unwrap();
    let model = tiny_model(dir.path());

    let rt = Runtime::with_reserve(
        BackendPolicy::CpuReference,
        OsReserve::for_mode(RunMode::Balanced).with_ram_bytes(u64::MAX),
    );
    let handle = rt.load(&model.to_string_lossy());
    let events = wait_for(&rt, handle.id(), |e| {
        e.iter().any(|x| matches!(x.kind, EventKind::EngineReady { .. }))
            || e.iter()
                .any(|x| matches!(x.kind, EventKind::ResolveRefused { .. }))
    });

    let said = notes(&events).join("\n");
    assert!(
        said.contains("no candidate fits"),
        "the trace says that nothing fits: {said}"
    );
    assert!(
        said.contains("may not run properly"),
        "the trace warns with the numbers of the machine: {said}"
    );
    assert!(
        events
            .iter()
            .any(|x| matches!(x.kind, EventKind::PlanComputed { fits: false, .. })),
        "the plan says it does not fit: {events:?}"
    );

    let reason = events
        .iter()
        .find_map(|x| match &x.kind {
            EventKind::ResolveRefused { reason } => Some(reason.clone()),
            _ => None,
        })
        .expect("the attempt is made and reported");
    assert!(
        reason.contains("could not be run on this machine"),
        "the failure says the model was attempted: {reason}"
    );
    assert!(
        reason.contains("budget"),
        "the failure says the budget is what stopped it: {reason}"
    );

    rt.shutdown();
}
