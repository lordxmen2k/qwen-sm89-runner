use barracuda::runtime::{BackendPolicy, CallParams, Runtime};
use trace::EventKind;

/// Waits until the trace holds an event that satisfies `done`, or gives up.
fn wait_for(
    rt: &Runtime,
    id: trace::TraceId,
    done: impl Fn(&[trace::Event]) -> bool,
) -> Vec<trace::Event> {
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

#[test]
fn a_load_and_a_call_produce_one_trace_with_the_documented_events() {
    let dir = tempfile::tempdir().unwrap();
    let model = tiny_model(dir.path());

    // The CPU reference backend is the oracle and it needs no card, so this
    // test runs on any machine.
    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    let handle = rt.load(&model.to_string_lossy());

    let events = wait_for(&rt, handle.id(), |e| {
        e.iter().any(|x| matches!(x.kind, EventKind::EngineReady { .. }))
            || e.iter()
                .any(|x| matches!(x.kind, EventKind::ResolveRefused { .. }))
    });
    assert!(
        !events
            .iter()
            .any(|x| matches!(x.kind, EventKind::ResolveRefused { .. })),
        "the tiny fixture must load: {events:?}"
    );
    assert!(events
        .iter()
        .any(|x| matches!(x.kind, EventKind::TraceStarted { .. })));
    assert!(events
        .iter()
        .any(|x| matches!(x.kind, EventKind::ResolveStarted { .. })));
    assert!(events
        .iter()
        .any(|x| matches!(x.kind, EventKind::ResolveChosen { .. })));
    assert!(events
        .iter()
        .any(|x| matches!(x.kind, EventKind::OpenStarted { .. })));
    assert!(events
        .iter()
        .any(|x| matches!(x.kind, EventKind::OpenFinished { .. })));
    assert!(events
        .iter()
        .any(|x| matches!(x.kind, EventKind::PlanComputed { .. })));
    assert!(events
        .iter()
        .any(|x| matches!(x.kind, EventKind::ProbeFinished { .. })));
    assert!(events
        .iter()
        .any(|x| matches!(x.kind, EventKind::TuneSelected { .. })));
    assert!(events
        .iter()
        .any(|x| matches!(x.kind, EventKind::BackendChosen { .. })));
    assert!(events
        .iter()
        .any(|x| matches!(x.kind, EventKind::EngineReady { .. })));

    rt.call(handle.id(), "hello", CallParams::default()).unwrap();
    let events = wait_for(&rt, handle.id(), |e| {
        e.iter().any(|x| matches!(x.kind, EventKind::CallFinished { .. }))
            || e.iter().any(|x| matches!(x.kind, EventKind::CallFailed { .. }))
    });
    assert!(events
        .iter()
        .any(|x| matches!(x.kind, EventKind::CallStarted { .. })));
    assert!(events.iter().any(|x| matches!(x.kind, EventKind::Token { .. })));
    assert!(
        !events
            .iter()
            .any(|x| matches!(x.kind, EventKind::CallFailed { .. })),
        "the call must finish: {events:?}"
    );

    rt.shutdown();
}

#[test]
fn a_call_for_a_trace_that_does_not_exist_is_refused() {
    let rt = Runtime::new();
    let err = rt.call(trace::TraceId(9999), "hello", CallParams::default()).unwrap_err();
    assert!(matches!(err, barracuda::runtime::RuntimeError::NoSuchTrace));
    rt.shutdown();
}

#[test]
fn a_second_call_while_the_first_one_runs_is_refused_as_busy() {
    let dir = tempfile::tempdir().unwrap();
    let model = tiny_model(dir.path());

    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    let handle = rt.load(&model.to_string_lossy());
    wait_for(&rt, handle.id(), |e| {
        e.iter().any(|x| matches!(x.kind, EventKind::EngineReady { .. }))
    });

    rt.call(handle.id(), "hello", CallParams::default()).unwrap();
    let err = rt.call(handle.id(), "hello", CallParams::default()).unwrap_err();
    assert!(matches!(err, barracuda::runtime::RuntimeError::Busy));

    rt.shutdown();
}

#[test]
fn a_budget_that_fits_the_context_is_cut_down_instead_of_refused() {
    // The window asks for a budget that fits; a caller that names its budget
    // is refused. Both rules are checked here against the same session.
    let dir = tempfile::tempdir().unwrap();
    let model = tiny_model(dir.path());

    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    let handle = rt.load(&model.to_string_lossy());
    wait_for(&rt, handle.id(), |e| {
        e.iter().any(|x| matches!(x.kind, EventKind::EngineReady { .. }))
    });

    // The call runs at a context of its own, so the test does not depend on the
    // context the tuner chose and does not ask the CPU reference backend for
    // hundreds of tokens.
    let ctx = 8usize;

    // A budget of the whole context is above what is left of it once the
    // prompt is tokenized, so a caller that names it is refused.
    let named = CallParams {
        ctx: Some(ctx),
        max_tokens: ctx,
        ..CallParams::default()
    };
    let events = call_and_wait(&rt, handle.id(), "hi", named, 0);
    let reason = events
        .iter()
        .find_map(|x| match &x.kind {
            EventKind::CallFailed { reason, .. } => Some(reason.clone()),
            _ => None,
        })
        .expect("a budget that does not fit is refused");
    assert!(
        reason.contains("remaining context"),
        "the refusal says what the session allows: {reason}"
    );

    // The same budget, asked for as one that fits, is cut down to what is
    // left: the call runs and the trace says the reply was cut off.
    let fitted = CallParams {
        ctx: Some(ctx),
        max_tokens: ctx,
        fit_to_context: true,
        ..CallParams::default()
    };
    let events = call_and_wait(&rt, handle.id(), "hi", fitted, 1);
    let stop = events
        .iter()
        .filter_map(|x| match &x.kind {
            EventKind::CallFinished { stop, .. } => Some(*stop),
            _ => None,
        })
        .next_back()
        .expect("the call that fits ran and finished");
    assert_eq!(
        stop,
        trace::StopReason::Length,
        "the fixture carries no end-of-text token, so the reply was cut off"
    );
    let refused = events
        .iter()
        .filter(|x| matches!(x.kind, EventKind::CallFailed { .. }))
        .count();
    assert_eq!(
        refused, 1,
        "only the call that named a budget above the context was refused"
    );

    rt.shutdown();
}

/// Runs a call and waits until the trace holds one more ended call than it did.
///
/// Waiting for "an ended call" alone would return at once when an earlier call
/// had already ended, so the count of the calls that ended before is named.
fn call_and_wait(
    rt: &Runtime,
    id: trace::TraceId,
    prompt: &str,
    params: CallParams,
    ended_before: usize,
) -> Vec<trace::Event> {
    rt.call(id, prompt, params).unwrap();
    wait_for(rt, id, |e| {
        e.iter()
            .filter(|x| {
                matches!(
                    x.kind,
                    EventKind::CallFinished { .. } | EventKind::CallFailed { .. }
                )
            })
            .count()
            > ended_before
    })
}

#[test]
fn a_model_that_is_not_there_is_refused_with_a_reason() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("missing.gguf");

    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    let handle = rt.load(&missing.to_string_lossy());
    let events = wait_for(&rt, handle.id(), |e| {
        e.iter()
            .any(|x| matches!(x.kind, EventKind::ResolveRefused { .. }))
    });
    let reason = events
        .iter()
        .find_map(|x| match &x.kind {
            EventKind::ResolveRefused { reason } => Some(reason.clone()),
            _ => None,
        })
        .expect("the trace carries the reason");
    assert!(reason.contains("missing.gguf"), "the reason names the file: {reason}");

    rt.shutdown();
}

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn the_measured_path_uses_the_card_when_the_machine_has_one() {
    let dir = tempfile::tempdir().unwrap();
    let model = tiny_model(dir.path());

    let rt = Runtime::new();
    let handle = rt.load(&model.to_string_lossy());
    let events = wait_for(&rt, handle.id(), |e| {
        e.iter().any(|x| matches!(x.kind, EventKind::EngineReady { .. }))
            || e.iter()
                .any(|x| matches!(x.kind, EventKind::ResolveRefused { .. }))
    });
    assert!(
        !events
            .iter()
            .any(|x| matches!(x.kind, EventKind::ResolveRefused { .. })),
        "the tiny fixture must load: {events:?}"
    );
    let backend = events
        .iter()
        .find_map(|x| match &x.kind {
            EventKind::BackendChosen { backend } => Some(backend.clone()),
            _ => None,
        })
        .expect("the trace names the backend");
    assert_eq!(backend, "cuda");

    rt.shutdown();
}
