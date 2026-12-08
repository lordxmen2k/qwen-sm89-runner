// Closing a session is what the window does when a row is deleted: the worker
// stops, the model it holds is released and the trace leaves the registry, so
// nothing adds the row back. What must stay true afterwards is written here.

use barracuda::runtime::{
    BackendPolicy, CallParams, Closed, Runtime, RuntimeError,
};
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

fn ready(events: &[trace::Event]) -> bool {
    events
        .iter()
        .any(|x| matches!(x.kind, EventKind::EngineReady { .. }))
}

fn refused(events: &[trace::Event]) -> bool {
    events
        .iter()
        .any(|x| matches!(x.kind, EventKind::ResolveRefused { .. }))
}

fn finished(events: &[trace::Event]) -> bool {
    events
        .iter()
        .any(|x| matches!(x.kind, EventKind::CallFinished { .. }))
}

/// The tiny fixture with a byte-level tokenizer, on disk.
fn tiny_model(dir: &std::path::Path, name: &str) -> std::path::PathBuf {
    let model = dir.join(name);
    std::fs::write(&model, testutil::qwen3_fixture_seeded_with_tokenizer(7)).unwrap();
    model
}

/// A file that is not a model: the load of it is refused, and the session
/// that was refused is a session all the same.
fn not_a_model(dir: &std::path::Path) -> std::path::PathBuf {
    let path = dir.join("not-a-model.gguf");
    std::fs::write(&path, b"this is not a model file").unwrap();
    path
}

#[test]
fn closing_a_session_that_is_ready_removes_the_session_and_its_trace() {
    let dir = tempfile::tempdir().unwrap();
    let model = tiny_model(dir.path(), "tiny.gguf");
    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    let handle = rt.load(&model.to_string_lossy());
    let id = handle.id();
    wait_for(&rt, id, ready);
    assert!(rt.report(id).expect("the session is known").ready);

    let closed = rt.close(id).expect("a session that is ready can be closed");
    assert_eq!(closed, Closed::Stopped, "the worker was at rest and was stopped");

    assert!(rt.report(id).is_none(), "the session is gone");
    assert!(rt.reports().is_empty(), "no session is left");
    assert!(rt.ready_report().is_none(), "nothing is ready any more");
    assert!(!rt.busy(id));
    assert!(rt.registry().handle(id).is_none(), "the trace is gone");
    assert!(
        rt.registry().events_since(id, 0).is_empty(),
        "the events of the trace are gone"
    );
    assert!(matches!(
        rt.call(id, "hello", CallParams::default()),
        Err(RuntimeError::NoSuchTrace)
    ));
    rt.shutdown();
}

#[test]
fn closing_a_session_that_is_not_there_is_refused() {
    let rt = Runtime::new();
    assert!(matches!(
        rt.close(trace::TraceId(4242)),
        Err(RuntimeError::NoSuchTrace)
    ));
    rt.shutdown();
}

#[test]
fn closing_a_session_that_is_running_a_call_is_refused_and_changes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let model = tiny_model(dir.path(), "tiny.gguf");
    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    let handle = rt.load(&model.to_string_lossy());
    let id = handle.id();
    wait_for(&rt, id, ready);

    rt.call(id, "hello", CallParams::default()).unwrap();
    assert!(rt.busy(id), "the call was queued, so the session is busy");

    assert!(
        matches!(rt.close(id), Err(RuntimeError::Busy)),
        "a session that is answering is never closed under the call"
    );
    assert!(rt.report(id).is_some(), "the session is still there");
    assert!(rt.registry().handle(id).is_some(), "the trace is still there");

    // The call that was running is not disturbed: it finishes in its trace.
    let events = wait_for(&rt, id, finished);
    assert!(events
        .iter()
        .any(|x| matches!(x.kind, EventKind::CallFinished { .. })));
    rt.shutdown();
}

#[test]
fn closing_a_session_that_was_refused_removes_it() {
    let dir = tempfile::tempdir().unwrap();
    let path = not_a_model(dir.path());
    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    let handle = rt.load(&path.to_string_lossy());
    let id = handle.id();
    wait_for(&rt, id, refused);

    let closed = rt.close(id).expect("a session that failed can be closed");
    assert_eq!(closed, Closed::Stopped);
    assert!(rt.report(id).is_none());
    assert!(rt.registry().handle(id).is_none());
    rt.shutdown();
}

#[test]
fn closing_a_session_that_is_still_loading_returns_and_removes_it() {
    let dir = tempfile::tempdir().unwrap();
    let model = tiny_model(dir.path(), "tiny.gguf");
    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    let handle = rt.load(&model.to_string_lossy());
    let id = handle.id();

    // The load may be over by now or not: either way the session leaves, and
    // closing it never waits for a load that cannot be interrupted.
    let closed = rt.close(id).expect("a session that is loading can be closed");
    assert!(matches!(closed, Closed::Stopped | Closed::Detached));
    assert!(rt.report(id).is_none(), "the session is gone");
    assert!(rt.registry().handle(id).is_none(), "the trace is gone");
    assert!(rt.registry().events_since(id, 0).is_empty());
    rt.shutdown();
}

#[test]
fn a_trace_whose_worker_never_started_can_still_be_removed() {
    let rt = Runtime::new();
    // A worker that could not be started leaves a trace with no session: the
    // row is in the window all the same, so it can be deleted.
    let handle = rt.registry().start_trace("a trace with no session");
    let id = handle.id();
    assert!(rt.report(id).is_none(), "there is no session for this trace");

    assert_eq!(
        rt.close(id).expect("a trace without a session can be removed"),
        Closed::Stopped
    );
    assert!(rt.registry().handle(id).is_none());
    assert!(matches!(
        rt.close(id),
        Err(RuntimeError::NoSuchTrace)
    ));
    rt.shutdown();
}

#[test]
fn closing_one_session_leaves_the_others_alone() {
    let dir = tempfile::tempdir().unwrap();
    let first = tiny_model(dir.path(), "first.gguf");
    let second = tiny_model(dir.path(), "second.gguf");
    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    let one = rt.load(&first.to_string_lossy()).id();
    let two = rt.load(&second.to_string_lossy()).id();
    wait_for(&rt, one, ready);
    wait_for(&rt, two, ready);

    assert_eq!(rt.close(two).expect("the newest session can be closed"), Closed::Stopped);

    let left = rt.report(one).expect("the session that stayed is known");
    assert!(left.ready, "the session that stayed is still ready");
    assert_eq!(rt.ready_report().map(|report| report.id), Some(one));
    rt.call(one, "hello", CallParams::default()).unwrap();
    wait_for(&rt, one, finished);
    rt.shutdown();
}
