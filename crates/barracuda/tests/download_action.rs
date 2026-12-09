// The Download button: a model that is asked for is fetched without being
// opened, and a model that is already on this machine is never fetched again.
//
// A download is a job of its own: it has a trace of its own, so its progress is
// in a log the user can read, and it stops when the file is on this machine.

use barracuda::runtime::{BackendPolicy, Runtime};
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

/// Whether the trace reached the end of the work it was given.
fn ended(events: &[trace::Event]) -> bool {
    events.iter().any(|x| {
        matches!(x.kind, EventKind::AcquisitionFinished { .. })
            || matches!(x.kind, EventKind::ResolveRefused { .. })
    })
}

#[test]
fn a_download_of_a_model_that_is_already_here_fetches_nothing_and_opens_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("tiny.gguf");
    std::fs::write(&model, testutil::qwen3_fixture_seeded_with_tokenizer(7)).unwrap();

    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    rt.set_models_dir(dir.path().to_path_buf());
    let handle = rt.download("owner/name:tiny.gguf");
    let id = handle.id();
    let events = wait_for(&rt, id, ended);

    assert!(
        !events
            .iter()
            .any(|x| matches!(x.kind, EventKind::ResolveRefused { .. })),
        "the model of the folder must be found: {events:?}"
    );
    assert!(
        !events
            .iter()
            .any(|x| matches!(x.kind, EventKind::DownloadStarted { .. })),
        "the model was already there, so nothing may be fetched: {events:?}"
    );
    assert!(
        !events
            .iter()
            .any(|x| matches!(x.kind, EventKind::OpenStarted { .. })),
        "a download opens nothing: {events:?}"
    );
    assert!(
        !events
            .iter()
            .any(|x| matches!(x.kind, EventKind::EngineReady { .. })),
        "a download loads nothing: {events:?}"
    );

    let (path, transferred) = events
        .iter()
        .find_map(|x| match &x.kind {
            EventKind::AcquisitionFinished {
                path, transferred, ..
            } => Some((path.clone(), *transferred)),
            _ => None,
        })
        .expect("the download ends with the model on this machine");
    assert_eq!(path, model.to_string_lossy());
    assert!(!transferred, "no transfer happened, so none may be claimed");

    let report = rt.report(id).expect("the job is known");
    assert!(!report.ready, "a download loads nothing");
    assert_eq!(
        report.path.as_deref(),
        Some(model.to_string_lossy().as_ref()),
        "the job knows where the model is"
    );
    rt.close(id).ok();
}

#[test]
fn a_download_of_a_model_that_is_not_there_is_refused_in_the_trace() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("missing.gguf");

    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    rt.set_models_dir(dir.path().to_path_buf());
    let handle = rt.download(&missing.to_string_lossy());
    let id = handle.id();
    let events = wait_for(&rt, id, ended);

    assert!(
        events
            .iter()
            .any(|x| matches!(x.kind, EventKind::ResolveRefused { .. })),
        "the trace carries the refusal: {events:?}"
    );
    assert!(
        !events
            .iter()
            .any(|x| matches!(x.kind, EventKind::AcquisitionFinished { .. })),
        "nothing was acquired: {events:?}"
    );

    let report = rt.report(id).expect("the job is known");
    assert!(report.failure.is_some(), "the job says why it failed");
    assert!(!report.ready);
    rt.close(id).ok();
}

#[test]
fn a_download_keeps_the_folder_it_was_started_with() {
    let dir = tempfile::tempdir().unwrap();
    let folder = dir.path().join("models");
    std::fs::create_dir_all(&folder).unwrap();
    let model = folder.join("tiny.gguf");
    std::fs::write(&model, b"not really a model").unwrap();

    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    rt.set_models_dir(folder.clone());
    let handle = rt.download("owner/name:tiny.gguf");
    let id = handle.id();
    // The folder changes under the job: the job keeps the one it started with.
    rt.set_models_dir(dir.path().join("elsewhere"));
    let events = wait_for(&rt, id, ended);

    let path = events
        .iter()
        .find_map(|x| match &x.kind {
            EventKind::AcquisitionFinished { path, .. } => Some(path.clone()),
            _ => None,
        })
        .expect("the model of the folder the job started with is found");
    assert_eq!(path, model.to_string_lossy());
    rt.close(id).ok();
}
