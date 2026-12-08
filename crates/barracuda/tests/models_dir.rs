// The folder the models are kept in. It is the one the user chose, it reaches
// the loader — a load that names a repository file finds the file in that
// folder and downloads nothing — and a folder that cannot be used is refused
// with the reason instead of being written into the settings.

use barracuda::download::{default_models_dir, models_dir_of, prepare_models_dir};
use barracuda::runtime::{BackendPolicy, Runtime};
use std::path::PathBuf;
use trace::EventKind;

#[test]
fn no_folder_chosen_is_the_default_folder() {
    assert_eq!(models_dir_of(None), default_models_dir());
    assert_eq!(models_dir_of(Some(&PathBuf::new())), default_models_dir());
}

#[test]
fn the_folder_the_user_chose_wins_over_the_default() {
    let chosen = PathBuf::from(r"D:\barracuda\models");
    assert_eq!(models_dir_of(Some(&chosen)), chosen);
}

#[test]
fn a_folder_that_is_not_there_is_created() {
    let dir = tempfile::tempdir().unwrap();
    let folder = dir.path().join("models").join("nested");

    prepare_models_dir(&folder).expect("a folder that is not there can be used");

    assert!(folder.is_dir(), "the folder is there now");
}

#[test]
fn a_folder_that_is_there_is_used_as_it_is() {
    let dir = tempfile::tempdir().unwrap();
    prepare_models_dir(dir.path()).expect("a folder that is there can be used");
    assert!(dir.path().is_dir());
}

#[test]
fn a_path_that_is_a_file_is_refused_as_a_folder() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("models.txt");
    std::fs::write(&file, b"not a folder").unwrap();

    let reason = prepare_models_dir(&file).expect_err("a file is not a folder");
    assert!(reason.contains("models.txt"), "{reason}");
}

#[test]
fn an_empty_folder_is_refused() {
    let reason = prepare_models_dir(&PathBuf::new()).expect_err("an empty path is not a folder");
    assert!(reason.contains("empty"), "{reason}");
}

#[test]
fn a_runtime_keeps_the_models_where_they_are_by_default() {
    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    assert_eq!(rt.models_dir(), default_models_dir());
}

#[test]
fn a_runtime_takes_the_folder_it_is_given() {
    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    rt.set_models_dir(PathBuf::from(r"D:\barracuda\models"));
    assert_eq!(rt.models_dir(), PathBuf::from(r"D:\barracuda\models"));
}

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

#[test]
fn a_load_finds_the_model_in_the_folder_of_the_settings_and_downloads_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("tiny.gguf");
    std::fs::write(&model, testutil::qwen3_fixture_seeded_with_tokenizer(7)).unwrap();

    let rt = Runtime::with_policy(BackendPolicy::CpuReference);
    rt.set_models_dir(dir.path().to_path_buf());
    // A repository file: the loader looks for it in the folder it was given.
    // Nothing is fetched, because the file is already there.
    let handle = rt.load("owner/name:tiny.gguf");
    let id = handle.id();
    let events = wait_for(&rt, id, |e| {
        e.iter()
            .any(|x| matches!(x.kind, EventKind::EngineReady { .. }))
            || e.iter()
                .any(|x| matches!(x.kind, EventKind::ResolveRefused { .. }))
    });

    assert!(
        !events
            .iter()
            .any(|x| matches!(x.kind, EventKind::ResolveRefused { .. })),
        "the model of the folder must load: {events:?}"
    );
    assert!(
        !events
            .iter()
            .any(|x| matches!(x.kind, EventKind::DownloadStarted { .. })),
        "the model was already there, so nothing may be fetched: {events:?}"
    );
    let report = rt.report(id).expect("the session is known");
    assert_eq!(
        report.path.as_deref(),
        Some(model.to_string_lossy().as_ref()),
        "the model that was loaded is the one of the folder of the settings"
    );
    assert!(report.ready, "the session is ready");
    rt.close(id).ok();
}
