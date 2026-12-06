use barracuda::download::{acquire, destination_for, DestinationPolicy};
use qwen_sm89_runner::model_ref::NullSink;
use trace::{EventKind, SourceKind, TraceRegistry};

#[test]
fn a_local_path_is_used_as_it_is() {
    let p = destination_for("G:\\models\\model.gguf", DestinationPolicy::default())
        .expect("a local path is accepted");
    assert_eq!(p.to_string_lossy(), "G:\\models\\model.gguf");
}

#[test]
fn a_repository_file_lands_in_the_models_directory() {
    let p = destination_for(
        "unsloth/Qwen3-0.6B-GGUF:Qwen3-0.6B-IQ4_XS.gguf",
        DestinationPolicy {
            models_dir: std::path::PathBuf::from("G:\\models"),
        },
    )
    .expect("a repository file is accepted");
    assert!(p.ends_with("Qwen3-0.6B-IQ4_XS.gguf"));
    assert!(p.starts_with("G:\\models"));
}

#[test]
fn a_file_name_that_would_escape_the_models_directory_is_refused() {
    let err = destination_for("o/n:../escape.gguf", DestinationPolicy::default()).unwrap_err();
    assert!(err.to_string().contains("escape"));
}

#[test]
fn the_models_directory_is_the_one_the_environment_names() {
    let policy = DestinationPolicy {
        models_dir: std::path::PathBuf::from("G:\\models"),
    };
    let p = destination_for(
        "https://example.invalid/models/other.gguf",
        policy.clone(),
    )
    .expect("a URL is accepted");
    assert!(p.starts_with("G:\\models"));
    assert!(p.ends_with("other.gguf"));
}

#[test]
fn a_repository_of_the_curated_table_names_its_own_file() {
    let policy = DestinationPolicy {
        models_dir: std::path::PathBuf::from("G:\\models"),
    };
    let p = destination_for("unsloth/Qwen3-0.6B-GGUF", policy).expect("a curated repository");
    assert!(p.ends_with("Qwen3-0.6B-IQ4_XS.gguf"));
    assert!(p.starts_with("G:\\models"));
}

#[test]
fn a_repository_that_is_not_in_the_curated_table_has_to_be_named() {
    let err = destination_for("o/n", DestinationPolicy::default()).unwrap_err();
    assert!(
        err.to_string().contains("owner/name") || err.to_string().contains("o/n:file.gguf"),
        "the message says how to name the file: {err}"
    );
}

#[test]
fn a_model_that_is_on_the_machine_is_reported_as_in_place() {
    let dir = tempfile::tempdir().unwrap();
    let model = dir.path().join("model.gguf");
    let content = b"not really a model";
    std::fs::write(&model, content).unwrap();

    let registry = TraceRegistry::new();
    let handle = registry.start_trace("model.gguf");
    let policy = DestinationPolicy {
        models_dir: dir.path().join("models"),
    };
    let mut sink = NullSink;
    let acquired = acquire(
        &model.to_string_lossy(),
        &policy,
        &mut sink,
        &handle,
    )
    .expect("a file that is on the machine is acquired");

    assert_eq!(acquired.path, model);
    assert_eq!(acquired.bytes, content.len() as u64);
    assert!(!acquired.digest_checked, "no digest was given, so none was checked");
    assert_eq!(acquired.source, SourceKind::LocalPath);

    let events = handle.events();
    assert!(
        !events
            .iter()
            .any(|event| matches!(event.kind, EventKind::DownloadFinished { .. })),
        "no transfer happened, so the trace must not claim one: {events:?}"
    );
    let note = events
        .iter()
        .find_map(|event| match &event.kind {
            EventKind::Note { text } => Some(text.clone()),
            _ => None,
        })
        .expect("the trace records that the file was already on this machine");
    assert!(
        note.contains("already on this machine"),
        "the note says what happened: {note}"
    );
    assert!(
        note.contains(&content.len().to_string()),
        "the note carries the size that was found: {note}"
    );
}

#[test]
fn a_model_that_is_not_there_is_refused_in_the_trace() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("missing.gguf");

    let registry = TraceRegistry::new();
    let handle = registry.start_trace("missing.gguf");
    let policy = DestinationPolicy {
        models_dir: dir.path().join("models"),
    };
    let mut sink = NullSink;
    let err = acquire(&missing.to_string_lossy(), &policy, &mut sink, &handle)
        .expect_err("a file that is not there cannot be acquired");
    assert!(err.to_string().contains("missing.gguf"), "{err}");

    let events = handle.events();
    assert!(
        events
            .iter()
            .any(|event| matches!(event.kind, EventKind::ResolveRefused { .. })),
        "the trace carries the refusal: {events:?}"
    );
}
