//! The settings and the trace files must survive a round trip.
//!
//! A missing settings file gives the defaults. A malformed one is reported,
//! never discarded. The trace files are the JSON Lines the trace crate
//! writes, read back into events.

use barracuda::persist::*;
use trace::{Event, EventKind, Level, SourceKind, StopReason, TuneCandidate};

#[test]
fn the_settings_round_trip() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settings.json");
    let mut s = Settings::default();
    s.last_models.push("owner/name:file.gguf".into());
    s.theme = "Light".into();
    s.save(&path).unwrap();
    let back = Settings::load(&path).unwrap();
    assert_eq!(back.last_models, s.last_models);
    assert_eq!(back.theme, s.theme);
}

#[test]
fn a_missing_settings_file_gives_the_defaults() {
    let dir = tempfile::tempdir().unwrap();
    let s = Settings::load(&dir.path().join("nope.json")).unwrap();
    assert_eq!(s, Settings::default());
}

#[test]
fn a_malformed_settings_file_is_reported_not_discarded() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settings.json");
    std::fs::write(&path, "{not json").unwrap();
    assert!(Settings::load(&path).is_err());
}

#[test]
fn a_trace_is_written_and_read_back() {
    let dir = tempfile::tempdir().unwrap();
    let events = vec![Event { seq: 1, at: std::time::UNIX_EPOCH,
        level: trace::Level::Info, kind: trace::EventKind::Note { text: "hello".into() } }];
    let path = write_trace_jsonl(dir.path(), 42, &events).unwrap();
    assert!(path.to_string_lossy().contains("42"));
    let back = read_trace_jsonl(&path).unwrap();
    assert_eq!(back.len(), 1);
    assert_eq!(back[0].seq, 1);
}

#[test]
fn every_event_kind_survives_the_round_trip() {
    let dir = tempfile::tempdir().unwrap();
    let at = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000);
    let kinds = vec![
        EventKind::TraceStarted { model_ref: "owner/name:file.gguf".into() },
        EventKind::ResolveStarted { model_ref: "owner/name:file.gguf".into() },
        EventKind::ResolveChosen {
            source: SourceKind::HuggingFaceRepositoryListing,
            file: "file.gguf".into(),
            how: "the listing names the file".into(),
        },
        EventKind::ResolveRefused { reason: "ambiguous".into() },
        EventKind::DownloadStarted { url: "https://example.invalid/f".into(), total_bytes: Some(100) },
        EventKind::DownloadProgress { received_bytes: 50, total_bytes: Some(100) },
        EventKind::DownloadFinished { path: "C:\\models\\f.gguf".into(), bytes: 100, digest_checked: true },
        EventKind::OpenStarted { path: "C:\\models\\f.gguf".into() },
        EventKind::ModelDetected {
            architecture: Some("qwen3".into()),
            model_kind: "a dense model".into(),
            can_run: true,
            reason: None,
        },
        EventKind::OpenRefused { reason: "this build runs dense qwen3 only".into() },
        EventKind::OpenFinished {
            arch: "qwen3".into(),
            layers: 28,
            quantisation: "Q4_K".into(),
            bytes: 367_804_096,
        },
        EventKind::PlanComputed { total_bytes: 123, fits: true, max_ctx: Some(2048) },
        EventKind::ProbeFinished { summary: "one card".into() },
        EventKind::TuneSelected {
            candidates: vec![TuneCandidate {
                name: "cuda ctx=2048".into(),
                tokens_per_second: Some(10.44),
                fits: true,
                chosen: true,
            }],
            chosen: "cuda ctx=2048".into(),
            reason: "fastest measured".into(),
        },
        EventKind::BackendChosen { backend: "cuda".into() },
        EventKind::EngineReady { ctx: 2048, device_bytes: 4096 },
        EventKind::CallStarted { call_id: 3, prompt: "hi".into(), params: "greedy".into() },
        EventKind::Token { call_id: 3, index: 0, token_id: 1, text: "a".into() },
        EventKind::CallFinished { call_id: 3, tokens: 2, elapsed_ms: 100, tokens_per_second: Some(20.0), stop: StopReason::EndOfText },
        EventKind::CallFailed { call_id: 3, reason: "out of memory".into() },
        EventKind::Note { text: "hello".into() },
    ];
    let events: Vec<Event> = kinds
        .into_iter()
        .enumerate()
        .map(|(index, kind)| Event {
            seq: index as u64 + 1,
            at,
            level: Level::Info,
            kind,
        })
        .collect();

    let path = write_trace_jsonl(dir.path(), 7, &events).unwrap();
    let back = read_trace_jsonl(&path).unwrap();
    assert_eq!(back, events);
}

#[test]
fn the_settings_file_holds_one_key_per_line_and_no_secret() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settings.json");
    let mut s = Settings::default();
    s.window = Some(WindowGeometry { width: 1280.0, height: 720.0 });
    s.models_dir = Some(std::path::PathBuf::from("C:\\models"));
    s.calibration = Some(CalibrationRecord {
        at_unix: 1_700_000_000,
        candidates: vec![CalibrationEntry {
            name: "cuda ctx=2048".into(),
            tokens_per_second: 10.44,
            chosen: true,
        }],
    });
    s.save(&path).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();

    // One top-level key per line.
    for key in ["theme", "last_models", "models_dir", "window", "calibration"] {
        assert!(
            text.lines().any(|line| line.starts_with(&format!("  \"{key}\":"))),
            "{key} is not on a line of its own:\n{text}"
        );
    }

    // Nothing secret is stored: no key of the file names a credential.
    let value = qwen_sm89_runner::json::parse(&text).unwrap();
    let mut keys = Vec::new();
    collect_keys(&value, &mut keys);
    for forbidden in [
        "token",
        "tokens",
        "secret",
        "password",
        "credential",
        "api_key",
        "access_token",
        "refresh_token",
        "bearer",
        "auth",
    ] {
        assert!(
            !keys.iter().any(|key| key == forbidden),
            "{forbidden:?} must not be stored in the settings file: {keys:?}"
        );
    }

    let back = Settings::load(&path).unwrap();
    assert_eq!(back, s);
}

/// Every key of a document, at every level.
fn collect_keys(value: &qwen_sm89_runner::json::JsonValue, out: &mut Vec<String>) {
    use qwen_sm89_runner::json::JsonValue;
    match value {
        JsonValue::Object(members) => {
            for (name, member) in members {
                out.push(name.clone());
                collect_keys(member, out);
            }
        }
        JsonValue::Array(items) => {
            for item in items {
                collect_keys(item, out);
            }
        }
        _ => {}
    }
}

#[test]
fn the_settings_file_is_written_atomically() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settings.json");
    Settings::default().save(&path).unwrap();
    let names: Vec<String> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert!(names.contains(&"settings.json".to_string()));
    assert!(
        !names.iter().any(|name| name.ends_with(".tmp")),
        "the temporary file must be gone: {names:?}"
    );
}
