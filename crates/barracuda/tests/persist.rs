//! The settings and the trace files must survive a round trip.
//!
//! A missing settings file gives the defaults. A malformed one is reported,
//! never discarded. The trace files are the JSON Lines the trace crate
//! writes, read back into events.

use barracuda::persist::*;
use model::{OsReserve, RunMode};
use trace::{Event, EventKind, Level, SourceKind, StopReason, TuneCandidate};

const GIB: u64 = 1024 * 1024 * 1024;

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
    let events = vec![Event {
        seq: 1,
        at: std::time::UNIX_EPOCH,
        level: trace::Level::Info,
        kind: trace::EventKind::Note {
            text: "hello".into(),
        },
    }];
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
        EventKind::TraceStarted {
            model_ref: "owner/name:file.gguf".into(),
        },
        EventKind::ResolveStarted {
            model_ref: "owner/name:file.gguf".into(),
        },
        EventKind::ResolveChosen {
            source: SourceKind::HuggingFaceRepositoryListing,
            file: "file.gguf".into(),
            how: "the listing names the file".into(),
        },
        EventKind::ResolveRefused {
            reason: "ambiguous".into(),
        },
        EventKind::DownloadStarted {
            url: "https://example.invalid/f".into(),
            total_bytes: Some(100),
        },
        EventKind::DownloadProgress {
            received_bytes: 50,
            total_bytes: Some(100),
        },
        EventKind::DownloadFinished {
            path: "C:\\models\\f.gguf".into(),
            bytes: 100,
            digest_checked: true,
        },
        EventKind::AcquisitionFinished {
            path: "C:\\models\\f.gguf".into(),
            bytes: 100,
            transferred: false,
            digest_checked: false,
        },
        EventKind::OpenStarted {
            path: "C:\\models\\f.gguf".into(),
        },
        EventKind::ModelDetected {
            architecture: Some("qwen3".into()),
            model_kind: "a dense model".into(),
            can_run: true,
            reason: None,
        },
        EventKind::OpenRefused {
            reason: "this build runs dense qwen3 only".into(),
        },
        EventKind::OpenFinished {
            arch: "qwen3".into(),
            layers: 28,
            quantisation: "Q4_K".into(),
            bytes: 367_804_096,
        },
        EventKind::PlanComputed {
            total_bytes: 123,
            fits: true,
            max_ctx: Some(2048),
        },
        EventKind::ProbeFinished {
            summary: "one card".into(),
        },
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
        EventKind::BackendChosen {
            backend: "cuda".into(),
        },
        EventKind::EngineReady {
            ctx: 2048,
            device_bytes: 4096,
        },
        EventKind::CallStarted {
            call_id: 3,
            prompt: "hi".into(),
            params: "greedy".into(),
        },
        EventKind::Token {
            call_id: 3,
            index: 0,
            token_id: 1,
            text: "a".into(),
        },
        EventKind::CallFinished {
            call_id: 3,
            tokens: 2,
            elapsed_ms: 100,
            tokens_per_second: Some(20.0),
            stop: StopReason::EndOfText,
        },
        EventKind::CallFinished {
            call_id: 4,
            tokens: 1,
            elapsed_ms: 10,
            tokens_per_second: None,
            stop: StopReason::Stopped,
        },
        EventKind::SessionUnloaded {
            path: Some("C:\\models\\f.gguf".into()),
            device_bytes: Some(4096),
        },
        EventKind::SessionUnloaded {
            path: None,
            device_bytes: None,
        },
        EventKind::CallFailed {
            call_id: 3,
            reason: "out of memory".into(),
        },
        EventKind::Note {
            text: "hello".into(),
        },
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
    s.window = Some(WindowGeometry {
        width: 1280.0,
        height: 720.0,
    });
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
    for key in [
        "theme",
        "last_models",
        "hidden_models",
        "models_dir",
        "endpoint",
        "window",
        "calibration",
        "run_mode",
        "os_vram_reserve_bytes",
        "os_ram_reserve_bytes",
        "model_settings",
    ] {
        assert!(
            text.lines()
                .any(|line| line.starts_with(&format!("  \"{key}\":"))),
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

// ---------------------------------------------------------------------
// The run mode and what the system keeps.
// ---------------------------------------------------------------------

#[test]
fn the_defaults_are_the_balanced_mode_and_nothing_asked_for() {
    let s = Settings::default();
    assert_eq!(s.run_mode, "balanced");
    assert_eq!(s.os_vram_reserve_bytes, None);
    assert_eq!(s.os_ram_reserve_bytes, None);
    assert_eq!(reserve_of(&s), OsReserve::for_mode(RunMode::Balanced));
}

#[test]
fn the_run_mode_and_the_reserves_round_trip() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settings.json");
    let s = Settings {
        run_mode: "performance".into(),
        os_vram_reserve_bytes: Some(3 * GIB),
        // Nothing at all is a reserve the user may ask for.
        os_ram_reserve_bytes: Some(0),
        ..Settings::default()
    };
    s.save(&path).unwrap();

    let back = Settings::load(&path).unwrap();
    assert_eq!(back, s);
    assert_eq!(
        reserve_of(&back),
        OsReserve::for_mode(RunMode::Performance)
            .with_vram_bytes(3 * GIB)
            .with_ram_bytes(0)
    );
}

#[test]
fn the_settings_and_the_reserve_convert_both_ways() {
    let reserve = OsReserve::for_mode(RunMode::Normal)
        .with_vram_bytes(7)
        .with_ram_bytes(9);
    let mut s = Settings::default();
    set_reserve(&mut s, reserve);
    assert_eq!(s.run_mode, "normal");
    assert_eq!(s.os_vram_reserve_bytes, Some(7));
    assert_eq!(s.os_ram_reserve_bytes, Some(9));
    assert_eq!(reserve_of(&s), reserve);

    // Choosing a mode again forgets what was asked for.
    set_reserve(&mut s, OsReserve::for_mode(RunMode::Normal));
    assert_eq!(s.os_vram_reserve_bytes, None);
    assert_eq!(s.os_ram_reserve_bytes, None);
    assert_eq!(reserve_of(&s), OsReserve::for_mode(RunMode::Normal));
}

/// A name that is not a mode is a mistake in the file, and a file that is
/// silently discarded is a file that is silently overwritten.
#[test]
fn a_mode_that_is_not_a_mode_is_reported() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settings.json");
    std::fs::write(&path, "{\n  \"run_mode\": \"turbo\"\n}\n").unwrap();

    let message = Settings::load(&path).unwrap_err().to_string();
    assert!(
        message.contains("turbo"),
        "the message names what was read: {message}"
    );
    for mode in RunMode::ALL {
        assert!(
            message.contains(mode.as_str()),
            "the message names the mode {mode:?}: {message}"
        );
    }
}

#[test]
fn a_reserve_that_is_not_a_whole_number_of_bytes_is_reported() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settings.json");
    for text in [
        "{\n  \"os_vram_reserve_bytes\": -1\n}\n",
        "{\n  \"os_ram_reserve_bytes\": 1.5\n}\n",
        "{\n  \"os_vram_reserve_bytes\": \"a lot\"\n}\n",
    ] {
        std::fs::write(&path, text).unwrap();
        assert!(
            Settings::load(&path).is_err(),
            "a reserve that is not a whole number of bytes is reported: {text}"
        );
    }
}

/// A file written by an earlier build has none of the new keys, and it still
/// loads: the product does not ask the user to write a settings file again.
#[test]
fn a_settings_file_of_an_earlier_build_still_loads() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settings.json");
    std::fs::write(&path, "{\n  \"theme\": \"Light\"\n}\n").unwrap();

    let s = Settings::load(&path).unwrap();
    assert_eq!(s.theme, "Light");
    assert_eq!(s.run_mode, "balanced");
    assert_eq!(s.os_vram_reserve_bytes, None);
    assert_eq!(s.os_ram_reserve_bytes, None);
    assert!(
        s.model_settings.is_empty(),
        "a file that never named a load holds no load settings"
    );
}

// ---------------------------------------------------------------------
// What was asked for of the last load of a model.
// ---------------------------------------------------------------------

#[test]
fn what_was_asked_for_of_a_load_round_trips() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settings.json");
    let mut s = Settings::default();
    remember_model_settings(
        &mut s,
        "owner/name:file.gguf",
        Some(4096),
        Some(512),
        Some(0.7),
        Some(0.9),
        Some("gpu".to_string()),
    );
    s.save(&path).unwrap();

    let back = Settings::load(&path).unwrap();
    assert_eq!(back, s);
    let entry = model_settings(&back, "owner/name:file.gguf").expect("the model is remembered");
    assert_eq!(entry.context, Some(4096));
    assert_eq!(entry.max_tokens, Some(512));
    assert_eq!(entry.temperature, Some(0.7));
    assert_eq!(entry.top_p, Some(0.9));
    assert_eq!(entry.device.as_deref(), Some("gpu"));
}

#[test]
fn what_was_not_asked_for_stays_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settings.json");
    let mut s = Settings::default();
    remember_model_settings(&mut s, "m", None, None, None, None, None);
    s.save(&path).unwrap();

    let back = Settings::load(&path).unwrap();
    let entry = model_settings(&back, "m").expect("the model is remembered");
    assert_eq!(entry.context, None);
    assert_eq!(entry.max_tokens, None);
    assert_eq!(entry.temperature, None);
    assert_eq!(entry.top_p, None);
    assert_eq!(entry.device, None);
}

#[test]
fn the_settings_of_a_model_are_what_was_last_asked_for() {
    let mut s = Settings::default();
    remember_model_settings(&mut s, "m", Some(512), None, None, None, None);
    remember_model_settings(&mut s, "m", Some(4096), Some(64), Some(0.2), None, None);
    assert_eq!(
        s.model_settings.len(),
        1,
        "one entry per model: {:?}",
        s.model_settings
    );
    let entry = model_settings(&s, "m").expect("the model is remembered");
    assert_eq!(entry.context, Some(4096));
    assert_eq!(entry.max_tokens, Some(64));
    assert_eq!(entry.temperature, Some(0.2));
    assert_eq!(entry.top_p, None);
}

#[test]
fn a_model_that_was_never_loaded_has_no_settings() {
    let mut s = Settings::default();
    remember_model_settings(&mut s, "other", Some(512), None, None, None, None);
    assert!(model_settings(&s, "m").is_none());
    assert!(model_settings(&Settings::default(), "m").is_none());
}

#[test]
fn the_settings_keep_the_newest_models_and_drop_the_oldest() {
    let mut s = Settings::default();
    for index in 0..(MODEL_SETTINGS_KEPT + 5) {
        remember_model_settings(&mut s, &format!("m{index}"), None, None, None, None, None);
    }
    assert_eq!(s.model_settings.len(), MODEL_SETTINGS_KEPT);
    assert!(
        model_settings(&s, "m0").is_none(),
        "the oldest model is forgotten"
    );
    assert!(
        model_settings(&s, &format!("m{}", MODEL_SETTINGS_KEPT + 4)).is_some(),
        "the newest model is kept"
    );
}

#[test]
fn a_device_that_is_not_a_device_is_reported() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settings.json");
    std::fs::write(
        &path,
        "{\n  \"model_settings\": [\n    {\"model\": \"m\", \"device\": \"tpu\"}\n  ]\n}\n",
    )
    .unwrap();

    let message = Settings::load(&path).unwrap_err().to_string();
    assert!(
        message.contains("tpu"),
        "the message names what was read: {message}"
    );
    for device in MODEL_DEVICES {
        assert!(
            message.contains(device),
            "the message names the device {device:?}: {message}"
        );
    }
}

#[test]
fn a_count_that_is_not_a_whole_number_of_tokens_is_reported() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settings.json");
    for text in [
        "{\n  \"model_settings\": [\n    {\"model\": \"m\", \"context\": -1}\n  ]\n}\n",
        "{\n  \"model_settings\": [\n    {\"model\": \"m\", \"max_tokens\": 1.5}\n  ]\n}\n",
        "{\n  \"model_settings\": [\n    {\"model\": \"m\", \"context\": \"many\"}\n  ]\n}\n",
        "{\n  \"model_settings\": [\n    {\"model\": \"m\", \"temperature\": \"warm\"}\n  ]\n}\n",
    ] {
        std::fs::write(&path, text).unwrap();
        assert!(
            Settings::load(&path).is_err(),
            "a load setting that is not a number is reported: {text}"
        );
    }
}

#[test]
fn a_budget_of_until_the_context_is_full_is_kept_as_minus_one() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settings.json");
    let mut s = Settings::default();
    remember_model_settings(
        &mut s,
        "m",
        None,
        Some(barracuda::runtime::UNTIL_CONTEXT_FULL),
        None,
        None,
        None,
    );
    s.save(&path).unwrap();

    // The file says what a person would type: -1, as llama.cpp writes it.
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.contains("\"max_tokens\": -1"), "{text}");

    let back = Settings::load(&path).unwrap();
    assert_eq!(
        model_settings(&back, "m")
            .expect("the model is remembered")
            .max_tokens,
        Some(barracuda::runtime::UNTIL_CONTEXT_FULL)
    );
}

#[test]
fn a_budget_that_is_negative_and_not_minus_one_is_reported() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settings.json");
    std::fs::write(
        &path,
        "{\n  \"model_settings\": [\n    {\"model\": \"m\", \"max_tokens\": -2}\n  ]\n}\n",
    )
    .unwrap();
    assert!(Settings::load(&path).is_err());
}

#[test]
fn a_load_setting_that_is_not_a_list_is_reported() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settings.json");
    for text in [
        "{\n  \"model_settings\": 4\n}\n",
        "{\n  \"model_settings\": [\n    4\n  ]\n}\n",
    ] {
        std::fs::write(&path, text).unwrap();
        assert!(
            Settings::load(&path).is_err(),
            "the load settings are a list of models: {text}"
        );
    }
}

// ---------------------------------------------------------------------
// The list of models: what is kept, what is taken out of it.
// ---------------------------------------------------------------------

#[test]
fn a_model_that_was_opened_is_kept_once_and_newest_last() {
    let mut s = Settings::default();
    remember_model(&mut s, "owner/one:one.gguf");
    remember_model(&mut s, "owner/two:two.gguf");
    remember_model(&mut s, "owner/one:one.gguf");

    assert_eq!(
        s.last_models,
        vec![
            "owner/two:two.gguf".to_string(),
            "owner/one:one.gguf".to_string()
        ]
    );
}

#[test]
fn a_model_that_is_taken_out_of_the_list_stays_out_of_it() {
    let mut s = Settings::default();
    remember_model(&mut s, "owner/one:one.gguf");
    remember_model(&mut s, "owner/two:two.gguf");

    forget_model(&mut s, "owner/one:one.gguf");

    assert_eq!(s.last_models, vec!["owner/two:two.gguf".to_string()]);
    assert_eq!(s.hidden_models, vec!["owner/one:one.gguf".to_string()]);
}

#[test]
fn a_model_that_is_taken_out_of_the_list_twice_is_hidden_once() {
    let mut s = Settings::default();
    remember_model(&mut s, "owner/one:one.gguf");

    forget_model(&mut s, "owner/one:one.gguf");
    forget_model(&mut s, "owner/one:one.gguf");

    assert!(s.last_models.is_empty());
    assert_eq!(s.hidden_models, vec!["owner/one:one.gguf".to_string()]);
}

#[test]
fn a_model_that_was_never_in_the_list_can_still_be_taken_out_of_it() {
    // A model of the folder is offered without ever being saved, so taking it
    // out of the list must work on a reference the settings never held.
    let mut s = Settings::default();

    forget_model(&mut s, "G:\\models\\tiny.gguf");

    assert!(s.last_models.is_empty());
    assert_eq!(s.hidden_models, vec!["G:\\models\\tiny.gguf".to_string()]);
}

#[test]
fn a_model_that_is_opened_again_comes_back_to_the_list() {
    let mut s = Settings::default();
    remember_model(&mut s, "owner/one:one.gguf");
    forget_model(&mut s, "owner/one:one.gguf");

    remember_model(&mut s, "owner/one:one.gguf");

    assert_eq!(s.last_models, vec!["owner/one:one.gguf".to_string()]);
    assert!(s.hidden_models.is_empty(), "it is in the list again");
}

#[test]
fn the_lists_of_models_do_not_grow_without_end() {
    let mut s = Settings::default();
    for i in 0..(LAST_MODELS_KEPT + 10) {
        remember_model(&mut s, &format!("owner/m{i}:m{i}.gguf"));
        forget_model(&mut s, &format!("owner/h{i}:h{i}.gguf"));
    }

    assert_eq!(s.last_models.len(), LAST_MODELS_KEPT);
    assert_eq!(s.hidden_models.len(), LAST_MODELS_KEPT);
    assert_eq!(
        s.last_models.last().map(String::as_str),
        Some(
            format!(
                "owner/m{}:m{}.gguf",
                LAST_MODELS_KEPT + 9,
                LAST_MODELS_KEPT + 9
            )
            .as_str()
        ),
        "the newest model is the one that is kept"
    );
}

#[test]
fn the_models_that_were_taken_out_of_the_list_survive_the_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settings.json");
    let mut s = Settings::default();
    remember_model(&mut s, "owner/one:one.gguf");
    forget_model(&mut s, "owner/two:two.gguf");
    s.save(&path).unwrap();

    let back = Settings::load(&path).unwrap();
    assert_eq!(back, s);
    assert_eq!(back.hidden_models, vec!["owner/two:two.gguf".to_string()]);
}

#[test]
fn a_hidden_model_that_is_not_a_string_is_reported() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settings.json");
    for text in [
        "{\n  \"hidden_models\": 4\n}\n",
        "{\n  \"hidden_models\": [\n    4\n  ]\n}\n",
    ] {
        std::fs::write(&path, text).unwrap();
        assert!(
            Settings::load(&path).is_err(),
            "the models taken out of the list are a list of references: {text}"
        );
    }
}

// ---------------------------------------------------------------------
// The endpoint the product listens on.
// ---------------------------------------------------------------------

#[test]
fn the_endpoint_survives_the_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settings.json");
    let s = Settings {
        endpoint: Some("127.0.0.1:8080".to_string()),
        ..Settings::default()
    };
    s.save(&path).unwrap();

    let back = Settings::load(&path).unwrap();
    assert_eq!(back, s);
    assert_eq!(back.endpoint.as_deref(), Some("127.0.0.1:8080"));
}

#[test]
fn no_endpoint_in_the_file_is_no_endpoint() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settings.json");
    std::fs::write(&path, "{\n  \"theme\": \"Dark\"\n}\n").unwrap();

    let back = Settings::load(&path).unwrap();
    assert_eq!(back.endpoint, None);
}

#[test]
fn an_endpoint_that_is_not_a_string_is_reported() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settings.json");
    std::fs::write(&path, "{\n  \"endpoint\": 8080\n}\n").unwrap();

    assert!(Settings::load(&path).is_err());
}
