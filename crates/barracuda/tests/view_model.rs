//! The view model is the projection of a trace, and it is checked without a
//! display: nothing here needs a card, a window or a widget.

use barracuda::ui::view_model::*;
use trace::{Event, EventKind, Level};

fn ev(seq: u64, kind: EventKind) -> Event {
    Event { seq, at: std::time::UNIX_EPOCH, level: Level::Info, kind }
}

#[test]
fn a_failed_call_is_shown_with_its_reason_verbatim() {
    let d = detail(&[
        ev(1, EventKind::CallFailed { call_id: 3, reason: "out of memory".into() }),
    ]);
    assert_eq!(d.errors, vec!["out of memory".to_string()]);
}

#[test]
fn the_tokens_of_a_call_are_joined_in_order() {
    let d = detail(&[
        ev(1, EventKind::CallStarted { call_id: 3, prompt: "hi".into(), params: "greedy".into() }),
        ev(2, EventKind::Token { call_id: 3, index: 0, token_id: 1, text: "a".into() }),
        ev(3, EventKind::Token { call_id: 3, index: 1, token_id: 2, text: "b".into() }),
        ev(4, EventKind::CallFinished { call_id: 3, tokens: 2, elapsed_ms: 100, tokens_per_second: Some(20.0) }),
    ]);
    assert_eq!(d.calls.len(), 1);
    assert_eq!(d.calls[0].output, "ab");
    assert_eq!(d.calls[0].tokens, 2);
    assert_eq!(d.calls[0].tokens_per_second, Some(20.0));
}

#[test]
fn the_summary_counts_the_calls_and_the_dropped_events() {
    let s = summarise(trace::TraceId(1), &[
        ev(1, EventKind::CallStarted { call_id: 1, prompt: "a".into(), params: "greedy".into() }),
        ev(2, EventKind::CallFinished { call_id: 1, tokens: 1, elapsed_ms: 10, tokens_per_second: Some(100.0) }),
    ], 0);
    assert_eq!(s.calls, 1);
    assert_eq!(s.events, 2);
    assert_eq!(s.dropped, 0);
}

#[test]
fn the_description_of_a_tuning_event_names_the_winner() {
    let text = describe(&EventKind::TuneSelected {
        candidates: vec![trace::TuneCandidate { name: "cuda ctx=2048".into(),
            tokens_per_second: Some(10.44), fits: true, chosen: true }],
        chosen: "cuda ctx=2048".into(),
        reason: "fastest measured".into(),
    });
    assert!(text.contains("cuda ctx=2048"));
    assert!(text.contains("10.44"));
}

#[test]
fn the_view_model_does_not_mention_egui() {
    let source = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/ui/view_model.rs")
    ).expect("the view model is readable");
    assert!(
        !source.contains("egui::") && !source.contains("use egui"),
        "the view model must stay egui-free: it is unit tested without a display"
    );
}

#[test]
fn the_title_of_a_trace_is_its_reference() {
    let s = summarise(trace::TraceId(7), &[
        ev(1, EventKind::TraceStarted { model_ref: "owner/name:file.gguf".into() }),
    ], 0);
    assert_eq!(s.title, "owner/name:file.gguf");
    assert_eq!(s.id, trace::TraceId(7));
}

#[test]
fn a_trace_without_a_reference_is_titled_after_its_id() {
    let s = summarise(trace::TraceId(7), &[], 0);
    assert_eq!(s.title, "trace 7");
    assert_eq!(s.events, 0);
    assert_eq!(s.calls, 0);
}

#[test]
fn the_state_follows_the_steps_of_the_trace() {
    let state = |events: &[Event]| summarise(trace::TraceId(1), events, 0).state;
    assert_eq!(state(&[]), TraceState::Resolving);
    assert_eq!(
        state(&[ev(1, EventKind::ResolveStarted { model_ref: "x".into() })]),
        TraceState::Resolving
    );
    assert_eq!(
        state(&[ev(1, EventKind::DownloadStarted { url: "u".into(), total_bytes: None })]),
        TraceState::Downloading
    );
    assert_eq!(
        state(&[ev(1, EventKind::OpenStarted { path: "p".into() })]),
        TraceState::Loading
    );
    assert_eq!(
        state(&[ev(1, EventKind::EngineReady { ctx: 2048, device_bytes: 1 })]),
        TraceState::Ready
    );
    assert_eq!(
        state(&[ev(1, EventKind::ResolveRefused { reason: "no".into() })]),
        TraceState::Failed
    );
    assert_eq!(
        state(&[ev(1, EventKind::CallFailed { call_id: 1, reason: "no".into() })]),
        TraceState::Failed
    );
}

#[test]
fn the_header_holds_only_the_facts_the_trace_has() {
    let d = detail(&[
        ev(1, EventKind::TraceStarted { model_ref: "owner/name:file.gguf".into() }),
        ev(2, EventKind::OpenStarted { path: "C:\\models\\f.gguf".into() }),
        ev(3, EventKind::OpenFinished {
            arch: "qwen3".into(),
            layers: 28,
            quantisation: "Q4_K".into(),
            bytes: 367_804_096,
        }),
        ev(4, EventKind::EngineReady { ctx: 2048, device_bytes: 4096 }),
        ev(5, EventKind::TuneSelected {
            candidates: vec![trace::TuneCandidate {
                name: "cuda ctx=2048".into(),
                tokens_per_second: Some(10.44),
                fits: true,
                chosen: true,
            }],
            chosen: "cuda ctx=2048".into(),
            reason: "fastest measured".into(),
        }),
    ]);
    let header = d.header;
    let find = |label: &str| {
        header.iter().find(|(key, _)| key == label).map(|(_, value)| value.clone())
    };
    assert_eq!(find("Reference").as_deref(), Some("owner/name:file.gguf"));
    assert_eq!(find("Path").as_deref(), Some("C:\\models\\f.gguf"));
    assert_eq!(find("Architecture").as_deref(), Some("qwen3"));
    assert_eq!(find("Context").as_deref(), Some("2048"));
    assert_eq!(find("Device bytes").as_deref(), Some("4096"));
    assert_eq!(find("Configuration").as_deref(), Some("cuda ctx=2048"));
    assert_eq!(find("State").as_deref(), Some("Ready"));
    assert_eq!(find("Elapsed").as_deref(), Some("0 ms"));
}

#[test]
fn the_elapsed_time_is_measured_from_the_first_event_to_the_last() {
    let at = std::time::UNIX_EPOCH + std::time::Duration::from_millis(1500);
    let mut events = vec![ev(1, EventKind::TraceStarted { model_ref: "x".into() })];
    events[0].at = std::time::UNIX_EPOCH;
    events.push(ev(2, EventKind::Note { text: "later".into() }));
    events[1].at = at;
    let d = detail(&events);
    let elapsed = d.header.iter().find(|(key, _)| key == "Elapsed").map(|(_, v)| v.clone());
    assert_eq!(elapsed.as_deref(), Some("1.500 s"));
}

#[test]
fn the_header_of_an_empty_trace_holds_only_the_state() {
    let d = detail(&[]);
    assert_eq!(d.header.len(), 1);
    assert_eq!(d.header[0].0, "State");
    assert!(d.timeline.is_empty());
    assert!(d.calls.is_empty());
    assert!(d.errors.is_empty());
}

#[test]
fn the_calls_are_in_the_order_they_started() {
    let d = detail(&[
        ev(1, EventKind::CallStarted { call_id: 7, prompt: "b".into(), params: "greedy".into() }),
        ev(2, EventKind::CallStarted { call_id: 2, prompt: "a".into(), params: "greedy".into() }),
        ev(3, EventKind::CallFinished { call_id: 7, tokens: 1, elapsed_ms: 1, tokens_per_second: Some(1.0) }),
        ev(4, EventKind::CallFinished { call_id: 2, tokens: 1, elapsed_ms: 1, tokens_per_second: Some(1.0) }),
    ]);
    assert_eq!(d.calls.len(), 2);
    assert_eq!(d.calls[0].call_id, 7);
    assert_eq!(d.calls[1].call_id, 2);
}

#[test]
fn a_call_that_did_not_finish_claims_no_rate() {
    let d = detail(&[
        ev(1, EventKind::CallStarted { call_id: 1, prompt: "hi".into(), params: "greedy".into() }),
        ev(2, EventKind::CallFailed { call_id: 1, reason: "out of memory".into() }),
    ]);
    assert_eq!(d.calls.len(), 1);
    assert!(!d.calls[0].finished);
    assert_eq!(d.calls[0].tokens_per_second, None);
    assert_eq!(d.calls[0].error.as_deref(), Some("out of memory"));
    assert_eq!(d.errors, vec!["out of memory".to_string()]);
}

#[test]
fn a_call_that_was_not_measured_claims_no_rate() {
    let d = detail(&[
        ev(1, EventKind::CallStarted { call_id: 1, prompt: "hi".into(), params: "greedy".into() }),
        ev(2, EventKind::CallFinished {
            call_id: 1,
            tokens: 0,
            elapsed_ms: 0,
            tokens_per_second: None,
        }),
    ]);
    assert_eq!(d.calls.len(), 1);
    assert!(d.calls[0].finished);
    assert_eq!(
        d.calls[0].tokens_per_second, None,
        "a call that produced no token has no rate: never a zero"
    );
}

#[test]
fn a_refusal_and_a_failure_are_both_errors() {
    let d = detail(&[
        ev(1, EventKind::ResolveRefused { reason: "the repository is ambiguous".into() }),
        ev(2, EventKind::CallFailed { call_id: 1, reason: "out of memory".into() }),
    ]);
    assert_eq!(
        d.errors,
        vec![
            "the repository is ambiguous".to_string(),
            "out of memory".to_string()
        ]
    );
}

#[test]
fn the_timeline_holds_one_row_per_event() {
    let d = detail(&[
        ev(1, EventKind::TraceStarted { model_ref: "x".into() }),
        ev(2, EventKind::Note { text: "hello".into() }),
    ]);
    assert_eq!(d.timeline.len(), 2);
    assert_eq!(d.timeline[0].seq, 1);
    assert_eq!(d.timeline[1].seq, 2);
    assert_eq!(d.timeline[1].text, "hello");
    assert_eq!(d.timeline[1].time, "00:00:00");
}

#[test]
fn a_description_never_invents_a_value_that_is_not_there() {
    let text = describe(&EventKind::DownloadStarted { url: "u".into(), total_bytes: None });
    assert!(text.contains("u"));
    assert!(!text.contains("bytes"), "the total is not there: {text}");
    let text = describe(&EventKind::DownloadStarted { url: "u".into(), total_bytes: Some(10) });
    assert!(text.contains("10 bytes"));
}

#[test]
fn a_description_never_claims_a_digest_that_was_not_checked() {
    let text = describe(&EventKind::DownloadFinished {
        path: "p".into(),
        bytes: 1,
        digest_checked: false,
    });
    assert!(!text.contains("digest"), "the digest was not checked: {text}");
    let text = describe(&EventKind::DownloadFinished {
        path: "p".into(),
        bytes: 1,
        digest_checked: true,
    });
    assert!(text.contains("digest checked"));
}

#[test]
fn a_candidate_that_was_not_measured_has_no_rate() {
    let text = describe(&EventKind::TuneSelected {
        candidates: vec![trace::TuneCandidate {
            name: "cpu ctx=512".into(),
            tokens_per_second: None,
            fits: true,
            chosen: false,
        }],
        chosen: "cpu ctx=512".into(),
        reason: "the only one that fits".into(),
    });
    assert!(text.contains("not measured"), "{text}");
    assert!(!text.contains("tok/s"), "no rate was measured: {text}");
}

/// An event at a moment of its own.
fn at(seq: u64, kind: EventKind, seconds: u64) -> Event {
    Event {
        seq,
        at: std::time::UNIX_EPOCH + std::time::Duration::from_secs(seconds),
        level: Level::Info,
        kind,
    }
}

/// A moment, `seconds` after the epoch.
fn moment(seconds: u64) -> std::time::SystemTime {
    std::time::UNIX_EPOCH + std::time::Duration::from_secs(seconds)
}

#[test]
fn the_elapsed_time_of_a_running_trace_grows_with_the_moment() {
    // The trace is still resolving: it has not reached a terminal state.
    let events = vec![at(
        1,
        EventKind::ResolveStarted {
            model_ref: "x".into(),
        },
        0,
    )];
    let first = elapsed(&events, moment(5)).expect("the elapsed time is there");
    let later = elapsed(&events, moment(9)).expect("the elapsed time is there");
    assert_eq!(first, "5.000 s");
    assert_eq!(later, "9.000 s");
}

#[test]
fn the_elapsed_time_of_a_finished_trace_does_not_move() {
    let events = vec![
        at(
            1,
            EventKind::ResolveStarted {
                model_ref: "x".into(),
            },
            0,
        ),
        at(
            2,
            EventKind::EngineReady {
                ctx: 512,
                device_bytes: 0,
            },
            3,
        ),
    ];
    let first = elapsed(&events, moment(100)).expect("the elapsed time is there");
    let later = elapsed(&events, moment(1000)).expect("the elapsed time is there");
    assert_eq!(first, later, "a finished trace keeps the span it took");
    assert_eq!(first, "3.000 s");
}

#[test]
fn a_trace_with_no_events_has_no_elapsed_time() {
    assert_eq!(elapsed(&[], moment(10)), None);
}

#[test]
fn the_elapsed_time_of_a_call_in_progress_grows() {
    // The trace is ready and a call is running: it is still running.
    let events = vec![
        at(
            1,
            EventKind::ResolveStarted {
                model_ref: "x".into(),
            },
            0,
        ),
        at(
            2,
            EventKind::EngineReady {
                ctx: 512,
                device_bytes: 0,
            },
            1,
        ),
        at(
            3,
            EventKind::CallStarted {
                call_id: 1,
                prompt: "hi".into(),
                params: "greedy".into(),
            },
            2,
        ),
    ];
    let during = elapsed(&events, moment(7)).expect("the elapsed time is there");
    assert_eq!(during, "7.000 s");
}

#[test]
fn the_header_of_a_running_trace_carries_the_live_elapsed_time() {
    let events = vec![at(
        1,
        EventKind::ResolveStarted {
            model_ref: "x".into(),
        },
        0,
    )];
    let header = header_at(&events, moment(4));
    let elapsed = header
        .iter()
        .find(|(label, _)| label == "Elapsed")
        .map(|(_, value)| value.as_str());
    assert_eq!(elapsed, Some("4.000 s"));
}
