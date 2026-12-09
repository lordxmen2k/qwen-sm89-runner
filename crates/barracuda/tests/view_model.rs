//! The view model is the projection of a trace, and it is checked without a
//! display: nothing here needs a card, a window or a widget.

use barracuda::ui::view_model::*;
use barracuda::runtime::SessionReport;
use trace::{CallTimings, Event, EventKind, Level, StopReason};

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
        ev(4, EventKind::CallFinished { call_id: 3, tokens: 2, elapsed_ms: 100, tokens_per_second: Some(20.0), stop: StopReason::EndOfText }),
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
        ev(2, EventKind::CallFinished { call_id: 1, tokens: 1, elapsed_ms: 10, tokens_per_second: Some(100.0), stop: StopReason::EndOfText }),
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

// -------------------------------------------------------------------------
// The live line: the numbers of the call that is running right now.
// -------------------------------------------------------------------------

fn value_of(rows: &[(String, String)], label: &str) -> String {
    rows.iter()
        .find(|(name, _)| name == label)
        .map(|(_, value)| value.clone())
        .unwrap_or_else(|| panic!("the rows hold no {label}: {rows:?}"))
}

#[test]
fn a_call_that_is_running_shows_its_numbers_so_far() {
    let started = std::time::UNIX_EPOCH + std::time::Duration::from_secs(100);
    let now = started + std::time::Duration::from_secs(2);
    let live = LiveCall { prompt_tokens: Some(19), tokens: 8, started };

    let rows = live_rows(&live, now);
    assert_eq!(value_of(&rows, "Prompt tokens"), "19");
    assert_eq!(value_of(&rows, "Generated tokens"), "8");
    assert_eq!(value_of(&rows, "Elapsed"), "2.000 s");
    assert_eq!(value_of(&rows, "Tokens per second"), "4.00 tok/s");
}

#[test]
fn a_call_that_has_produced_no_token_yet_claims_no_rate() {
    let started = std::time::UNIX_EPOCH + std::time::Duration::from_secs(100);
    let now = started + std::time::Duration::from_millis(300);
    let live = LiveCall { prompt_tokens: Some(5), tokens: 0, started };

    let rows = live_rows(&live, now);
    assert_eq!(value_of(&rows, "Generated tokens"), "0");
    assert_eq!(value_of(&rows, "Elapsed"), "300 ms");
    assert_eq!(
        value_of(&rows, "Tokens per second"),
        "not measured",
        "no token has been produced, so no rate was measured"
    );
}

#[test]
fn a_call_whose_prompt_was_not_counted_claims_no_prompt_tokens() {
    // A call the endpoint of the product serves is not one the window started,
    // so the window never saw how many tokens its prompt had. That is not a
    // zero: it is a number nobody measured.
    let started = std::time::UNIX_EPOCH + std::time::Duration::from_secs(100);
    let live = LiveCall { prompt_tokens: None, tokens: 3, started };

    let rows = live_rows(&live, started + std::time::Duration::from_secs(1));
    assert_eq!(value_of(&rows, "Prompt tokens"), "not measured");
    assert_eq!(value_of(&rows, "Generated tokens"), "3");
}

// -------------------------------------------------------------------------
// The call of a trace that is running, as the events of the trace say it.
// -------------------------------------------------------------------------

fn ev_at(seq: u64, at: std::time::SystemTime, kind: EventKind) -> Event {
    Event { seq, at, level: Level::Info, kind }
}

fn started_call(call_id: u64) -> EventKind {
    EventKind::CallStarted { call_id, prompt: "hi".into(), params: "greedy".into() }
}

fn token_of(call_id: u64, index: u32) -> EventKind {
    EventKind::Token { call_id, index, token_id: index, text: "a".into() }
}

#[test]
fn a_call_of_a_trace_that_is_running_shows_the_tokens_it_has_produced() {
    let started = std::time::UNIX_EPOCH + std::time::Duration::from_secs(100);
    let later = started + std::time::Duration::from_millis(500);
    let events = [
        ev_at(1, started, started_call(3)),
        ev_at(2, later, token_of(3, 0)),
        ev_at(3, later, token_of(3, 1)),
    ];

    let live = running_call(&events).expect("the call of the trace is running");
    assert_eq!(live.tokens, 2, "two tokens have been produced so far");
    assert_eq!(
        live.started, started,
        "the call started when the trace says it did, not when the window read it"
    );
    assert_eq!(
        live.prompt_tokens, None,
        "the events of a call do not say how many tokens its prompt had"
    );

    let rows = live_rows(&live, started + std::time::Duration::from_secs(2));
    assert_eq!(value_of(&rows, "Prompt tokens"), "not measured");
    assert_eq!(value_of(&rows, "Generated tokens"), "2");
    assert_eq!(value_of(&rows, "Tokens per second"), "1.00 tok/s");
}

#[test]
fn a_call_of_a_trace_that_is_running_reports_the_tokens_of_its_prompt() {
    // The count of the tokens of a prompt is known the moment the prompt has
    // been tokenized, so a reader that watches the trace sees it while the
    // call runs and not only when the call is over.
    let started = std::time::UNIX_EPOCH + std::time::Duration::from_secs(100);
    let events = [
        ev_at(1, started, started_call(3)),
        ev_at(
            2,
            started,
            EventKind::CallPrompted { call_id: 3, prompt_tokens: 18 },
        ),
        ev_at(3, started + std::time::Duration::from_millis(500), token_of(3, 0)),
    ];

    let live = running_call(&events).expect("the call of the trace is running");
    assert_eq!(live.prompt_tokens, Some(18));

    let rows = live_rows(&live, started + std::time::Duration::from_secs(2));
    assert_eq!(value_of(&rows, "Prompt tokens"), "18");
    assert_eq!(value_of(&rows, "Generated tokens"), "1");
}

#[test]
fn a_call_that_has_ended_is_not_running() {
    let at = std::time::UNIX_EPOCH + std::time::Duration::from_secs(100);
    let events = [
        ev_at(1, at, started_call(3)),
        ev_at(2, at, token_of(3, 0)),
        ev_at(
            3,
            at,
            EventKind::CallFinished {
                call_id: 3,
                tokens: 1,
                elapsed_ms: 10,
                tokens_per_second: Some(100.0),
                stop: StopReason::EndOfText,
            },
        ),
    ];
    assert!(running_call(&events).is_none(), "a finished call is not running");
}

#[test]
fn a_call_that_failed_is_not_running() {
    let at = std::time::UNIX_EPOCH + std::time::Duration::from_secs(100);
    let events = [
        ev_at(1, at, started_call(3)),
        ev_at(2, at, EventKind::CallFailed { call_id: 3, reason: "out of memory".into() }),
    ];
    assert!(running_call(&events).is_none(), "a failed call is not running");
}

// -------------------------------------------------------------------------
// The support of a model this build cannot run.
// -------------------------------------------------------------------------

/// A model this build cannot run, with a reason as long as the one the
/// detector writes for a hybrid model of thirty-three unknown components.
fn hybrid_refused_detection() -> model::detect::Detection {
    let components: Vec<model::detect::UnsupportedComponent> = (0..33)
        .map(|index| model::detect::UnsupportedComponent {
            role: format!("component_{index}"),
            blocks: 30,
            example: format!("blk.0.component_{index}.weight"),
        })
        .collect();
    let reason = format!(
        "this is a hybrid model mixing 11 attention layers with 30 ssm layers, and a \
         mixture-of-experts model (256 experts, 8 used per token) with architecture qwen4exp; \
         this build does not run it: {}; 30 blocks are missing the attention tensors attn_norm, \
         attn_q, attn_k, attn_v, attn_output; the architecture qwen4exp rotates its queries and \
         keys with IMROPE, which this build does not implement; it runs models whose blocks use \
         attention plus a dense or a mixture-of-experts feed-forward",
        components
            .iter()
            .map(|c| format!("{} ({} blocks, e.g. {})", c.role, c.blocks, c.example))
            .collect::<Vec<_>>()
            .join(", ")
    );
    model::detect::Detection {
        architecture: Some("qwen4exp".into()),
        kind: model::detect::ModelKind::Hybrid {
            other_block_kind: "ssm".into(),
            attention_blocks: Some(11),
            other_blocks: Some(30),
            experts: Some(model::detect::ExpertCounts {
                expert_count: Some(256),
                experts_used: Some(8),
            }),
        },
        facts: model::detect::ModelFacts {
            layer_count: Some(41),
            ..model::detect::ModelFacts::default()
        },
        support: model::detect::Support::Unsupported { reason },
        unsupported_components: components,
        contradictions: Vec::new(),
        notes: Vec::new(),
    }
}

#[test]
fn the_support_of_a_model_this_build_cannot_run_is_short_in_the_stats() {
    // The stats are a table of facts. A refusal that names every component it
    // does not run is a paragraph, and a paragraph in a table pushes every
    // other fact and the log off the screen.
    let rows = detection_rows(&hybrid_refused_detection());
    let support = value_of(&rows, "Support");
    let length = support.chars().count();
    assert!(
        length <= 120,
        "the support row is {length} characters long: {support}"
    );
    assert!(
        support.contains("33"),
        "the row says how many components this build does not run: {support}"
    );
}

#[test]
fn the_whole_reason_is_in_the_log_line_of_the_detection() {
    // What the stats leave out is not lost: the log line of the detection
    // carries the reason the detector wrote, in full.
    let detection = hybrid_refused_detection();
    let reason = detection
        .refusal_reason()
        .expect("the model is one this build cannot run");

    let line = describe(&EventKind::ModelDetected {
        architecture: detection.architecture.clone(),
        model_kind: detection.kind.phrase(),
        can_run: false,
        reason: Some(reason.clone()),
    });

    assert!(
        line.contains(&reason),
        "the log line holds the whole reason: {line}"
    );
    assert!(line.contains("qwen4exp"), "the architecture is named: {line}");
}

#[test]
fn a_model_this_build_runs_says_so_in_one_line() {
    let mut detection = hybrid_refused_detection();
    detection.support = model::detect::Support::Supported;
    detection.unsupported_components.clear();

    let rows = detection_rows(&detection);
    assert_eq!(value_of(&rows, "Support"), "this build runs it");
}

#[test]
fn a_trace_without_a_call_has_nothing_running() {
    assert!(running_call(&[]).is_none());
    assert!(running_call(&[ev(1, EventKind::TraceStarted { model_ref: "x".into() })]).is_none());
}

#[test]
fn the_call_that_is_running_is_the_one_that_has_not_ended() {
    let at = std::time::UNIX_EPOCH + std::time::Duration::from_secs(100);
    let events = [
        ev_at(1, at, started_call(1)),
        ev_at(
            2,
            at,
            EventKind::CallFinished {
                call_id: 1,
                tokens: 0,
                elapsed_ms: 10,
                tokens_per_second: None,
                stop: StopReason::EndOfText,
            },
        ),
        ev_at(3, at + std::time::Duration::from_secs(1), started_call(2)),
        ev_at(4, at + std::time::Duration::from_secs(1), token_of(2, 0)),
    ];
    let live = running_call(&events).expect("the second call is running");
    assert_eq!(live.tokens, 1);
    assert_eq!(live.started, at + std::time::Duration::from_secs(1));
}

#[test]
fn the_tokens_of_the_call_that_is_running_are_its_own() {
    // The tokens of a call that already ended are never counted again for the
    // call that is running now.
    let at = std::time::UNIX_EPOCH + std::time::Duration::from_secs(100);
    let events = [
        ev_at(1, at, started_call(1)),
        ev_at(2, at, token_of(1, 0)),
        ev_at(3, at, token_of(1, 1)),
        ev_at(
            4,
            at,
            EventKind::CallFinished {
                call_id: 1,
                tokens: 2,
                elapsed_ms: 10,
                tokens_per_second: Some(200.0),
                stop: StopReason::EndOfText,
            },
        ),
        ev_at(5, at + std::time::Duration::from_secs(1), started_call(2)),
        ev_at(6, at + std::time::Duration::from_secs(1), token_of(2, 0)),
    ];
    let live = running_call(&events).expect("the second call is running");
    assert_eq!(live.tokens, 1, "only the tokens of the running call are counted");
}

// -------------------------------------------------------------------------
// The resources of the machine, by kind.
// -------------------------------------------------------------------------

fn gib(value: u64) -> u64 {
    value * 1024 * 1024 * 1024
}

fn one_gpu(free: Option<u64>, total: Option<u64>) -> barracuda::hardware::Hardware {
    barracuda::hardware::Hardware::from_parts(
        vec![barracuda::hardware::GpuInfo {
            index: 0,
            name: "RTX 4070 SUPER".into(),
            compute_capability: Some((8, 9)),
            total_vram_bytes: total,
            free_vram_bytes: free,
        }],
        barracuda::hardware::HostInfo {
            logical_cores: Some(16),
            physical_cores: Some(8),
            total_ram_bytes: Some(gib(32)),
            free_ram_bytes: Some(gib(8)),
        },
    )
}

#[test]
fn the_resources_of_the_machine_are_shown_by_kind() {
    let hardware = one_gpu(Some(gib(2)), Some(gib(12)));
    let disk = barracuda::hardware::DiskInfo { free_bytes: gib(300), total_bytes: gib(1000) };

    let rows = resource_rows(Some(&hardware), Some(&disk));
    assert_eq!(value_of(&rows, "GPU memory"), "10.00 GiB of 12.00 GiB used");
    assert_eq!(value_of(&rows, "System memory"), "24.00 GiB of 32.00 GiB used");
    assert_eq!(value_of(&rows, "Disk"), "700.00 GiB of 1000.00 GiB used");
}

#[test]
fn a_resource_that_was_not_measured_says_so() {
    let hardware = one_gpu(None, Some(gib(12)));
    let rows = resource_rows(Some(&hardware), None);
    assert_eq!(
        value_of(&rows, "GPU memory"),
        "not measured",
        "a card that did not report its free memory has no used memory to show"
    );
    assert_eq!(value_of(&rows, "Disk"), "not measured");
}

#[test]
fn a_machine_that_was_not_probed_has_no_resources_to_show() {
    let rows = resource_rows(None, None);
    assert_eq!(value_of(&rows, "GPU memory"), "not measured");
    assert_eq!(value_of(&rows, "System memory"), "not measured");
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
        ev(3, EventKind::CallFinished { call_id: 7, tokens: 1, elapsed_ms: 1, tokens_per_second: Some(1.0), stop: StopReason::EndOfText }),
        ev(4, EventKind::CallFinished { call_id: 2, tokens: 1, elapsed_ms: 1, tokens_per_second: Some(1.0), stop: StopReason::Length }),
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
            stop: StopReason::Length,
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

/// A session that ran one call, with every fact the product measured.
fn session_with_one_call() -> SessionReport {
    SessionReport {
        id: trace::TraceId(1),
        model_ref: "unsloth/Qwen3-0.6B-GGUF:Qwen3-0.6B-IQ4_XS.gguf".into(),
        path: Some(r"G:\models\Qwen3-0.6B-IQ4_XS.gguf".into()),
        architecture: Some("qwen3".into()),
        quantisation: Some("iq4_xs".into()),
        backend: Some("cuda".into()),
        context: Some(2048),
        max_tokens: None,
        device_bytes: Some(597_422_592),
        ready: true,
        failure: None,
        acquired: false,
        started_at: None,
        ready_at: None,
        calibration: None,
        calls: 1,
        prompt_tokens: 24,
        generated_tokens: 64,
        last_call: Some(CallTimings {
            prompt_tokens: 24,
            prefill_ms: 1768.9,
            prefill_tokens_per_second: Some(13.57),
            decode_tokens: 64,
            decode_ms: 6422.6,
            decode_tokens_per_second: Some(9.96),
            total_ms: 8191.5,
        }),
        last_stop: Some(StopReason::Length),
        engine_failures: 0,
        detection: None,
    }
}

/// A detection of a dense qwen3 model, with one fact the metadata did not
/// carry, so the facts can be checked for a value that is not stated.
fn dense_detection() -> model::detect::Detection {
    model::detect::Detection {
        architecture: Some("qwen3".into()),
        kind: model::detect::ModelKind::Dense,
        facts: model::detect::ModelFacts {
            layer_count: Some(28),
            embedding_length: Some(1024),
            feed_forward_length: Some(3072),
            head_count: Some(16),
            head_count_kv: Some(8),
            key_length: None,
            value_length: None,
            context_length: Some(32_768),
            vocab_size: Some(151_936),
            expert_blocks: None,
            dominant_quantisation: Some("IQ4_XS".into()),
            dominant_quantisation_share: Some(0.97),
            tensor_count: 310,
        },
        support: model::detect::Support::Supported,
        unsupported_components: Vec::new(),
        contradictions: Vec::new(),
        notes: Vec::new(),
    }
}

/// A detection of a model this build cannot run.
fn refused_detection() -> model::detect::Detection {
    model::detect::Detection {
        architecture: Some("qwen3moe".into()),
        kind: model::detect::ModelKind::MixtureOfExperts {
            expert_count: Some(128),
            experts_used: Some(8),
        },
        facts: model::detect::ModelFacts {
            layer_count: Some(48),
            expert_blocks: Some(48),
            ..model::detect::ModelFacts::default()
        },
        support: model::detect::Support::Unsupported {
            reason: "this is a mixture-of-experts model (128 experts, 8 used per token) with \
                     architecture qwen3moe; this build does not run: ssm_conv1d (30 blocks, e.g. \
                     blk.0.ssm_conv1d.weight); it runs models whose blocks are attention plus a \
                     dense or a mixture-of-experts feed-forward"
                .into(),
        },
        unsupported_components: vec![model::detect::UnsupportedComponent {
            role: "ssm_conv1d".into(),
            blocks: 30,
            example: "blk.0.ssm_conv1d.weight".into(),
        }],
        contradictions: Vec::new(),
        notes: Vec::new(),
    }
}

#[test]
fn a_model_this_build_refuses_makes_the_trace_failed_with_the_reason() {
    let reason = "this is a mixture-of-experts model (128 experts, 8 used per token) with \
                  architecture qwen3moe; this build runs dense qwen3 only";
    let events = [
        ev(1, EventKind::OpenStarted { path: "C:\\models\\moe.gguf".into() }),
        ev(2, EventKind::ModelDetected {
            architecture: Some("qwen3moe".into()),
            model_kind: "a mixture-of-experts model (128 experts, 8 used per token)".into(),
            can_run: false,
            reason: Some(reason.into()),
        }),
        ev(3, EventKind::OpenRefused { reason: reason.into() }),
    ];
    assert_eq!(
        summarise(trace::TraceId(1), &events, 0).state,
        TraceState::Failed,
        "a model this build refuses is a failed trace"
    );
    let d = detail(&events);
    assert_eq!(d.errors, vec![reason.to_string()], "the reason is shown verbatim");
    assert_eq!(
        describe(&EventKind::OpenRefused { reason: reason.into() }),
        format!("refused: {reason}")
    );
}

#[test]
fn the_log_says_what_kind_of_model_was_detected() {
    let line = describe(&EventKind::ModelDetected {
        architecture: Some("qwen3".into()),
        model_kind: "a dense model".into(),
        can_run: true,
        reason: None,
    });
    assert!(line.contains("qwen3"), "{line}");
    assert!(line.contains("a dense model"), "{line}");
    assert!(!line.contains("cannot run"), "a model this build runs says so: {line}");

    let refused = describe(&EventKind::ModelDetected {
        architecture: Some("qwen3moe".into()),
        model_kind: "a mixture-of-experts model (128 experts, 8 used per token)".into(),
        can_run: false,
        reason: Some("this build runs dense qwen3 only".into()),
    });
    assert!(refused.contains("mixture-of-experts"), "{refused}");
    assert!(
        refused.contains("cannot run"),
        "a model this build does not run says so: {refused}"
    );

    // An architecture the metadata does not carry is not invented.
    let unknown = describe(&EventKind::ModelDetected {
        architecture: None,
        model_kind: "a model whose kind could not be settled".into(),
        can_run: false,
        reason: None,
    });
    assert!(unknown.contains("unknown architecture"), "{unknown}");
}

#[test]
fn the_header_names_the_kind_of_model_that_was_detected() {
    let d = detail(&[
        ev(1, EventKind::OpenStarted { path: "p".into() }),
        ev(2, EventKind::ModelDetected {
            architecture: Some("qwen3".into()),
            model_kind: "a dense model".into(),
            can_run: true,
            reason: None,
        }),
    ]);
    let kind = d
        .header
        .iter()
        .find(|(label, _)| label == "Model kind")
        .map(|(_, value)| value.as_str());
    assert_eq!(kind, Some("a dense model"));
}

#[test]
fn the_facts_of_a_session_show_what_was_detected() {
    let mut report = session_with_one_call();
    report.detection = Some(dense_detection());
    let groups = session_groups(&report);
    let detected = groups
        .iter()
        .find(|(title, _)| *title == "Detected")
        .expect("the facts of the session show the detection");
    let value = |label: &str| {
        detected
            .1
            .iter()
            .find(|(name, _)| name == label)
            .map(|(_, value)| value.as_str())
    };
    assert_eq!(value("Architecture"), Some("qwen3"));
    assert_eq!(value("Kind"), Some("a dense model"));
    assert_eq!(value("Layers"), Some("28"));
    assert_eq!(value("Vocabulary"), Some("151936"));
    assert_eq!(value("Heads"), Some("16 (8 key-value)"));
    // A fact the metadata does not carry is not a number that was invented.
    assert_eq!(value("Key length"), Some(NOT_STATED));
    // A dense model has no experts, so the row is not there at all.
    assert!(value("Experts").is_none(), "a dense model has no expert row");
}

#[test]
fn the_facts_of_a_session_show_the_experts_and_the_refusal_of_a_model_it_cannot_run() {
    let mut report = session_with_one_call();
    report.ready = false;
    report.detection = Some(refused_detection());
    let groups = session_groups(&report);
    let detected = groups
        .iter()
        .find(|(title, _)| *title == "Detected")
        .expect("the facts of the session show the detection");
    let value = |label: &str| {
        detected
            .1
            .iter()
            .find(|(name, _)| name == label)
            .map(|(_, value)| value.as_str())
    };
    assert_eq!(
        value("Experts"),
        Some("128 experts, 8 used per token"),
        "the expert layout of a mixture-of-experts model is shown"
    );
    // The facts say in one line what this build does not run and where the
    // whole reason is: a paragraph in a table of facts pushed the log off the
    // screen, so the reason belongs to the log line of the detection.
    assert_eq!(
        value("Support"),
        Some("this build does not run it: 1 component (ssm_conv1d); the log says why"),
        "the facts say in one line what this build does not run and where the reason is"
    );
}

#[test]
fn the_facts_of_a_session_are_grouped_and_no_name_stands_beside_itself() {
    let report = session_with_one_call();
    let groups = session_groups(&report);
    let titles: Vec<&str> = groups.iter().map(|(title, _)| *title).collect();
    assert_eq!(titles, vec!["Session", "Last call"]);

    // The session and the last call both have a "Prompt tokens"; the groups
    // keep them apart, so a window can lay them side by side.
    let session = &groups[0].1;
    let last = &groups[1].1;
    assert!(session.iter().any(|(label, _)| label == "Prompt tokens"));
    assert!(last.iter().any(|(label, _)| label == "Prompt tokens"));
    assert!(!last.iter().any(|(label, _)| label == "Model"));
}

#[test]
fn the_last_call_says_why_it_ended() {
    let report = session_with_one_call();
    let groups = session_groups(&report);
    let ended = groups[1]
        .1
        .iter()
        .find(|(label, _)| label == "Ended")
        .map(|(_, value)| value.as_str());
    assert_eq!(ended, Some("cut off at the limit of the turn"));
}

#[test]
fn a_session_that_ran_no_call_has_no_last_call_and_no_reason() {
    let mut report = session_with_one_call();
    report.calls = 0;
    report.last_call = None;
    report.last_stop = None;
    let groups = session_groups(&report);
    let titles: Vec<&str> = groups.iter().map(|(title, _)| *title).collect();
    assert_eq!(titles, vec!["Session"]);
}

#[test]
fn a_fact_that_was_not_measured_is_not_a_zero() {
    let mut report = session_with_one_call();
    report.backend = None;
    report.device_bytes = None;
    let rows = session_rows(&report);
    let backend = rows
        .iter()
        .find(|(label, _)| label == "Backend")
        .map(|(_, value)| value.as_str());
    assert_eq!(backend, Some(NOT_MEASURED));
    let bytes = rows
        .iter()
        .find(|(label, _)| label == "Device bytes")
        .map(|(_, value)| value.as_str());
    assert_eq!(bytes, Some(NOT_MEASURED));
}

#[test]
fn a_session_that_stopped_at_the_acquisition_is_not_still_loading() {
    let state_of = |report: &SessionReport| {
        session_rows(report)
            .iter()
            .find(|(label, _)| label == "State")
            .map(|(_, value)| value.clone())
    };
    let mut report = session_with_one_call();
    report.ready = false;
    report.acquired = false;
    assert_eq!(
        state_of(&report).as_deref(),
        Some("Loading"),
        "a session that has not opened its model is still loading"
    );
    report.acquired = true;
    assert_eq!(
        state_of(&report).as_deref(),
        Some("Downloaded"),
        "a download that is over must not read as a load that is running"
    );
    report.failure = Some("the transfer was refused".to_string());
    assert_eq!(
        state_of(&report).as_deref(),
        Some("Failed"),
        "a failure is a failure whatever else the session did"
    );
}

#[test]
fn a_reply_the_model_ended_is_not_reported_as_cut_off() {
    assert_eq!(stop_phrase(StopReason::EndOfText), "the model ended the reply");
    assert_eq!(stop_phrase(StopReason::Length), "cut off at the limit of the turn");
    assert_eq!(stop_phrase(StopReason::Stopped), "stopped by the user");
}

#[test]
fn a_trace_whose_model_was_unloaded_is_not_ready_any_more() {
    let state = |events: &[Event]| summarise(trace::TraceId(1), events, 0).state;
    assert_eq!(
        state(&[ev(1, EventKind::EngineReady { ctx: 2048, device_bytes: 4096 })]),
        TraceState::Ready
    );
    assert_eq!(
        state(&[
            ev(1, EventKind::EngineReady { ctx: 2048, device_bytes: 4096 }),
            ev(
                2,
                EventKind::SessionUnloaded {
                    path: Some("C:\\models\\f.gguf".into()),
                    device_bytes: Some(4096),
                }
            ),
        ]),
        TraceState::Unloaded,
        "a model that left memory is not a model that is ready"
    );
}

#[test]
fn the_line_of_an_unload_says_what_left_the_device() {
    let text = describe(&EventKind::SessionUnloaded {
        path: Some("C:\\models\\f.gguf".into()),
        device_bytes: Some(4096),
    });
    assert!(text.contains("unloaded"), "{text}");
    assert!(text.contains("4096"), "{text}");
    assert!(text.contains("f.gguf"), "{text}");
    let text = describe(&EventKind::SessionUnloaded {
        path: None,
        device_bytes: None,
    });
    assert!(text.contains("unloaded"), "{text}");
    assert!(
        !text.contains("bytes"),
        "a session that held nothing on a device claims no bytes: {text}"
    );
}

#[test]
fn a_trace_that_stopped_at_the_acquisition_is_downloaded() {
    let state = |events: &[Event]| summarise(trace::TraceId(1), events, 0).state;
    assert_eq!(
        state(&[ev(1, EventKind::DownloadStarted { url: "u".into(), total_bytes: None })]),
        TraceState::Downloading,
        "a transfer that is running is a download in progress"
    );
    assert_eq!(
        state(&[ev(
            1,
            EventKind::AcquisitionFinished {
                path: "p".into(),
                bytes: 1,
                transferred: true,
                digest_checked: false,
            }
        )]),
        TraceState::Downloaded,
        "the model is on this machine and nothing was opened"
    );
    assert_eq!(TraceState::Downloaded.label(), "Downloaded");
}

#[test]
fn the_line_of_an_acquisition_never_claims_a_transfer_that_did_not_happen() {
    let text = describe(&EventKind::AcquisitionFinished {
        path: "C:\\models\\f.gguf".into(),
        bytes: 10,
        transferred: true,
        digest_checked: false,
    });
    assert!(text.contains("C:\\models\\f.gguf"), "{text}");
    assert!(text.contains("loaded"), "the line says the model can be loaded: {text}");

    let text = describe(&EventKind::AcquisitionFinished {
        path: "C:\\models\\f.gguf".into(),
        bytes: 10,
        transferred: false,
        digest_checked: false,
    });
    assert!(
        text.contains("already on this machine"),
        "the line says the file was here: {text}"
    );
    assert!(
        !text.contains("downloaded"),
        "nothing was downloaded, so the line must not say so: {text}"
    );
    assert!(text.contains("loaded"), "the line says the model can be loaded: {text}");
}

#[test]
fn the_line_of_an_acquisition_never_claims_a_digest_that_was_not_checked() {
    let text = describe(&EventKind::AcquisitionFinished {
        path: "p".into(),
        bytes: 1,
        transferred: true,
        digest_checked: false,
    });
    assert!(!text.contains("digest"), "the digest was not checked: {text}");
    let text = describe(&EventKind::AcquisitionFinished {
        path: "p".into(),
        bytes: 1,
        transferred: true,
        digest_checked: true,
    });
    assert!(text.contains("digest"), "the digest was checked: {text}");
}