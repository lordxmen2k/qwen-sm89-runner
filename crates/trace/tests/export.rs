use trace::export::{to_jsonl, to_jsonl_line};
use trace::{Event, EventKind, Level, StopReason};

fn ev(seq: u64, kind: EventKind) -> Event {
    Event { seq, at: std::time::UNIX_EPOCH, level: Level::Info, kind }
}

#[test]
fn each_event_is_one_line() {
    let text = to_jsonl(&[
        ev(1, EventKind::Note { text: "a".into() }),
        ev(2, EventKind::Note { text: "b".into() }),
    ]);
    assert_eq!(text.lines().count(), 2);
    for line in text.lines() {
        assert!(line.starts_with('{') && line.ends_with('}'), "bad line: {line}");
    }
}

#[test]
fn a_string_with_a_newline_stays_on_one_line() {
    let line = to_jsonl_line(&ev(1, EventKind::Note { text: "one\ntwo".into() }));
    assert_eq!(line.lines().count(), 1);
    assert!(line.contains("\\n"), "the newline must be escaped: {line}");
}

#[test]
fn quotes_and_backslashes_are_escaped() {
    let line = to_jsonl_line(&ev(1, EventKind::Note { text: "a \"b\" \\ c".into() }));
    assert!(line.contains("\\\""), "the quote must be escaped: {line}");
    assert!(line.contains("\\\\"), "the backslash must be escaped: {line}");
}

#[test]
fn the_level_and_kind_tags_are_stable() {
    assert!(to_jsonl_line(&ev(1, EventKind::TraceStarted { model_ref: "x".into() })).contains("\"trace_started\""));
    assert!(to_jsonl_line(&ev(1, EventKind::Token { call_id: 1, index: 0, token_id: 2, text: "x".into() })).contains("\"token\""));
    assert!(to_jsonl_line(&ev(1, EventKind::CallFailed { call_id: 1, reason: "boom".into() })).contains("\"call_failed\""));
}

// The checks below are the ones the plan describes in prose rather than in a
// test: the key order, the RFC 3339 timestamp, the number format and the
// control-character escape.

#[test]
fn the_keys_are_in_the_fixed_order() {
    let line = to_jsonl_line(&ev(7, EventKind::Note { text: "x".into() }));
    assert!(line.starts_with("{\"seq\":7,\"at\":\""), "bad line: {line}");
    assert!(line.contains("\"level\":\"info\""), "bad line: {line}");
    assert!(line.contains("\"kind\":\"note\""), "bad line: {line}");
    assert!(line.ends_with("\"text\":\"x\"}"), "bad line: {line}");
}

#[test]
fn the_timestamp_is_rfc3339_in_utc() {
    let line = to_jsonl_line(&ev(1, EventKind::Note { text: "x".into() }));
    assert!(line.contains("\"at\":\"1970-01-01T00:00:00Z\""), "bad line: {line}");

    // 2026-12-06T21:59:12Z
    let at = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_796_594_352);
    let line = to_jsonl_line(&Event {
        seq: 1,
        at,
        level: Level::Info,
        kind: EventKind::Note { text: "x".into() },
    });
    assert!(line.contains("\"at\":\"2026-12-06T21:59:12Z\""), "bad line: {line}");
}

#[test]
fn a_whole_number_keeps_its_fractional_part() {
    let line = to_jsonl_line(&ev(1, EventKind::CallFinished {
        call_id: 1,
        tokens: 10,
        elapsed_ms: 1000,
        tokens_per_second: Some(10.0),
        stop: StopReason::EndOfText,
    }));
    assert!(line.contains("\"tokens_per_second\":10.0"), "bad line: {line}");
}

#[test]
fn the_reason_a_call_ended_is_written_as_the_api_names_it() {
    let line = to_jsonl_line(&ev(1, EventKind::CallFinished {
        call_id: 1,
        tokens: 10,
        elapsed_ms: 1000,
        tokens_per_second: Some(10.0),
        stop: StopReason::Length,
    }));
    assert!(line.contains("\"stop\":\"length\""), "bad line: {line}");
    assert_eq!(StopReason::parse("length"), Some(StopReason::Length));
    assert_eq!(StopReason::parse("stop"), Some(StopReason::EndOfText));
    assert_eq!(StopReason::parse("content_filter"), None);
}

#[test]
fn a_control_character_is_escaped_as_unicode() {
    let line = to_jsonl_line(&ev(1, EventKind::Note { text: "\u{1}".into() }));
    assert!(line.contains("\\u0001"), "bad line: {line}");
}

#[test]
fn a_non_ascii_character_stays_raw() {
    let line = to_jsonl_line(&ev(1, EventKind::Note { text: "é".into() }));
    assert!(line.contains("é"), "bad line: {line}");
}
