use qwen_sm89_runner::json::{parse, JsonValue};
use trace::{Event, EventKind, Level};

#[test]
fn a_trace_round_trips_through_the_json_module() {
    let events = vec![
        Event { seq: 1, at: std::time::UNIX_EPOCH, level: Level::Info,
                kind: EventKind::TraceStarted { model_ref: "owner/name:file.gguf".into() } },
        Event { seq: 2, at: std::time::UNIX_EPOCH, level: Level::Error,
                kind: EventKind::CallFailed { call_id: 7, reason: "out of memory\n".into() } },
    ];
    let text = trace::to_jsonl(&events);
    for line in text.lines() {
        let v: JsonValue = parse(line).expect("each line is valid JSON");
        assert!(v.get("seq").is_some());
        assert!(v.get("kind").is_some());
    }
}
