// The plan's expectations for this file were written as if `start_trace` did
// not put its `TraceStarted` event into the log. The contract in the plan says
// the opposite: `start_trace` "emits EventKind::TraceStarted { model_ref } as
// the first event", and sequence numbers "start at 1 for each trace and are
// dense". The event is therefore counted here: the started event is event 1,
// and every count below includes it. See the corrections table in the plan.

use trace::{EventKind, TraceRegistry};

#[test]
fn sequence_numbers_are_strictly_increasing() {
    let reg = TraceRegistry::new();
    let h = reg.start_trace("owner/name:file.gguf");
    for i in 0..50 {
        h.emit(EventKind::Note { text: format!("n{i}") });
    }
    let events = h.events();
    // The started event plus the fifty notes.
    assert_eq!(events.len(), 51);
    for (i, e) in events.iter().enumerate() {
        assert_eq!(e.seq, i as u64 + 1, "sequence numbers must be dense and increasing");
    }
}

#[test]
fn events_since_returns_only_newer_events() {
    let reg = TraceRegistry::new();
    let h = reg.start_trace("x");
    h.emit(EventKind::Note { text: "a".into() });
    h.emit(EventKind::Note { text: "b".into() });
    // The started event is 1, so the two notes are 2 and 3.
    let later = h.events_since(3);
    assert_eq!(later.len(), 0, "nothing is newer than the last sequence");
    let two = h.events_since(1);
    assert_eq!(two.len(), 2);
    assert_eq!(two[0].seq, 2);
}

#[test]
fn the_log_drops_the_oldest_events_and_counts_them() {
    let reg = TraceRegistry::new();
    let h = reg.start_trace("x");
    for i in 0..(trace::TRACE_EVENT_CAPACITY + 25) {
        h.emit(EventKind::Note { text: format!("n{i}") });
    }
    // The started event is dropped as well, so 26 events leave the log.
    assert_eq!(h.dropped(), 26);
    let events = h.events();
    assert_eq!(events.len(), trace::TRACE_EVENT_CAPACITY);
    assert_eq!(events[0].seq, 27, "the oldest events are the ones dropped");
}

#[test]
fn a_subscriber_that_never_reads_does_not_block_the_producer() {
    let reg = TraceRegistry::new();
    let _rx = reg.subscribe();           // never read from
    let h = reg.start_trace("x");
    for i in 0..5_000 {
        h.emit(EventKind::Note { text: format!("n{i}") });
    }
    // The started event plus the five thousand notes.
    assert_eq!(h.events().len(), 5_001, "no event was lost to a slow reader");
}

#[test]
fn a_trace_started_event_is_the_first_event_of_a_trace() {
    let reg = TraceRegistry::new();
    let h = reg.start_trace("owner/name:file.gguf");
    let events = h.events();
    assert_eq!(events.len(), 1);
    assert!(matches!(events[0].kind, EventKind::TraceStarted { .. }));
    assert_eq!(events[0].seq, 1);
}
