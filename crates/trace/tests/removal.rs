// Removing a trace is how a session leaves the window: the row, the tab and
// the events of the session go away together. What the registry promises
// afterwards is written here, so nothing that reads the registry can be
// surprised by a trace that is gone.

use trace::{EventKind, TraceRegistry, TraceUpdate};

#[test]
fn a_removed_trace_is_forgotten() {
    let reg = TraceRegistry::new();
    let kept = reg.start_trace("kept");
    let gone = reg.start_trace("gone");
    gone.emit(EventKind::Note { text: "a".into() });

    assert!(reg.remove(gone.id()), "the trace was there, so it is removed");

    assert!(reg.handle(gone.id()).is_none(), "a removed trace has no handle");
    assert!(
        reg.events_since(gone.id(), 0).is_empty(),
        "a removed trace has no events"
    );
    assert_eq!(reg.dropped(gone.id()), 0, "a removed trace dropped nothing");
    let ids: Vec<_> = reg.handles().iter().map(|handle| handle.id()).collect();
    assert_eq!(ids, vec![kept.id()], "only the trace that stayed is listed");
    assert_eq!(kept.events().len(), 1, "the trace that stayed is untouched");
}

#[test]
fn removing_a_trace_that_is_not_there_says_so_and_changes_nothing() {
    let reg = TraceRegistry::new();
    let kept = reg.start_trace("kept");
    let stranger = reg.start_trace("stranger");
    assert!(reg.remove(stranger.id()));

    assert!(
        !reg.remove(stranger.id()),
        "a trace that is already gone cannot be removed again"
    );
    assert!(
        !reg.remove(trace::TraceId(9_999)),
        "an id that was never handed out is not a trace"
    );
    assert_eq!(reg.handles().len(), 1, "the trace that stayed is still there");
    assert_eq!(kept.events().len(), 1);
}

#[test]
fn a_subscriber_is_told_that_a_trace_was_closed() {
    let reg = TraceRegistry::new();
    let updates = reg.subscribe();
    let handle = reg.start_trace("x");

    assert!(reg.remove(handle.id()));

    // The subscriber was told about the events of the trace first: the
    // notifications are a stream, and a close comes after what the trace did.
    let mut seen = Vec::new();
    loop {
        match updates.try_recv() {
            Ok(TraceUpdate::Closed { id }) => {
                assert_eq!(id, handle.id());
                break;
            }
            Ok(update) => seen.push(update),
            Err(e) => panic!("the close never came, after {seen:?}: {e}"),
        }
    }
    assert!(
        seen.iter()
            .all(|update| matches!(update, TraceUpdate::Dirty { id, .. } if *id == handle.id())),
        "everything before the close belongs to the trace that was removed: {seen:?}"
    );
}

#[test]
fn a_handle_that_outlives_its_trace_writes_nothing() {
    let reg = TraceRegistry::new();
    let kept = reg.start_trace("kept");
    let gone = reg.start_trace("gone");

    assert!(reg.remove(gone.id()));
    // The worker of a session may still hold the handle while it stops. What
    // it writes then goes nowhere, and it never brings the trace back.
    let seq = gone.emit(EventKind::Note { text: "late".into() });
    assert_eq!(seq, 0, "an event of a removed trace has no sequence number");
    assert!(gone.events().is_empty());
    assert!(reg.handle(gone.id()).is_none(), "the trace does not come back");

    kept.emit(EventKind::Note { text: "still here".into() });
    assert_eq!(kept.events().len(), 2, "the trace that stayed still takes events");
    assert_eq!(reg.handles().len(), 1);
}

#[test]
fn the_ids_that_are_handed_out_after_a_removal_are_still_new() {
    let reg = TraceRegistry::new();
    let first = reg.start_trace("first");
    let second = reg.start_trace("second");
    assert!(reg.remove(second.id()));

    let third = reg.start_trace("third");
    assert!(third.id() > first.id(), "an id is never handed out twice");
    assert_ne!(third.id(), second.id());
    assert_eq!(third.events().len(), 1, "the new trace starts with its own event");
}
