//! The registry of traces and the handles that write into them.
//!
//! One mutex guards the whole registry. The lock is never held while a
//! notification is sent, and notifications are hints only: the events
//! themselves live in the authoritative per-trace log, so a subscriber that
//! never reads cannot lose anything and cannot block a producer.

use std::collections::VecDeque;
use std::sync::mpsc::{sync_channel, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex, MutexGuard};

use crate::event::{Event, EventKind, Level, TraceId};
use crate::TRACE_EVENT_CAPACITY;

/// How many notifications a subscriber may fall behind by before the
/// notifications are dropped. The events are never dropped.
const NOTIFICATION_CAPACITY: usize = 64;

/// A hint that the trace has new events from this sequence number. A hint,
/// not a delivery guarantee: the UI re-reads every trace every frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TraceUpdate {
    /// A hint that the trace has new events from this sequence number. A hint,
    /// not a delivery guarantee: the UI re-reads every trace every frame.
    Dirty { id: TraceId, from_seq: u64 },
    Closed { id: TraceId },
}

/// The bounded log of one trace.
#[derive(Debug, Default)]
struct TraceLog {
    /// The retained events, oldest first.
    events: VecDeque<Event>,
    /// How many events were dropped because the log was full.
    dropped: u64,
    /// The sequence number of the last event that was appended.
    last_seq: u64,
}

impl TraceLog {
    fn new() -> Self {
        Self {
            events: VecDeque::new(),
            dropped: 0,
            last_seq: 0,
        }
    }

    /// Append one event and return its sequence number.
    ///
    /// The log is bounded: once it holds `TRACE_EVENT_CAPACITY` events the
    /// oldest one is dropped and the drop counter grows.
    fn push(&mut self, level: Level, kind: EventKind) -> u64 {
        self.last_seq += 1;
        let seq = self.last_seq;
        self.events.push_back(Event {
            seq,
            at: std::time::SystemTime::now(),
            level,
            kind,
        });
        while self.events.len() > TRACE_EVENT_CAPACITY {
            self.events.pop_front();
            self.dropped += 1;
        }
        seq
    }

    /// The events that are strictly newer than `from_seq`.
    fn since(&self, from_seq: u64) -> Vec<Event> {
        self.events
            .iter()
            .filter(|e| e.seq > from_seq)
            .cloned()
            .collect()
    }
}

/// Everything the registry owns.
struct RegistryState {
    /// The traces, oldest first.
    traces: Vec<(TraceId, TraceLog)>,
    /// The id that will be handed to the next trace.
    next_id: u64,
    /// One sender per subscriber.
    subscribers: Vec<SyncSender<TraceUpdate>>,
    /// How many notifications were dropped because a subscriber was too slow.
    dropped_notifications: u64,
}

impl RegistryState {
    fn new() -> Self {
        Self {
            traces: Vec::new(),
            next_id: 0,
            subscribers: Vec::new(),
            dropped_notifications: 0,
        }
    }

    fn trace_mut(&mut self, id: TraceId) -> Option<&mut TraceLog> {
        self.traces
            .iter_mut()
            .find(|(tid, _)| *tid == id)
            .map(|(_, log)| log)
    }

    fn trace(&self, id: TraceId) -> Option<&TraceLog> {
        self.traces
            .iter()
            .find(|(tid, _)| *tid == id)
            .map(|(_, log)| log)
    }
}

/// Lock the registry, taking the poison with it.
///
/// A panic in another thread must not make the whole spine unusable: the
/// registry holds no invariant that a panic could break.
fn lock(state: &Mutex<RegistryState>) -> MutexGuard<'_, RegistryState> {
    match state.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// The registry of every trace in the process.
pub struct TraceRegistry {
    state: Arc<Mutex<RegistryState>>,
}

impl TraceRegistry {
    /// A registry with no traces and no subscribers.
    pub fn new() -> TraceRegistry {
        TraceRegistry {
            state: Arc::new(Mutex::new(RegistryState::new())),
        }
    }

    /// Start a trace for a model reference.
    ///
    /// The trace's first event is always `EventKind::TraceStarted`.
    pub fn start_trace(&self, model_ref: &str) -> TraceHandle {
        let id = {
            let mut state = lock(&self.state);
            state.next_id += 1;
            let id = TraceId(state.next_id);
            state.traces.push((id, TraceLog::new()));
            id
        };
        let handle = TraceHandle {
            id,
            state: Arc::clone(&self.state),
        };
        handle.emit(EventKind::TraceStarted {
            model_ref: model_ref.to_string(),
        });
        handle
    }

    /// The handle of a trace, if the trace is known.
    pub fn handle(&self, id: TraceId) -> Option<TraceHandle> {
        let state = lock(&self.state);
        if state.trace(id).is_some() {
            Some(TraceHandle {
                id,
                state: Arc::clone(&self.state),
            })
        } else {
            None
        }
    }

    /// Every trace, newest first.
    pub fn handles(&self) -> Vec<TraceHandle> {
        let state = lock(&self.state);
        state
            .traces
            .iter()
            .rev()
            .map(|(id, _)| TraceHandle {
                id: *id,
                state: Arc::clone(&self.state),
            })
            .collect()
    }

    /// Removes a trace and everything it holds, and says whether the trace
    /// was there.
    ///
    /// A handle that outlives its trace writes nothing afterwards and never
    /// brings the trace back: the events of a trace that was removed are gone
    /// for good. The ids that were handed out are never handed out again, so a
    /// trace that is removed and one that is new can never be confused.
    ///
    /// The subscribers are told once, after the trace is gone and with the
    /// lock released, exactly as an event is announced.
    pub fn remove(&self, id: TraceId) -> bool {
        let senders = {
            let mut state = lock(&self.state);
            let before = state.traces.len();
            state.traces.retain(|(tid, _)| *tid != id);
            if state.traces.len() == before {
                return false;
            }
            state.subscribers.clone()
        };

        let update = TraceUpdate::Closed { id };
        let mut dropped = 0u64;
        let mut disconnected: Vec<usize> = Vec::new();
        for (index, sender) in senders.iter().enumerate() {
            match sender.try_send(update.clone()) {
                Ok(()) => {}
                Err(TrySendError::Full(_)) => dropped += 1,
                Err(TrySendError::Disconnected(_)) => disconnected.push(index),
            }
        }
        if dropped > 0 || !disconnected.is_empty() {
            let mut state = lock(&self.state);
            state.dropped_notifications += dropped;
            for index in disconnected.into_iter().rev() {
                state.subscribers.remove(index);
            }
        }
        true
    }

    /// The events of a trace that are strictly newer than `from_seq`.
    pub fn events_since(&self, id: TraceId, from_seq: u64) -> Vec<Event> {
        let state = lock(&self.state);
        state
            .trace(id)
            .map(|log| log.since(from_seq))
            .unwrap_or_default()
    }

    /// How many events the trace dropped because its log was full.
    pub fn dropped(&self, id: TraceId) -> u64 {
        let state = lock(&self.state);
        state.trace(id).map(|log| log.dropped).unwrap_or(0)
    }

    /// Subscribe to the trace notifications.
    ///
    /// Every subscriber gets its own receiver and its own bounded channel.
    pub fn subscribe(&self) -> Receiver<TraceUpdate> {
        let (tx, rx) = sync_channel(NOTIFICATION_CAPACITY);
        let mut state = lock(&self.state);
        state.subscribers.push(tx);
        rx
    }

    /// How many notifications were dropped because a subscriber was too slow.
    pub fn dropped_notifications(&self) -> u64 {
        let state = lock(&self.state);
        state.dropped_notifications
    }
}

impl Default for TraceRegistry {
    fn default() -> Self {
        TraceRegistry::new()
    }
}

/// A handle to one trace. Cloning it gives another writer to the same trace.
#[derive(Clone)]
pub struct TraceHandle {
    id: TraceId,
    state: Arc<Mutex<RegistryState>>,
}

impl TraceHandle {
    /// The id of the trace.
    pub fn id(&self) -> TraceId {
        self.id
    }

    /// Append an event at the level its kind implies.
    ///
    /// A refusal and a failed call are errors; everything else is info.
    pub fn emit(&self, kind: EventKind) -> u64 {
        let level = match &kind {
            EventKind::ResolveRefused { .. }
            | EventKind::OpenRefused { .. }
            | EventKind::CallFailed { .. } => Level::Error,
            _ => Level::Info,
        };
        self.emit_at(level, kind)
    }

    /// Append an event at an explicit level and return its sequence number.
    pub fn emit_at(&self, level: Level, kind: EventKind) -> u64 {
        let seq = {
            let mut state = lock(&self.state);
            let Some(log) = state.trace_mut(self.id) else {
                return 0;
            };
            log.push(level, kind)
        };

        // The lock is released before any notification is sent.
        let senders = {
            let state = lock(&self.state);
            state.subscribers.clone()
        };
        let update = TraceUpdate::Dirty {
            id: self.id,
            from_seq: seq.saturating_sub(1),
        };
        let mut dropped = 0u64;
        let mut disconnected: Vec<usize> = Vec::new();
        for (index, sender) in senders.iter().enumerate() {
            match sender.try_send(update.clone()) {
                Ok(()) => {}
                Err(TrySendError::Full(_)) => dropped += 1,
                Err(TrySendError::Disconnected(_)) => disconnected.push(index),
            }
        }
        if dropped > 0 || !disconnected.is_empty() {
            let mut state = lock(&self.state);
            state.dropped_notifications += dropped;
            for index in disconnected.into_iter().rev() {
                state.subscribers.remove(index);
            }
        }
        seq
    }

    /// Every retained event of the trace, oldest first.
    pub fn events(&self) -> Vec<Event> {
        let state = lock(&self.state);
        state
            .trace(self.id)
            .map(|log| log.events.iter().cloned().collect())
            .unwrap_or_default()
    }

    /// The retained events that are strictly newer than `from_seq`.
    pub fn events_since(&self, from_seq: u64) -> Vec<Event> {
        let state = lock(&self.state);
        state
            .trace(self.id)
            .map(|log| log.since(from_seq))
            .unwrap_or_default()
    }

    /// How many events the trace dropped because its log was full.
    pub fn dropped(&self) -> u64 {
        let state = lock(&self.state);
        state.trace(self.id).map(|log| log.dropped).unwrap_or(0)
    }
}
