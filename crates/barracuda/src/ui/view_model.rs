//! The egui-free projection of a trace.
//!
//! Everything the interface shows is computed here: the header of a trace,
//! its timeline, its calls and its errors. The egui layer paints what this
//! module produces and decides nothing, so the logic of the interface can be
//! tested without a display and without a card.
//!
//! This module knows nothing about a widget. It must stay that way.

use std::time::{SystemTime, UNIX_EPOCH};

use trace::{Event, EventKind, Level, SourceKind, TraceId, TuneCandidate};

/// The state of a trace, as the events of the trace say it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TraceState {
    /// The reference is being resolved.
    Resolving,
    /// The model is being fetched.
    Downloading,
    /// The model is being opened and built.
    Loading,
    /// The engine is ready and the trace can be called.
    Ready,
    /// The trace holds a refusal or a failure.
    Failed,
}

impl TraceState {
    /// The name of the state, as the side list shows it.
    pub fn label(self) -> &'static str {
        match self {
            TraceState::Resolving => "Resolving",
            TraceState::Downloading => "Downloading",
            TraceState::Loading => "Loading",
            TraceState::Ready => "Ready",
            TraceState::Failed => "Failed",
        }
    }
}

/// What the side list shows of one trace.
#[derive(Debug, Clone, PartialEq)]
pub struct TraceSummary {
    /// The id of the trace.
    pub id: TraceId,
    /// The title of the trace: the model reference, or the trace id when the
    /// trace has no reference.
    pub title: String,
    /// The state of the trace.
    pub state: TraceState,
    /// How many calls the trace holds.
    pub calls: usize,
    /// How many events the trace holds.
    pub events: usize,
    /// How many events the trace dropped because its log was full.
    pub dropped: u64,
}

/// One row of the timeline of a trace.
#[derive(Debug, Clone, PartialEq)]
pub struct TimelineRow {
    /// The sequence number of the event.
    pub seq: u64,
    /// The moment the event happened.
    pub at: SystemTime,
    /// The clock time of the event, in UTC.
    pub time: String,
    /// The level of the event.
    pub level: Level,
    /// The description of the event.
    pub text: String,
}

/// One call of a trace.
#[derive(Debug, Clone, PartialEq)]
pub struct CallSummary {
    /// The id of the call.
    pub call_id: u64,
    /// The prompt of the call.
    pub prompt: String,
    /// The sampling parameters of the call.
    pub params: String,
    /// The output of the call: the tokens, joined in order.
    pub output: String,
    /// The number of tokens the call produced.
    pub tokens: u32,
    /// How long the call took, in milliseconds.
    pub elapsed_ms: u64,
    /// The measured rate of the call, in tokens per second.
    ///
    /// The rate is only a measurement when the call finished. When it did
    /// not, the field holds zero and `finished` says so.
    pub tokens_per_second: f64,
    /// Whether the call finished.
    pub finished: bool,
    /// The reason the call failed, verbatim, when it failed.
    pub error: Option<String>,
}

/// What the tab of one trace shows.
#[derive(Debug, Clone, PartialEq)]
pub struct TraceDetail {
    /// The key facts of the trace, as label and value pairs.
    pub header: Vec<(String, String)>,
    /// One row per event, oldest first.
    pub timeline: Vec<TimelineRow>,
    /// One entry per call, in the order the calls started.
    pub calls: Vec<CallSummary>,
    /// Every refusal and every failure, verbatim, in the order they happened.
    pub errors: Vec<String>,
}

/// The summary of a trace.
///
/// The number of dropped events is passed in, because only the registry
/// knows it.
pub fn summarise(id: TraceId, events: &[Event], dropped: u64) -> TraceSummary {
    let title = events
        .iter()
        .find_map(|event| match &event.kind {
            EventKind::TraceStarted { model_ref } => Some(model_ref.clone()),
            _ => None,
        })
        .unwrap_or_else(|| format!("trace {}", id.0));
    TraceSummary {
        id,
        title,
        state: state_of(events),
        calls: call_ids(events).len(),
        events: events.len(),
        dropped,
    }
}

/// The detail of a trace: its header, its timeline, its calls and its errors.
pub fn detail(events: &[Event]) -> TraceDetail {
    TraceDetail {
        header: header(events),
        timeline: events.iter().map(timeline_row).collect(),
        calls: call_ids(events)
            .into_iter()
            .map(|call_id| call_summary(events, call_id))
            .collect(),
        errors: errors(events),
    }
}

/// One human-readable line for one event kind.
///
/// The line never invents a value: a field that is not there is simply not in
/// the line.
pub fn describe(kind: &EventKind) -> String {
    match kind {
        EventKind::TraceStarted { model_ref } => format!("trace started: {model_ref}"),
        EventKind::ResolveStarted { model_ref } => format!("resolving {model_ref}"),
        EventKind::ResolveChosen {
            source,
            file,
            how,
        } => format!(
            "chose {file} from {}: {how}",
            source_label(source)
        ),
        EventKind::ResolveRefused { reason } => format!("refused: {reason}"),
        EventKind::DownloadStarted { url, total_bytes } => {
            let mut line = format!("download started: {url}");
            if let Some(total) = total_bytes {
                line.push_str(&format!(" of {total} bytes"));
            }
            line
        }
        EventKind::DownloadProgress {
            received_bytes,
            total_bytes,
        } => {
            let mut line = format!("downloaded {received_bytes} bytes");
            if let Some(total) = total_bytes {
                line.push_str(&format!(" of {total} bytes"));
            }
            line
        }
        EventKind::DownloadFinished {
            path,
            bytes,
            digest_checked,
        } => {
            let mut line = format!("downloaded {bytes} bytes to {path}");
            // The digest is only claimed when it was checked.
            if *digest_checked {
                line.push_str(", digest checked");
            }
            line
        }
        EventKind::OpenStarted { path } => format!("opening {path}"),
        EventKind::OpenFinished {
            arch,
            layers,
            quantisation,
            bytes,
        } => format!("opened {arch}: {layers} layers, {quantisation}, {bytes} bytes"),
        EventKind::PlanComputed {
            total_bytes,
            fits,
            max_ctx,
        } => {
            let mut line = format!("plan needs {total_bytes} bytes, fits: {fits}");
            if let Some(max) = max_ctx {
                line.push_str(&format!(", largest context that fits: {max}"));
            }
            line
        }
        EventKind::ProbeFinished { summary } => format!("probe: {summary}"),
        EventKind::TuneSelected {
            candidates,
            chosen,
            reason,
        } => tune_line(candidates, chosen, reason),
        EventKind::BackendChosen { backend } => format!("backend: {backend}"),
        EventKind::EngineReady { ctx, device_bytes } => {
            format!("engine ready: context {ctx}, {device_bytes} bytes on the device")
        }
        EventKind::CallStarted {
            call_id,
            prompt,
            params,
        } => format!("call {call_id} started: {prompt} ({params})"),
        EventKind::Token {
            call_id,
            index,
            token_id,
            text,
        } => format!("call {call_id} token {index} ({token_id}): {text}"),
        EventKind::CallFinished {
            call_id,
            tokens,
            elapsed_ms,
            tokens_per_second,
        } => format!(
            "call {call_id} finished: {tokens} tokens in {elapsed_ms} ms at {} tok/s",
            rate(*tokens_per_second)
        ),
        EventKind::CallFailed { call_id, reason } => format!("call {call_id} failed: {reason}"),
        EventKind::Note { text } => text.clone(),
    }
}

/// The state of a trace, as the events of the trace say it.
///
/// The state follows the last step the trace reached. A refusal or a
/// failure makes the trace failed, and a later step does not take that back.
fn state_of(events: &[Event]) -> TraceState {
    let mut state = TraceState::Resolving;
    for event in events {
        match &event.kind {
            EventKind::ResolveStarted { .. } => state = TraceState::Resolving,
            EventKind::DownloadStarted { .. } => state = TraceState::Downloading,
            EventKind::OpenStarted { .. } => state = TraceState::Loading,
            EventKind::EngineReady { .. } => state = TraceState::Ready,
            EventKind::ResolveRefused { .. } | EventKind::CallFailed { .. } => {
                state = TraceState::Failed
            }
            _ => {}
        }
    }
    state
}

/// The key facts of a trace, as label and value pairs.
///
/// Only a fact that the trace actually holds is in the header.
fn header(events: &[Event]) -> Vec<(String, String)> {
    let mut header: Vec<(String, String)> = Vec::new();

    if let Some(reference) = first_string(events, |kind| match kind {
        EventKind::TraceStarted { model_ref } => Some(model_ref.clone()),
        EventKind::ResolveStarted { model_ref } => Some(model_ref.clone()),
        _ => None,
    }) {
        header.push(("Reference".to_string(), reference));
    }

    let path = first_string(events, |kind| match kind {
        EventKind::OpenStarted { path } => Some(path.clone()),
        _ => None,
    })
    .or_else(|| {
        first_string(events, |kind| match kind {
            EventKind::DownloadFinished { path, .. } => Some(path.clone()),
            _ => None,
        })
    });
    if let Some(path) = path {
        header.push(("Path".to_string(), path));
    }

    if let Some(arch) = first_string(events, |kind| match kind {
        EventKind::OpenFinished { arch, .. } => Some(arch.clone()),
        _ => None,
    }) {
        header.push(("Architecture".to_string(), arch));
    }

    if let Some((ctx, device_bytes)) = events.iter().find_map(|event| match &event.kind {
        EventKind::EngineReady { ctx, device_bytes } => Some((*ctx, *device_bytes)),
        _ => None,
    }) {
        header.push(("Context".to_string(), ctx.to_string()));
        header.push(("Device bytes".to_string(), device_bytes.to_string()));
    }

    if let Some(chosen) = first_string(events, |kind| match kind {
        EventKind::TuneSelected { chosen, .. } => Some(chosen.clone()),
        _ => None,
    }) {
        header.push(("Configuration".to_string(), chosen));
    }

    header.push(("State".to_string(), state_of(events).label().to_string()));

    if let Some(elapsed) = elapsed(events) {
        header.push(("Elapsed".to_string(), elapsed));
    }

    header
}

/// One row of the timeline.
fn timeline_row(event: &Event) -> TimelineRow {
    TimelineRow {
        seq: event.seq,
        at: event.at,
        time: clock_time(event.at),
        level: event.level,
        text: describe(&event.kind),
    }
}

/// One call of a trace, gathered from the events that carry its id.
fn call_summary(events: &[Event], call_id: u64) -> CallSummary {
    let mut prompt = String::new();
    let mut params = String::new();
    let mut pieces: Vec<(u32, String)> = Vec::new();
    let mut tokens = 0u32;
    let mut elapsed_ms = 0u64;
    let mut tokens_per_second = 0.0f64;
    let mut finished = false;
    let mut error = None;

    for event in events {
        match &event.kind {
            EventKind::CallStarted {
                call_id: id,
                prompt: text,
                params: sampling,
            } if *id == call_id => {
                prompt = text.clone();
                params = sampling.clone();
            }
            EventKind::Token {
                call_id: id,
                index,
                text,
                ..
            } if *id == call_id => pieces.push((*index, text.clone())),
            EventKind::CallFinished {
                call_id: id,
                tokens: count,
                elapsed_ms: elapsed,
                tokens_per_second: measured,
            } if *id == call_id => {
                tokens = *count;
                elapsed_ms = *elapsed;
                tokens_per_second = *measured;
                finished = true;
            }
            EventKind::CallFailed {
                call_id: id,
                reason,
            } if *id == call_id => error = Some(reason.clone()),
            _ => {}
        }
    }

    pieces.sort_by_key(|(index, _)| *index);
    let output: String = pieces.into_iter().map(|(_, text)| text).collect();

    CallSummary {
        call_id,
        prompt,
        params,
        output,
        tokens,
        elapsed_ms,
        tokens_per_second,
        finished,
        error,
    }
}

/// Every refusal and every failure, verbatim, in the order they happened.
fn errors(events: &[Event]) -> Vec<String> {
    events
        .iter()
        .filter_map(|event| match &event.kind {
            EventKind::ResolveRefused { reason } => Some(reason.clone()),
            EventKind::CallFailed { reason, .. } => Some(reason.clone()),
            _ => None,
        })
        .collect()
}

/// The ids of the calls of a trace, in the order the calls started.
fn call_ids(events: &[Event]) -> Vec<u64> {
    let mut ids: Vec<u64> = Vec::new();
    for event in events {
        if let Some(call_id) = call_id_of(&event.kind) {
            if !ids.contains(&call_id) {
                ids.push(call_id);
            }
        }
    }
    ids
}

/// The id of the call an event belongs to, when it belongs to one.
fn call_id_of(kind: &EventKind) -> Option<u64> {
    match kind {
        EventKind::CallStarted { call_id, .. }
        | EventKind::Token { call_id, .. }
        | EventKind::CallFinished { call_id, .. }
        | EventKind::CallFailed { call_id, .. } => Some(*call_id),
        _ => None,
    }
}

/// The first value of a kind in the events, when there is one.
fn first_string(events: &[Event], pick: impl Fn(&EventKind) -> Option<String>) -> Option<String> {
    events.iter().find_map(|event| pick(&event.kind))
}

/// How long the trace ran, from its first event to its last one.
fn elapsed(events: &[Event]) -> Option<String> {
    let first = events.first()?.at;
    let last = events.last()?.at;
    let span = last.duration_since(first).ok()?;
    let millis = span.as_millis();
    if millis < 1000 {
        Some(format!("{millis} ms"))
    } else {
        Some(format!("{:.3} s", span.as_secs_f64()))
    }
}

/// The clock time of a moment, in UTC.
fn clock_time(at: SystemTime) -> String {
    let seconds = at
        .duration_since(UNIX_EPOCH)
        .map(|since| since.as_secs())
        .unwrap_or(0);
    let day = seconds % 86_400;
    format!(
        "{:02}:{:02}:{:02}",
        day / 3600,
        (day % 3600) / 60,
        day % 60
    )
}

/// The line of a tuning decision, with the measured rate of every candidate.
fn tune_line(candidates: &[TuneCandidate], chosen: &str, reason: &str) -> String {
    let mut line = format!("chose {chosen}: {reason}");
    for candidate in candidates {
        line.push_str(&format!("; {}", candidate.name));
        match candidate.tokens_per_second {
            Some(measured) => line.push_str(&format!(" at {} tok/s", rate(measured))),
            // A candidate that was not measured has no rate.
            None => line.push_str(" not measured"),
        }
        if candidate.chosen {
            line.push_str(" (chosen)");
        }
        if !candidate.fits {
            line.push_str(" (does not fit)");
        }
    }
    line
}

/// A measured rate, as a number that says it was measured.
fn rate(value: f64) -> String {
    let text = format!("{value}");
    if text.contains('.') || text.contains('e') || text.contains('E') {
        text
    } else {
        // `10` would read back as an integer; `10.0` says it was measured.
        format!("{text}.0")
    }
}

/// The name of a source, as the line of a resolution reads it.
fn source_label(source: &SourceKind) -> &'static str {
    match source {
        SourceKind::LocalPath => "a local path",
        SourceKind::HuggingFaceFile => "a repository file",
        SourceKind::HuggingFaceRepositoryListing => "a repository listing",
        SourceKind::Url => "a URL",
    }
}
