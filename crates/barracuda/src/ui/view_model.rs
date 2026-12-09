//! The egui-free projection of a trace.
//!
//! Everything the interface shows is computed here: the header of a trace,
//! its timeline, its calls and its errors. The egui layer paints what this
//! module produces and decides nothing, so the logic of the interface can be
//! tested without a display and without a card.
//!
//! This module knows nothing about a widget. It must stay that way.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use model::detect::{expert_phrase, Detection, ModelFacts, ModelKind};
use trace::{
    CallTimings, Event, EventKind, Level, SourceKind, StopReason, TraceId, TuneCandidate,
};

use crate::chat::Timings;
use crate::hardware::{DiskInfo, Hardware};
use crate::runtime::{Calibration, SessionReport};

/// The words the window uses for a number that was not measured.
pub const NOT_MEASURED: &str = "not measured";

/// The words the window uses for a fact the model file does not state.
///
/// A fact that is not in the file is not a measurement that was missed: the
/// product says the file does not state it rather than showing a number.
pub const NOT_STATED: &str = "not stated";

/// The state of a trace, as the events of the trace say it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TraceState {
    /// The reference is being resolved.
    Resolving,
    /// The model is being fetched.
    Downloading,
    /// The model is on this machine and nothing was opened: the work of the
    /// trace stopped at the acquisition.
    Downloaded,
    /// The model is being opened and built.
    Loading,
    /// The engine is ready and the trace can be called.
    Ready,
    /// The model of the trace left memory: the session ended and the trace
    /// stays, so its log can still be read.
    Unloaded,
    /// The trace holds a refusal or a failure.
    Failed,
}

impl TraceState {
    /// The name of the state, as the side list shows it.
    pub fn label(self) -> &'static str {
        match self {
            TraceState::Resolving => "Resolving",
            TraceState::Downloading => "Downloading",
            TraceState::Downloaded => "Downloaded",
            TraceState::Loading => "Loading",
            TraceState::Ready => "Ready",
            TraceState::Unloaded => "Unloaded",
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
    /// The rate is `None` when it was not measured: a call that produced no
    /// token, or that is not finished, has no rate. It is never a zero that
    /// pretends to be a measurement.
    pub tokens_per_second: Option<f64>,
    /// Whether the call finished.
    pub finished: bool,
    /// The reason the call failed, verbatim, when it failed.
    pub error: Option<String>,
    /// The measurements of the call: the prefill and the decode, apart.
    ///
    /// The measurements are there when the call was measured. A call that was
    /// not measured carries none, and the interface shows nothing.
    pub timings: Option<CallTimings>,
    /// Why the call ended, when it ended and said so.
    pub stop: Option<StopReason>,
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
///
/// The elapsed time of the header is the span the trace holds. A caller that
/// wants the live value of a running trace uses [`detail_at`].
pub fn detail(events: &[Event]) -> TraceDetail {
    detail_at(events, frozen_now(events))
}

/// The detail of a trace, at the moment the window is at.
///
/// The elapsed time of a trace that is still running counts to that moment,
/// so a long phase ticks instead of standing still.
pub fn detail_at(events: &[Event], now: SystemTime) -> TraceDetail {
    TraceDetail {
        header: header_at(events, now),
        timeline: events.iter().map(timeline_row).collect(),
        calls: call_ids(events)
            .into_iter()
            .map(|call_id| call_summary(events, call_id))
            .collect(),
        errors: errors(events),
    }
}

/// The header of a trace, at the moment the window is at.
///
/// The header is the part of the detail that changes while a trace runs, so
/// the window refreshes it every frame.
pub fn header_at(events: &[Event], now: SystemTime) -> Vec<(String, String)> {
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

    // What kind of model the detector found. It is here and not in the
    // architecture row, because a model says what it is in more than one way:
    // a mixture of experts and a dense model can share an architecture string.
    if let Some(kind) = first_string(events, |kind| match kind {
        EventKind::ModelDetected { model_kind, .. } => Some(model_kind.clone()),
        _ => None,
    }) {
        header.push(("Model kind".to_string(), kind));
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

    if let Some(elapsed) = elapsed(events, now) {
        header.push(("Elapsed".to_string(), elapsed));
    }

    header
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
        EventKind::AcquisitionFinished {
            path,
            bytes,
            transferred,
            digest_checked,
        } => {
            // A file that was already here is not a download, and the line
            // says so: the product never claims a transfer it did not make.
            let mut line = if *transferred {
                format!("downloaded {bytes} bytes to {path}")
            } else {
                format!("the model was already on this machine: {path} ({bytes} bytes)")
            };
            if *digest_checked {
                line.push_str(", digest checked");
            }
            line.push_str("; the model can be loaded now");
            line
        }
        EventKind::OpenStarted { path } => format!("opening {path}"),
        EventKind::ModelDetected {
            architecture,
            model_kind,
            can_run,
            reason,
        } => {
            let arch = architecture.as_deref().unwrap_or("unknown architecture");
            let mut line = format!("detected {arch}: {model_kind}");
            if !can_run {
                line.push_str("; this build cannot run it");
            }
            // The reason is a paragraph — every component this build does not
            // run, every block that is short of what it runs — so it is in the
            // log, which scrolls, and not in the stats, which is a table.
            if let Some(reason) = reason {
                line.push_str(&format!(": {reason}"));
            }
            line
        }
        EventKind::OpenRefused { reason } => format!("refused: {reason}"),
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
        EventKind::CallPrompted {
            call_id,
            prompt_tokens,
        } => format!("call {call_id} read the prompt: {prompt_tokens} tokens"),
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
            stop,
        } => format!(
            "call {call_id} finished: {tokens} tokens in {elapsed_ms} ms at {}, {}",
            rate_text(*tokens_per_second),
            stop_phrase(*stop)
        ),
        EventKind::CallTimed { call_id, timings } => format!(
            "call {call_id} measured: prefill {} tokens in {:.1} ms, decode {} tokens in {:.1} ms",
            timings.prompt_tokens, timings.prefill_ms, timings.decode_tokens, timings.decode_ms
        ),
        EventKind::CallFailed { call_id, reason } => format!("call {call_id} failed: {reason}"),
        EventKind::SessionUnloaded {
            path,
            device_bytes,
        } => {
            let mut text = "the model was unloaded".to_string();
            if let Some(path) = path {
                text.push_str(&format!(": {path}"));
            }
            if let Some(bytes) = device_bytes {
                text.push_str(&format!("; {bytes} bytes left the device"));
            }
            text
        }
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
            EventKind::AcquisitionFinished { .. } => state = TraceState::Downloaded,
            EventKind::OpenStarted { .. } => state = TraceState::Loading,
            EventKind::EngineReady { .. } => state = TraceState::Ready,
            EventKind::SessionUnloaded { .. } => state = TraceState::Unloaded,
            EventKind::ResolveRefused { .. }
            | EventKind::OpenRefused { .. }
            | EventKind::CallFailed { .. } => state = TraceState::Failed,
            _ => {}
        }
    }
    state
}

/// The moment a trace is at, when it is not running.
///
/// A trace that is not running is at the moment of its last event: its
/// elapsed time is the span it really took.
fn frozen_now(events: &[Event]) -> SystemTime {
    events
        .last()
        .map(|event| event.at)
        .unwrap_or(SystemTime::UNIX_EPOCH)
}

/// How long the trace ran.
///
/// A trace that is still running counts to the moment the window is at, so a
/// long phase ticks instead of standing still. A trace that has finished
/// keeps the span it really took, and a trace that has no events has no
/// elapsed time at all: it is not zero, it is nothing.
pub fn elapsed(events: &[Event], now: SystemTime) -> Option<String> {
    let first = events.first()?.at;
    let last = events.last()?.at;
    let end = if is_running(events) { now } else { last };
    let span = end.duration_since(first).ok()?;
    let millis = span.as_millis();
    if millis < 1000 {
        Some(format!("{millis} ms"))
    } else {
        Some(format!("{:.3} s", span.as_secs_f64()))
    }
}

/// Whether the trace is still running.
///
/// A trace that has not reached a terminal state is running, and so is a
/// trace whose call has started and has not finished.
fn is_running(events: &[Event]) -> bool {
    if !matches!(
        state_of(events),
        TraceState::Ready | TraceState::Failed | TraceState::Unloaded
    ) {
        return true;
    }
    call_ids(events).iter().any(|call_id| {
        let started = events.iter().any(|event| {
            matches!(&event.kind, EventKind::CallStarted { call_id: id, .. } if id == call_id)
        });
        let ended = events.iter().any(|event| {
            matches!(&event.kind, EventKind::CallFinished { call_id: id, .. } | EventKind::CallFailed { call_id: id, .. } if id == call_id)
        });
        started && !ended
    })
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
    let mut tokens_per_second: Option<f64> = None;
    let mut finished = false;
    let mut error = None;
    let mut timings = None;
    let mut stop = None;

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
                stop: reason,
            } if *id == call_id => {
                tokens = *count;
                elapsed_ms = *elapsed;
                tokens_per_second = *measured;
                stop = Some(*reason);
                finished = true;
            }
            EventKind::CallFailed {
                call_id: id,
                reason,
            } if *id == call_id => error = Some(reason.clone()),
            EventKind::CallTimed {
                call_id: id,
                timings: measured,
            } if *id == call_id => timings = Some(*measured),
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
        timings,
        stop,
    }
}

/// Every refusal and every failure, verbatim, in the order they happened.
fn errors(events: &[Event]) -> Vec<String> {
    events
        .iter()
        .filter_map(|event| match &event.kind {
            EventKind::ResolveRefused { reason } => Some(reason.clone()),
            EventKind::OpenRefused { reason } => Some(reason.clone()),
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
        | EventKind::CallPrompted { call_id, .. }
        | EventKind::Token { call_id, .. }
        | EventKind::CallFinished { call_id, .. }
        | EventKind::CallTimed { call_id, .. }
        | EventKind::CallFailed { call_id, .. } => Some(*call_id),
        _ => None,
    }
}

/// The first value of a kind in the events, when there is one.
fn first_string(events: &[Event], pick: impl Fn(&EventKind) -> Option<String>) -> Option<String> {
    events.iter().find_map(|event| pick(&event.kind))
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

/// The facts of the session itself, as the window shows them.
///
/// Every number is a measurement the product took. A fact that was not
/// measured reads "not measured": it is never a zero pretending to be one.
pub fn session_rows(report: &SessionReport) -> Vec<(String, String)> {
    let mut rows: Vec<(String, String)> = Vec::new();
    rows.push(("Model".to_string(), report.model_id()));
    rows.push((
        "State".to_string(),
        if report.ready {
            "Ready".to_string()
        } else if report.failure.is_some() {
            "Failed".to_string()
        } else if report.acquired {
            // The model is on this machine and nothing was opened: the work of
            // this session stopped at the acquisition, so it is not a load
            // that is still running.
            "Downloaded".to_string()
        } else {
            "Loading".to_string()
        },
    ));
    rows.push((
        "Backend".to_string(),
        report
            .backend
            .clone()
            .unwrap_or_else(|| NOT_MEASURED.to_string()),
    ));
    rows.push((
        "Architecture".to_string(),
        report
            .architecture
            .clone()
            .unwrap_or_else(|| NOT_MEASURED.to_string()),
    ));
    rows.push((
        "Quantisation".to_string(),
        report
            .quantisation
            .clone()
            .unwrap_or_else(|| NOT_MEASURED.to_string()),
    ));
    rows.push((
        "Context".to_string(),
        report
            .context
            .map(|context| context.to_string())
            .unwrap_or_else(|| NOT_MEASURED.to_string()),
    ));
    rows.push((
        "Device bytes".to_string(),
        report
            .device_bytes
            .map(|bytes| bytes.to_string())
            .unwrap_or_else(|| NOT_MEASURED.to_string()),
    ));
    rows.push(("Calls".to_string(), report.calls.to_string()));
    rows.push((
        "Prompt tokens".to_string(),
        report.prompt_tokens.to_string(),
    ));
    rows.push((
        "Generated tokens".to_string(),
        report.generated_tokens.to_string(),
    ));
    rows
}

/// The facts the detector found in the model file, as the window shows them.
///
/// Every value is one the detector read from the file. A fact the file does
/// not state reads "not stated": the product never shows a number it did not
/// read, and never a zero in its place.
pub fn detection_rows(detection: &Detection) -> Vec<(String, String)> {
    let facts = &detection.facts;
    let mut rows: Vec<(String, String)> = Vec::new();
    rows.push((
        "Architecture".to_string(),
        detection
            .architecture
            .clone()
            .unwrap_or_else(|| NOT_STATED.to_string()),
    ));
    rows.push(("Kind".to_string(), detection.kind.phrase()));
    rows.push(("Layers".to_string(), stated(facts.layer_count)));
    rows.push((
        "Heads".to_string(),
        heads_text(facts.head_count, facts.head_count_kv),
    ));
    rows.push(("Key length".to_string(), stated(facts.key_length)));
    rows.push(("Vocabulary".to_string(), stated(facts.vocab_size)));
    // A model with no experts has no expert row at all: an absence is not a
    // zero that the reader has to interpret.
    if let Some(experts) = expert_text(&detection.kind) {
        rows.push(("Experts".to_string(), experts));
    }
    rows.push((
        "Weight quantisation".to_string(),
        quantisation_text(facts),
    ));
    rows.push((
        "Support".to_string(),
        match detection.refusal_reason() {
            Some(_) => support_line(detection),
            None => "this build runs it".to_string(),
        },
    ));
    rows
}

/// The support of a model this build cannot run, in one line.
///
/// The reason the detector writes names every component this build does not
/// run, and every block that is short of what it runs: it is a paragraph, and
/// a paragraph in a table of facts pushes the rest of the facts and the log off
/// the screen. The stats carry the count and the whole reason stays where a
/// paragraph belongs — in the log line of the detection.
fn support_line(detection: &Detection) -> String {
    let components = detection.unsupported_components.len();
    if components == 0 {
        return "this build does not run it; the log says why".to_string();
    }
    let names = components.min(3);
    let plural = if components == 1 { "component" } else { "components" };
    let mut line = format!(
        "this build does not run it: {components} {plural} ({}",
        detection.unsupported_components[..names]
            .iter()
            .map(|component| component.role.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    );
    if components > names {
        line.push_str(&format!(" and {} more", components - names));
    }
    line.push_str("); the log says why");
    line
}

/// A count the file states, or the words that say it does not.
fn stated(value: Option<u32>) -> String {
    match value {
        Some(value) => value.to_string(),
        None => NOT_STATED.to_string(),
    }
}

/// The head counts, as one line.
fn heads_text(head_count: Option<u32>, head_count_kv: Option<u32>) -> String {
    match (head_count, head_count_kv) {
        (Some(heads), Some(kv)) => format!("{heads} ({kv} key-value)"),
        (Some(heads), None) => heads.to_string(),
        (None, Some(kv)) => format!("{kv} key-value"),
        (None, None) => NOT_STATED.to_string(),
    }
}

/// The expert layout of a model that has one.
fn expert_text(kind: &ModelKind) -> Option<String> {
    match kind {
        ModelKind::MixtureOfExperts {
            expert_count,
            experts_used,
        } => Some(expert_phrase(*expert_count, *experts_used)),
        ModelKind::Hybrid {
            experts: Some(counts),
            ..
        } => Some(expert_phrase(counts.expert_count, counts.experts_used)),
        _ => None,
    }
}

/// The quantisation that covers most of the weights, and how much of them.
fn quantisation_text(facts: &ModelFacts) -> String {
    match (
        facts.dominant_quantisation.as_deref(),
        facts.dominant_quantisation_share,
    ) {
        (Some(name), Some(share)) => {
            format!("{name}, {:.1}% of the weights", share * 100.0)
        }
        (Some(name), None) => name.to_string(),
        (None, _) => NOT_STATED.to_string(),
    }
}

/// The facts of a session, in the groups the window shows them in.
///
/// The groups are the session itself, the measurements of the last call and
/// the decision of the tuner. A group that has nothing to say is not there: a
/// session that has run no call has no last call, and a session that was not
/// tuned has no decision.
///
/// The groups are named, so a window can lay them out side by side without
/// ever putting two rows with the same name next to each other — the session
/// and the last call both have a "Prompt tokens".
pub fn session_groups(report: &SessionReport) -> Vec<(&'static str, Vec<(String, String)>)> {
    let mut groups: Vec<(&'static str, Vec<(String, String)>)> = Vec::new();
    groups.push(("Session", session_rows(report)));
    if let Some(detection) = &report.detection {
        groups.push(("Detected", detection_rows(detection)));
    }
    if let Some(call) = report.last_call {
        let mut rows = call_measurements(&Timings::measured(&call));
        // Why the call ended is a fact of the call, not of the model: a reply
        // that was cut off must say so where the measurements are shown.
        if let Some(stop) = report.last_stop {
            rows.push(("Ended".to_string(), stop_phrase(stop).to_string()));
        }
        groups.push(("Last call", rows));
    }
    if let Some(calibration) = &report.calibration {
        groups.push(("Tuner", calibration_rows(calibration)));
    }
    groups
}

/// The measurements of a call, as the window shows them.
///
/// A number that was not measured reads "not measured": it is never a zero
/// pretending to be one.
pub fn call_measurements(timings: &Timings) -> Vec<(String, String)> {
    vec![
        (
            "Prompt tokens".to_string(),
            count(timings.prompt_tokens),
        ),
        ("Prefill".to_string(), millis(timings.prefill_ms)),
        (
            "Prefill rate".to_string(),
            rate_text(timings.prefill_tokens_per_second),
        ),
        (
            "Decode tokens".to_string(),
            count(timings.completion_tokens),
        ),
        ("Decode".to_string(), millis(timings.decode_ms)),
        (
            "Decode rate".to_string(),
            rate_text(timings.decode_tokens_per_second),
        ),
        ("Total".to_string(), millis(timings.total_ms)),
    ]
}

/// Why a call ended, as a sentence the log and the facts can show.
///
/// A reply that was cut off must never read like a whole one, so the reason is
/// a phrase and not a word the reader has to know.
pub fn stop_phrase(stop: StopReason) -> &'static str {
    match stop {
        StopReason::EndOfText => "the model ended the reply",
        StopReason::Length => "cut off at the limit of the turn",
        StopReason::Stopped => "stopped by the user",
    }
}

/// The decision of the tuner, as the window shows it.
pub fn calibration_rows(calibration: &Calibration) -> Vec<(String, String)> {
    vec![
        (
            "Configuration".to_string(),
            calibration.chosen.clone(),
        ),
        (
            "Calibration rate".to_string(),
            rate_text(calibration.tokens_per_second),
        ),
        (
            "Calibration reason".to_string(),
            calibration.reason.clone(),
        ),
    ]
}

/// The numbers of a reply, as the window shows them under the message.
///
/// A number that was not measured is not in the line at all: the line holds
/// what was measured and nothing else.
pub fn reply_measurements(timings: &Timings) -> Vec<String> {
    let mut parts: Vec<String> = Vec::new();
    if let Some(tokens) = timings.completion_tokens {
        parts.push(format!("{tokens} tokens"));
    }
    if let Some(rate) = timings.decode_tokens_per_second {
        parts.push(format!("{rate:.1} tok/s"));
    }
    if let Some(prefill) = timings.prefill_ms {
        parts.push(format!("prefill {prefill:.1} ms"));
    }
    if let Some(prompt) = timings.prompt_tokens {
        parts.push(format!("{prompt} prompt tokens"));
    }
    parts
}

/// A count that was measured.
fn count(value: Option<u32>) -> String {
    match value {
        Some(value) => value.to_string(),
        None => NOT_MEASURED.to_string(),
    }
}

/// A duration that was measured.
fn millis(value: Option<f64>) -> String {
    match value {
        Some(value) => format!("{value:.1} ms"),
        None => NOT_MEASURED.to_string(),
    }
}

/// A rate that was measured.
fn rate_text(value: Option<f64>) -> String {
    match value {
        Some(value) => format!("{value:.2} tok/s"),
        None => NOT_MEASURED.to_string(),
    }
}

/// A call that is running right now.
///
/// The numbers are the ones the product has: the tokens of the prompt, when
/// the call was one the window started and the runtime counted them; the
/// tokens the model has produced since; and the moment the call began. A
/// number nobody measured is `None`, never a zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LiveCall {
    /// The tokens of the prompt, when they were counted.
    pub prompt_tokens: Option<u32>,
    /// The tokens the model has produced so far.
    pub tokens: u32,
    /// The moment the call started.
    pub started: SystemTime,
}

/// The facts of the call that is running, as the window shows them while it
/// runs.
///
/// The rate is the tokens produced divided by the time since the call started.
/// A call that has produced no token yet has no rate, and says so rather than
/// showing a zero that looks like a measurement. So does a call whose prompt
/// was never counted.
pub fn live_rows(live: &LiveCall, now: SystemTime) -> Vec<(String, String)> {
    let span = now.duration_since(live.started).ok();
    let rate = match span {
        Some(span) if live.tokens > 0 && !span.is_zero() => {
            Some(live.tokens as f64 / span.as_secs_f64())
        }
        _ => None,
    };
    vec![
        (
            "Prompt tokens".to_string(),
            count(live.prompt_tokens),
        ),
        (
            "Generated tokens".to_string(),
            live.tokens.to_string(),
        ),
        ("Elapsed".to_string(), span_text(span)),
        ("Tokens per second".to_string(), rate_text(rate)),
    ]
}

/// The call of a trace that is running right now, as the events of the trace
/// say it.
///
/// This is how a call the window did not start — one the endpoint of the
/// product serves for another client — is watched: the trace carries the
/// moment the call started and every token it produced. The events of a call
/// do not say how many tokens its prompt had, so that number is `None` until
/// the call is measured.
pub fn running_call(events: &[Event]) -> Option<LiveCall> {
    // The newest call is looked at first, and a call that has ended is passed
    // over: what the reader watches is the call that is producing tokens now.
    call_ids(events)
        .into_iter()
        .rev()
        .find_map(|call_id| running_call_of(events, call_id))
}

/// One call of a trace, when it has started and has not ended.
fn running_call_of(events: &[Event], call_id: u64) -> Option<LiveCall> {
    let mut started = None;
    let mut ended = false;
    let mut tokens = 0u32;
    let mut prompt_tokens = None;
    for event in events {
        match &event.kind {
            EventKind::CallStarted {
                call_id: id, ..
            } if *id == call_id => started = Some(event.at),
            EventKind::CallPrompted {
                call_id: id,
                prompt_tokens: counted,
            } if *id == call_id => prompt_tokens = Some(*counted),
            EventKind::Token { call_id: id, .. } if *id == call_id => {
                tokens = tokens.saturating_add(1);
            }
            EventKind::CallFinished { call_id: id, .. }
            | EventKind::CallFailed { call_id: id, .. }
                if *id == call_id =>
            {
                ended = true;
            }
            _ => {}
        }
    }
    if ended {
        return None;
    }
    Some(LiveCall {
        prompt_tokens,
        tokens,
        started: started?,
    })
}

/// A span that was measured, in the units that read best.
fn span_text(span: Option<Duration>) -> String {
    match span {
        Some(span) if span.as_millis() < 1000 => format!("{} ms", span.as_millis()),
        Some(span) => format!("{:.3} s", span.as_secs_f64()),
        None => NOT_MEASURED.to_string(),
    }
}

/// The resources of the machine, as the window shows them.
///
/// Every kind is a row of its own, so a reader can tell what is used where: the
/// memory of each card, the memory of the system, and the disk the model was
/// read from. A kind that was not measured says so; it is never a zero.
pub fn resource_rows(
    hardware: Option<&Hardware>,
    disk: Option<&DiskInfo>,
) -> Vec<(String, String)> {
    let mut rows: Vec<(String, String)> = Vec::new();
    match hardware {
        Some(hardware) => {
            let several = hardware.gpus.len() > 1;
            for gpu in &hardware.gpus {
                let label = if several {
                    format!("GPU {} memory", gpu.index)
                } else {
                    "GPU memory".to_string()
                };
                rows.push((label, used_text(gpu.free_vram_bytes, gpu.total_vram_bytes)));
            }
            if hardware.gpus.is_empty() {
                rows.push(("GPU memory".to_string(), NOT_MEASURED.to_string()));
            }
            rows.push((
                "System memory".to_string(),
                used_text(hardware.host.free_ram_bytes, hardware.host.total_ram_bytes),
            ));
        }
        None => {
            rows.push(("GPU memory".to_string(), NOT_MEASURED.to_string()));
            rows.push(("System memory".to_string(), NOT_MEASURED.to_string()));
        }
    }
    rows.push((
        "Disk".to_string(),
        match disk {
            Some(disk) => used_text(Some(disk.free_bytes), Some(disk.total_bytes)),
            None => NOT_MEASURED.to_string(),
        },
    ));
    rows
}

/// How much of a resource is used, of how much there is.
fn used_text(free: Option<u64>, total: Option<u64>) -> String {
    match (free, total) {
        (Some(free), Some(total)) => format!(
            "{} of {} used",
            gibibytes(total.saturating_sub(free)),
            gibibytes(total)
        ),
        _ => NOT_MEASURED.to_string(),
    }
}

/// A number of bytes in GiB, to two decimals.
fn gibibytes(bytes: u64) -> String {
    format!("{:.2} GiB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
}

/// A long text, shortened in the middle.
///
/// A path that is too long for its place is cut in the middle, so that the
/// file name and the directory it is in both stay readable.
pub fn shorten(text: &str, max: usize) -> String {
    let count = text.chars().count();
    if count <= max || max < 5 {
        return text.to_string();
    }
    let keep = (max - 1) / 2;
    let head: String = text.chars().take(keep).collect();
    let tail: String = text.chars().skip(count.saturating_sub(keep)).collect();
    format!("{head}…{tail}")
}
