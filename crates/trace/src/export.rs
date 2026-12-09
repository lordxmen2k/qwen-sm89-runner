//! The JSON Lines export of a trace.
//!
//! One event is one line, and one line is one JSON object. The keys are
//! written in a fixed order — `seq`, `at`, `level`, `kind`, then the fields of
//! the variant — so two exports of the same trace are byte identical and a
//! diff of two trace files is readable.
//!
//! The timestamp is RFC 3339 in UTC with second precision. It is computed by
//! hand from the Unix epoch: the spine has no dependency on a date crate.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::event::{Event, EventKind, Level, SourceKind, TuneCandidate};

/// The whole trace as JSON Lines. Every line, including the last, ends with
/// a newline.
pub fn to_jsonl(events: &[Event]) -> String {
    let mut out = String::new();
    for event in events {
        out.push_str(&to_jsonl_line(event));
        out.push('\n');
    }
    out
}

/// One event as one JSON object, without a trailing newline.
pub fn to_jsonl_line(event: &Event) -> String {
    let mut out = String::new();
    out.push('{');
    out.push_str("\"seq\":");
    out.push_str(&event.seq.to_string());
    out.push_str(",\"at\":");
    push_string(&mut out, &rfc3339_utc(event.at));
    out.push_str(",\"level\":");
    push_string(&mut out, level_tag(event.level));
    out.push_str(",\"kind\":");
    push_string(&mut out, kind_tag(&event.kind));
    write_fields(&mut out, &event.kind);
    out.push('}');
    out
}

/// The tag of a severity.
fn level_tag(level: Level) -> &'static str {
    match level {
        Level::Debug => "debug",
        Level::Info => "info",
        Level::Warn => "warn",
        Level::Error => "error",
    }
}

/// The tag of an event kind.
///
/// The match is exhaustive on purpose: a new variant without a tag breaks the
/// build, so the tag set can never drift away from the event set.
fn kind_tag(kind: &EventKind) -> &'static str {
    match kind {
        EventKind::TraceStarted { .. } => "trace_started",
        EventKind::ResolveStarted { .. } => "resolve_started",
        EventKind::ResolveChosen { .. } => "resolve_chosen",
        EventKind::ResolveRefused { .. } => "resolve_refused",
        EventKind::DownloadStarted { .. } => "download_started",
        EventKind::DownloadProgress { .. } => "download_progress",
        EventKind::DownloadFinished { .. } => "download_finished",
        EventKind::AcquisitionFinished { .. } => "acquisition_finished",
        EventKind::OpenStarted { .. } => "open_started",
        EventKind::ModelDetected { .. } => "model_detected",
        EventKind::OpenRefused { .. } => "open_refused",
        EventKind::OpenFinished { .. } => "open_finished",
        EventKind::PlanComputed { .. } => "plan_computed",
        EventKind::ProbeFinished { .. } => "probe_finished",
        EventKind::TuneSelected { .. } => "tune_selected",
        EventKind::BackendChosen { .. } => "backend_chosen",
        EventKind::EngineReady { .. } => "engine_ready",
        EventKind::CallStarted { .. } => "call_started",
        EventKind::CallPrompted { .. } => "call_prompted",
        EventKind::Token { .. } => "token",
        EventKind::CallFinished { .. } => "call_finished",
        EventKind::CallTimed { .. } => "call_timed",
        EventKind::CallFailed { .. } => "call_failed",
        EventKind::SessionUnloaded { .. } => "session_unloaded",
        EventKind::Note { .. } => "note",
    }
}

/// The tag of a source.
fn source_tag(source: &SourceKind) -> &'static str {
    match source {
        SourceKind::LocalPath => "local_path",
        SourceKind::HuggingFaceFile => "hugging_face_file",
        SourceKind::HuggingFaceRepositoryListing => "hugging_face_repository_listing",
        SourceKind::Url => "url",
    }
}

/// The fields of the variant, in the order the variant declares them.
fn write_fields(out: &mut String, kind: &EventKind) {
    match kind {
        EventKind::TraceStarted { model_ref } => field_string(out, "model_ref", model_ref),
        EventKind::ResolveStarted { model_ref } => field_string(out, "model_ref", model_ref),
        EventKind::ResolveChosen {
            source,
            file,
            how,
        } => {
            field_string(out, "source", source_tag(source));
            field_string(out, "file", file);
            field_string(out, "how", how);
        }
        EventKind::ResolveRefused { reason } => field_string(out, "reason", reason),
        EventKind::DownloadStarted { url, total_bytes } => {
            field_string(out, "url", url);
            field_opt_u64(out, "total_bytes", *total_bytes);
        }
        EventKind::DownloadProgress {
            received_bytes,
            total_bytes,
        } => {
            field_u64(out, "received_bytes", *received_bytes);
            field_opt_u64(out, "total_bytes", *total_bytes);
        }
        EventKind::DownloadFinished {
            path,
            bytes,
            digest_checked,
        } => {
            field_string(out, "path", path);
            field_u64(out, "bytes", *bytes);
            field_bool(out, "digest_checked", *digest_checked);
        }
        EventKind::AcquisitionFinished {
            path,
            bytes,
            transferred,
            digest_checked,
        } => {
            field_string(out, "path", path);
            field_u64(out, "bytes", *bytes);
            field_bool(out, "transferred", *transferred);
            field_bool(out, "digest_checked", *digest_checked);
        }
        EventKind::OpenStarted { path } => field_string(out, "path", path),
        EventKind::ModelDetected {
            architecture,
            model_kind,
            can_run,
            reason,
        } => {
            field_opt_string(out, "architecture", architecture.as_deref());
            field_string(out, "model_kind", model_kind);
            field_bool(out, "can_run", *can_run);
            field_opt_string(out, "reason", reason.as_deref());
        }
        EventKind::OpenRefused { reason } => field_string(out, "reason", reason),
        EventKind::OpenFinished {
            arch,
            layers,
            quantisation,
            bytes,
        } => {
            field_string(out, "arch", arch);
            field_u32(out, "layers", *layers);
            field_string(out, "quantisation", quantisation);
            field_u64(out, "bytes", *bytes);
        }
        EventKind::PlanComputed {
            total_bytes,
            fits,
            max_ctx,
        } => {
            field_u64(out, "total_bytes", *total_bytes);
            field_bool(out, "fits", *fits);
            field_opt_usize(out, "max_ctx", *max_ctx);
        }
        EventKind::ProbeFinished { summary } => field_string(out, "summary", summary),
        EventKind::TuneSelected {
            candidates,
            chosen,
            reason,
        } => {
            write_candidates(out, candidates);
            field_string(out, "chosen", chosen);
            field_string(out, "reason", reason);
        }
        EventKind::BackendChosen { backend } => field_string(out, "backend", backend),
        EventKind::EngineReady {
            ctx,
            device_bytes,
        } => {
            field_usize(out, "ctx", *ctx);
            field_u64(out, "device_bytes", *device_bytes);
        }
        EventKind::CallStarted {
            call_id,
            prompt,
            params,
        } => {
            field_u64(out, "call_id", *call_id);
            field_string(out, "prompt", prompt);
            field_string(out, "params", params);
        }
        EventKind::CallPrompted {
            call_id,
            prompt_tokens,
        } => {
            field_u64(out, "call_id", *call_id);
            field_u32(out, "prompt_tokens", *prompt_tokens);
        }
        EventKind::Token {
            call_id,
            index,
            token_id,
            text,
        } => {
            field_u64(out, "call_id", *call_id);
            field_u32(out, "index", *index);
            field_u32(out, "token_id", *token_id);
            field_string(out, "text", text);
        }
        EventKind::CallFinished {
            call_id,
            tokens,
            elapsed_ms,
            tokens_per_second,
            stop,
        } => {
            field_u64(out, "call_id", *call_id);
            field_u32(out, "tokens", *tokens);
            field_u64(out, "elapsed_ms", *elapsed_ms);
            field_opt_f64(out, "tokens_per_second", *tokens_per_second);
            field_string(out, "stop", stop.as_str());
        }
        EventKind::CallTimed { call_id, timings } => {
            field_u64(out, "call_id", *call_id);
            field_u32(out, "prompt_tokens", timings.prompt_tokens);
            field_f64(out, "prefill_ms", timings.prefill_ms);
            field_opt_f64(
                out,
                "prefill_tokens_per_second",
                timings.prefill_tokens_per_second,
            );
            field_u32(out, "decode_tokens", timings.decode_tokens);
            field_f64(out, "decode_ms", timings.decode_ms);
            field_opt_f64(
                out,
                "decode_tokens_per_second",
                timings.decode_tokens_per_second,
            );
            field_f64(out, "total_ms", timings.total_ms);
        }
        EventKind::CallFailed { call_id, reason } => {
            field_u64(out, "call_id", *call_id);
            field_string(out, "reason", reason);
        }
        EventKind::SessionUnloaded {
            path,
            device_bytes,
        } => {
            field_opt_string(out, "path", path.as_deref());
            field_opt_u64(out, "device_bytes", *device_bytes);
        }
        EventKind::Note { text } => field_string(out, "text", text),
    }
}

/// The candidates of a tuning decision, as an array of objects.
fn write_candidates(out: &mut String, candidates: &[TuneCandidate]) {
    out.push_str(",\"candidates\":[");
    for (index, candidate) in candidates.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push('{');
        out.push_str("\"name\":");
        push_string(out, &candidate.name);
        out.push_str(",\"tokens_per_second\":");
        match candidate.tokens_per_second {
            Some(value) => push_f64(out, value),
            None => out.push_str("null"),
        }
        out.push_str(",\"fits\":");
        out.push_str(if candidate.fits { "true" } else { "false" });
        out.push_str(",\"chosen\":");
        out.push_str(if candidate.chosen { "true" } else { "false" });
        out.push('}');
    }
    out.push(']');
}

fn field_string(out: &mut String, key: &str, value: &str) {
    out.push(',');
    push_string(out, key);
    out.push(':');
    push_string(out, value);
}

/// A string that may not be there.
fn field_opt_string(out: &mut String, key: &str, value: Option<&str>) {
    out.push(',');
    push_string(out, key);
    out.push(':');
    match value {
        Some(value) => push_string(out, value),
        None => out.push_str("null"),
    }
}

fn field_u64(out: &mut String, key: &str, value: u64) {
    out.push(',');
    push_string(out, key);
    out.push(':');
    out.push_str(&value.to_string());
}

fn field_u32(out: &mut String, key: &str, value: u32) {
    out.push(',');
    push_string(out, key);
    out.push(':');
    out.push_str(&value.to_string());
}

fn field_usize(out: &mut String, key: &str, value: usize) {
    out.push(',');
    push_string(out, key);
    out.push(':');
    out.push_str(&value.to_string());
}

fn field_bool(out: &mut String, key: &str, value: bool) {
    out.push(',');
    push_string(out, key);
    out.push(':');
    out.push_str(if value { "true" } else { "false" });
}

fn field_f64(out: &mut String, key: &str, value: f64) {
    out.push(',');
    push_string(out, key);
    out.push(':');
    push_f64(out, value);
}

fn field_opt_u64(out: &mut String, key: &str, value: Option<u64>) {
    out.push(',');
    push_string(out, key);
    out.push(':');
    match value {
        Some(value) => out.push_str(&value.to_string()),
        None => out.push_str("null"),
    }
}

/// A number that may not have been measured.
fn field_opt_f64(out: &mut String, key: &str, value: Option<f64>) {
    out.push(',');
    push_string(out, key);
    out.push(':');
    match value {
        Some(value) => push_f64(out, value),
        None => out.push_str("null"),
    }
}

fn field_opt_usize(out: &mut String, key: &str, value: Option<usize>) {
    out.push(',');
    push_string(out, key);
    out.push(':');
    match value {
        Some(value) => out.push_str(&value.to_string()),
        None => out.push_str("null"),
    }
}

/// A JSON number.
///
/// JSON has no infinity and no NaN, so a value that is not finite is written
/// as `null` rather than as something a JSON parser would reject.
fn push_f64(out: &mut String, value: f64) {
    if !value.is_finite() {
        out.push_str("null");
        return;
    }
    let text = format!("{value}");
    out.push_str(&text);
    if !text.contains('.') && !text.contains('e') && !text.contains('E') {
        // `10` would read back as an integer; `10.0` says it was measured.
        out.push_str(".0");
    }
}

/// A JSON string, with the escapes the plan lists.
fn push_string(out: &mut String, value: &str) {
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// A timestamp as RFC 3339 in UTC, with second precision.
fn rfc3339_utc(at: SystemTime) -> String {
    let since_epoch = at
        .duration_since(UNIX_EPOCH)
        .unwrap_or(Duration::from_secs(0));
    let seconds = since_epoch.as_secs();
    let days = (seconds / 86_400) as i64;
    let rest = seconds % 86_400;
    let (year, month, day) = civil_from_days(days);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rest / 3600,
        (rest % 3600) / 60,
        rest % 60
    )
}

/// The civil date of a count of days since 1970-01-01.
///
/// This is the standard days-to-civil conversion: the era is shifted so that
/// the leap day lands at the end of the four-year cycle.
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let shifted = days + 719_468;
    let era = if shifted >= 0 {
        shifted
    } else {
        shifted - 146_096
    } / 146_097;
    let day_of_era = (shifted - era * 146_097) as u64;
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let year = year_of_era as i64 + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_prime = (5 * day_of_year + 2) / 153;
    let day = (day_of_year - (153 * month_prime + 2) / 5 + 1) as u32;
    let month = if month_prime < 10 {
        month_prime + 3
    } else {
        month_prime - 9
    } as u32;
    let year = if month <= 2 { year + 1 } else { year };
    (year, month, day)
}
