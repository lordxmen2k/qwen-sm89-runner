//! The speed of the real 35B model on this machine, measured.
//!
//! This is a measurement, not a check of correctness: every rate printed here
//! is the rate the product itself reports in `CallTimed`, read out of the
//! trace. Nothing in this file computes a rate of its own, and a rate that was
//! not measured is printed as `none` and never as a zero.
//!
//! What is varied is the window the session is built at and the length of the
//! prompt, because those are the two things that change the cost of a token.
//! The prompt is read one token at a time by this build, so the prefill rate is
//! a per-token rate and it is expected to be close to the generation rate; that
//! is a property of the loader, and it is what this measurement is for.
//!
//! It is ignored because it needs the model of this machine and a free NVIDIA
//! GPU, and it takes as long as the loads and the calls take:
//!
//! ```powershell
//! cargo test --release -p barracuda --test real_model_speed -- --ignored --nocapture
//! ```
//!
//! The matrix is read from the environment, so a probe can be run before the
//! whole of it:
//!
//! | variable | default | meaning |
//! |---|---|---|
//! | `BARRACUDA_SPEED_CONTEXTS` | `8192,32768,65536` | the windows to build at |
//! | `BARRACUDA_SPEED_PROMPTS` | `0,8000,32000,64000,120000` | prompt lengths in characters, `0` being the bare question |
//! | `BARRACUDA_SPEED_TOKENS` | `64` | the tokens each measured call may produce |
//! | `BARRACUDA_SPEED_SUSTAINED` | `256` | the tokens of the one long decode, `0` to skip it |
//!
//! The model is `BARRACUDA_QWEN4EXP_MODEL`, then `BARRACUDA_REAL_MODEL`, then
//! `QWEN_SM89_REAL_MODEL`, then the 35B of `G:\models\UD-IQ4_XS`.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use barracuda::runtime::{BackendPolicy, CallParams, LoadOptions, Runtime};
use trace::{CallTimings, Event, EventKind, TraceId};

/// A paragraph with nothing in it that a reader has to keep.
const FILLER: &str = "The harbour office keeps its ledgers in the north room. Every morning the \
                      clerk walks the quay and counts the crates that came in on the night tide. \
                      The tide tables are pinned beside the door, and the lamp on the pier is lit \
                      at dusk whatever the weather. ";

/// What is asked at the end of every prompt, so the calls are the same work at
/// every length.
const QUESTION: &str = "In one short sentence, what does the harbour office do in the morning?";

/// A prompt of about `chars` characters, ending in the question.
///
/// The number of tokens is not computed here: the trace reports how many tokens
/// the prompt really was, and the measurement prints that.
fn prompt_of(chars: usize) -> String {
    if chars == 0 {
        return QUESTION.to_string();
    }
    let mut out = String::with_capacity(chars + QUESTION.len() + 2);
    while out.len() < chars {
        out.push_str(FILLER);
    }
    out.push_str("\n\n");
    out.push_str(QUESTION);
    out
}

fn real_model() -> Option<PathBuf> {
    for name in [
        "BARRACUDA_QWEN4EXP_MODEL",
        "BARRACUDA_REAL_MODEL",
        "QWEN_SM89_REAL_MODEL",
    ] {
        if let Ok(value) = std::env::var(name) {
            let path = PathBuf::from(value);
            if path.is_file() {
                return Some(path);
            }
        }
    }
    let path = PathBuf::from(r"G:\models\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf");
    path.is_file().then_some(path)
}

/// The comma-separated numbers of an environment variable, or the default.
fn numbers(name: &str, default: &str) -> Vec<usize> {
    let raw = std::env::var(name).unwrap_or_else(|_| default.to_string());
    raw.split(',')
        .filter_map(|part| part.trim().parse::<usize>().ok())
        .collect()
}

/// Waits until the engine of a session is ready or the load has failed.
///
/// A load of a model that is larger than the card streams its weights and
/// measures its candidates, so the wait is long: two hours of half-second
/// looks. A load that failed is a result of the measurement, not an error of
/// the harness, so it is returned as `false` with the events that say why.
fn wait_ready(rt: &Runtime, id: TraceId) -> (bool, Vec<Event>) {
    for _ in 0..14_400 {
        let events = rt.registry().events_since(id, 0);
        if events
            .iter()
            .any(|event| matches!(event.kind, EventKind::EngineReady { .. }))
        {
            return (true, events);
        }
        if rt.report(id).is_some_and(|report| report.failure.is_some()) {
            return (false, events);
        }
        std::thread::sleep(Duration::from_millis(500));
    }
    panic!("the load neither became ready nor failed in two hours");
}

/// Waits until the trace holds one more ended call than `ended_before`.
fn wait_call(rt: &Runtime, id: TraceId, ended_before: usize) -> Vec<Event> {
    for _ in 0..28_800 {
        let events = rt.registry().events_since(id, 0);
        let ended = events
            .iter()
            .filter(|event| {
                matches!(
                    event.kind,
                    EventKind::CallFinished { .. } | EventKind::CallFailed { .. }
                )
            })
            .count();
        if ended > ended_before {
            return events;
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    panic!("the call never ended in two hours");
}

/// The notes of a trace, which say what ran in place of what was asked for.
fn notes(events: &[Event]) -> Vec<String> {
    events
        .iter()
        .filter_map(|event| match &event.kind {
            EventKind::Note { text } => Some(text.clone()),
            _ => None,
        })
        .collect()
}

/// The id of the last call of a trace.
fn last_call(events: &[Event]) -> Option<u64> {
    events.iter().rev().find_map(|event| match &event.kind {
        EventKind::CallStarted { call_id, .. } => Some(*call_id),
        _ => None,
    })
}

/// The measurements of one call, when the call reached them.
fn timings_of(events: &[Event], call_id: u64) -> Option<CallTimings> {
    events.iter().find_map(|event| match &event.kind {
        EventKind::CallTimed {
            call_id: id,
            timings,
        } if *id == call_id => Some(*timings),
        _ => None,
    })
}

/// Why the last call of a trace failed, when it did.
fn failure_of(events: &[Event], call_id: u64) -> Option<String> {
    events.iter().find_map(|event| match &event.kind {
        EventKind::CallFailed {
            call_id: id,
            reason,
        } if *id == call_id => Some(reason.clone()),
        _ => None,
    })
}

/// A rate as it is printed: `none` when it was not measured.
fn rate(value: Option<f64>) -> String {
    value.map_or_else(|| "none".to_string(), |value| format!("{value:.2}"))
}

/// One measured call of a session.
struct Measured {
    /// What the call was, in the words of the measurement.
    label: String,
    /// The window the session was built at.
    ctx: usize,
    /// The measurements of the call, when it reached them.
    timings: Option<CallTimings>,
    /// Why the call failed, when it did.
    failure: Option<String>,
}

/// Runs one call of a session and measures it.
fn measure(
    rt: &Runtime,
    id: TraceId,
    label: &str,
    prompt: &str,
    max_tokens: usize,
    ended_before: usize,
) -> Measured {
    rt.call(
        id,
        prompt,
        CallParams {
            max_tokens: Some(max_tokens),
            temperature: Some(0.0),
            ..CallParams::default()
        },
    )
    .expect("the call is started");
    let events = wait_call(rt, id, ended_before);
    for note in notes(&events) {
        println!("  note: {note}");
    }
    let call_id = last_call(&events).expect("the call started");
    let ctx = rt
        .report(id)
        .and_then(|report| report.context)
        .expect("the session is known");
    Measured {
        label: label.to_string(),
        ctx,
        timings: timings_of(&events, call_id),
        failure: failure_of(&events, call_id),
    }
}

/// The line of one measurement, in a shape that reads as a table.
fn row(measured: &Measured) -> String {
    match (&measured.timings, &measured.failure) {
        (Some(t), _) => format!(
            "{:>7}  {:<24} {:>7}  {:>10.1}  {:>10}  {:>6}  {:>10.1}  {:>10}",
            measured.ctx,
            measured.label,
            t.prompt_tokens,
            t.prefill_ms,
            rate(t.prefill_tokens_per_second),
            t.decode_tokens,
            t.decode_ms,
            rate(t.decode_tokens_per_second),
        ),
        (None, Some(reason)) => format!(
            "{:>7}  {:<24} the call failed: {reason}",
            measured.ctx, measured.label
        ),
        (None, None) => format!(
            "{:>7}  {:<24} the call was not measured",
            measured.ctx, measured.label
        ),
    }
}

const HEADER: &str = "   ctx  what                     prompt   prefill ms  prompt t/s  tokens   decode ms    gen t/s";

#[test]
#[ignore = "needs the local 35B model and a free NVIDIA GPU; run with --ignored"]
fn the_speed_of_the_real_model_is_measured_at_every_window_and_prompt_length() {
    let Some(path) = real_model() else {
        println!("no qwen4exp model on this machine: nothing to measure");
        return;
    };
    println!("model: {}", path.display());

    let contexts = numbers("BARRACUDA_SPEED_CONTEXTS", "8192,32768,65536");
    let prompts = numbers("BARRACUDA_SPEED_PROMPTS", "0,8000,32000,64000,120000");
    let tokens = numbers("BARRACUDA_SPEED_TOKENS", "64").first().copied();
    let sustained = numbers("BARRACUDA_SPEED_SUSTAINED", "256").first().copied();
    println!("windows: {contexts:?}");
    println!("prompt lengths in characters: {prompts:?}");
    println!("tokens of a measured call: {tokens:?}");
    println!("tokens of the long decode: {sustained:?}");

    let mut rows: Vec<String> = Vec::new();
    let mut failures: Vec<String> = Vec::new();

    for ctx in contexts {
        println!("\n=== window {ctx} ===");
        let rt = Runtime::with_policy(BackendPolicy::Measured);
        let started = Instant::now();
        let handle = rt.load_with_options(
            &path.to_string_lossy(),
            LoadOptions {
                context: Some(ctx),
                max_tokens: tokens,
                temperature: Some(0.0),
                ..LoadOptions::default()
            },
        );
        let (ready, events) = wait_ready(&rt, handle.id());
        let load_seconds = started.elapsed().as_secs_f64();
        for note in notes(&events) {
            println!("note: {note}");
        }
        if !ready {
            let reason = rt
                .report(handle.id())
                .and_then(|report| report.failure)
                .unwrap_or_else(|| "the load failed without saying why".to_string());
            println!("the load of {ctx} failed after {load_seconds:.1} s: {reason}");
            failures.push(format!("window {ctx}: the load failed: {reason}"));
            rt.shutdown();
            continue;
        }
        let report = rt.report(handle.id()).expect("the session is known");
        let built = report.context.expect("a ready session has a window");
        println!(
            "loaded in {load_seconds:.1} s at a window of {built} tokens, {} MiB on the device",
            report.device_bytes.unwrap_or(0) / (1024 * 1024)
        );
        // The window is what was asked for: a measurement of a window that was
        // brought down would be a measurement of something else.
        assert_eq!(
            built, ctx,
            "the session was built at {built} and not at the {ctx} that was asked for"
        );

        println!("{HEADER}");
        let mut ended = 0usize;
        if let Some(sustained) = sustained.filter(|tokens| *tokens > 0) {
            let measured = measure(
                &rt,
                handle.id(),
                &format!("decode of {sustained} tokens"),
                QUESTION,
                sustained,
                ended,
            );
            ended += 1;
            println!("{}", row(&measured));
            rows.push(row(&measured));
        }
        for chars in &prompts {
            let measured = measure(
                &rt,
                handle.id(),
                &format!("prompt of {chars} chars"),
                &prompt_of(*chars),
                tokens.unwrap_or(64),
                ended,
            );
            ended += 1;
            println!("{}", row(&measured));
            rows.push(row(&measured));
        }

        // A measurement of a session that was cut short by a failure of the
        // engine is not a measurement of the speed of the model.
        let broken = rt
            .report(handle.id())
            .map_or(0, |report| report.engine_failures);
        if broken > 0 {
            failures.push(format!(
                "window {ctx}: {broken} call(s) failed in the engine"
            ));
        }
        rt.shutdown();
    }

    println!("\n=== measured ===");
    println!("{HEADER}");
    for line in &rows {
        println!("{line}");
    }
    if !failures.is_empty() {
        println!("\n=== what did not run ===");
        for line in &failures {
            println!("{line}");
        }
    }
}
