//! The real 35B model at a long context, on the card.
//!
//! Two things are checked here that no fixture can check. The session runs at
//! the window it was asked for, and not at the ceiling of the CUDA attention
//! kernel, which this architecture never uses. And a fact buried in the middle
//! of a long prompt is retrieved as it is when the same fact is the whole
//! prompt: a sparse attention that read the wrong cells would answer something
//! else with no error at all.
//!
//! It is ignored because it needs the model of this machine and a free NVIDIA
//! GPU:
//!
//! ```powershell
//! cargo test --release -p barracuda --test real_model_long_context -- --ignored --nocapture
//! ```
//!
//! The model is `BARRACUDA_QWEN4EXP_MODEL`, then `BARRACUDA_REAL_MODEL`, then
//! `QWEN_SM89_REAL_MODEL`, then the 35B of `G:\models\UD-IQ4_XS`.

use std::path::PathBuf;

use barracuda::runtime::{BackendPolicy, CallParams, LoadOptions, Runtime};
use trace::{Event, EventKind, TraceId};

/// The window the session is asked for.
const CONTEXT: usize = 32_768;

/// The fact that is buried in the prompt.
const NEEDLE: &str = "The vault code of the harbour office is 7391.";

/// What is asked at the end of the prompt.
const QUESTION: &str = "What is the vault code of the harbour office? Answer with the number only.";

/// What the answer has to hold.
const ANSWER: &str = "7391";

/// A paragraph with nothing in it that could answer the question.
const FILLER: &str = "The harbour office keeps its ledgers in the north room. Every morning the \
                      clerk walks the quay and counts the crates that came in on the night tide. \
                      The tide tables are pinned beside the door, and the lamp on the pier is lit \
                      at dusk whatever the weather. ";

/// The prompt of a long call: the fact in the middle of about thirty thousand
/// tokens of text, and the question at the end.
///
/// The number of tokens is not computed here: the trace reports how many tokens
/// the prompt really was, and the test reads that.
fn long_prompt() -> String {
    let mut out = String::new();
    while out.len() < 60_000 {
        out.push_str(FILLER);
    }
    out.push_str(NEEDLE);
    out.push(' ');
    while out.len() < 120_000 {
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

/// Waits until the trace holds an event that satisfies `done`.
///
/// A load of a model that is larger than the card streams its weights and
/// measures its candidates, so the wait is long: an hour of half-second looks.
fn wait_for(rt: &Runtime, id: TraceId, done: impl Fn(&[Event]) -> bool) -> Vec<Event> {
    for _ in 0..7200 {
        let events = rt.registry().events_since(id, 0);
        if done(&events) {
            return events;
        }
        std::thread::sleep(std::time::Duration::from_millis(500));
    }
    panic!("the trace never reached the expected state");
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

/// The text of the answer of the last call of a trace.
fn answer(events: &[Event]) -> String {
    let Some(call_id) = events.iter().rev().find_map(|event| match &event.kind {
        EventKind::CallStarted { call_id, .. } => Some(*call_id),
        _ => None,
    }) else {
        return String::new();
    };
    events
        .iter()
        .filter_map(|event| match &event.kind {
            EventKind::Token {
                call_id: id, text, ..
            } if *id == call_id => Some(text.as_str()),
            _ => None,
        })
        .collect()
}

/// Runs a call and waits until the trace holds one more ended call than it did.
fn call_and_wait(rt: &Runtime, id: TraceId, prompt: &str, ended_before: usize) -> Vec<Event> {
    rt.call(
        id,
        prompt,
        CallParams {
            max_tokens: Some(24),
            temperature: Some(0.0),
            ..CallParams::default()
        },
    )
    .expect("the call is started");
    wait_for(rt, id, |events| {
        events
            .iter()
            .filter(|event| {
                matches!(
                    event.kind,
                    EventKind::CallFinished { .. } | EventKind::CallFailed { .. }
                )
            })
            .count()
            > ended_before
    })
}

#[test]
#[ignore = "needs the local 35B model and a free NVIDIA GPU; run with --ignored"]
fn the_real_model_answers_the_needle_of_a_long_prompt_as_it_answers_a_short_one() {
    let Some(path) = real_model() else {
        println!("no qwen4exp model on this machine: nothing to check");
        return;
    };
    println!("model: {}", path.display());

    let rt = Runtime::with_policy(BackendPolicy::Measured);
    let handle = rt.load_with_options(
        &path.to_string_lossy(),
        LoadOptions {
            context: Some(CONTEXT),
            max_tokens: Some(24),
            temperature: Some(0.0),
            ..LoadOptions::default()
        },
    );
    let events = wait_for(&rt, handle.id(), |events| {
        events
            .iter()
            .any(|event| matches!(event.kind, EventKind::EngineReady { .. }))
    });
    for note in notes(&events) {
        println!("note: {note}");
    }

    let report = rt.report(handle.id()).expect("the session is known");
    println!("the session runs at {:?}", report.context);
    assert_eq!(
        report.context,
        Some(CONTEXT),
        "the window of this model is not capped by the ceiling of the CUDA attention kernel, \
         which its attention never uses: {:?}",
        notes(&events)
    );

    // The same fact as the whole prompt: what the model answers when nothing
    // has to be retrieved.
    let short = call_and_wait(&rt, handle.id(), &format!("{NEEDLE}\n\n{QUESTION}"), 0);
    let short_answer = answer(&short);
    println!("short prompt: {short_answer:?}");
    assert!(
        short_answer.contains(ANSWER),
        "the model did not answer the short prompt: {short_answer:?}"
    );

    // The same fact in the middle of a long prompt.
    let long = call_and_wait(&rt, handle.id(), &long_prompt(), 1);
    for note in notes(&long) {
        println!("note: {note}");
    }
    // The events are the whole trace, so the prompt of this call is the one of
    // the last call that started, and not the one of the call before it.
    let call_id = long
        .iter()
        .rev()
        .find_map(|event| match &event.kind {
            EventKind::CallStarted { call_id, .. } => Some(*call_id),
            _ => None,
        })
        .expect("the call started");
    let prompted = long
        .iter()
        .find_map(|event| match &event.kind {
            EventKind::CallPrompted {
                call_id: id,
                prompt_tokens,
            } if *id == call_id => Some(*prompt_tokens),
            _ => None,
        })
        .expect("the prompt was tokenized");
    println!("the long prompt is {prompted} tokens");
    assert!(
        prompted > 20_000,
        "the prompt is a long one: {prompted} tokens"
    );
    assert!(
        (prompted as usize) < CONTEXT,
        "the prompt fits the window: {prompted} tokens in {CONTEXT}"
    );
    let long_answer = answer(&long);
    println!("long prompt: {long_answer:?}");
    assert!(
        long_answer.contains(ANSWER),
        "the fact was not retrieved from a prompt of {prompted} tokens: {long_answer:?}"
    );

    rt.shutdown();
}
