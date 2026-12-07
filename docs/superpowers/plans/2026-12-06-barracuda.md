# Barracuda AI Systems Accelerator — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (- [ ]) syntax for tracking.

**Goal:** Build a native Windows desktop application, `barracuda.exe`, that loads a GGUF model on the local NVIDIA GPU, runs it, and records every model load and every model call as a trace with its own tab — installed unattended by `install.ps1 -Model <ref>`.

**Architecture:** Two new crates. `crates/trace` is the event spine: typed events, a registry of traces, a bounded per-trace log, a JSON Lines export, and **no egui dependency at all**. `crates/barracuda` is the product: the runtime, the hardware probe, the tuning policy, model acquisition, the theme, the settings, the branding lines and the eframe application. The UI reads traces through an egui-free view model, so the interface logic is unit tested without a display and without a GPU.

**Tech Stack:** Rust stable (`stable-x86_64-pc-windows-msvc`, pinned in `rust-toolchain.toml`), `eframe` + `egui` with the `glow` renderer, `clap` (derive) for the headless modes, `thiserror`, and the existing workspace crates (`gguf`, `quant`, `tokenizer`, `model`, `kernels`, `engine`). No new inference library, no llama.cpp dependency, no browser, no webview.

**Design document:** `docs/superpowers/specs/2026-12-06-barracuda-design.md`. It is the authority for the design; this plan is the authority for the order of the work. Where the two disagree, the design document wins and this plan is corrected.

## Global Constraints

- Rust stable, edition 2021, cargo workspace. The channel is pinned in `rust-toolchain.toml` and is already `stable-x86_64-pc-windows-msvc`.
- `crates/trace` must have **no egui dependency and no eframe dependency**. A test enforces this by reading the crate's own manifest. The spine must also stay free of the other workspace crates: it is std only.
- No unwrap or expect in library code. Tests may use them.
- Every task ends with a commit using conventional prefixes: `feat`, `test`, `chore`, `docs`.
- One commit per task. Never amend a previous task's commit; record a correction in the corrections table instead.
- No browser, no webview, no HTML. The GUI is `eframe` + `egui` with the `glow` renderer.
- `crates/trace` never imports `egui`, and no `egui` type appears in an `Event`, an `EventKind` or a `TraceRegistry` signature.
- Every legal and branding line is rendered **verbatim**. No line may be paraphrased. The division line is a placeholder until the owner supplies the text; no substitute may be invented.
- The copyright holder in every legal line is **Tico Internet LLC**. A personal name is never a copyright holder.
- The product never states a measurement it did not take, and never claims a capability it does not have.
- The installer takes **exactly one** parameter, `-Model`. Everything else is internal and self-optimising, and is reachable only through environment variables, never through extra parameters.
- No network access is required for the unit tests. Tests that need the network are marked and named as such.
- The pinned `Cargo.lock` is tracked. Do not regenerate it with `--locked` off.

---

## File Structure

**Workspace root**

- `Cargo.toml` — workspace manifest; gains the two new members and the GUI dependencies
- `src/lib.rs` — **new in Task 3**: the library target exposing `sha256`, `model_ref`, `hf` and `json`
- `src/json.rs` — **new in Task 3**: the in-tree JSON value, parser and writer
- `src/hf.rs` — **new in Task 4**: the Hugging Face listing, the curated table and the selection rule
- `src/main.rs` — the existing CLI; switches from `mod sha256; mod model_ref;` to `use qwen_sm89_runner::…`
- `install.ps1` — **new in Task 15**: the unattended installer

**crates/trace** — the event spine, std only

- src/lib.rs — the public surface and `TRACE_EVENT_CAPACITY`
- src/event.rs — `TraceId`, `Level`, `Event`, `EventKind`, `SourceKind`, `TuneCandidate`
- src/registry.rs — `TraceRegistry`, `TraceHandle`, `TraceUpdate`
- src/export.rs — the JSON Lines export
- tests/ordering.rs, tests/export.rs, tests/no_egui.rs

**crates/barracuda** — the product

- src/lib.rs — the public surface; `run_gui`, `run_fetch`, `run_probe`, `run_legal_check`, `run_version`, `run_serve`
- src/main.rs — the binary `barracuda`; the GUI and the headless modes
- src/error.rs — `BarracudaError`
- src/runtime.rs — sessions, worker threads, the command queue, the trace wiring, the report of a session
- src/chat.rs — the conversation of a session and the one path from messages to prompt
- src/endpoint_client.rs — the client of the OpenAI-compatible endpoint the product itself serves
- src/server/mod.rs, src/server/http.rs, src/server/openai.rs — the endpoint of the product
- src/hardware.rs — the probe
- src/tuning.rs — the candidate list, the calibration and the selection
- src/download.rs — model acquisition, progress into the trace
- src/branding.rs — the product name and the legal lines
- src/persist.rs — the settings file, the trace files and the file of the endpoint
- src/json.rs — re-exports the root package's JSON module for the product's own use
- src/ui/app.rs — the eframe application
- src/ui/trace_tab.rs — the painting of one trace
- src/ui/view_model.rs — the egui-free projection of a trace
- src/ui/about.rs — the About panel
- src/ui/theme.rs — the palette and the text styles
- tests/probe.rs, tests/tuning.rs, tests/download.rs, tests/legal_lines.rs, tests/end_to_end.rs, tests/server.rs, tests/endpoint_client.rs, tests/view_model.rs

**crates/testutil** — one addition

- src/lib.rs — gains `qwen3_fixture_seeded_with_tokenizer(seed)`, because the existing fixture carries no tokenizer metadata and a call cannot be tokenized without one

---

### Task 1: The trace spine — events, registry and the bounded log

**Files:**
- Create: `crates/trace/Cargo.toml`
- Create: `crates/trace/src/lib.rs`
- Create: `crates/trace/src/event.rs`
- Create: `crates/trace/src/registry.rs`
- Create: `crates/trace/tests/ordering.rs`
- Create: `crates/trace/tests/no_egui.rs`
- Modify: `Cargo.toml` (add `crates/trace` to `members`)

**Interfaces:**
- Consumes: nothing.
- Produces: `TraceId`, `Level`, `Event`, `EventKind`, `SourceKind`, `TuneCandidate`, `TraceRegistry`, `TraceHandle`, `TraceUpdate`, `TRACE_EVENT_CAPACITY`.

The spine is the event model of section 6 of the design document. Write the types exactly as specified; later tasks bind to them.

- [ ] **Step 1: Write the failing tests**

Create `crates/trace/tests/ordering.rs`:

```rust
use trace::{EventKind, TraceRegistry};

#[test]
fn sequence_numbers_are_strictly_increasing() {
    let reg = TraceRegistry::new();
    let h = reg.start_trace("owner/name:file.gguf");
    for i in 0..50 {
        h.emit(EventKind::Note { text: format!("n{i}") });
    }
    let events = h.events();
    assert_eq!(events.len(), 50);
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
    let later = h.events_since(2);
    assert_eq!(later.len(), 0, "nothing is newer than the last sequence");
    let two = h.events_since(1);
    assert_eq!(two.len(), 1);
    assert_eq!(two[0].seq, 2);
}

#[test]
fn the_log_drops_the_oldest_events_and_counts_them() {
    let reg = TraceRegistry::new();
    let h = reg.start_trace("x");
    for i in 0..(trace::TRACE_EVENT_CAPACITY + 25) {
        h.emit(EventKind::Note { text: format!("n{i}") });
    }
    assert_eq!(h.dropped(), 25);
    let events = h.events();
    assert_eq!(events.len(), trace::TRACE_EVENT_CAPACITY);
    assert_eq!(events[0].seq, 26, "the oldest events are the ones dropped");
}

#[test]
fn a_subscriber_that_never_reads_does_not_block_the_producer() {
    let reg = TraceRegistry::new();
    let _rx = reg.subscribe();           // never read from
    let h = reg.start_trace("x");
    for i in 0..5_000 {
        h.emit(EventKind::Note { text: format!("n{i}") });
    }
    assert_eq!(h.events().len(), 5_000, "no event was lost to a slow reader");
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
```

Create `crates/trace/tests/no_egui.rs`:

```rust
use std::path::Path;

#[test]
fn the_crate_does_not_depend_on_egui_or_eframe() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let text = std::fs::read_to_string(&manifest).expect("the manifest is readable");
    assert!(!text.contains("egui"), "crates/trace must not depend on egui:\n{text}");
    assert!(!text.contains("eframe"), "crates/trace must not depend on eframe:\n{text}");
}
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cargo test -p trace`
Expected: FAIL — `error: package ID specification `trace` did not match any packages`, or `unresolved import trace::…`.

- [ ] **Step 3: Create the crate and the workspace entry**

Create `crates/trace/Cargo.toml`:

```toml
[package]
name = "trace"
version = "0.1.0"
edition.workspace = true
license = "Apache-2.0"
description = "The Barracuda event spine. Typed events, a registry of traces, a bounded per-trace log. No GUI dependency."

[dependencies]
# Intentionally empty. The spine is std only.
```

Add `"crates/trace"` to the `members` list in the workspace `Cargo.toml`.

Create `crates/trace/src/lib.rs`:

```rust
//! The Barracuda event spine.
//!
//! Typed events, a registry of traces, a bounded per-trace log and a
//! notification path to the UI. This crate depends on nothing but the
//! standard library: it must never learn what a widget is.

pub mod event;
pub mod registry;

pub use event::{Event, EventKind, Level, SourceKind, TraceId, TuneCandidate};
pub use registry::{TraceHandle, TraceRegistry, TraceUpdate};

/// The largest number of events a single trace keeps.
pub const TRACE_EVENT_CAPACITY: usize = 10_000;
```

Create `crates/trace/src/event.rs` with exactly these types:

```rust
/// A trace identifier. Allocated by the registry, never reused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TraceId(pub u64);

/// The severity of an event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    Debug,
    Info,
    Warn,
    Error,
}

/// Where a model reference was resolved from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SourceKind {
    LocalPath,
    HuggingFaceFile,
    HuggingFaceRepositoryListing,
    Url,
}

/// One candidate configuration considered by the tuner.
#[derive(Debug, Clone, PartialEq)]
pub struct TuneCandidate {
    pub name: String,
    pub tokens_per_second: Option<f64>,
    pub fits: bool,
    pub chosen: bool,
}

/// One event in a trace.
#[derive(Debug, Clone, PartialEq)]
pub struct Event {
    pub seq: u64,
    pub at: std::time::SystemTime,
    pub level: Level,
    pub kind: EventKind,
}

/// Everything that can happen inside a trace.
#[derive(Debug, Clone, PartialEq)]
pub enum EventKind {
    TraceStarted { model_ref: String },
    ResolveStarted { model_ref: String },
    ResolveChosen { source: SourceKind, file: String, how: String },
    ResolveRefused { reason: String },
    DownloadStarted { url: String, total_bytes: Option<u64> },
    DownloadProgress { received_bytes: u64, total_bytes: Option<u64> },
    DownloadFinished { path: String, bytes: u64, digest_checked: bool },
    OpenStarted { path: String },
    OpenFinished { arch: String, layers: u32, quantisation: String, bytes: u64 },
    PlanComputed { total_bytes: u64, fits: bool, max_ctx: Option<usize> },
    ProbeFinished { summary: String },
    TuneSelected { candidates: Vec<TuneCandidate>, chosen: String, reason: String },
    BackendChosen { backend: String },
    EngineReady { ctx: usize, device_bytes: u64 },
    CallStarted { call_id: u64, prompt: String, params: String },
    Token { call_id: u64, index: u32, token_id: u32, text: String },
    CallFinished { call_id: u64, tokens: u32, elapsed_ms: u64, tokens_per_second: f64 },
    CallFailed { call_id: u64, reason: String },
    Note { text: String },
}
```

Create `crates/trace/src/registry.rs` with this contract:

- `TraceRegistry::new() -> TraceRegistry`
- `TraceRegistry::start_trace(&self, model_ref: &str) -> TraceHandle` — allocates the next id, creates the
  log, emits `EventKind::TraceStarted { model_ref }` as the first event, returns the handle.
- `TraceRegistry::handle(&self, id: TraceId) -> Option<TraceHandle>`
- `TraceRegistry::handles(&self) -> Vec<TraceHandle>` — newest first.
- `TraceRegistry::events_since(&self, id: TraceId, from_seq: u64) -> Vec<Event>`
- `TraceRegistry::dropped(&self, id: TraceId) -> u64`
- `TraceRegistry::subscribe(&self) -> std::sync::mpsc::Receiver<TraceUpdate>` — many subscribers, each
  getting its own receiver.
- `TraceHandle::id(&self) -> TraceId`
- `TraceHandle::emit(&self, kind: EventKind) -> u64` — level `Info` unless the kind is an error kind
  (`ResolveRefused`, `CallFailed`), which are level `Error`.
- `TraceHandle::emit_at(&self, level: Level, kind: EventKind) -> u64` — returns the sequence number.
- `TraceHandle::events(&self) -> Vec<Event>`
- `TraceHandle::events_since(&self, from_seq: u64) -> Vec<Event>`
- `TraceHandle::dropped(&self) -> u64`

`TraceUpdate` is:

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TraceUpdate {
    /// A hint that the trace has new events from this sequence number. A hint,
    /// not a delivery guarantee: the UI re-reads every trace every frame.
    Dirty { id: TraceId, from_seq: u64 },
    Closed { id: TraceId },
}
```

Implementation rules, which the tests above pin down:

- The registry state is behind one `Arc<Mutex<…>>`. The lock is never held while a
  notification is sent.
- The notification channel is `sync_channel(64)` per subscriber, cloned from a stored
  sender. Sends use `try_send`; a full channel drops the notification and increments a
  dropped-notification counter. The authoritative events are never dropped, so a slow
  reader cannot lose anything.
- The per-trace log is a `Vec<Event>` plus a `u64` drop counter. When the length reaches
  `TRACE_EVENT_CAPACITY`, the oldest event is removed and the counter is incremented.
- Sequence numbers start at 1 for each trace and are dense.

- [ ] **Step 4: Run the tests**

Run: `cargo test -p trace`
Expected: PASS — 6 tests.

- [ ] **Step 5: Commit**

`feat: add the trace spine with a bounded event log`

---

### Task 2: The trace export — JSON Lines

**Files:**
- Create: `crates/trace/src/export.rs`
- Create: `crates/trace/tests/export.rs`
- Modify: `crates/trace/src/lib.rs`

**Interfaces:**
- Consumes: Task 1.
- Produces: `trace::export::to_jsonl(&[Event]) -> String` and `trace::export::to_jsonl_line(&Event) -> String`.

- [ ] **Step 1: Write the failing test**

Create `crates/trace/tests/export.rs`:

```rust
use trace::export::{to_jsonl, to_jsonl_line};
use trace::{Event, EventKind, Level};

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
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cargo test -p trace`
Expected: FAIL — `unresolved import trace::export`.

- [ ] **Step 3: Implement the export**

Create `crates/trace/src/export.rs`:

- `to_jsonl(events: &[Event]) -> String` — one `to_jsonl_line` per event, each followed by `\n`.
- `to_jsonl_line(event: &Event) -> String` — a single JSON object with the keys in this
  fixed order: `seq`, `at`, `level`, `kind`, then the fields of the variant.
- `at` is RFC 3339 in UTC with second precision, for example `2026-12-06T21:59:12Z`.
  Implement it by hand from `SystemTime::duration_since(UNIX_EPOCH)`; do not add a date
  crate.
- `level` is `debug`, `info`, `warn` or `error`.
- `kind` is a snake_case tag per variant: `trace_started`, `resolve_started`,
  `resolve_chosen`, `resolve_refused`, `download_started`, `download_progress`,
  `download_finished`, `open_started`, `open_finished`, `plan_computed`,
  `probe_finished`, `tune_selected`, `backend_chosen`, `engine_ready`, `call_started`,
  `token`, `call_finished`, `call_failed`, `note`.
- String escaping: `"` becomes `\"`, `\` becomes `\\`, `\n` `\r` `\t` `\b` `\f` become their
  two-character escapes, any other control character below 0x20 becomes `\u00XX`, and
  non-ASCII characters are emitted as raw UTF-8.
- The `kind` tag function matches **every** variant of `EventKind`. Adding a variant
  without a tag breaks the build, which is the point: the tag set must never drift from
  the event set.
- `f64` values are written with `{}` and a `.0` appended when the value has no fractional
  part, so `10.0` never becomes `10`.

Add `pub mod export;` to `crates/trace/src/lib.rs` and re-export
`pub use export::{to_jsonl, to_jsonl_line};`.

- [ ] **Step 4: Run the tests**

Run: `cargo test -p trace`
Expected: PASS — 10 tests.

- [ ] **Step 5: Commit**

`feat: export traces as JSON Lines`

---

### Task 3: The root package's library target and the in-tree JSON module

**Files:**
- Create: `src/lib.rs`
- Create: `src/json.rs`
- Modify: `src/main.rs` (replace `mod model_ref; mod sha256;` with a use of the library)
- Modify: `Cargo.toml` (add the `[lib]` target to the root package; add `trace` as a dev-dependency)
- Create: `tests/trace_jsonl_roundtrip.rs`

**Interfaces:**
- Consumes: Task 2.
- Produces: the `qwen_sm89_runner` library target exposing `sha256`, `model_ref` and `json`;
  `json::JsonValue`, `json::JsonError`.

**Proposal P-1** in the design document: the root package gains a library target so that
`crates/barracuda` can use the resolver and the digest checker without copying them.
**Proposal P-2**: the JSON module is written in tree, because the approved dependency
list has no JSON crate — the same reasoning that produced the in-tree SHA-256.

- [ ] **Step 1: Write the failing test**

Create `src/json.rs` with the module skeleton and, inside it, a `#[cfg(test)] mod tests`
holding these tests:

```rust
#[test]
fn parses_the_scalar_values() { /* null, true, false, numbers, strings */ }

#[test]
fn parses_escapes_and_unicode() {
    let v = parse("\"a\\nb\\u00e9\"").unwrap();
    assert_eq!(v.as_str(), Some("a\nbé"));
}

#[test]
fn parses_nested_structures() {
    let v = parse(r#"{"siblings":[{"rfilename":"a.gguf"},{"rfilename":"b.gguf"}]}"#).unwrap();
    let siblings = v.get("siblings").and_then(|x| x.as_array()).unwrap();
    assert_eq!(siblings.len(), 2);
    assert_eq!(siblings[0].get("rfilename").and_then(|x| x.as_str()), Some("a.gguf"));
}

#[test]
fn refuses_malformed_input() {
    for bad in ["", "{", "{\"a\"}", "[1,]", "{\"a\":}", "tru", "\"unterminated", "01", "{'a':1}"] {
        assert!(parse(bad).is_err(), "must refuse {bad:?}");
    }
}

#[test]
fn writes_and_reads_back() { /* object -> string -> object, equal */ }
```

Also create `tests/trace_jsonl_roundtrip.rs`, which parses the output of
`trace::to_jsonl` with the JSON module and asserts that the events round-trip:

```rust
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
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `cargo test --lib`
Expected: FAIL — no `json` module, and the root package has no library target.

- [ ] **Step 3: Create the library target**

Create `src/lib.rs`:

```rust
//! Shared, GUI-free building blocks of the sm_89 runner.
//!
//! This library target exists so that `crates/barracuda` can reuse the model
//! reference resolver and the digest checker instead of carrying a second copy
//! of them. The binary in `src/main.rs` uses this same library.

pub mod hf;
pub mod json;
pub mod model_ref;
pub mod sha256;
```

`src/hf.rs` is created in Task 4; until then, create it as an empty module with a
comment saying so, and remove the placeholder when Task 4 fills it in.

In `src/main.rs`, delete the lines `mod model_ref;` and `mod sha256;`, and add:

```rust
use qwen_sm89_runner::{model_ref, sha256};
```

The one `use crate::sha256;` inside the `mod tests` of `src/main.rs` becomes
`use qwen_sm89_runner::sha256;`.

In the root `Cargo.toml`, add to the `[package]` section:

```toml
[lib]
name = "qwen_sm89_runner"
path = "src/lib.rs"
```

and add to `[dev-dependencies]`:

```toml
trace = { path = "crates/trace" }
```

- [ ] **Step 4: Implement the JSON module**

Create `src/json.rs` with this surface:

```rust
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    pub fn parse(text: &str) -> Result<JsonValue, JsonError>;
    pub fn get(&self, key: &str) -> Option<&JsonValue>;
    pub fn as_str(&self) -> Option<&str>;
    pub fn as_f64(&self) -> Option<f64>;
    pub fn as_array(&self) -> Option<&[JsonValue]>;
    pub fn as_bool(&self) -> Option<bool>;
    pub fn write(&self) -> String;          // compact
    pub fn write_pretty(&self) -> String;   // two-space indent, one key per line
}

#[derive(Debug, Clone, PartialEq)]
pub struct JsonError { pub message: String, pub offset: usize }
```

Implementation rules:

- A hand-written recursive descent parser over `&[u8]`. Depth is limited to 64 levels;
  deeper input is an error, never a stack overflow.
- Object keys keep their insertion order in a `Vec<(String, JsonValue)>`, so the output is
  stable and a settings file does not churn between runs.
- Duplicate keys are an error.
- The number grammar is the JSON one: `-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?`.
  A leading zero is an error.
- Strings accept `\" \\ \/ \b \f \n \r \t \uXXXX`, including surrogate pairs. A lone
  surrogate is an error.
- The writer escapes the same set as the parser accepts, and writes non-ASCII as raw
  UTF-8.
- No `unwrap` in the module. Every error carries the byte offset where it was detected.

- [ ] **Step 5: Run the tests**

Run: `cargo test --workspace`
Expected: PASS — the existing tests still pass in their new home in the library target,
plus the new JSON tests and the round-trip test. Count the tests and record the number
in the corrections table if it differs from the count before this task.

- [ ] **Step 6: Commit**

`refactor: move the resolver and the digest into a library target, and add an in-tree JSON module`

---

### Task 4: Model resolution — the bare repository id, the curated table, the progress sink

**Files:**
- Modify: `src/hf.rs` (created as an empty placeholder in Task 3)
- Create: `src/fixtures/hf_model_listing.json`
- Modify: `src/model_ref.rs`
- Modify: `src/main.rs` (only if a call site changes)

**Interfaces:**
- Consumes: Task 3.
- Produces: `model_ref::Source::HuggingFaceRepo { repo }`; `hf::curated`, `hf::list_repo_files`,
  `hf::select_model`, `hf::Selection`, `hf::SelectionError`; `model_ref::ProgressSink`,
  `model_ref::resolve_with`.

This is the task that reconciles the approved installer contract ("the installer accepts a
bare repository id") with the runner's existing refusal. The rule is in section 7 of the
design document. It must fail loudly and never guess.

- [ ] **Step 1: Write the failing tests**

In `src/hf.rs`, write a `#[cfg(test)] mod tests` holding:

```rust
#[test]
fn a_single_gguf_is_selected() {
    let sel = select_model(&["README.md".into(), "model.gguf".into()]).unwrap();
    assert_eq!(sel, Selection::Single("model.gguf".into()));
}

#[test]
fn a_complete_split_set_is_selected() {
    let files = vec![
        "m-00001-of-00002.gguf".to_string(),
        "m-00002-of-00002.gguf".to_string(),
    ];
    let sel = select_model(&files).unwrap();
    assert_eq!(sel, Selection::Split { base: "m".into(), shards: 2 });
}

#[test]
fn an_incomplete_split_set_is_dropped_and_named() {
    let files = vec!["m-00001-of-00002.gguf".to_string(), "model.gguf".to_string()];
    let sel = select_model(&files).unwrap();
    assert_eq!(sel, Selection::Single("model.gguf".into()));
    // and the dropped set must be reported
    assert!(selection_warnings().contains("m-00001-of-00002"));
}

#[test]
fn several_quantisations_are_refused_with_the_candidate_list() {
    let files = vec!["a-IQ4_XS.gguf".into(), "a-Q4_K_M.gguf".into()];
    let err = select_model(&files).unwrap_err();
    match err {
        SelectionError::Ambiguous(candidates) => {
            assert_eq!(candidates.len(), 2);
            assert!(candidates.iter().any(|c| c.contains("Q4_K_M")));
        }
        other => panic!("expected an ambiguity, got {other:?}"),
    }
}

#[test]
fn a_repository_without_gguf_files_is_refused() {
    let err = select_model(&["README.md".into(), "tokenizer.json".into()]).unwrap_err();
    assert!(matches!(err, SelectionError::NoCandidates(_)));
}

#[test]
fn the_curated_table_resolves_the_default_repository() {
    let (file, sha) = curated("unsloth/Qwen3-0.6B-GGUF").expect("the default repo is curated");
    assert_eq!(file, "Qwen3-0.6B-IQ4_XS.gguf");
    assert_eq!(sha, "dacc1fe1dc6f4799f366ac3385299f71c7e02c58b8702448a174f14d91b1c64d");
}

#[test]
fn a_hugging_face_listing_response_parses() {
    // The fixture is a captured response; see the note below.
    let text = include_str!("fixtures/hf_model_listing.json");
    let files = parse_siblings(text).expect("the fixture parses");
    assert!(files.iter().any(|f| f == "Qwen3-0.6B-IQ4_XS.gguf"));
}
```

In `src/model_ref.rs`, add tests to the existing `mod tests`:

```rust
#[test]
fn a_bare_repository_id_is_classified_as_a_repository() {
    assert_eq!(
        parse("unsloth/Qwen3-0.6B-GGUF").unwrap(),
        Source::HuggingFaceRepo { repo: "unsloth/Qwen3-0.6B-GGUF".into() }
    );
}

#[test]
fn a_relative_gguf_path_is_still_a_local_path() {
    assert_eq!(
        parse(r"models\model.gguf").unwrap(),
        Source::Local(PathBuf::from(r"models\model.gguf"))
    );
}

#[test]
fn a_relative_gguf_path_with_forward_slashes_is_a_local_path() {
    assert_eq!(
        parse("models/model.gguf").unwrap(),
        Source::Local(PathBuf::from("models/model.gguf"))
    );
}

#[test]
fn a_two_segment_name_without_a_gguf_extension_is_a_repository() {
    assert_eq!(
        parse("owner/name").unwrap(),
        Source::HuggingFaceRepo { repo: "owner/name".into() }
    );
}
```

The existing test `a_bare_repository_id_is_refused_with_an_actionable_message` **changes
meaning** in this task and must be replaced by the tests above. Delete it, and record the
change in the corrections table.

- [ ] **Step 2: Run the test to verify it fails**

Run: `cargo test --lib`
Expected: FAIL — `Source::HuggingFaceRepo` does not exist; `hf::select_model` does not
exist.

- [ ] **Step 3: Implement the listing and the selection**

Create `src/hf.rs`:

```rust
/// The repository the runner already records as its default.
pub const DEFAULT_REPO: &str = "unsloth/Qwen3-0.6B-GGUF";
pub const DEFAULT_FILE: &str = "Qwen3-0.6B-IQ4_XS.gguf";
pub const DEFAULT_SHA256: &str = "dacc1fe1dc6f4799f366ac3385299f71c7e02c58b8702448a174f14d91b1c64d";

/// The curated table: repository id -> (file, sha256).
/// Only entries whose digest is known are listed here.
pub fn curated(repo: &str) -> Option<(&'static str, &'static str)>;

/// The file names in a repository, from the Hugging Face model listing.
pub fn list_repo_files(repo: &str, curl: &str) -> Result<Vec<String>, String>;

/// The `rfilename` values of a captured listing response.
pub fn parse_siblings(text: &str) -> Result<Vec<String>, String>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Selection {
    Single(String),
    Split { base: String, shards: usize },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelectionError {
    NoCandidates(Vec<String>),
    Ambiguous(Vec<String>),
}

/// The incomplete split sets that were dropped by the last selection.
pub fn selection_warnings() -> Vec<String>;
```

Rules:

- `list_repo_files` runs `curl -L --fail --silent --show-error
  https://huggingface.co/api/models/{repo}` and parses the body with the in-tree JSON
  module. The `curl` binary comes from the `QWEN_SM89_CURL` environment variable and
  defaults to `curl`, exactly as `model_ref` already does.
- The URL is built from the repository id; the id is validated against
  `[A-Za-z0-9._/-]+` before it is put into a URL, so an id cannot smuggle a query string
  or a fragment.
- `parse_siblings` reads the `siblings` array and collects every `rfilename`. A response
  without a `siblings` array is an error, not an empty list.
- `select_model` applies the rule of section 7 of the design document, exactly:
  root-level `.gguf` entries only; split sets grouped by the `-00001-of-000NN.gguf`
  pattern and kept only when every shard from 1 to N is present; one candidate is
  chosen; zero is `NoCandidates`; more than one is `Ambiguous` with the candidate list.
- `Ambiguous` and `NoCandidates` both carry a list the caller can print.

**The fixture.** `src/fixtures/hf_model_listing.json` must be a **real captured
response**. Capture it with:

```
curl -L --fail --silent --show-error https://huggingface.co/api/models/unsloth/Qwen3-0.6B-GGUF -o src/fixtures/hf_model_listing.json
```

If the capture cannot be made, write a hand-written fixture with the same shape, mark it
as hand-written in a comment at the top of the file, and record the gap in the
corrections table. Never present a hand-written fixture as a capture.

- [ ] **Step 4: Extend the resolver**

In `src/model_ref.rs`:

- Add the variant `HuggingFaceRepo { repo: String }` to `Source`.
- `parse` classifies a specification as follows, in this order:
  1. empty → error, unchanged;
  2. `http://` or `https://` → `Source::Url`, unchanged;
  3. a Windows drive path or anything with a backslash → `Source::Local`, unchanged;
  4. `owner/name:file` → `Source::HuggingFace`, unchanged;
  5. a specification that ends in `.gguf` (case-insensitive) → `Source::Local`, **new**;
  6. a specification with exactly one `/`, whose two segments are non-empty and match
     `[A-Za-z0-9._-]+` and are neither `.` nor `..` → `Source::HuggingFaceRepo`, **new**;
  7. anything else → the existing errors, unchanged.
- `resolve` gains the `HuggingFaceRepo` arm:
  - look the repository up in the curated table; if it is there, use the curated file and
    the curated digest, and verify the digest after the transfer;
  - otherwise list the repository, apply `hf::select_model`, and use the chosen file
    **without** a digest, because none is known;
  - `Ambiguous` and `NoCandidates` become errors whose message names the candidates and
    tells the caller to use `owner/name:file.gguf`;
  - a `Split` selection downloads the first shard, and the existing shard resolution in
    `crates/gguf` finds the rest.
- Add the progress sink, so the caller can observe a transfer:

```rust
pub trait ProgressSink {
    fn on_start(&mut self, url: &str, dest: &std::path::Path);
    fn on_progress(&mut self, received_bytes: u64, total_bytes: Option<u64>);
    fn on_finished(&mut self, path: &std::path::Path, bytes: u64, digest_checked: bool);
    fn on_failed(&mut self, reason: &str);
}

pub struct PrintingSink;   // the behaviour of today's resolve
pub struct NullSink;

pub fn resolve_with(
    spec: &str,
    out_dir: &std::path::Path,
    expect_sha256: Option<&str>,
    sink: &mut dyn ProgressSink,
) -> Result<std::path::PathBuf, String>;

pub fn resolve(spec: &str, out_dir: &std::path::Path, expect_sha256: Option<&str>)
    -> Result<std::path::PathBuf, String>;   // resolve_with(..., &mut PrintingSink)
```

- The transfer keeps the existing discipline: land on `<file>.part`, rename only after
  success and after the digest check.
- The transfer now runs `curl` with `--no-progress-meter` so nothing is printed over the
  GUI, and a monitor thread stats the `.part` file every 250 ms and calls
  `sink.on_progress`. The total size comes from a `HEAD` request before the transfer;
  when it is unavailable, `total_bytes` is `None` and the UI shows a byte count only.

- [ ] **Step 5: Run the tests**

Run: `cargo test --workspace`
Expected: PASS. The number of tests changes because one test was replaced; record the
new count in the corrections table.

- [ ] **Step 6: Commit**

`feat: resolve a bare repository id by listing the repository and refusing an ambiguous choice`

---

### Task 5: The Barracuda package and the hardware probe

**Files:**
- Create: `crates/barracuda/Cargo.toml`
- Create: `crates/barracuda/src/lib.rs`
- Create: `crates/barracuda/src/error.rs`
- Create: `crates/barracuda/src/hardware.rs`
- Create: `crates/barracuda/tests/probe.rs`
- Modify: `Cargo.toml` (add `crates/barracuda` to `members`)

**Interfaces:**
- Consumes: Task 1 (`trace`), Task 3 (`qwen_sm89_runner`).
- Produces: `barracuda::hardware::{Hardware, GpuInfo, HostInfo}`.

- [ ] **Step 1: Write the failing test**

Create `crates/barracuda/tests/probe.rs`:

```rust
use barracuda::hardware::{parse_nvidia_smi_csv, GpuInfo, Hardware, HostInfo};

#[test]
fn the_nvidia_smi_output_is_parsed() {
    let text = "NVIDIA GeForce RTX 4070, 12282, 11000, 8, 9\n";
    let gpus = parse_nvidia_smi_csv(text).expect("the output parses");
    assert_eq!(gpus.len(), 1);
    assert_eq!(gpus[0].name, "NVIDIA GeForce RTX 4070");
    assert_eq!(gpus[0].total_vram_bytes, Some(12282 * 1024 * 1024));
    assert_eq!(gpus[0].free_vram_bytes, Some(11000 * 1024 * 1024));
    assert_eq!(gpus[0].compute_capability, Some((8, 9)));
}

#[test]
fn a_malformed_nvidia_smi_line_is_reported_not_guessed() {
    assert!(parse_nvidia_smi_csv("nonsense\n").is_err());
    assert!(parse_nvidia_smi_csv("").unwrap().is_empty());
}

#[test]
fn an_unknown_value_is_reported_as_unknown() {
    let hw = Hardware::from_parts(vec![GpuInfo { index: 0, name: "x".into(),
        compute_capability: (8, 9), total_vram_bytes: None, free_vram_bytes: None }],
        HostInfo { logical_cores: Some(8), physical_cores: None,
                   total_ram_bytes: None, free_ram_bytes: None });
    assert!(hw.summary().contains("unknown"));
}

#[test]
fn the_probe_never_fails() {
    let hw = Hardware::probe();
    let _ = hw.summary();
}
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cargo test -p barracuda`
Expected: FAIL — `package ID specification `barracuda` did not match any packages`.

- [ ] **Step 3: Create the package**

Create `crates/barracuda/Cargo.toml`:

```toml
[package]
name = "barracuda"
version = "0.1.0"
edition.workspace = true
license = "Apache-2.0"
description = "Barracuda AI Systems Accelerator. A native desktop accelerator for GGUF models."

[lib]
name = "barracuda"
path = "src/lib.rs"

[[bin]]
name = "barracuda"
path = "src/main.rs"

[dependencies]
thiserror.workspace = true
trace = { path = "../crates/trace" }
qwen-sm89-runner = { path = "../.." }
gguf = { path = "../gguf" }
quant = { path = "../quant" }
tokenizer = { path = "../tokenizer" }
model = { path = "../model" }
kernels = { path = "../kernels" }
engine = { path = "../engine" }

[dev-dependencies]
testutil = { path = "../testutil" }
tempfile.workspace = true
```

Add `"crates/barracuda"` to the workspace `members`. Create an empty `src/main.rs` for now
(it is filled in Task 14) and a `src/lib.rs` that declares `pub mod error;` and
`pub mod hardware;`.

- [ ] **Step 4: Implement the probe**

Create `crates/barracuda/src/hardware.rs`:

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuInfo {
    pub index: usize,
    pub name: String,
    pub compute_capability: (u32, u32),
    pub total_vram_bytes: Option<u64>,
    pub free_vram_bytes: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct HostInfo {
    pub logical_cores: Option<usize>,
    pub physical_cores: Option<usize>,
    pub total_ram_bytes: Option<u64>,
    pub free_ram_bytes: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Hardware {
    pub gpus: Vec<GpuInfo>,
    pub host: HostInfo,
}

impl Hardware {
    pub fn probe() -> Hardware;
    pub fn from_parts(gpus: Vec<GpuInfo>, host: HostInfo) -> Hardware;
    pub fn summary(&self) -> String;
}

/// Parses the CSV form of `nvidia-smi --query-gpu=… --format=csv,noheader,nounits`.
pub fn parse_nvidia_smi_csv(text: &str) -> Result<Vec<GpuInfo>, String>;
```

Rules:

- `probe()` never fails and never panics. It tries, in order:
  1. the CUDA driver API through `cudarc` for the device name, the compute capability
     and the total memory;
  2. `nvidia-smi --query-gpu=name,memory.total,memory.free,compute_cap
     --format=csv,noheader,nounits`, parsed by `parse_nvidia_smi_csv`, for the free
     memory and for every device when there is more than one;
  3. nothing, in which case `gpus` is empty.
  If the cudarc API names do not match cudarc 0.19, use path 2 alone and record it in the
  corrections table. The nvidia-smi path is fully specified here and fully tested, so it
  is a complete fallback, not a stub.
- Free VRAM that cannot be read is `None`, never a guess. The summary prints `unknown`.
- Host logical cores come from `std::thread::available_parallelism()`.
- Host total and free memory come from a direct `GlobalMemoryStatusEx` declaration
  (proposal P-12). Declare it inside an `extern "system"` block with
  `#[link(name = "kernel32")]` and a local `#[repr(C)]` struct whose fields match the
  documented layout: `dwLength` (u32), `dwMemoryLoad` (u32), `ullTotalPhys` (u64),
  `ullAvailPhys` (u64), `ullTotalPageFile` (u64), `ullAvailPageFile` (u64),
  `ullTotalVirtual` (u64), `ullAvailVirtual` (u64), `ullAvailExtendedVirtual` (u64).
  A failure is `None`, never a wrong number.
- Physical cores come from `GetLogicalProcessorInformation` and the
  `RelationProcessorCore` entries. If the call cannot be made or the layout is not
  confirmed, report `None` and record it in the corrections table.
- `summary()` returns one line, for example
  `gpu 0 NVIDIA GeForce RTX 4070 (sm_89) total 12003 MiB free 10742 MiB | cpu 8 logical cores, 4 physical, 32768 MiB total RAM`.
  Unknown parts print `unknown`.

- [ ] **Step 5: Run the tests**

Run: `cargo test -p barracuda`
Expected: PASS — 4 tests.

- [ ] **Step 6: Commit**

`feat: probe the hardware for the Barracuda runtime`

---

### Task 6: The tuning policy

**Files:**
- Create: `crates/barracuda/src/tuning.rs`
- Create: `crates/barracuda/tests/tuning.rs`
- Modify: `crates/barracuda/src/lib.rs`

**Interfaces:**
- Consumes: Task 5 (`Hardware`), the existing `model::plan` planner.
- Produces: `barracuda::tuning::{Candidate, Configuration, BackendChoice, choose, candidates, TuningError, ATTENTION_POSITION_CAP}`.

- [ ] **Step 1: Write the failing test**

Create `crates/barracuda/tests/tuning.rs`:

```rust
use barracuda::tuning::{choose, BackendChoice, Candidate, TuningError, ATTENTION_POSITION_CAP};

fn c(name: &str, fits: bool, tps: Option<f64>) -> Candidate {
    Candidate {
        name: name.into(),
        backend: BackendChoice::Cuda,
        ctx: 2048,
        vram_budget_bytes: 1 << 30,
        fits,
        measured_tps: tps,
    }
}

#[test]
fn the_fastest_measured_fitting_candidate_is_chosen() {
    let cands = vec![c("a", true, Some(10.0)), c("b", true, Some(12.0)), c("c", true, Some(11.0))];
    let chosen = choose(&cands).expect("a candidate is chosen");
    assert_eq!(chosen.name, "b");
}

#[test]
fn a_candidate_that_does_not_fit_is_never_chosen() {
    let cands = vec![c("a", false, Some(99.0)), c("b", true, Some(1.0))];
    let chosen = choose(&cands).expect("a candidate is chosen");
    assert_eq!(chosen.name, "b");
}

#[test]
fn nothing_fitting_is_refused_with_the_budget() {
    let cands = vec![c("a", false, Some(99.0))];
    let err = choose(&cands).unwrap_err();
    assert!(matches!(err, TuningError::NothingFits { .. }));
}

#[test]
fn a_missing_measurement_falls_back_to_the_first_fitting_candidate() {
    let cands = vec![c("a", false, None), c("b", true, None)];
    let chosen = choose(&cands).expect("a candidate is chosen");
    assert_eq!(chosen.name, "b");
}

#[test]
fn ties_are_broken_by_the_candidate_order() {
    let cands = vec![c("a", true, Some(12.0)), c("b", true, Some(12.0))];
    let chosen = choose(&cands).expect("a candidate is chosen");
    assert_eq!(chosen.name, "a");
}

#[test]
fn the_attention_cap_is_the_context_ceiling() {
    assert_eq!(ATTENTION_POSITION_CAP, 12_288);
}
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cargo test -p barracuda`
Expected: FAIL — `unresolved import barracuda::tuning`.

- [ ] **Step 3: Implement the policy**

Create `crates/barracuda/src/tuning.rs`:

```rust
/// The ceiling of the CUDA attention path, as recorded in the slice-1 plan
/// notes. A candidate above it is never offered.
pub const ATTENTION_POSITION_CAP: usize = 12_288;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendChoice { Cuda, CpuRef }

#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    pub name: String,
    pub backend: BackendChoice,
    pub ctx: usize,
    pub vram_budget_bytes: u64,
    pub fits: bool,
    pub measured_tps: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Configuration {
    pub name: String,
    pub backend: BackendChoice,
    pub ctx: usize,
    pub vram_budget_bytes: u64,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TuningError {
    NothingFits { candidates: Vec<String> },
    NoCandidate,
}

/// The ordered candidate list.
pub fn candidates(hw: &Hardware, plan_for: &dyn Fn(usize) -> Option<MemoryPlan>) -> Vec<Candidate>;

/// The pure selection function.
pub fn choose(candidates: &[Candidate]) -> Result<Configuration, TuningError>;
```

Rules:

- `candidates` is ordered and deterministic: the CUDA backend first, at the context
  lengths `[512, 1024, 2048, 4096, 8192, 12288]`, each clamped to
  `ATTENTION_POSITION_CAP`, then the CPU reference backend at the same context lengths.
  Every candidate's `fits` comes from `model::plan` for that context and the probed free
  VRAM. A candidate whose context is above the cap is not produced at all.
- The VRAM budget of a candidate is the probed free VRAM, minus a reserve of
  `max(256 MiB, free / 20)` — the same reserve the existing planner uses.
- When there is no GPU at all, only the CPU candidates are produced.
- `choose` picks the candidate with the highest measured rate among those that fit and
  have a measurement. Ties are broken by the candidate order. When no candidate has a
  measurement, the first fitting candidate is chosen with the reason
  `"no measurement was taken"`. When nothing fits, `NothingFits` carries every
  candidate's name and budget so the message can be printed.
- The `reason` string states which rule produced the choice, for example
  `"fastest measured: 10.44 tok/s over 16 calibration tokens"`.

- [ ] **Step 4: Run the tests**

Run: `cargo test -p barracuda`
Expected: PASS — 10 tests.

- [ ] **Step 5: Commit**

`feat: choose the operating configuration by measurement`

---

### Task 7: The runtime — sessions, workers and the trace wiring

**Files:**
- Create: `crates/barracuda/src/runtime.rs`
- Create: `crates/barracuda/src/error.rs`
- Modify: `crates/barracuda/src/lib.rs`
- Modify: `crates/testutil/src/lib.rs` (add the tokenizer-bearing fixture)
- Create: `crates/barracuda/tests/end_to_end.rs`

**Interfaces:**
- Consumes: Tasks 1, 4, 5, 6; the existing `engine`, `model`, `tokenizer` crates.
- Produces: `barracuda::runtime::{Runtime, Command, CallParams, RuntimeError}`.

- [ ] **Step 1: Write the failing test**

First add the fixture helper to `crates/testutil/src/lib.rs`:

```rust
/// The tiny qwen3 fixture, with a byte-level tokenizer so that a prompt can
/// be encoded. The plain fixture carries no tokenizer metadata, and the
/// tokenizer refuses it.
pub fn qwen3_fixture_seeded_with_tokenizer(seed: u32) -> Vec<u8> { /* … */ }
```

Build it from `qwen3_fixture_seeded` by adding the metadata keys
`tokenizer.ggml.model` = `"gpt2"`, `tokenizer.ggml.tokens` (one entry per byte, as a
`Value::String`), `tokenizer.ggml.token_type` (all `1`) and `tokenizer.ggml.merges`
(empty). Reuse the token vocabulary that `crates/tokenizer`'s own tests use where it can
be reused; otherwise the 256 single-byte entries above. Assert in the helper's own test
that a short ASCII string round-trips through the tokenizer.

Then create `crates/barracuda/tests/end_to_end.rs`:

```rust
use barracuda::runtime::{CallParams, Runtime};
use trace::EventKind;

/// Waits until the trace holds an event that satisfies `done`, or gives up.
fn wait_for(rt: &Runtime, id: trace::TraceId, done: impl Fn(&[trace::Event]) -> bool) -> Vec<trace::Event> {
    for _ in 0..600 {
        let events = rt.registry().events_since(id, 0);
        if done(&events) {
            return events;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    panic!("the trace never reached the expected state");
}

#[test]
fn a_load_and_a_call_produce_one_trace_with_the_documented_events() {
    let dir = std::env::temp_dir().join(format!("barracuda-e2e-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let model = dir.join("tiny.gguf");
    std::fs::write(&model, testutil::qwen3_fixture_seeded_with_tokenizer(7)).unwrap();

    let rt = Runtime::new();
    let handle = rt.load(&model.to_string_lossy());

    let events = wait_for(&rt, handle.id(), |e| {
        e.iter().any(|x| matches!(x.kind, EventKind::EngineReady { .. }))
            || e.iter().any(|x| matches!(x.kind, EventKind::ResolveRefused { .. }))
    });
    assert!(
        !events.iter().any(|x| matches!(x.kind, EventKind::ResolveRefused { .. })),
        "the tiny fixture must load: {events:?}"
    );
    assert!(events.iter().any(|x| matches!(x.kind, EventKind::TraceStarted { .. })));
    assert!(events.iter().any(|x| matches!(x.kind, EventKind::ResolveChosen { .. })));
    assert!(events.iter().any(|x| matches!(x.kind, EventKind::BackendChosen { .. })));

    rt.call(handle.id(), "hello", CallParams::default()).unwrap();
    let events = wait_for(&rt, handle.id(), |e| {
        e.iter().any(|x| matches!(x.kind, EventKind::CallFinished { .. }))
            || e.iter().any(|x| matches!(x.kind, EventKind::CallFailed { .. }))
    });
    assert!(events.iter().any(|x| matches!(x.kind, EventKind::Token { .. })));

    rt.shutdown();
    std::fs::remove_dir_all(&dir).unwrap();
}
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cargo test -p barracuda --test end_to_end`
Expected: FAIL — no `barracuda::runtime` module.

- [ ] **Step 3: Implement the runtime**

Create `crates/barracuda/src/runtime.rs`:

```rust
#[derive(Debug, Clone, PartialEq)]
pub struct CallParams {
    pub ctx: Option<usize>,
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub max_tokens: usize,
    pub seed: Option<u64>,
}
impl Default for CallParams { /* greedy, 64 tokens, ctx from the configuration */ }

#[derive(Debug, Clone, PartialEq)]
pub enum RuntimeError {
    NoSuchTrace,
    Busy,
    Invalid(String),
}

pub struct Runtime { /* the registry, the session table, the worker handles */ }

impl Runtime {
    pub fn new() -> Runtime;
    pub fn registry(&self) -> &TraceRegistry;
    pub fn load(&self, spec: &str) -> TraceHandle;   // starts a worker thread
    pub fn call(&self, id: TraceId, prompt: &str, params: CallParams) -> Result<(), RuntimeError>;
    pub fn shutdown(&self);
}
```

Worker rules:

- One worker thread per session. The worker owns the model, the engine and the backend;
  the UI thread never touches them.
- The worker's sequence for a load, each step emitting exactly one event:
  `TraceStarted` (already emitted by `start_trace`) → `ResolveStarted` →
  `ResolveChosen` or `ResolveRefused` → `DownloadStarted` … `DownloadFinished` when a
  transfer happened → `OpenStarted` → `OpenFinished` → `PlanComputed` →
  `ProbeFinished` → `TuneSelected` → `BackendChosen` → `EngineReady`.
- A refusal at any step ends the trace with the reason in `ResolveRefused` or
  `CallFailed`, verbatim, and no further events.
- A call emits `CallStarted`, then one `Token` per token, then `CallFinished` with the
  token count, the elapsed milliseconds and the measured rate.
- The engine is built on the CPU reference backend in the tests and on the CUDA backend
  when the tuner chooses it. The CPU reference is the oracle and always available.
- The worker never blocks the UI: it sends commands through a queue and reports through
  the trace.

- [ ] **Step 4: Run the tests**

Run: `cargo test --workspace`
Expected: PASS. The end-to-end test runs on the CPU reference backend with the tiny
fixture, so it needs no GPU.

- [ ] **Step 5: Commit**

`feat: run sessions on worker threads and record them as traces`

---

### Task 8: Model acquisition — progress into the trace

**Files:**
- Create: `crates/barracuda/src/download.rs`
- Create: `crates/barracuda/tests/download.rs`
- Modify: `crates/barracuda/src/lib.rs`
- Modify: `crates/barracuda/src/runtime.rs` (wire the download into the load path)

**Interfaces:**
- Consumes: Tasks 4 and 7.
- Produces: `barracuda::download::{acquire, Acquired, DownloadError}`.

- [ ] **Step 1: Write the failing test**

Create `crates/barracuda/tests/download.rs`:

```rust
use barracuda::download::{destination_for, DestinationPolicy};

#[test]
fn a_local_path_is_used_as_it_is() {
    let p = destination_for("G:\\models\\model.gguf", DestinationPolicy::default())
        .expect("a local path is accepted");
    assert_eq!(p.to_string_lossy(), "G:\\models\\model.gguf");
}

#[test]
fn a_repository_file_lands_in_the_models_directory() {
    let p = destination_for(
        "unsloth/Qwen3-0.6B-GGUF:Qwen3-0.6B-IQ4_XS.gguf",
        DestinationPolicy { models_dir: std::path::PathBuf::from("G:\\models") },
    ).expect("a repository file is accepted");
    assert!(p.ends_with("Qwen3-0.6B-IQ4_XS.gguf"));
    assert!(p.starts_with("G:\\models"));
}

#[test]
fn a_file_name_that_would_escape_the_models_directory_is_refused() {
    let err = destination_for("o/n:../escape.gguf", DestinationPolicy::default()).unwrap_err();
    assert!(err.to_string().contains("escape"));
}
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cargo test -p barracuda --test download`
Expected: FAIL — no `barracuda::download` module.

- [ ] **Step 3: Implement the acquisition**

Create `crates/barracuda/src/download.rs`:

```rust
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DestinationPolicy { pub models_dir: std::path::PathBuf }

impl Default for DestinationPolicy {
    fn default() -> Self {
        // $BARRACUDA_MODELS_DIR when it is set, otherwise the per-user models
        // directory under LOCALAPPDATA. Never a hard-coded drive letter.
        Self { models_dir: default_models_dir() }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Acquired {
    pub path: std::path::PathBuf,
    pub bytes: u64,
    pub digest_checked: bool,
    pub source: SourceKind,
}

/// The path a reference will land on, without touching the network.
pub fn destination_for(spec: &str, policy: DestinationPolicy) -> Result<std::path::PathBuf, DownloadError>;

/// Resolve and, when needed, download, reporting every step through the sink.
pub fn acquire(
    spec: &str,
    policy: &DestinationPolicy,
    sink: &mut dyn ProgressSink,
    trace: &TraceHandle,
) -> Result<Acquired, DownloadError>;
```

Rules:

- `acquire` delegates the resolution and the transfer to
  `qwen_sm89_runner::model_ref::resolve_with`, and turns the sink callbacks into trace
  events: `on_start` → `DownloadStarted`, `on_progress` → `DownloadProgress`,
  `on_finished` → `DownloadFinished`, `on_failed` → `ResolveRefused`.
- `DownloadFinished` carries `digest_checked` exactly as the resolver reports it. The
  product never claims a digest check it did not perform.
- A destination file name that contains a path separator, or that is `..`, is refused.
- The models directory is created when it does not exist.
- A file that is already present is never downloaded again; the resolver already
  guarantees this, and the trace records `DownloadFinished` with the existing size.

- [ ] **Step 4: Run the tests**

Run: `cargo test -p barracuda`
Expected: PASS.

- [ ] **Step 5: Commit**

`feat: acquire models and report the transfer into the trace`

---

### Task 9: The branding and legal lines, the checks and the release gate

**Files:**
- Create: `crates/barracuda/src/branding.rs`
- Create: `crates/barracuda/build.rs`
- Create: `crates/barracuda/tests/legal_lines.rs`
- Modify: `crates/barracuda/src/lib.rs`
- Modify: `crates/barracuda/Cargo.toml` (the build script)

**Interfaces:**
- Consumes: nothing beyond the workspace.
- Produces: `barracuda::branding::{PRODUCT_NAME, SHORT_NAME, DIVISION_LINE, COPYRIGHT_LINE, LICENSE_NOTICE, NO_WARRANTY, legal_lines, unverified_lines, is_placeholder, version_line}`.

**This task contains the one item that is blocked on the owner.** The division line's
text is unknown. It is carried as the explicit placeholder below, and no substitute may
be invented. The task is complete when the constants and the checks are in place; the
**release gate** stays red until the owner supplies the text.

- [ ] **Step 1: Write the failing test**

Create `crates/barracuda/tests/legal_lines.rs`:

```rust
use barracuda::branding::*;

#[test]
fn the_product_name_is_exact() {
    assert_eq!(PRODUCT_NAME, "Barracuda AI Systems Accelerator");
}

#[test]
fn the_copyright_line_is_exact() {
    assert_eq!(COPYRIGHT_LINE, "© 2026 Tico Internet LLC. All rights reserved.");
}

#[test]
fn the_licence_notice_matches_the_repository_licence() {
    let licence = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../LICENSE")
    ).expect("the repository licence is readable");
    assert!(normalise(&licence).contains(&normalise(&LICENSE_NOTICE)),
        "the notice is not the licence's");
}

#[test]
fn the_no_warranty_line_matches_the_repository_licence() {
    let licence = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../LICENSE")
    ).expect("the repository licence is readable");
    assert!(normalise(&licence).contains(&normalise(&NO_WARRANTY)),
        "the no-warranty line is not the licence's");
}

#[test]
fn no_legal_line_claims_a_registration_or_a_certification() {
    for line in legal_lines() {
        for forbidden in ["®", "™", "Registered", "U.S. Reg", "Patent", "Certified", "ISO 9001"] {
            assert!(!line.contains(forbidden), "{forbidden:?} found in {line:?}");
        }
    }
}

#[test]
fn the_division_line_is_flagged_until_the_owner_supplies_it() {
    assert!(is_placeholder(DIVISION_LINE));
    assert_eq!(unverified_lines(), vec!["division line"]);
}

#[test]
fn the_version_line_names_a_version_and_a_commit_or_unknown() {
    let line = version_line();
    assert!(line.starts_with(PRODUCT_NAME));
    assert!(line.contains(env!("CARGO_PKG_VERSION")));
    assert!(line.contains("commit "));
}
```

`normalise` is a local helper in the test that collapses runs of whitespace to a single
space and trims, because the `LICENSE` appendix wraps its text across lines:

```rust
fn normalise(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cargo test -p barracuda --test legal_lines`
Expected: FAIL — no `barracuda::branding` module.

- [ ] **Step 3: Implement the branding module**

Create `crates/barracuda/src/branding.rs` with these constants, **character for
character**:

```rust
pub const PRODUCT_NAME: &str = "Barracuda AI Systems Accelerator";
pub const SHORT_NAME: &str = "Barracuda";

/// PLACEHOLDER — the division line's text is not known. It is to be supplied
/// by the owner. No substitute may be invented, and this placeholder must be
/// rendered verbatim until the real text is supplied.
pub const DIVISION_LINE: &str = "DIVISION LINE — to be supplied by the owner; no substitute may be invented";

pub const COPYRIGHT_LINE: &str = "© 2026 Tico Internet LLC. All rights reserved.";

pub const LICENSE_NOTICE: &str = "Licensed under the Apache License, Version 2.0 (the \"License\"); you may not use this file except in compliance with the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0";

pub const NO_WARRANTY: &str = "Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an \"AS IS\" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language governing permissions and limitations under the License.";

pub const PLACEHOLDER_MARKER: &str = "to be supplied by the owner";
```

And these functions:

```rust
pub fn is_placeholder(line: &str) -> bool;
/// The legal lines, in the order they are rendered.
pub fn legal_lines() -> Vec<&'static str>;
/// The names of the lines that are still placeholders.
pub fn unverified_lines() -> Vec<&'static str>;
/// The version, build and commit line.
pub fn version_line() -> String;
```

`legal_lines()` returns, in order: `PRODUCT_NAME`, `DIVISION_LINE`, `COPYRIGHT_LINE`,
`LICENSE_NOTICE`, `NO_WARRANTY`. The version line is not a legal line and is not in that
list; it is rendered separately.

`unverified_lines()` returns the names of the placeholder lines: `"division line"` while
`DIVISION_LINE` is the placeholder, and the empty list once the owner has replaced it.

- [ ] **Step 4: Implement the version line and its build script**

Create `crates/barracuda/build.rs`:

- it prints `cargo:rerun-if-changed=build.rs` and `cargo:rerun-if-changed=../.git/HEAD`;
- it runs `git rev-parse --short HEAD`; on success it emits
  `cargo:rustc-env=BARRACUDA_COMMIT=<hash>`; on failure it emits
  `cargo:rustc-env=BARRACUDA_COMMIT=unknown`;
- it runs `git status --porcelain`; when the output is not empty it appends `-dirty` to
  the commit, so the line never claims a clean tree that was not clean;
- it emits `cargo:rustc-env=BARRACUDA_BUILD_DATE=<RFC 3339 UTC timestamp>` from the build
  time, or from `SOURCE_DATE_EPOCH` when that variable is set;
- it never fails the build. A missing git is `unknown`, not a fabricated hash.

`version_line()` then returns:

```
{PRODUCT_NAME} {version} (build {build_date}, commit {commit})
```

where `{version}` is `env!("CARGO_PKG_VERSION")`, `{build_date}` is
`env!("BARRACUDA_BUILD_DATE")` and `{commit}` is `env!("BARRACUDA_COMMIT")`.

Add `build = "build.rs"` to the `[package]` section of `crates/barracuda/Cargo.toml`.

- [ ] **Step 5: Run the tests**

Run: `cargo test -p barracuda --test legal_lines`
Expected: PASS. The division-line test passes **because** the placeholder is in place and
is correctly reported as unverified.

- [ ] **Step 6: Commit**

`feat: add the branding lines with a check that every line is true`

- [ ] **Step 7: BLOCKED — the division line**

The release gate (`barracuda.exe legal-check`, Task 14) exits non-zero while
`unverified_lines()` is not empty. It stays red until the owner supplies the division
line's text.

- [ ] **Step 8: When the owner supplies the text**

Replace the value of `DIVISION_LINE` with the owner's text, character for character.
Then:

- update `the_division_line_is_flagged_until_the_owner_supplies_it` to assert
  `!is_placeholder(DIVISION_LINE)` and `unverified_lines().is_empty()`;
- re-run `cargo test -p barracuda --test legal_lines` — it must pass;
- record the change in the corrections table.

Do not proceed past this step with a substitute line. A line that was not supplied by
the owner is a false legal claim, and the whole point of the branding boundary is that
every line is true.

**Commit:** `docs: replace the division line placeholder with the supplied text`

---

### Task 10: The settings and the trace files

**Files:**
- Create: `crates/barracuda/src/persist.rs`
- Create: `crates/barracuda/tests/persist.rs`
- Modify: `crates/barracuda/src/lib.rs`

**Interfaces:**
- Consumes: Tasks 2, 3.
- Produces: `barracuda::persist::{Settings, PersistError, default_settings_path, default_traces_dir, write_trace_jsonl, read_trace_jsonl}`.

- [ ] **Step 1: Write the failing test**

Create `crates/barracuda/tests/persist.rs`:

```rust
use barracuda::persist::*;

#[test]
fn the_settings_round_trip() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settings.json");
    let mut s = Settings::default();
    s.last_models.push("owner/name:file.gguf".into());
    s.theme = "Light".into();
    s.save(&path).unwrap();
    let back = Settings::load(&path).unwrap();
    assert_eq!(back.last_models, s.last_models);
    assert_eq!(back.theme, s.theme);
}

#[test]
fn a_missing_settings_file_gives_the_defaults() {
    let dir = tempfile::tempdir().unwrap();
    let s = Settings::load(&dir.path().join("nope.json")).unwrap();
    assert_eq!(s, Settings::default());
}

#[test]
fn a_malformed_settings_file_is_reported_not_discarded() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("settings.json");
    std::fs::write(&path, "{not json").unwrap();
    assert!(Settings::load(&path).is_err());
}

#[test]
fn a_trace_is_written_and_read_back() {
    let dir = tempfile::tempdir().unwrap();
    let events = vec![trace::Event { seq: 1, at: std::time::UNIX_EPOCH,
        level: trace::Level::Info, kind: trace::EventKind::Note { text: "hello".into() } }];
    let path = write_trace_jsonl(dir.path(), 42, &events).unwrap();
    assert!(path.to_string_lossy().contains("42"));
    let back = read_trace_jsonl(&path).unwrap();
    assert_eq!(back.len(), 1);
    assert_eq!(back[0].seq, 1);
}
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cargo test -p barracuda --test persist`
Expected: FAIL — no `barracuda::persist` module.

- [ ] **Step 3: Implement the persistence**

Create `crates/barracuda/src/persist.rs`:

```rust
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    pub theme: String,
    pub last_models: Vec<String>,
    pub models_dir: Option<std::path::PathBuf>,
    pub window: Option<WindowGeometry>,
    pub calibration: Option<CalibrationRecord>,
}
impl Default for Settings { /* "Dark", empty, none */ }

#[derive(Debug, Clone, PartialEq)]
pub struct WindowGeometry { pub width: f32, pub height: f32 }

#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationRecord { pub at_unix: u64, pub candidates: Vec<CalibrationEntry> }

#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationEntry { pub name: String, pub tokens_per_second: f64, pub chosen: bool }

#[derive(Debug, Clone, PartialEq)]
pub struct PersistError { pub message: String }

impl Settings {
    pub fn load(path: &std::path::Path) -> Result<Settings, PersistError>;
    pub fn save(&self, path: &std::path::Path) -> Result<(), PersistError>;
}

/// %APPDATA%\Barracuda\settings.json
pub fn default_settings_path() -> std::path::PathBuf;
/// %LOCALAPPDATA%\Barracuda\traces
pub fn default_traces_dir() -> std::path::PathBuf;
pub fn write_trace_jsonl(dir: &std::path::Path, id: u64, events: &[trace::Event]) -> Result<std::path::PathBuf, PersistError>;
pub fn read_trace_jsonl(path: &std::path::Path) -> Result<Vec<trace::Event>, PersistError>;
```

Rules:

- The settings file is JSON, written with the in-tree JSON writer, one key per line.
- A missing file is not an error: the defaults are returned.
- A malformed file **is** an error. The file is never silently discarded and never
  overwritten without a word.
- Writing the settings file is atomic: write to `settings.json.tmp`, then rename.
- `read_trace_jsonl` parses each line with the in-tree JSON module and rebuilds the
  events. It is used by the trace-file reader in the UI.
- Nothing secret is stored. There is no credential field, and no token support is added.

- [ ] **Step 4: Run the tests**

Run: `cargo test -p barracuda`
Expected: PASS.

- [ ] **Step 5: Commit**

`feat: persist the settings and the trace files`

---

### Task 11: The theme

**Files:**
- Create: `crates/barracuda/src/ui/mod.rs`
- Create: `crates/barracuda/src/ui/theme.rs`
- Modify: `crates/barracuda/src/lib.rs`

**Interfaces:**
- Consumes: the `egui` dependency, added in this task.
- Produces: `barracuda::ui::theme::{ThemeChoice, Palette, palette, apply, contrast_ratio}`.

- [ ] **Step 1: Add the GUI dependency**

Add to `crates/barracuda/Cargo.toml`:

```toml
eframe = { version = "0.29", default-features = false, features = ["glow", "default_fonts"] }
egui = "0.29"
```

Use one matched pair of `eframe` and `egui` of the same minor version. If the pinned
version does not build on this machine, change the version and record the change in the
corrections table; do not leave the two crates at different versions.

- [ ] **Step 2: Write the failing test**

Create `crates/barracuda/src/ui/theme.rs` with a `#[cfg(test)] mod tests` holding:

```rust
#[test]
fn the_text_contrasts_with_the_background() {
    for choice in [ThemeChoice::Dark, ThemeChoice::Light] {
        let p = palette(choice);
        assert!(contrast_ratio(p.text, p.background) >= 4.5,
            "{choice:?} text contrast is too low");
        assert!(contrast_ratio(p.error, p.background) >= 3.0);
    }
}
```

- [ ] **Step 3: Implement the theme**

Create `crates/barracuda/src/ui/theme.rs`:

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThemeChoice { Dark, Light, System }
impl ThemeChoice { pub fn parse(name: &str) -> Option<ThemeChoice>; }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Palette {
    pub background: egui::Color32,
    pub panel: egui::Color32,
    pub text: egui::Color32,
    pub dim: egui::Color32,
    pub accent: egui::Color32,
    pub warn: egui::Color32,
    pub error: egui::Color32,
}

pub fn palette(choice: ThemeChoice) -> Palette;
pub fn apply(ctx: &egui::Context, choice: ThemeChoice);
/// The WCAG relative-luminance contrast ratio between two colours.
pub fn contrast_ratio(a: egui::Color32, b: egui::Color32) -> f32;
```

Rules:

- Two palettes, one dark and one light. The colours are a starting point and the owner
  may overrule them; they are not a brand guideline.
- `contrast_ratio` follows the WCAG 2.1 definition: the relative luminance of each
  colour, `(L1 + 0.05) / (L2 + 0.05)` with `L2` the lighter one.
- `apply` sets the `egui::Visuals` for the chosen palette and returns the fonts and
  spacing it changed, so the caller can log it.

- [ ] **Step 4: Run the tests**

Run: `cargo test -p barracuda`
Expected: PASS — the contrast test and the existing tests.

- [ ] **Step 5: Commit**

`feat: add the Barracuda theme with a checked contrast ratio`

---

### Task 12: The view model

**Files:**
- Create: `crates/barracuda/src/ui/view_model.rs`
- Create: `crates/barracuda/tests/view_model.rs`
- Modify: `crates/barracuda/src/ui/mod.rs`

**Interfaces:**
- Consumes: Task 1 (`Event`, `EventKind`), Task 6 (`TuneCandidate`).
- Produces: `barracuda::ui::view_model::{TraceSummary, TraceDetail, TimelineRow, CallSummary, TraceState, summarise, detail, describe}`.

This is the egui-free projection of a trace (proposal P-13). Everything the UI shows is
computed here, so it can be tested without a display.

- [ ] **Step 1: Write the failing test**

Create `crates/barracuda/tests/view_model.rs`:

```rust
use barracuda::ui::view_model::*;
use trace::{Event, EventKind, Level};

fn ev(seq: u64, kind: EventKind) -> Event {
    Event { seq, at: std::time::UNIX_EPOCH, level: Level::Info, kind }
}

#[test]
fn a_failed_call_is_shown_with_its_reason_verbatim() {
    let d = detail(&[
        ev(1, EventKind::CallFailed { call_id: 3, reason: "out of memory".into() }),
    ]);
    assert_eq!(d.errors, vec!["out of memory".to_string()]);
}

#[test]
fn the_tokens_of_a_call_are_joined_in_order() {
    let d = detail(&[
        ev(1, EventKind::CallStarted { call_id: 3, prompt: "hi".into(), params: "greedy".into() }),
        ev(2, EventKind::Token { call_id: 3, index: 0, token_id: 1, text: "a".into() }),
        ev(3, EventKind::Token { call_id: 3, index: 1, token_id: 2, text: "b".into() }),
        ev(4, EventKind::CallFinished { call_id: 3, tokens: 2, elapsed_ms: 100, tokens_per_second: 20.0 }),
    ]);
    assert_eq!(d.calls.len(), 1);
    assert_eq!(d.calls[0].output, "ab");
    assert_eq!(d.calls[0].tokens, 2);
    assert_eq!(d.calls[0].tokens_per_second, 20.0);
}

#[test]
fn the_summary_counts_the_calls_and_the_dropped_events() {
    let s = summarise(trace::TraceId(1), &[
        ev(1, EventKind::CallStarted { call_id: 1, prompt: "a".into(), params: "greedy".into() }),
        ev(2, EventKind::CallFinished { call_id: 1, tokens: 1, elapsed_ms: 10, tokens_per_second: 100.0 }),
    ], 0);
    assert_eq!(s.calls, 1);
    assert_eq!(s.events, 2);
    assert_eq!(s.dropped, 0);
}

#[test]
fn the_description_of_a_tuning_event_names_the_winner() {
    let text = describe(&EventKind::TuneSelected {
        candidates: vec![trace::TuneCandidate { name: "cuda ctx=2048".into(),
            tokens_per_second: Some(10.44), fits: true, chosen: true }],
        chosen: "cuda ctx=2048".into(),
        reason: "fastest measured".into(),
    });
    assert!(text.contains("cuda ctx=2048"));
    assert!(text.contains("10.44"));
}
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cargo test -p barracuda --test view_model`
Expected: FAIL — no `barracuda::ui::view_model` module.

- [ ] **Step 3: Implement the view model**

Create `crates/barracuda/src/ui/view_model.rs` with the types named in the interface
block and these rules:

- `summarise(id: TraceId, events: &[Event], dropped: u64) -> TraceSummary` returns the title
  (the model reference when the trace has a `TraceStarted` event, otherwise the trace
  id), the state, the number of calls, the number of events and the number of dropped
  events, which the caller passes in because only the registry knows it.
- `detail(events)` groups the events by call id, in the order the calls started, and
  builds:
  - `header`: the key facts of the trace as `(label, value)` pairs — the reference, the
    resolved path, the architecture, the context length, the device bytes, the chosen
    configuration;
  - `timeline`: one row per event, with its sequence number, its time, its level and the
    description of its kind;
  - `calls`: one entry per call, with the prompt, the parameters, the joined output, the
    token count, the elapsed time, the rate, and the failure reason when it failed;
  - `errors`: every refusal and every failure, **verbatim**, in the order they happened.
- `describe(kind)` returns one human-readable line per event kind. It never invents a
  value: a field that is absent is simply absent from the line.
- `TraceState` is derived from the events: `Resolving` after `ResolveStarted`,
  `Downloading` after `DownloadStarted`, `Loading` after `OpenStarted`, `Ready` after
  `EngineReady`, `Failed` after a refusal or a failure.

- [ ] **Step 4: Run the tests**

Run: `cargo test -p barracuda`
Expected: PASS.

- [ ] **Step 5: Commit**

`feat: project traces into an egui-free view model`

---

### Task 13: The eframe application — one tab per trace

**Files:**
- Create: `crates/barracuda/src/ui/app.rs`
- Create: `crates/barracuda/src/ui/trace_tab.rs`
- Create: `crates/barracuda/src/ui/about.rs`
- Modify: `crates/barracuda/src/ui/mod.rs`

**Interfaces:**
- Consumes: Tasks 7, 10, 11, 12.
- Produces: `barracuda::ui::app::BarracudaApp`.

- [ ] **Step 1: Write the application**

`BarracudaApp` holds the `Runtime`, the `TraceRegistry`, the settings, the theme choice
and the index of the selected tab.

```rust
pub struct BarracudaApp {
    runtime: Runtime,
    settings: Settings,
    theme: ThemeChoice,
    selected: usize,
}
```

`impl eframe::App for BarracudaApp` implements:

- `update`: applies the theme, then paints:
  - a `TopBottomPanel::top` with the window title and the trace tab bar;
  - a `SidePanel::left` with the list of traces, newest first, each a selectable label
    showing the title and the state;
  - the `CentralPanel` with the selected trace: the header, the timeline, the calls and
    the errors;
  - a `Window::new("About")` holding the branding and legal lines, verbatim, with the
    version line underneath.
- `on_exit`: saves the settings and shuts the runtime down.

Rules:

- **One tab per trace.** The tab bar holds one entry for every trace the registry knows,
  in creation order, and the tab title is the trace's short label. Adding a trace adds a
  tab; a trace never shares a tab with another.
- The tab bar is built from `egui::SelectableLabel`s in a `TopBottomPanel`, or from
  `egui::Tabs` when the resolved egui version provides it. Choose one when the version
  is pinned and record the choice in the corrections table. Both satisfy the constraint.
- The application **never blocks**. Every frame it reads the events it has not seen from
  the registry and repaints. A load or a call is issued by sending a command to the
  runtime, and the result arrives as trace events.
- The window title is the product name. The title bar does not carry a version string;
  the version line lives in the About panel, so there is one place where it can be
  wrong and one place where it is checked.
- `egui::Context::set_fonts` is left at the default. No font is bundled, so the binary
  carries no font licence question.

- [ ] **Step 2: Verify that it builds**

Run: `cargo build -p barracuda`
Expected: a successful build. A GUI that cannot be built is not a GUI.

- [ ] **Step 3: Verify it on the machine — this step is manual**

There is no display in an automated environment, so the GUI is checked by a person on the
machine. Run:

```
cargo run -p barracuda
```

and confirm, one item at a time:

1. the window opens and its title is `Barracuda AI Systems Accelerator`;
2. loading a model adds a tab, and each load adds its own tab;
3. the tab shows the timeline, the chosen configuration and the errors;
4. a call streams its tokens into the tab;
5. the About panel shows every legal line, verbatim, including the division-line
   placeholder while it is still the placeholder;
6. closing and reopening the window restores the theme and the window size.

Record the result of each item in the acceptance note of Task 16. If an item fails, fix
it in this task and record the correction.

- [ ] **Step 4: Commit**

`feat: show every trace in its own tab`

---

### Task 14: The binary — the GUI and the headless modes

**Files:**
- Create: `crates/barracuda/src/main.rs`
- Modify: `crates/barracuda/src/lib.rs`

**Interfaces:**
- Consumes: every earlier task.
- Produces: the `barracuda` binary with the modes `gui` (the default), `fetch`, `probe`,
  `legal-check` and `version`.

- [ ] **Step 1: Write the argument parsing and the modes**

Use `clap` with derive, as the rest of the workspace does:

```rust
#[derive(Parser)]
#[command(name = "barracuda", about = "Barracuda AI Systems Accelerator")]
struct Cli {
    #[command(subcommand)]
    mode: Option<Mode>,
}

#[derive(Subcommand)]
enum Mode {
    /// Run the desktop application
    Gui,
    /// Resolve and download a model, then print its path
    Fetch {
        /// A local path, a repository id, or owner/name:file.gguf
        #[arg(long)]
        model: String,
        #[arg(long)]
        models_dir: Option<std::path::PathBuf>,
        #[arg(long)]
        sha256: Option<String>,
    },
    /// Print the hardware probe
    Probe,
    /// Print the legal lines; exit 6 when a line is still a placeholder
    LegalCheck,
    /// Print the version line
    Version,
}
```

Behaviour:

- No subcommand opens the GUI.
- `fetch` resolves and downloads, prints the final path on stdout, and exits 0. It
  prints the same messages the resolver prints, and exits 3 on a refusal or a failed
  transfer.
- `probe` prints the hardware summary and exits 0.
- `legal-check` prints every legal line and the version line, and exits **6** when
  `unverified_lines()` is not empty. The message names the lines that are still
  placeholders.
- `version` prints the version line and exits 0.
- The exit codes are those of section 11 of the design document: 0, 2, 3, 4, 5, 6.
- An unknown subcommand exits 2 with clap's usage message.

- [ ] **Step 2: Verify the modes**

Run:

```
cargo build -p barracuda
.\target\debug\barracuda.exe version
.\target\debug\barracuda.exe probe
.\target\debug\barracuda.exe legal-check
```

Expected: `version` and `probe` exit 0. `legal-check` exits **6** while the division line
is the placeholder, and prints the placeholder verbatim. That non-zero exit is the
expected state of this task and is not a failure.

- [ ] **Step 3: Commit**

`feat: add the Barracuda binary with its headless modes`

---

### Task 15: The unattended installer

**Files:**
- Create: `install.ps1`
- Create: `docs/superpowers/notes/2026-12-06-barracuda-installer.md` (the acceptance note
  for this task)

**Interfaces:**
- Consumes: the `barracuda` binary from Task 14.
- Produces: `install.ps1`, with exactly one parameter.

- [ ] **Step 1: Write the installer**

`install.ps1` takes **exactly one** parameter:

```powershell
param(
    [Parameter(Mandatory = $true, HelpMessage = "A local model path, a repository id, or owner/name:file.gguf")]
    [string]$Model
)
```

Rules:

- `$ErrorActionPreference = 'Stop'` at the top.
- **No interaction.** No `Read-Host`, no `pause`, no `-Confirm`. It must run under
  `powershell -NonInteractive -File install.ps1 -Model …`.
- Every failure exits with a non-zero code and a message that says what to do.
- The install directory is `$env:LOCALAPPDATA\Programs\Barracuda`, overridable with the
  environment variable `BARRACUDA_HOME`. The models directory is
  `$env:LOCALAPPDATA\Barracuda\models`, overridable with `BARRACUDA_MODELS_DIR`. These
  are environment variables, **not** parameters: the parameter list stays at one.
- The log is `$env:LOCALAPPDATA\Barracuda\install.log`.

The steps, in order:

1. Check that the platform is Windows, and that the PowerShell version is at least 5.1.
2. Find the repository root: the script's own directory.
3. Check that `cargo` is on `PATH` and that the toolchain resolves to
   `x86_64-pc-windows-msvc`. Fail with a message that names `rust-toolchain.toml` and
   `rustup toolchain install stable-x86_64-pc-windows-msvc` when it does not.
4. `cargo build --release --locked -p barracuda`. Capture the output into the log and
   show the last lines on failure.
5. Copy `target\release\barracuda.exe` into the install directory.
6. `barracuda.exe fetch --model <Model> --models-dir <models dir>`. A failure here is
   the installer's failure: exit non-zero with the resolver's message.
7. `barracuda.exe probe`, appended to the log and shown in the summary.
8. `barracuda.exe legal-check`. A non-zero exit **does not fail the installation**: the
   division line is still a placeholder, which the summary states plainly, with the
   placeholder text. The installation succeeds; the release is blocked.
9. Write `barracuda.cmd` into the install directory, a launcher that runs the
   executable.
10. Create a Start-menu shortcut through `WScript.Shell` if it is available. A failure
    here is logged and ignored; the shortcut is a convenience, not a step.
11. Print the summary: what was installed, where, which model and its path, the probe
    summary, the legal lines, and the release-gate state.

- [ ] **Step 2: Verify it unattended, with a local model**

Run:

```
powershell -NoProfile -NonInteractive -ExecutionPolicy Bypass -File .\install.ps1 -Model G:\models\Qwen3-0.6B-IQ4_XS.gguf
```

Expected: exit 0, `barracuda.exe` in the install directory, and a summary that names the
model path. The script must not have asked anything.

- [ ] **Step 3: Verify it unattended, with a repository id and with `repo:file`**

Run, each in turn:

```
powershell -NoProfile -NonInteractive -ExecutionPolicy Bypass -File .\install.ps1 -Model unsloth/Qwen3-0.6B-GGUF
powershell -NoProfile -NonInteractive -ExecutionPolicy Bypass -File .\install.ps1 -Model unsloth/Qwen3-0.6B-GGUF:Qwen3-0.6B-IQ4_XS.gguf
```

Expected: exit 0 for both. The first resolves through the curated table, the second
directly. The second run must not transfer the file again, because it is already there.

- [ ] **Step 4: Verify that an ambiguous repository fails loudly**

Run:

```
powershell -NoProfile -NonInteractive -ExecutionPolicy Bypass -File .\install.ps1 -Model unsloth/Qwen3-0.6B-GGUF:does-not-exist.gguf
```

Expected: a non-zero exit and a message that names the problem. A silent success here
would be a bug.

- [ ] **Step 5: Write the installer note**

Write `docs/superpowers/notes/2026-12-06-barracuda-installer.md`: what was installed,
where, the exact commands that were run, their exit codes, the probe output, and the
legal lines as they were printed. Do not claim anything that was not run.

- [ ] **Step 6: Commit**

`feat: add the unattended Windows installer`

---

### Task 16: The end-to-end acceptance

**Files:**
- Create: `docs/superpowers/notes/2026-12-06-barracuda-acceptance.md`
- Modify: `docs/superpowers/plans/2026-12-06-barracuda.md` (the corrections table and the
  notes below)

**Interfaces:**
- Consumes: every earlier task.
- Produces: the acceptance note.

- [ ] **Step 1: The automated suite**

Run: `cargo test --workspace`
Expected: PASS, with every test green. Record the number of tests in the acceptance
note. Do not claim a number that was not observed.

- [ ] **Step 2: The release build**

Run: `cargo build --release --locked -p barracuda`
Expected: a successful build and `target\release\barracuda.exe`.

- [ ] **Step 3: The headless modes**

Run each of them and record the output and the exit code:

```
.\target\release\barracuda.exe version
.\target\release\barracuda.exe probe
.\target\release\barracuda.exe legal-check
.\target\release\barracuda.exe fetch --model unsloth/Qwen3-0.6B-GGUF
```

Expected: the first three exit 0, 0 and **6** respectively, while the division line is
the placeholder. `fetch` exits 0 and prints the model path.

- [ ] **Step 4: The installer, end to end**

Run:

```
powershell -NoProfile -NonInteractive -ExecutionPolicy Bypass -File .\install.ps1 -Model G:\models\Qwen3-0.6B-IQ4_XS.gguf
```

Expected: exit 0, nothing asked, and a runnable installation.

- [ ] **Step 5: The real model on the card**

Launch `barracuda.exe`, load the real model, and record:

- the probe summary the tuner used;
- the chosen backend, the context length and the measured rate for each candidate;
- the trace's events;
- one call, its token count and its measured rate.

Compare the measured rate with the recorded figures. The bench note
`docs/superpowers/notes/2026-12-06-bench-on-a-real-model.md` records, on an RTX 4070 with
`Qwen3-0.6B-IQ4_XS`, a CUDA decode of 10.48 tok/s, a CUDA prefill of 9.97 tok/s and a CPU
reference decode of 1.46 tok/s; the 2026-12-06 briefing records a separate run of the same
command at 10.44 tok/s decode and 9.90 tok/s prefill. **A different number is not a
failure** — the machine, the driver and the build differ from the session that recorded
those figures. Record the number that was measured here and do not adjust it.

- [ ] **Step 6: The GUI checklist**

Walk the six items of Task 13 Step 3 and record each one's result.

- [ ] **Step 7: Write the acceptance note**

Write `docs/superpowers/notes/2026-12-06-barracuda-acceptance.md` with: the environment,
the exact commands, the outputs, the exit codes, the measured rates, the GUI checklist
results, and an explicit list of what was **not** verified.

- [ ] **Step 8: Update this plan**

Fill the corrections table below with everything that was found during the
implementation. Record the test counts, the version choices, and every deviation between
this plan and the code.

- [ ] **Step 9: Commit**

`docs: record the Barracuda acceptance run`

---

## Deferred, explicitly not in this plan

- Native OS windows instead of tabs (proposal P-4).
- The `wgpu`/DX12 renderer, deferred by the owner.
- MoE and the Qwen4 hybrid architecture.
- q8_0 KV cache, batched prefill, CUDA graphs, weight streaming, multi-GPU.
- A model manager: a catalogue of installed models, a per-model settings profile.
- Exporting a trace to a shareable file format.
- Token support for private repositories. Done in Task 18; see the corrections table.
- The `windows` crate; the two FFI calls the probe needs are declared directly.

## Corrections applied during implementation

This table is empty because the plan has not been executed. The agent that executes it
appends one row per defect found in this plan, in the same style as the slice-1 plan's
table: the task, the defect, and the resolution. The plan text above keeps its original
wording in the places listed here; the code is the authority.

| Task | Defect | Resolution |
|---|---|---|
| 1 | The plan's `crates/trace/tests/ordering.rs` (Task 1, Step 1) expects event counts that omit the `TraceStarted` event, even though the contract in the same task says `start_trace` "emits `EventKind::TraceStarted { model_ref }` as the first event" and that "sequence numbers start at 1 for each trace and are dense". Four expectations are off by exactly one event. | The contract was kept and the tests were corrected: the started event is event 1 of the trace and is counted by `events()`, by the drop counter and by the capacity. Corrected numbers: `events().len()` 50 -> 51, `events_since(2)`/`events_since(1)` -> 3 and 2, `dropped()` 25 -> 26, first retained `seq` 26 -> 27, retained events 5_000 -> 5_001. |
| 1 | The plan says the per-trace log is a `Vec<Event>` from which the oldest event is removed when the log is full. Removing the front of a `Vec` is O(n) on every event past the capacity. | The log is a `VecDeque<Event>`. The observable behaviour — bounded length, oldest first, the oldest dropped, the counter incremented — is the same, and the removal is constant time. |
| 1 | The plan's `TraceUpdate::Dirty { from_seq }` does not say whether `from_seq` is inclusive or exclusive, while `events_since` is exclusive ("only newer events"). | `from_seq` is exclusive: it is the sequence number of the last event the subscriber already has, so `events_since(from_seq)` yields exactly the new events. The first event of a trace is announced with `from_seq = 0`. |
| 1 | The plan's registry contract has no way to observe the dropped-notification counter that its own implementation rules require ("a full channel drops the notification and increments a dropped-notification counter"). | `TraceRegistry::dropped_notifications()` exposes the counter. Every method of the planned contract is present and unchanged. |
| 2 | The plan fixes the key order and the `kind` tags of the JSON Lines export, but not how `SourceKind` and `TuneCandidate` are written. | `SourceKind` is written as a snake_case string (`local_path`, `hugging_face_file`, `hugging_face_repository_listing`, `url`) and `TuneCandidate` as an object with the keys `name`, `tokens_per_second`, `fits`, `chosen`. |
| 2 | The plan says an `f64` is written with `{}` and a `.0` appended when it has no fractional part. JSON has no infinity and no NaN, so `{}` alone would emit invalid JSON for those two values. | A value that is not finite is written as `null`. Every finite value follows the plan's rule. |
| 3 | The plan's JSON surface lists `JsonValue::parse` only, but the plan's own test file imports a free `json::parse` (`use qwen_sm89_runner::json::{parse, JsonValue};`). | Both exist: the free `json::parse` does the work and `JsonValue::parse` delegates to it. |
| 3 | The plan tells the binary to `use qwen_sm89_runner::{model_ref, sha256};`, but the binary uses `sha256` only inside its test module, so the top-level import of `sha256` would be an unused import in every non-test build. | The binary imports `model_ref` at the top level, and the test module imports `use qwen_sm89_runner::sha256;` exactly as the plan says. `cargo build --workspace` is warning-free. |
| 3 | `sha256::sha256_bytes` is `#[cfg(test)]` in `src/sha256.rs`. It was visible to the binary's own test build because the binary compiled the module itself; once the module lives in the library, the binary's test target links the library without `cfg(test)` and the function is gone. | `src/sha256.rs` is not a file this task may touch, so the one binary test that used it now builds the same digest with the public `Sha256` streaming API. The digest it checks is unchanged. |
| 3 | The plan asks for the test count to be recorded when it differs from the count before the task. | Before the task: 96 passed, 26 ignored. After the task: 123 passed, 26 ignored, 0 failed. The 47 tests of the old binary target are now 28 in the binary target and 19 in the library target; the new ones are 11 JSON tests and 1 JSON Lines round-trip test. |
| 4 | The plan's test calls `selection_warnings().contains("m-00001-of-00002")`, but the signature the same plan declares is `Vec<String>`, and `Vec::contains` takes a `&String`, not a `&str`. The plan's own test does not compile against the plan's own signature. | The declared signature was kept, because it is the surface later tasks bind to, and the test now reads `selection_warnings().iter().any(|w| w.contains("m-00001-of-00002"))`. The warning still names the dropped shard file. |
| 4 | The plan says a repository resolved through the listing uses "the chosen file **without** a digest, because none is known", but the runner's own `--sha256` flag promises to verify the digest "whenever it is given". | A digest is used whenever one is known: the curated digest for a curated repository, and the caller's digest when the caller gave one. Without either, no digest is claimed and none is checked. |
| 4 | The plan does not say what the progress sink reports when the model file is already on the disk, and no transfer happens. | `on_start` and `on_progress` are not called, because nothing is transferred. `on_finished` is called with the size of the file and whether a digest was checked, so the caller can still record that the model is in place. |
| 4 | The plan says a split selection "downloads the first shard" but does not name the file. | The first shard is `{base}-00001-of-{shards:05}.gguf`, which is the naming `crates/gguf` uses to find the other shards of a split model. |
| 4 | The runner's message for a missing local file listed the accepted forms, and the bare repository id became a fourth form in this task. | The message now names `owner/name` as well. |
| 4 | The plan's `src/main.rs` note says the file is only touched "if a call site changes". The call site did not change, but the help text of the model argument listed the accepted forms and no longer told the whole truth. | One line of the help text of `--model` now names the bare repository id. The call sites are unchanged. |
| 4 | The plan asks for the test count to be recorded when it differs from the count before the task. | Before the task: 123 passed, 26 ignored. After the task: 139 passed, 26 ignored, 0 failed. The replaced test is one out and four in, and 16 new tests cover the listing, the selection rule, the curated table and the monitored transfer. |
| 4 | The plan says the fixture "must be a real captured response" and asks for the gap to be recorded when it cannot be made. | The fixture is a real capture, taken with the plan's own command on 2026-12-06: `curl -L --fail --silent --show-error https://huggingface.co/api/models/unsloth/Qwen3-0.6B-GGUF`. It is 9 110 bytes and holds the `siblings` array of that repository. There is no gap. |
| 5 | The plan's `crates/barracuda/Cargo.toml` (Task 5, Step 3) points at `../crates/trace`, `../crates/gguf` and the other crates. The package lives in `crates/barracuda`, so those paths would point at `crates/crates/…`, which does not exist. | The paths are the siblings of the package: `../trace`, `../gguf`, `../quant`, `../tokenizer`, `../model`, `../kernels`, `../engine` and `../testutil`. The root package stays `../..`. |
| 5 | The plan's probe rules ask for the device name, the compute capability and the total memory "through the CUDA driver API via `cudarc`", and the design document names `cudarc` for the probe, but the plan's own `crates/barracuda/Cargo.toml` does not list it. | `cudarc.workspace = true` was added to the package. It is the same pinned workspace dependency `crates/kernels` uses, so no new third-party crate enters the workspace and `Cargo.lock` only gains the new local package. |
| 5 | The plan's `GpuInfo` declares `compute_capability: (u32, u32)`, but the plan's own test asserts `gpus[0].compute_capability == Some((8, 9))` and builds a `GpuInfo` with a plain `(8, 9)`. The two cannot both hold. | The field is `Option<(u32, u32)>`, which the parse assertion needs, and it keeps the rule that a value that was not measured is `None` and never a guess. The one construction in the test reads `Some((8, 9))`. |
| 5 | The plan's sample row of the nvidia-smi output is `"NVIDIA GeForce RTX 4070, 12282, 11000, 8, 9"` — five fields — while the query the same plan names, `compute_cap`, writes the capability as one `8.9` field. The tool on this machine writes `NVIDIA GeForce RTX 4070 SUPER, 12282, 7993, 8.9`. | The parser accepts both forms: four fields with `major.minor`, and five fields with the major and the minor apart. A row of any other length is an error. |
| 5 | The plan's physical-core rule says to report `None` "if the call cannot be made or the layout is not confirmed". | The buffer of `GetLogicalProcessorInformationEx` is read by offset, so no assumption about the size of the union is needed, and the count is the number of distinct (group, mask) pairs of the `RelationProcessorCore` entries. On this machine, an i7-14700F, it reports 20 physical cores against 28 logical ones, which is what the operating system reports. The call is made, so nothing is reported as `None` for it. |
| 5 | The plan says to create "an empty `src/main.rs` for now (it is filled in Task 14)"; an empty file is not a Rust program and does not build. | The file holds a `fn main() {}` and a comment that the later task fills it in. |
| 5 | The plan asks for the test count to be recorded when it differs from the count before the task. | Before the task: 139 passed, 26 ignored. After the task: 143 passed, 26 ignored, 0 failed. The four new tests are the plan's own probe tests. |
| 6 | The plan says "the VRAM budget of a candidate is the probed free VRAM, minus a reserve of `max(256 MiB, free / 20)`", for every candidate. The CPU reference backend does not use the card at all, so on a machine without a GPU every candidate would carry a budget of zero. | The budget of a candidate is the free memory of the device it runs on: the free VRAM of the card for a CUDA candidate, the free host memory for a CPU reference candidate, minus the same reserve. The reserve and the rule are unchanged. |
| 6 | The plan's `tests/tuning.rs` covers the selection function only. The candidate list, which is the part the runtime binds to, was untested. | Four tests were added for the candidate list: the order and the context ladder, the machine without a GPU, the budget of a candidate on each device, and the fit that comes from the planner. The count of the package is 14 instead of the plan's 10. |
| 6 | The plan asks for the test count to be recorded when it differs from the count before the task. | Before the task: 143 passed, 26 ignored. After the task: 153 passed, 26 ignored, 0 failed. |
| 7 | The plan's `Runtime::new()` takes no argument, and the plan's end-to-end test calls it. The plan's own rule says the engine runs "on the CUDA backend when the tuner chooses it", which would make that test depend on a card. | `BackendPolicy` was added, with `Runtime::with_policy`. `Runtime::new()` keeps the behaviour of the product — every candidate is measured and the fastest one that fits is used — and the end-to-end test asks for `BackendPolicy::CpuReference`, so it runs on the CPU reference backend and needs no GPU. |
| 7 | The plan's `qwen3_fixture_seeded_with_tokenizer` is "built from `qwen3_fixture_seeded`", but that fixture has a vocabulary of 32 while the byte-level tokenizer the plan asks for has 256 entries. A token id would be outside the embedding matrix and the engine would refuse every prompt. | The tokenizer-bearing fixture has a vocabulary of 256, one row per byte, and the same seeded generator. The plain fixture keeps its vocabulary of 32, so every other test is untouched. |
| 7 | The plan does not say how the fixture gets the byte-unicode table of the tokenizer. The vocabulary has to be exactly that table, or the tokenizer cannot encode anything. | `crates/testutil` depends on `crates/tokenizer` and uses its public `bytes_to_unicode_table`. It is a path dependency on a crate of the workspace, so no new third-party crate enters the workspace. |
| 7 | The plan's end-to-end test writes its fixture into `std::env::temp_dir()` and removes the directory at the end. A panic in the test leaves the directory behind, outside the workspace. | The test uses `tempfile::TempDir`, which is already a declared dev-dependency of the package and removes the directory whatever happens. |
| 7 | The plan's load sequence reports `PlanComputed` before `ProbeFinished`, but the plan is computed for the free memory that the probe measures. | The probe runs first and is reported in the order the plan gives. The events of the trace are unchanged. |
| 7 | The plan's `TuningError::NothingFits` "carries every candidate's name and budget so the message can be printed", but the candidate carries no footprint, so only the budget can be named. | Every name carries its budget: `cuda ctx 2048 (budget 8160437863 bytes)`. |
| 7 | The plan does not say what happens to a candidate whose engine cannot be built, which is what a machine without a card, or without the kernels, produces. | Such a candidate has no measurement and is marked as not fitting, because a configuration that cannot be built cannot be chosen. |
| 7 | The plan's example reason is "fastest measured: 10.44 tok/s over 16 calibration tokens", but the number of calibration tokens is not in the candidate the selection reads. | The number of calibration tokens is a constant of the policy, `tuning::CALIBRATION_TOKENS`, and the reason names it. The runtime calibrates with the same constant. |
| 7 | The plan's end-to-end test file holds one test. | Four more tests were added: a call for a trace that does not exist, a second call while the first one runs, a model that is not there, and the measured path on the card. The last one is `#[ignore]`, because it needs an NVIDIA GPU and the NVIDIA driver. |
| 7 | The plan lists `crates/barracuda/src/error.rs` as a file of this task. | The file was created by Task 5 and this task did not change it. |
| 7 | The plan asks for the test count to be recorded when it differs from the count before the task. | Before the task: 153 passed, 26 ignored. After the task: 159 passed, 27 ignored, 0 failed. The new ignored test is the one that needs the card. |
| 8 | The plan's `acquire` takes the digest of the model out of its hands, so a model that is named as `owner/name:file.gguf` is never checked. | The digest is only checked when one is known: the curated digest of a curated repository, which the runner itself uses. Without one, no digest is claimed and `digest_checked` is `false`. |
| 8 | The plan's `destination_for` is "the path a reference will land on, without touching the network", but a bare repository id has no file name until the repository is listed. | The curated table is consulted, which needs no network. A repository that is not in it is refused with a message that says how to name the file. The acquisition itself still resolves such a repository through the listing. |
| 8 | The plan does not say what the trace carries when the resolution itself fails, which is the one failure the runner does not report through its sink. | Every failure of the acquisition is reported through the sink and into the trace as a `ResolveRefused`, and the worker of the session does not report it a second time. |
| 8 | The plan's runtime section of Task 7 resolves a local path only. | The load path now calls the acquisition, so a reference that names a repository or a URL is fetched, with its progress in the trace. The sequence of the events is the one of Task 7, with the download events in the middle. |
| 8 | The plan's `crates/barracuda/src/download.rs` interface lists `acquire`, `Acquired` and `DownloadError`, and the test uses `destination_for` and `DestinationPolicy` as well. | `describe` was added: the runtime needs the source, the file and the way a reference was chosen, and that is the same knowledge the acquisition has. |
| 8 | The plan's `tests/download.rs` holds three tests, none of which reaches the network. | Five tests were added: the models directory of a URL, the curated repository, a model that is on the machine (reported as in place, with no digest claimed), a model that is not there (refused in the trace), and the repository that has to be named. None of them touches the network. |
| 8 | The plan asks for the test count to be recorded when it differs from the count before the task. | Before the task: 159 passed, 27 ignored. After the task: 167 passed, 27 ignored, 0 failed. |
| 8 | The plan does not ask for the real model to be run. | It was run once, without a download: the model already on this machine was acquired (367 804 096 bytes, no digest claimed, the trace holding `DownloadFinished`), and sixteen tokens were decoded on the card at 10.41 tok/s. The file was not touched and nothing was written next to it. |
| 9 | The plan's build script prints `cargo:rerun-if-changed=../.git/HEAD`, but the package lives in `crates/barracuda` and the repository's git directory is at the workspace root, so that path names `crates/.git/HEAD`, which does not exist. | The script asks git where its git directory is (`git rev-parse --git-dir`) and points at the real `HEAD`, and falls back to `../../.git/HEAD` when git is not there. |
| 9 | The plan does not say what the commit line reports when `git status --porcelain` fails. | A status that cannot be read is reported as dirty: the line never claims a clean tree that was not clean. The line on this machine reads `93d4274-dirty`, because the tree holds the uncommitted work. |
| 9 | The plan's Task 9 has a blocked step: the division line's text is unknown, and the plan forbids a substitute. | The task was executed with the plan's explicit placeholder in place, rendered verbatim and reported by `unverified_lines()`. The release gate stays red until the owner supplies the text. |
| 9 | The plan asks for the test count to be recorded when it differs from the count before the task. | Before the task: 167 passed, 27 ignored. After the task: 178 passed, 27 ignored, 0 failed. The eleven new tests are the seven of `tests/legal_lines.rs` and four unit tests of the branding module. |
| 10 | The plan says `read_trace_jsonl` "parses each line with the in-tree JSON module and rebuilds the events", but the trace crate writes the timestamp as RFC 3339 with second precision and the in-tree JSON module has no date type. | The reader parses `YYYY-MM-DDTHH:MM:SSZ` back into a `SystemTime` at second precision, so the conversion is exact for a whole-second instant and loses the sub-second part. The round-trip test uses whole-second instants, and every one of the nineteen event kinds is checked against it. |
| 10 | The plan's `write_trace_jsonl(dir, id, events)` does not name the file it writes. | The file is `trace-{id}.jsonl`, so one trace is one file. The directory is created when it does not exist. |
| 10 | The plan says a malformed settings file is an error but does not say what a member of the wrong type is, nor what an empty file is. | A member of the wrong type is an error, and an empty file is malformed and is an error too. A member that is missing takes its default, so a file written by another version still loads. |
| 10 | The plan's `default_settings_path` and `default_traces_dir` do not say what happens when `%APPDATA%` or `%LOCALAPPDATA%` is not set. | The working directory is used, and the path is still the per-user layout below a `Barracuda` directory. The function never panics. |
| 10 | The plan's `PersistError` is a plain struct with no `Display` and no `Error`. | `thiserror` gives it both, as the other modules of the crate do. The `message` field and the shape of the type are the plan's. |
| 10 | The plan asks for the test count to be recorded when it differs from the count before the task. | Before the task: 178 passed, 27 ignored. After the task: 190 passed, 27 ignored, 0 failed. The twelve new tests are the seven of `tests/persist.rs` and five unit tests of the persistence module. |
| 11 | The plan's Step 3 says `apply` "returns the fonts and spacing it changed", but the interface block declares `pub fn apply(ctx: &egui::Context, choice: ThemeChoice);` with no return. The two cannot both hold. | `apply` returns a `ThemeApplied` report: the theme, the text styles it set and the spacing it set. Every planned call site (`apply(ctx, choice);`) still compiles and stays warning-free, because the report is not `#[must_use]`. |
| 11 | The plan's `apply` returns "the fonts", but Task 13 says "`egui::Context::set_fonts` is left at the default. No font is bundled, so the binary carries no font licence question." | The theme sets the text styles — the size and the family of each style — and leaves the font families at egui's own. No font is bundled, so the report names the text styles and not fonts. |
| 11 | The plan does not say what `ThemeChoice::System` means, and `palette(choice)` has to answer for it without a context. | `apply` follows the operating system through egui's `ThemePreference::System`, and falls back to the theme in effect when the system does not say. `palette(System)` answers the dark palette, and says so. |
| 11 | The plan's `apply` "sets the `egui::Visuals` for the chosen palette", but egui 0.29 holds two styles in one context, one for each theme. | Both of egui's styles are set, each with its own palette, and the preference of the user is set as well, so a later switch is consistent and the report never claims a theme that is not the one in effect. |
| 11 | The plan's contrast rule names the text and the error colour only. | The test checks every colour of both palettes against the background at 4.5, and the ratio of black against white is 21.0, which is the value WCAG 2.1 defines. |
| 11 | The plan does not say what the `Cargo.lock` may gain when the GUI dependencies arrive. | The lock gains the 245 packages of the `eframe`/`egui` tree and nothing else: no existing package was removed and no existing version was moved. `Cargo.lock` is committed with the task. |
| 11 | The plan asks for the test count to be recorded when it differs from the count before the task. | Before the task: 190 passed, 27 ignored. After the task: 197 passed, 27 ignored, 0 failed. The seven new tests are the unit tests of the theme module. |
| 12 | The plan's header holds "the reference, the resolved path, the architecture, the context length, the device bytes, the chosen configuration", while the design document (section 9) holds "reference, resolved path, state, elapsed, device bytes, the chosen configuration". The two lists differ. | The header holds the union: the six of the plan and the state and the elapsed time of the design. Every fact is read from the events, and a fact the trace does not hold is not in the header. |
| 12 | The plan says a timeline row holds "its time" but does not say what the time is or who formats it. | The row holds the `SystemTime` of the event and the clock time of the event in UTC, as `HH:MM:SS`. The interface paints the text and never formats a date itself. |
| 12 | The plan's `CallSummary` holds "the token count, the elapsed time, the rate" but does not say what the rate is for a call that did not finish. | The rate is a measurement only when the call finished. A call that did not finish carries `finished: false` and a rate of zero, and the interface shows no rate for it. |
| 12 | The plan does not say what the title of a trace is when the trace has no `TraceStarted` event. | The title is `trace {id}`. The id is the trace's own, so the title names a trace that has no reference. |
| 12 | The plan does not say how the calls are ordered when a call has no `CallStarted` event. | The calls are ordered by the first event that mentions them, so a call that only failed still has its place. |
| 12 | The plan's `TraceState` is "Failed after a refusal or a failure". A failed call therefore marks the trace as failed, even when the engine was ready and the trace can still be called. | The rule is the plan's, unchanged. The consequence is recorded here so that it is a decision and not a surprise: the side list says `Failed`, and the tab lists the failure verbatim in the errors. |
| 12 | The plan asks for the view model to be egui-free but does not say how that is kept true. | A test reads the source of the view model and fails when it names an egui type. The module imports nothing but `std` and the trace crate. |
| 12 | The plan asks for the test count to be recorded when it differs from the count before the task. | Before the task: 197 passed, 27 ignored. After the task: 215 passed, 27 ignored, 0 failed. The eighteen new tests are the eighteen of `tests/view_model.rs`. |
| 13 | The plan's `BarracudaApp` holds "the `Runtime`, the `TraceRegistry`, the settings, the theme choice and the index of the selected tab", but the runtime owns the registry (`Runtime::registry()`) and the plan's own struct has no registry field. | The application reads the registry through the runtime. The registry is never held twice. |
| 13 | The plan says the application "never blocks" and reads "the events it has not seen from the registry", but neither the plan nor the design document says how a model is loaded from the interface, so the window could not load a model at all. | The top panel holds a model-reference field, pre-filled with the built-in default, and a **Load** button that sends `Runtime::load`. The selected tab holds a prompt field and a **Call** button that sends `Runtime::call` with `CallParams::default()`. Every load has a trace of its own, and therefore a tab of its own. |
| 13 | The plan does not say when the default model is loaded. | The first frame loads the model the settings name, or the built-in default. The acquisition never downloads a model that is already on the machine, so the model on this machine is found and not fetched again. |
| 13 | The plan says the tab bar is built from `egui::SelectableLabel`s "or from `egui::Tabs` when the resolved egui version provides it". egui 0.29 has no `egui::Tabs`. | The tab bar is built from `egui::SelectableLabel`s. The choice is recorded here, as the plan asks. |
| 13 | The plan's Step 3 asks that "closing and reopening the window restores the theme and the window size", but the plan never says where the size is kept, and eframe's own storage is not enabled. | The settings file holds the theme and the window geometry. The size is read from the viewport every frame and written back on exit. |
| 13 | The plan says the application "never blocks" and that it "reads the events it has not seen and repaints", but egui only repaints when it is asked to, so an interface that waited would never see the result of a load. | The interface reads the events it has not seen every frame and asks for a repaint while a load or a call is running. A load that never finishes therefore costs a poll every 100 ms and nothing more. |
| 13 | The plan says `on_exit` "saves the settings and shuts the runtime down", but the plan does not say what happens when the settings file cannot be read, and the persistence module refuses to overwrite such a file. | The problem is shown in the interface, the defaults are used for the run, and the file is never written over. |
| 13 | The plan says the About panel holds "the branding and legal lines, verbatim, with the version line underneath", but does not say whether the panel can be closed. | The About panel is a window of its own. It is open when the application starts, it can be closed, and an "About" button in the top panel opens it again. |
| 13 | The design document (section 9) says the side list shows "its state and its elapsed time", while the plan says "the title and the state". | The row shows the label, the state and the elapsed time. The elapsed time is read from the header the view model built, so no fact is derived twice. |
| 13 | The design document (section 9) says the tab title is "the trace's short label (model file name and the first line of the reference)", while the view model gives the whole reference as the title of a trace. | `trace_tab::short_label` turns the reference into the file name and the repository it came from. It is a pure function and it has its own tests. |
| 13 | The plan's struct has no field for the model reference, the prompt or the messages of the interface. | Three fields were added: the model reference, the prompt and the notice. |
| 13 | The plan asks for the test count to be recorded when it differs from the count before the task. | Before the task: 216 passed, 27 ignored. After the task: 222 passed, 27 ignored, 0 failed. The six new tests are the four of the short label and the two of the model the product starts with. |
| 14 | The plan's Task 14 parses the modes with `clap`, but the manifest of the package (Task 5) does not list clap, so the binary cannot parse anything. | `clap.workspace = true` was added to `crates/barracuda/Cargo.toml`. The crate is already a dependency of the root package, so no new package enters the workspace: the lock gains one dependency edge and nothing else. The manifest is not a file the task lists, but the task cannot be done without it. |
| 14 | The plan does not show the `run_native` call, and eframe 0.29 takes a boxed closure whose error type is `Box<dyn Error + Send + Sync>`. | The closure is boxed and its error type is written out, as eframe 0.29 requires. |
| 14 | The plan says `on_exit` "saves the settings and shuts the runtime down", but eframe 0.29 calls `on_exit` with `Option<&glow::Context>` and the package does not depend on `glow`. | eframe re-exports the crate, so the signature is written as `Option<&eframe::glow::Context>` and no dependency is added. |
| 14 | The plan says `fetch` "prints the same messages the resolver prints", but does not say which resolver, and the product has an acquisition of its own. | The runner's own resolver is used with the runner's `PrintingSink`, so the messages are the runner's and the digest of a curated model is checked. The directory of the product wins, so `BARRACUDA_MODELS_DIR` and then the runner's `G:\models` are the places the model is looked for. |
| 14 | The plan says the exit codes are "those of section 11 of the design document: 0, 2, 3, 4, 5, 6", but no mode of the plan ends in 4 or in 5. | A window that cannot be opened ends in 4, which is a hardware error, and a failed model resolution ends in 3. No mode of the plan ends in 5. |
| 14 | The plan says `legal-check` "exits 6 when `unverified_lines()` is not empty. The message names the lines that are still placeholders." | The gate is decided against `branding::unverified_lines()` itself, so the exit code and the message cannot disagree. |
| 14 | The plan asks for the test count to be recorded when it differs from the count before the task. | Before the task: 222 passed, 27 ignored. After the task: 225 passed, 27 ignored, 0 failed. The three new tests are the exit codes of the binary: a success is 0, a failure carries the code of its kind, and the gate is red while a line is a placeholder. |
| 15 | The plan's runtime measures the decode rate of a call and reports it in `CallFinished`, and the plan's view model shows that rate. A measured call says nothing about how long the prefill took, so the endpoint and the window could not report the two phases apart. | The prefill and the decode are timed apart. A new event kind, `CallTimed`, carries the prompt tokens, the milliseconds of the two phases and their rates; `CallFinished` keeps its fields, so every event of the plan keeps working. A rate that was not measured is `None`, never a zero pretending to be a measurement. |
| 15 | The plan has no endpoint: the product talks to nobody. The owner runs a model server of their own and asked for the same capability in the product. | `crates/barracuda/src/server/` holds the endpoint, written with `std::net::TcpListener` and threads: no new dependency, no tuning flag. It serves `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/stats` and `/stats`, and it goes through `barracuda::runtime::Runtime`, which owns the sessions. The `serve` mode of the binary serves it until the process is interrupted, and the window starts it without a word from the user. |
| 15 | The plan names no port for the endpoint, and the usual ports are often taken on the machine of the owner. | `BARRACUDA_PORT` names the port and is bound exactly: a port that is taken is an error, never a silent fall back to another port. Without it the operating system chooses a free port, so a saturated machine still gets an endpoint. The URL the listener really bound is in the window, in `%LOCALAPPDATA%\Barracuda\endpoint.txt` and in the first line the `serve` mode prints. `BARRACUDA_BIND` names the address, and the loopback address is the default. |
| 15 | The plan's calibration measures every candidate, including the CPU reference ones. A measurement of the CPU reference backend takes tens of seconds, and the calibration of the whole ladder takes minutes on a machine with a card, with no event in between. | The CPU reference candidates are measured only when no CUDA candidate produced a measurement. The decision is recorded in the trace, with the rate that made it unnecessary, and `TuneSelected` carries only the measurements that were really taken. |
| 15 | The plan's view model computes the elapsed time of a trace from its first event to its last one, so the timer of a trace stands still while a long phase runs and looks frozen. | The elapsed time of a trace that is running counts to the moment the window is at, and a trace that has finished keeps the span it really took. A trace with no events has no elapsed time: it is not zero, it is nothing. The rule is egui-free and is unit tested. |
| 15 | The plan's window shows the facts of a trace in stacked rows, repeats the model in the tab, in the sidebar and in the header, and holds the log in a fixed box that can be taller than the window. | The window has a top bar (the product, the model that is ready, the state and the URL of the endpoint), a narrow sidebar and the area of the tabs. The facts are a grid of muted labels, the log is a terminal that follows the newest line and says when it follows, and the conversation is a panel of its own. The view model stays egui-free and the interface decides nothing. |
| 15 | The plan's window has no way to talk to the model of the owner, who runs a server of their own. | `crates/barracuda/src/remote.rs` is a client of a remote OpenAI-compatible endpoint, written with `std::net::TcpStream`. The window talks to it with the same conversation panel as its own model, and the numbers it shows are the numbers the server sent: a number the server did not report is `None`, never a guess and never a zero. |
| 15 | The plan's chat template is a method of the tokenizer, so neither the endpoint nor the window could build a prompt from a conversation without a model in hand. | The template is a free function of the tokenizer crate, `tokenizer::render_chatml`, and the runner's `generate::build_prompt` reaches it. The library of the root package exposes it as `qwen_sm89_runner::chat::build_prompt`, and the endpoint and the window both build their prompt with `barracuda::chat::prompt_of`. There is one template in the workspace. |
| 15 | The plan asks for the test count to be recorded when it differs from the count before the task. | Before the task: 225 passed, 27 ignored. After the task: 309 passed, 28 ignored, 0 failed. The forty-three new tests of this task are the eleven of the conversation, the thirteen of the endpoint over loopback, the eleven of the remote client, the five of the live elapsed time and the three of the calibration policy. The rest of the difference belongs to the work on the detection of the MoE experts, which ran beside this one and is not this task. |
| 15 | A review of the work of this task found that the request of the remote endpoint was built from the conversation before the message of the user joined it, so the endpoint was asked the history without the newest question — and the first message of a conversation sent no message at all. | The message joins the history first, in `remote_request`, and three tests of the request cover the first turn, the whole history and the stream flag. |
| 15 | A review found that the turn of the remote endpoint was never drained, so its reply never reached the conversation and every later message was refused as "still answering"; and that a turn whose sender went away after a finished call was failed with "the turn ended without an answer", which also overwrote a real refusal. | `drain_turns` drains the turn of the session as well as the turns of the tabs, and `drain_one` fails a turn only when it ended without reporting its own end. `busy()` counts the remote turn and the probe, and the tabs that are not traces no longer keep the window repainting. |
| 15 | A review found that the endpoint read one header line without a bound, answered nothing to a body shorter than its content length, held a thread for a connection that never spoke, wrote a stream that ended only with the connection, and left the endpoint file behind when its thread could not start. | A header line is read under the cap, a short body is answered with a 400, a request that does not arrive in time is answered with a 408, a stream is written with the chunked transfer encoding and closed with its last chunk whatever ended it, and the endpoint file is removed when the thread cannot start. |
| 15 | A review found that `BARRACUDA_ENDPOINT` was read with a silent fall back to the built-in address, so a variable that could not be used made the window show an endpoint the operator never asked for. | `remote::Endpoint::from_env` is fallible and the window reports the refusal; `Default` is the built-in endpoint and reads no environment. |
| 15 | `CallFinished` carried a rate of `0.0` for a call that produced no token in no time, which is a zero pretending to be a measurement. | The rate of `CallFinished` is `Option<f64>`: it is `None` when it was not measured, the JSONL writes `null` and reads it back, and the view model says "not measured" instead of a rate. |
| 15 | The plan asks for the test count to be recorded when it differs from the count before the task. | Before the review: 309 passed, 28 ignored. After the review: 320 passed, 28 ignored, 0 failed. The eleven new tests are the three of the request of the remote endpoint, the five of the draining of the turns, the one of the default of the remote endpoint, the one of a call that was not measured, and the one of the header line of the endpoint. |
| 15 | Every `.strong()` label of the window was invisible: egui paints strong text with `widgets.active.text_color()`, and the theme set the active foreground to the panel background. The title of the product, the model that is ready and the panel names were all drawn in the background colour. | The active foreground is the text colour and the accent moved to the outline of the active widget. `strong_text_is_readable` measures the luminance of strong text against the panel and fails if it is not readable. |
| 15 | The version of the window was stale after a commit: `build.rs` watched `HEAD` only, and the file `HEAD` contains does not change when a commit lands on the branch. | `build.rs` watches the symbolic ref `HEAD` points at, and `packed-refs`. The version went from a stale `93d4274-dirty` to the real `d9b70b6-dirty` after the rebuild. |
| 15 | The endpoint reported `finish_reason: "stop"` for every call, so a client was told a reply was whole when it had been cut off by the number of tokens it was allowed. | `runtime::StopReason { EndOfText, Length }` is carried by `CallResult` and `CallEvent::Finished`, and the JSON answer and the stream report `stop` or `length`. `StopReason::parse` reads the two names the product knows and refuses to read any other name as one of them. |
| 15 | The facts of a session were painted with an egui `Grid` of wrapping labels, which handed a value whatever width was left of the row: a model name was broken into `Qwen / 3- / 0.6B- / IQ4_ / XS` and a byte count into `59742 / 2592`. | The pairs are laid out with widths of their own — `fact_pairs`, `fact_pair_width`, `fact_group_width` — and every value gets at least `FACT_VALUE_MIN`. The facts are grouped Session, Last call and Tuner, so no label stands next to a label of the same name. |
| 15 | The window's chat and its single call used the 64-token default of the runtime and said nothing when a reply was cut off, so a truncated answer read as a whole one. | The window asks for `WINDOW_MAX_TOKENS` with `CallParams::fit_to_context`, so the context cuts a reply down instead of refusing the turn; the conversation keeps the reason the reply ended and the window says in amber that the answer is not whole. The endpoint still refuses a client that names a budget above the remaining context. The field a message was typed in is emptied only when the message was really sent. |
| 15 | The plan asks for the test count to be recorded when it differs from the count before the task. | Before this work: 320 passed, 28 ignored. After it: 339 passed, 28 ignored, 0 failed. The nineteen new tests are the seven of the widths of the facts, the five of the reason a reply ended, the four of the parameters of a call that fits, the one of the readable strong text, the one of the reason of a call as the OpenAI API names it, and the one of the two server answers that now report the real reason. |
| 15 | A review found that the reason a call ended never reached the trace: `CallFinished` had no reason, so the log, the facts and the JSONL export could not tell a reply that was cut off from a whole one — and the single call of the window, which is not shown in the conversation, said nothing at all. | `StopReason` moved into `crates/trace`, which owns the schema, and `CallFinished` carries it. The JSONL writes `stop` or `length`, reading a line back requires a reason the product knows, the log line says "cut off at the limit of the turn" or "the model ended the reply", and the facts of the last call carry an `Ended` row. |
| 15 | A review found that the layout did not fit at the smallest window the product allows: the floors of the widths were added on top of each other, so at 640x480 the conversation and its field were off the screen and the facts of the last call were cut. | The groups sit side by side only when every one of them fits and are stacked otherwise, the log and the conversation are stacked when the window is too narrow for both, a field that has a button beside it takes the width that is left of the row, and the smallest window is 900x600 — the smallest size at which both panels still fit. `the_smallest_window_shows_both_panels_side_by_side` keeps the arithmetic honest. |
| 15 | A review found that the test that was meant to protect the width of a value could not fail: it asserted a property of the pair, which is clamped, and the width of the value was computed inline. | `fact_label_width` and `fact_value_width` are functions of their own, and the tests assert the width of the value and that the row never exceeds the pair — including a label far wider than any pair the product lays out. |
| 15 | A review found that `build.rs` watched a path that does not exist in a linked worktree, and that watching a path that is not there makes cargo run the build script on every build. | The paths come from `git rev-parse --git-path`, which is right in a worktree too, and only paths that exist are watched. |
| 15 | A review found that a message the runtime refused stayed in the history and in the field, so sending it again sent it twice. | `Conversation::retract_user` takes the message back when the turn never ran; the message stays in the field it was typed in. |
| 15 | A review found that the window never learned about a call its own endpoint served until something else made it paint: `busy()` reads the copy of the trace the window keeps, so a call that arrives from outside never makes the window look. | A thread subscribes to the notifications of the registry and asks for a frame for every new event, and the window also looks once a second whatever happens. An endpoint call now shows in the window with no input at all. |
| 15 | The endpoint's refusal of a budget above the remaining context — the contract `fit_to_context` protects — had no test, and the two server tests that asserted the reason of a call could pass with the server reverted to always saying `stop`. | A test drives the endpoint with a budget of the whole context and asserts the 400 and the reason; a test drives the runtime both ways and asserts that a budget that fits is cut down and that the trace says the reply was cut off; the two server tests assert `length` outright, because the fixture carries no end-of-text token. |
| 15 | The calibration of the CPU reference backend read 0.07 tok/s against 1.46 tok/s in the bench note, and nothing in the product said which build took the measurement. | The trace of a calibration names the profile it was taken in, and `docs/superpowers/notes/2026-12-06-cpu-reference-speed.md` records the measurement: the same backend in a release build measures 1.45 tok/s, so the backend did not get slower — the debug build measured a release number's work. |
| 15 | The owner asked for the product to detect, on its own, whether a model is a mixture of experts, dense or another kind, and to detect the architecture on the fly. The detector existed in `crates/model/src/detect.rs` but nothing used it: the load path compared the architecture with the string `qwen3` and refused everything else with "unsupported architecture …, expected qwen3", so a mixture-of-experts model failed without saying what it was. | The runtime detects every model it loads and reports what it found — `ModelDetected` in the trace, a "Detected" group of facts in the window, a "Model kind" row in the header — and refuses a model this build cannot run with `OpenRefused` before anything is planned, calibrated or moved onto a device. `ArchConfig` no longer compares a string: `from_detected` gates on the detector's support table and reads the keys under the architecture of the model, so teaching the build a new architecture is a row of that table. |
| 15 | The first version of the detection read the tensor list through an opened model. A model whose weights use a tensor type this build cannot decode cannot be listed that way, so the real 35B model on this machine was described from its metadata alone: the vocabulary and the quantisation read "not stated" and the trace carried a note saying the detection was limited. | The detection is taken from the header of the file (`detect_path`), whose tensor list is read whatever the tensor types are. The same real model now reports 248 320 tokens and `IQ4_XS, 59.8% of the weights`, and no note says the detection was limited. A test builds a model with an undecodable tensor type and asserts the facts and the absence of that note. |
| 15 | The first version of `ModelDetected` named its field `kind`, which is also the name of the tag every JSON Lines line carries. The line held two `kind` keys, and the trace reader refused it as a duplicate key — found by the round-trip test, not by review. | The field is `model_kind`, in the event, in the export and in the read-back. |
| 15 | The plan asks for the test count to be recorded when it differs from the count before the task. | Before this work: 354 passed, 28 ignored. After it: 366 passed, 28 ignored, 0 failed. The twelve new tests are the four of the gate of the configuration, the one of the export of a detection and a refusal, the one of the round trip of every event kind, the five of the view model and the two of the runtime refusals. |
| 15 | The installer had been written and committed but never run. Its first run failed with exit 1 on a machine that satisfies every requirement it states: Windows PowerShell turns each stderr line of a native command into an error record, and the script's `$ErrorActionPreference = 'Stop'` ends the script on the first one. cargo writes its progress to stderr, so any build that compiles anything failed the installation, while a cached build — which prints nothing — passed. | `Invoke-Native` runs every native command of the script with the preference lowered for the call and restored after it, so the exit code of the command decides. The plan's Step 2 was run as written, after `cargo clean -p barracuda` so the installer had to compile: exit 0. Steps 3 and 4 were run as written: exit 0, exit 0 and exit 5. |
| 15 | The merged stderr of a native command is rendered by Windows PowerShell as a decorated error record, so the summary of the legal lines carried a script position and a `NativeCommandError` id in the middle of the product's legal text. | `Invoke-Native` flattens every error record to the text it carries: a line of stderr is a line of output. |
| 16 | The plan's Step 6 asks for the six items of the Task 13 checklist to be walked, and the notes say the GUI is verified by a person. There is no display in an automated environment. | The six items were walked on this machine with screen captures of the window, and each result is recorded in the acceptance note with what was seen. Nothing claims an automated GUI test. |
| 16 | The plan's Step 5 says to compare the measured rate with the recorded figures and that a different number is not a failure. | The acceptance note records what was measured here — 10.37 tok/s decode and 8.38 tok/s prefill on a 64-token call, with a calibration of 10.40 tok/s — beside the 10.48/9.97 and 10.44/9.90 of the earlier sessions, and says why they differ. No number was adjusted. |
| 16 | The version line of the release binary reads `commit e9f0963-dirty` although no tracked file was modified. | The build script asks `git status --porcelain`, and the untracked `qwen-sm89-runner-handoff.md` makes that command print a line. The script is right not to claim a clean tree; the note records the cause so the `-dirty` is not read as a modified source file. |
| 16 | The plan asks for the test count to be recorded when it differs from the count before the task. | Before the acceptance run: 366 passed, 28 ignored. After it: 366 passed, 28 ignored, 0 failed. The acceptance run added no code. |
| 17 | The client of Task 15 was built for a server of the owner — a llama-server at `http://127.0.0.1:8080/v1`, named by `BARRACUDA_ENDPOINT` — and the owner said the product runs everything itself: no llama-server is used, and the product is the one that serves. The tab contradicted the product, and the acceptance note had to list the panel as unverified because the server it talked to was never there. | The module is `crates/barracuda/src/endpoint_client.rs` and its error is `ClientError`. It has no built-in address, no `Default` and no environment variable: the window hands it `Server::client_base_url()` — the address the endpoint of the product really bound — and holds no address at all when that endpoint could not start, saying why. The tab is "Endpoint client" and its text says what it asks. A message that cannot be sent never joins the conversation, so sending it again sends it once. |
| 17 | `Endpoint::parse` kept the brackets of an IPv6 authority, so the host it handed to a socket was `[::1]` and no IPv6 endpoint could ever be reached; and the address of an endpoint bound to every address (`0.0.0.0`, `::`) is not an address a client can connect to. | The brackets are stripped from the host and written back in the URLs, and `Server::client_base_url` replaces an unspecified address with the loopback address of the same family. Both were written as tests first and watched fail: the host came back as `"[::1]"`. |
| 17 | `paint_chat` claimed in its doc comment that the numbers of a reply are painted in a muted line under it, which the painter never did: it paints the text, the error of a turn and the warning of a reply that was cut short. | The comment says what the painter does, and where the numbers are: the facts of the trace the call belongs to. The acceptance note records the gap. |
| 17 | The plan asks for the test count to be recorded when it differs from the count before the task. | Before this work: 366 passed, 28 ignored. After it: 380 passed, 28 ignored, 0 failed. The fourteen new tests are the five of the address a client uses, the two that replaced the two of the built-in endpoint, the three of the client of the window (its address, its absence, the refusal of a message) and the four that drive the endpoint of the product itself: its health and its models, a reply, a stream and a refusal. |
| 18 | The plan lists "Token support for private repositories" as deferred, and the product authenticated nothing: the listing, the size of a remote file and the transfer all called curl without a credential, so only a public repository could be resolved. | The token is read from `BARRACUDA_HF_TOKEN`, or from `HF_TOKEN` when that is not set, and is handed to curl on its standard input as a configuration line (`--config -`). It is never an argument of a process, never part of a URL, never printed — the `Debug` of a token says only that it is a token — and never written to a trace; a refusal is scrubbed of it. It is sent only to `huggingface.co`: a URL of another host is never given it, and curl 8.22 does not forward it when a download is redirected to another host. |
| 18 | The plan does not say what happens when a token cannot be sent in a header, nor what a repository that needs one says when none is set. | A token holding a quote, a backslash, a control character or a byte outside ASCII is refused with the name of the variable and nothing is fetched; a variable that holds only blanks counts as unset. A call that fails with 401 or 403 and carries no token names both variables in its reason. The token is read only for a reference Hugging Face serves, so a model that is already on this machine resolves without touching the environment. |
| 18 | The first version of the stdin path spawned curl without a pipe of its own, so `wait_with_output` captured nothing and the body of the listing was written to the console of the process instead of being parsed: the listing with a token failed with "the listing is not valid JSON". | `hf::run` pipes the standard output and the standard error of the command it spawns, exactly as `Command::output` does. Found by the test that reads the request back from a listener on the loopback interface, not by review. |
| 18 | The plan asks for the test count to be recorded when it differs from the count before the task. | Before this work: 380 passed, 28 ignored. After it: 395 passed, 28 ignored, 0 failed. The fifteen new tests are the eleven of the token in `src/hf.rs` and the four in `src/model_ref.rs`. The four that prove what reaches the wire drive a listener on the loopback interface, so no test of this task touches the network. |
| 19 | The plan resolves a bare repository id through the curated table and the listing, but a bare file name was refused unless it happened to be in the working directory: a model that is already downloaded in the models directory could not be named by its file name alone. | A bare file name is looked for where it was written first and then in the models directory, and a refusal names both places. A reference that carries a directory is still used exactly as it is. |
| 19 | The plan says a split selection "downloads the first shard", and the name of that shard was rebuilt as `{base}-00001-of-{shards:05}.gguf` instead of being taken from the listing — so a repository that pads its shard numbers differently could not be fetched at all, and a model that is split into shards was never fetched whole: `crates/gguf` opens the first shard and reads the others beside it, so half a set cannot be opened. | `Selection::Split` carries the file names the repository really uses, in the order of their index, and every shard of a set is fetched. The resolver still returns the path of the first shard. |
| 19 | The plan checks a digest only when one is known — the curated table or the caller's `--sha256` — so a file named as `owner/name:file.gguf` was downloaded without any check at all. | The digests a repository publishes are read from its tree (`/api/models/{repo}/tree/main`, the `lfs.oid` of each file) and a file that is about to be fetched is checked against the digest of its own entry. A file that is already on this machine is still used without a network call, and a digest that cannot be read is never claimed. The published digest of the default model is the curated one, which a test asserts against a real capture. |
| 19 | The plan asks for the test count to be recorded when it differs from the count before the task. | Before this work: 395 passed, 28 ignored. After it: 406 passed, 28 ignored, 0 failed. The eleven new tests are the six of `src/hf.rs` and the five of `src/model_ref.rs`; the four that prove what reaches the wire drive a listener on the loopback interface. |
| 20 | The detector decided support from the architecture and the kind alone. A model whose weights use a tensor type this build cannot decode was called supported, and the load failed later, inside the mapping, with `metadata error: unknown tensor type id 20` — an id nobody can read. The owner hit this with `Qwen3-0.6B-IQ4_NL.gguf`, which the product had just downloaded for them. | The detector reads the tensor types of the header and refuses a model that holds a type this build cannot decode, before anything is opened, planned, calibrated or moved onto a device. The reason names the quantisation — `IQ4_NL` — and what this build decodes, and the list of what it decodes is read from the quantisation crate itself, so teaching the build a type is a change there and nowhere else. |
| 20 | The name of a tensor type this build does not decode was its id, so the facts of a session said `ggml type 20` where the file says `IQ4_NL`. | The names of the ggml types are a table of the ggml enum, and the types this build decodes are still named by the quantisation crate. One assertion of `crates/barracuda/tests/end_to_end.rs` expected the old fallback for type 8 and now expects `Q8_0`, which is what type 8 is. |
| 20 | The field a model reference is typed in had the width egui gives any single-line field, which is shorter than a reference made of a repository, a file name and a quantisation. | `model_field_width` gives it twice that width and never more than the row it sits in, and the top bar paints it with that width. |
| 20 | The plan asks for the test count to be recorded when it differs from the count before the task. | Before this work: 406 passed, 28 ignored. After it: 411 passed, 28 ignored, 0 failed. The five new tests are the three of the detector and the two of the width of the model field. |

## Notes

- **The division line is the one blocking item.** `crates/barracuda/src/branding.rs`
  holds a placeholder, `DIVISION LINE — to be supplied by the owner; no substitute may
  be invented`. Task 9 Step 7 is blocked until the owner supplies the text. The release
  gate `barracuda.exe legal-check` exits 6 while the placeholder is in place. Nothing
  else in this plan depends on it.
- **The legal lines come from the repository, not from memory.** The Apache-2.0 notice
  and the no-warranty line are the appendix text of the repository's own `LICENSE`,
  whitespace-normalised. The test in Task 9 reads that file and compares, so the two
  constants cannot drift away from the real licence text.
- **The version line is generated, never typed.** The build script runs
  `git rev-parse --short HEAD` and reports `unknown` when git is not available. A commit
  is never invented, and a dirty tree is marked as dirty.
- **The bare repository id.** `src/model_ref.rs` used to refuse a bare id. It now
  accepts one, through the curated table first and the Hugging Face listing second, and
  it refuses an ambiguous repository with the candidate list. The old test
  `a_bare_repository_id_is_refused_with_an_actionable_message` was replaced by
  `a_bare_repository_id_is_classified_as_a_repository`; record it in the corrections
  table.
- **The listing fixture must be a real capture.** `src/fixtures/hf_model_listing.json`
  comes from a live `curl` of the API. If the capture cannot be made, the hand-written
  substitute must say so at the top of the file, and the gap must be recorded.
- **The JSON module is in tree on purpose.** The approved dependency list has no JSON
  crate, the same reason the SHA-256 is in tree. Do not add `serde_json` for it.
- **The root package gains a library target in Task 3.** The binary switches from
  `mod sha256; mod model_ref;` to `use qwen_sm89_runner::…`. The existing tests move
  with the files and keep running; the count changes location, not size. There is one
  `use crate::sha256;` inside the tests module of `src/main.rs` that becomes
  `use qwen_sm89_runner::sha256;`.
- **`crates/trace` is std only.** A test reads the crate's manifest and fails if it
  mentions `egui` or `eframe`. Keep it that way: the spine must not learn what a widget
  is.
- **The attention ceiling is 12 288 positions**, as recorded in the slice-1 plan notes.
  The tuner never offers a context above it.
- **The tiny fixture carries no tokenizer metadata**, as the slice-1 plan notes record.
  Task 7 adds `testutil::qwen3_fixture_seeded_with_tokenizer` so that a call can be
  tokenized in a test.
- **The `cudarc` API names are unverified for the probe.** The handoff records that
  cudarc 0.19's API was never compiled against a card. The probe therefore has a fully
  specified and fully tested `nvidia-smi` path, and uses the driver API only if its
  names match. When they do not, use the `nvidia-smi` path and record it.
- **The GUI is verified by a person.** There is no display in an automated environment,
  so Task 13 Step 3 and Task 16 Step 6 are manual checklists. Say so in the acceptance
  note rather than implying an automated GUI test.
- **The release gate does not block the installation.** `install.ps1` succeeds with the
  division line still a placeholder and says so in the summary. Only packaging a
  release is blocked.
