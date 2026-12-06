# Barracuda AI Systems Accelerator — design

- **Date:** 2026-12-06
- **Status:** approved during brainstorming on 2026-12-06, written up in this document
- **Repo:** lordxmen2k/qwen-sm89-runner (private)
- **Licence:** Apache-2.0. Copyright holder in every legal line: **Tico Internet LLC**.
- **Platform:** Windows only.

## 1. Goal

A native Windows desktop application that loads a GGUF model on the local NVIDIA GPU and
runs it, and that records **every** model load and **every** model call as a **trace** it
can display, save and replay.

Barracuda is the product. The sm_89 runner is its engine: Barracuda sits on top of the
existing workspace crates (`gguf`, `quant`, `tokenizer`, `model`, `kernels`, `engine`) and
adds the parts the runner deliberately left out — a desktop surface, a hardware probe, an
automatic configuration choice, model acquisition, and a durable record of what happened.

There is no browser and no webview. The GUI is `eframe` + `egui` with the `glow`
renderer.

### Success criteria

1. **Every load and every call is a trace.** A trace is created when a model is resolved,
   opened, planned and loaded; the calls made against that model belong to it. Each trace
   gets its own tab.
2. **`install.ps1 -Model <ref>` runs unattended** on Windows from a clean checkout and
   leaves a runnable `barracuda.exe` with the model in place. `-Model` is the only
   parameter.
3. **The application configures itself from the machine it is on** — backend, context
   length, memory budget — and records the choice together with the measurements that
   justified it.
4. **Every legal and branding line the product shows is true.** One required line is not
   yet sourced; it is carried as an explicit placeholder and a release gate refuses to
   package a build that still contains it.

## 2. Decisions

These are the constraints approved on 2026-12-06 and recorded in
`qwen-sm89-runner-handoff.md` section 6.2. They are binding and are not reopened here.

| Decision | Choice | Why |
|---|---|---|
| GUI technology | Native Rust: `eframe` + `egui`, `glow`/OpenGL renderer. No browser, no webview | Approved. `wgpu`/DX12 is deferred, not rejected on merit |
| Crate layout | `crates/trace` (event spine, **no egui dependency**) and `crates/barracuda` (runtime, hardware, tuning, download, ui, theme, persist), producing `barracuda.exe` | Approved. The spine stays UI-free so it can be tested and reused without a renderer |
| Trace surfaces | Every trace of model loading and calls gets its own window or tab | Approved |
| Installer | Windows-only unattended `install.ps1`, exactly one parameter `-Model`, accepting a local path, a repository id, or `repo:file`. Everything else internal and self-optimising | Approved |
| Branding boundary | Product name, division line, `© 2026 Tico Internet LLC. All rights reserved.`, the Apache-2.0 notice, a version/build/commit line, and the no-warranty line. No registration numbers, no patent marks, no certifications, no street address | Approved. Every line must be true |

### Runtime prerequisites

- NVIDIA driver. This is the only hard runtime dependency for the GPU path.
- Rust with the MSVC toolchain, to build. The repository pins
  `stable-x86_64-pc-windows-msvc` in `rust-toolchain.toml`.
- `curl` for HTTP transfers. It ships with Windows 10 and later; the location can be
  overridden with an environment variable, exactly as the runner already does.
- No CUDA toolkit is needed to run: the kernels are committed as PTX text and loaded
  through the driver at runtime.

## 3. Scope

### In scope

- A native desktop application, `barracuda.exe`, that loads and runs a GGUF model.
- A trace spine: typed events, a registry of traces, a bounded per-trace log, and a
  notification path to the UI.
- One tab per trace, with the trace's timeline, its calls, and its output.
- A hardware probe: GPU identity and memory, host cores and memory.
- A tuning policy that chooses the backend, the context length and the memory budget
  from the probe, the memory plan and a short calibration measurement.
- Model acquisition: local path, `repo:file`, a bare repository id, and an `https` URL,
  with progress reported into the trace and a digest check when a digest is known.
- Branding and legal lines, with a mechanical check that each line matches its source.
- An unattended, single-parameter Windows installer.
- Settings and trace logs persisted under the user's profile directory.

### Out of scope

MoE and the Qwen4 hybrid architecture, q8_0 KV cache, batched prefill, CUDA graphs,
weight streaming, multi-GPU, `wgpu`/DX12, native OS windows instead of tabs (see
proposal P-4), a model manager, and any web component of any kind.

## 4. Architecture

**The rule that shapes everything: the trace spine knows nothing about the GUI.**
`crates/trace` is a dependency-free crate: it emits typed events, keeps a bounded log per
trace, and notifies subscribers. It never imports `egui`, and a test enforces that.

The UI is a subscriber. It learns that a trace changed and reads the new events from the
registry. Nothing is pushed into a widget, and no widget type appears in a trace event.

~~~
qwen-sm89-runner/
├── crates/
│   ├── trace/                  # the event spine. std only. no egui.
│   │   ├── src/lib.rs          # TraceId, Event, EventKind, Level, TraceRegistry
│   │   ├── src/event.rs
│   │   ├── src/registry.rs
│   │   └── src/export.rs       # JSONL rendering of a trace
│   └── barracuda/              # the product
│       ├── src/lib.rs          # run_gui(), run_fetch(), run_probe(), run_legal_check()
│       ├── src/main.rs         # bin "barracuda": gui | fetch | probe | legal-check | version
│       ├── src/runtime.rs      # sessions, worker threads, command queue, trace wiring
│       ├── src/hardware.rs     # the probe
│       ├── src/tuning.rs       # configuration selection and calibration
│       ├── src/download.rs     # model acquisition, progress into the trace
│       ├── src/branding.rs     # product name and the legal lines
│       ├── src/persist.rs      # settings and trace files
│       ├── src/json.rs         # minimal JSON value, parser and writer
│       └── src/ui/             # app.rs, trace_tab.rs, view_model.rs, about.rs, theme.rs
│       └── tests/              # legal_lines.rs, tuning.rs, download.rs, end_to_end.rs
├── src/                       # the existing CLI, unchanged except for the shared library target
└── install.ps1                # the unattended installer, one parameter
~~~

`crates/barracuda` depends on the existing workspace crates for the engine
(`gguf`, `quant`, `tokenizer`, `model`, `kernels`, `engine`) and on `crates/trace`.

### Shared foundations and where they live

The resolver and the digest checker already exist in the root package
(`src/model_ref.rs`, `src/sha256.rs`), but they live in a **binary** crate, so no other
crate can use them. Barracuda needs the same resolver, with a bare-repository-id rule and
with progress reported as events rather than printed to a console.

**Proposal P-1.** The root package gains a library target. `src/lib.rs` exposes
`pub mod sha256; pub mod model_ref; pub mod json;` and the binary keeps its own
`main.rs`, calling into the library. `crates/barracuda` depends on the root package by
path.

- Trade-off against a fourth shared crate: a `crates/common` would be the tidier home,
  but the approved layout names two new crates, and a third is scope the owner did not
  approve.
- Trade-off against duplication: copying the resolver and the digest checker into
  `crates/barracuda` would leave two copies of the download policy to drift apart, and
  two copies of the digest rule.

The same library target carries the JSON module (**proposal P-2**): a small, dependency
free JSON value type with a parser and a writer, used for the Hugging Face listing
response and for the settings file. The repository's existing precedent is the in-tree
SHA-256, written because the approved dependency list has no hashing crate.

## 5. Components

### trace

- `TraceId` — a `u64` allocated by the registry, never reused.
- `Level` — `Debug`, `Info`, `Warn`, `Error`.
- `Event` — `seq` (monotonic within the trace), `at` (wall clock), `level`, `kind`.
- `EventKind` — the closed set of things that can happen, listed in section 6.
- `TraceRegistry` — owns every trace, allocates ids, hands out `TraceHandle`s.
- `TraceHandle` — the bounded event log plus the subscriber notification sender.
- `export::to_jsonl` — renders a trace as JSON Lines, one event per line.

The registry is the single source of truth. Notifications carry only "this trace has new
events from sequence N"; the UI reads the events it has not seen. A subscriber that
stops reading therefore cannot lose events and cannot block the producer.

### barracuda

- **runtime** — one worker thread per session. The UI sends commands (`Load`, `Call`,
  `Cancel`) into a queue; the worker owns the engine, emits trace events, and never
  touches a widget. A model load and the calls made against it share one trace.
- **hardware** — the probe, described in section 8.
- **tuning** — the configuration policy, described in section 8.
- **download** — model acquisition, described in section 7.
- **ui** — `view_model.rs` holds the egui-free projection of a trace (what the tab shows,
  in what order, with which labels); `app.rs`, `trace_tab.rs` and `about.rs` paint it.
  This split is what makes the UI logic testable without a display or a GPU
  (**proposal P-13**).
- **theme** — the colour set and the text styles, in light and dark.
- **persist** — the settings file and the trace log files.
- **branding** — the product name and the legal lines, described in section 10.

## 6. The trace event model

A trace covers one model session: the resolution, the download if any, the open, the
plan, the tuning decision, the engine build, and every call made against that model.

| `EventKind` | Emitted when | Key fields |
|---|---|---|
| `TraceStarted` | the trace is created | model reference |
| `ResolveStarted` | resolution begins | model reference |
| `ResolveChosen` | a source was chosen | source kind, the file chosen, how it was chosen |
| `ResolveRefused` | the reference could not be resolved | the reason, verbatim |
| `DownloadStarted` | a transfer begins | URL, expected size when known |
| `DownloadProgress` | progress | bytes received, total when known |
| `DownloadFinished` | a transfer ends | path, bytes, whether a digest was checked |
| `OpenStarted` / `OpenFinished` | the GGUF is opened | path, then architecture, layers, quantisation histogram, bytes |
| `PlanComputed` | the memory plan is computed | total bytes, fits, largest context that fits |
| `ProbeFinished` | the hardware probe ends | the probe summary |
| `TuneSelected` | a configuration is chosen | the candidate table with measured rates, the winner, the reason |
| `BackendChosen` | the backend is set | backend name |
| `EngineReady` | the engine is built | context length, device bytes |
| `CallStarted` | a call begins | call id, prompt, sampling parameters |
| `Token` | a token is produced | call id, index, token id, text |
| `CallFinished` | a call ends | call id, token count, elapsed milliseconds, tokens per second |
| `CallFailed` | a call fails | call id, the reason, verbatim |
| `Note` | anything worth saying | free text |

Three properties the spine guarantees and the tests lock:

1. **Ordering.** Sequence numbers are strictly increasing within a trace, with no gaps and
   no duplicates, whatever the order in which the worker and the UI produce events.
2. **Boundedness.** A trace keeps at most `TRACE_EVENT_CAPACITY` events. When the cap is
   reached the oldest events are dropped and a counter records how many, so the UI can
   say "12 000 earlier events are not shown" instead of silently losing them.
3. **No blocking.** A subscriber that never reads cannot stall the worker. The
   notification channel is bounded and sends are non-blocking; the registry holds the
   authoritative events.

## 7. Model reference resolution

### The accepted forms

| Form | Example | Behaviour |
|---|---|---|
| Local path | `G:\models\Qwen3-0.6B-IQ4_XS.gguf` | used as-is, never downloaded |
| Repository file | `unsloth/Qwen3-0.6B-GGUF:Qwen3-0.6B-IQ4_XS.gguf` | resolved through the Hugging Face CDN |
| Bare repository id | `unsloth/Qwen3-0.6B-GGUF` | **new** — resolved by listing the repository, section 7.2 |
| URL | `https://…/model.gguf` | downloaded verbatim |

The runner's `src/model_ref.rs` today accepts the first, second and fourth forms and
**refuses** a bare repository id, on the grounds that a repository can hold several GGUFs
and choosing one would need a JSON API client the dependency list does not allow. The
installer's contract requires the third form to be accepted. This section reconciles
that.

### The rule for a bare repository id

The resolver performs a listing step and then applies a deterministic selection rule. It
never guesses.

1. `GET https://huggingface.co/api/models/{owner}/{name}` and read the `rfilename` of
   every sibling. The response is JSON; it is read with the in-tree JSON module.
2. Keep the root-level entries whose name ends in `.gguf`. Entries in subdirectories are
   not candidates; they are reported in the refusal message if they are all that exist.
3. Group split shards. A file named `<base>-00001-of-00003.gguf` belongs to the split set
   `<base>`. A split set is a candidate only when every shard from 1 to N is present; an
   incomplete set is dropped and named in the refusal message.
4. The candidates are the logical models: each remaining `.gguf` file is one, and each
   complete split set is one.
5. **Exactly one candidate** — it is chosen, and the trace records that the choice came
   from a repository listing.
6. **No candidate** — the resolution fails loudly, listing the repository's files.
7. **More than one candidate** — the resolution fails loudly, listing the candidates and
   telling the caller to name one as `owner/name:file.gguf`. A repository such as
   `unsloth/Qwen3-0.6B-GGUF` holds several quantisations of the same model, and this is
   the case where refusing is the correct outcome: picking one would be a guess.

### The curated table

**Proposal P-6.** Before the network listing, a small built-in table maps a repository id
to exactly one file and one known digest. The repository already records one such pair —
`unsloth/Qwen3-0.6B-GGUF` → `Qwen3-0.6B-IQ4_XS.gguf`, sha256
`dacc1fe1dc6f4799f366ac3385299f71c7e02c58b8702448a174f14d91b1c64d` — and it is also the
runner's `DEFAULT_MODEL`. The table is consulted first, so the default model resolves
without a network round trip. Every other id goes to the listing step.

- Trade-off: a table needs maintaining, and it silently wins over the live repository
  listing for the ids it holds. That is acceptable only because each entry is a
  deliberate, digest-checked choice, and the table stays small.

### The options that were considered

| Option | What it does | Cost | Verdict |
|---|---|---|---|
| **A. Hugging Face API listing step** | List the repository, apply the deterministic rule above, refuse when ambiguous | One extra network round trip; needs a JSON reader; still ambiguous for multi-quantisation repositories, where it refuses | **Chosen.** It generalises to any repository id and it fails loudly instead of guessing |
| B. Internal table only | Map a bare id to a file through a maintained table, refuse unknown ids | The table must be maintained; every new repository fails; the ambiguity is decided by the table author rather than by the repository | Rejected as the sole mechanism; kept as the first lookup (P-6) |
| C. Refuse every bare id | Keep today's runner behaviour | Breaks the approved installer contract | Rejected |

### Private repositories and tokens

The listing step and the download use the same unauthenticated transport as the runner
today. A private repository is therefore not reachable, and the failure is reported
loudly as an HTTP error from the API, not as a silent empty list. Token support is out of
scope for this document; nothing is stored, and no credential handling is added.

### Transfer discipline

Transfers land on `<file>.part` and are renamed only after they succeed. A digest is
verified when one is known — from the curated table — and the trace records whether a
digest was checked. When no digest is known, the file is checked by parsing its GGUF
header, and the trace records `digest_checked: false`. The product never claims an
integrity check it did not perform.

## 8. Self-optimisation: what it means and how it is measured

**Definition (binding for this project).** "Self-optimising" means: *the product measures
the machine and the model it actually has, chooses its operating configuration from a
fixed, enumerated set of candidates by those measurements rather than by assumption, and
records the choice together with the evidence.* It does not mean the product changes
kernels, retrains anything, or fetches anything to improve itself.

Every number the product uses to choose is produced by a measurement it can repeat.

### Layer 1 — the probe

`hardware.rs` reports:

- the GPUs: count, name, compute capability, total VRAM and free VRAM, through the CUDA
  driver API via `cudarc`, with an `nvidia-smi` fallback when the driver API is
  unavailable;
- the host: logical and physical core count, total and free system memory.

Host memory comes from a direct `GlobalMemoryStatusEx` declaration (**proposal P-12**):
the project is Windows only, and this avoids adding a `windows` crate for one call.

The result is written to the trace as `ProbeFinished`.

### Layer 2 — fit

The existing planner in `crates/model/src/planner.rs` already computes the byte budget
for a candidate context and the largest context that fits. Barracuda asks it for each
candidate configuration and refuses to load a model whose weights do not fit at all. The
plan is written to the trace as `PlanComputed`.

### Layer 3 — calibration

`tuning.rs` measures rather than assumes. With a fixed calibration prompt and a fixed
number of calibration tokens, the runtime measures decode throughput for each candidate
configuration in a fixed, ordered candidate list — for example, the CUDA backend at each
candidate context length, then the CPU reference backend — and selects the **fastest
measured** candidate whose measured footprint fits the budget.

The selection is a pure function:

~~~
choose(probe, plan, measurements) -> Configuration
~~~

so it is unit tested with synthetic measurements and needs no GPU. The candidate table,
every measured rate, the winner and the reason are written to the trace as
`TuneSelected`.

### What this is not

It is not kernel tuning, and it does not claim a performance number in advance. The
context ceiling of the CUDA attention path — 12 288 positions, as recorded in the slice-1
plan notes — caps every candidate, so a candidate that exceeds it is never offered.

## 9. The UI: one tab per trace

**Proposal P-4.** Traces are shown as **tabs inside one window**, not as separate native
OS windows. The approved constraint allows either. Tabs are chosen because they work
identically on every renderer, need no viewport support from the `glow` backend, and can
be driven by a single `eframe` viewport. Native viewports are deferred; if the owner
prefers separate OS windows, the view model is unaffected and only `app.rs` changes.

The window holds:

- a **side list** of traces, newest first, each showing its state and its elapsed time;
- a **tab bar** with one tab per trace, the tab title being the trace's short label
  (model file name and the first line of the reference);
- the **active tab**, showing:
  - a header: reference, resolved path, state, elapsed, device bytes, the chosen
    configuration;
  - a timeline of the trace's events, newest last, each with its sequence number, its
    level and its time;
  - the calls of that trace, each with its prompt, its parameters, its streamed output,
    its token count and its measured rate;
  - the errors, verbatim, with no paraphrase;
- an **About** panel holding the branding and legal lines, verbatim.

The UI reads the trace through the view model, which is egui-free and unit tested
(**proposal P-13**). The egui layer paints what the view model produces.

## 10. Branding and legal lines

Every line below is rendered verbatim. No line may be paraphrased, and no line may be
added that is not sourced from this document, the briefing or the repository.

| Line | Text | Source |
|---|---|---|
| Product name | `Barracuda AI Systems Accelerator` | Approved constraint |
| Short name | `Barracuda` | Derived from the product name; used for the binary name and the settings directory |
| Division line | `DIVISION LINE — to be supplied by the owner; no substitute may be invented` | **PLACEHOLDER — not sourced. Awaiting the owner.** |
| Copyright | `© 2026 Tico Internet LLC. All rights reserved.` | Approved constraint, verbatim |
| Apache-2.0 notice | `Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance with the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0` | The appendix of the repository's `LICENSE` |
| No-warranty | `Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language governing permissions and limitations under the License.` | The appendix of the repository's `LICENSE` |
| Version / build / commit | `Barracuda AI Systems Accelerator 0.1.0 (build 2026-12-06T21:59:12Z, commit 6dff854)` | Generated at build time; the example shape is given, the values are produced by the build |

### The division line

The division line's text is unknown. This document does not invent one, and neither does
the implementation. The placeholder string above is the literal value of the constant
until the owner supplies the real text, and it is rendered verbatim wherever the other
lines are rendered, so that nobody can mistake it for a legal claim.

**Proposal P-11.** A release gate refuses to package a build that still contains the
placeholder: `barracuda.exe legal-check` prints every line and exits non-zero while any
line is a placeholder. The installer prints the same lines at the end of its run, so the
operator sees exactly what is in the binary.

### The version, build and commit line

The line is generated by a build script in `crates/barracuda`:

- the version is `CARGO_PKG_VERSION`;
- the build timestamp is the build time in UTC, RFC 3339;
- the commit is `git rev-parse --short HEAD` at build time, or the literal
  `unknown` when git is unavailable or the build is from an archive. A commit is never
  fabricated;
- when the working tree was dirty at build time, the commit is suffixed with `-dirty`.

### The mechanical check that every line is true

A test reads the repository's own `LICENSE` and compares the Apache-2.0 notice and the
no-warranty line against the appendix text, whitespace-normalised. The two constants are
therefore byte-identical to the real licence text in the repository, not to a
remembering of it. A second test asserts that no legal line contains a registration
number, a patent mark, a certification mark, a trademark symbol or a street address.
A third asserts the version line names a version and either a commit or `unknown`, and
never a commit that is not hexadecimal.

## 11. Errors and exit codes

The headless modes of `barracuda.exe` use the runner's exit code convention, extended
by one code for the release gate:

| Exit code | Meaning |
|---|---|
| 0 | success |
| 2 | usage error |
| 3 | model, reference or download error |
| 4 | GPU or hardware error |
| 5 | verification mismatch |
| 6 | legal-line gate: at least one line is still a placeholder |

The GUI does not exit on a user-level failure. A failed load or a failed call is shown
in its trace, with the engine's own message verbatim, and the application stays open.

## 12. Testing

**In `crates/trace`, without a GPU or a display:**

- sequence numbers are strictly increasing, with no gaps and no duplicates;
- the bounded log drops the oldest events and counts the drops;
- a subscriber that never reads does not block the producer;
- the JSON Lines export round-trips through the in-tree JSON module;
- the crate's own manifest contains no `egui` and no `eframe` dependency — the constraint
  is enforced by a test, not by a review.

**In `crates/barracuda`, without a GPU or a display:**

- the JSON module: known values, escapes, non-ASCII, nesting, and malformed input
  refused rather than guessed;
- the probe: the summary is formatted from a synthetic probe, and a missing GPU is
  reported as such;
- the tuning policy: a pure function over synthetic probe, plan and measurements, with
  the candidate ordering, the fits filter, and the refusal when nothing fits;
- the download policy: each reference form maps to the expected source, an ambiguous
  repository is refused with the candidate list, and an incomplete split set is dropped
  and named;
- the legal lines: the exact text of every known line, the LICENSE comparison, the
  forbidden-claim scan, and the version line's shape;
- the persist layer: settings round-trip, a missing file is not an error, and a
  malformed file is reported rather than silently discarded;
- the view model: the tab list, the event ordering, the call summary and the error
  rendering.

**Integration, without a GPU:** the synthetic tiny qwen3 fixture from `crates/testutil`
is loaded through the runtime on the CPU reference backend; the trace is asserted to
contain the events of section 6 in order; a call is made; the tokens are counted; the
trace is written to disk and read back.

**On the user's machine, with the card:** the same flow on the real model, with the CUDA
backend selected by the tuner. The `verify` path of the runner is the correctness oracle
and is not reimplemented here.

**Not a test:** the calibration measurement. It is a measurement, and it is reported.

## 13. Milestones

| # | Deliverable | Verifiable where |
|---|---|---|
| M1 | `crates/trace`: the event spine, the registry, the bounded log, the JSONL export | no GPU needed |
| M2 | `crates/barracuda`: the probe, the tuning policy, the runtime, the view model | no GPU needed |
| M3 | Model acquisition: the bare repository id rule, progress, the digest policy | needs the network |
| M4 | The eframe application: one tab per trace, the About panel, the theme | needs a display |
| M5 | The branding lines, the checks, the release gate | no GPU needed |
| M6 | `install.ps1` and the end-to-end acceptance run | needs the network and the card |

## 14. Open items to verify during implementation

These are unknown today. Each is written down so it is measured rather than assumed.

- **The Hugging Face listing response.** The exact shape of
  `https://huggingface.co/api/models/{owner}/{name}` for a repository that holds several
  quantisations, and for one that holds split shards, has not been captured in this
  session. The implementation must capture a real response as a test fixture.
- **The `glow` backend on this machine.** The `eframe` and `egui` versions, their
  MSVC build behaviour on Windows 11, and whether the window opens on this hardware are
  unverified here.
- **Free VRAM.** Reading free VRAM through the driver API on Windows, and the
  `nvidia-smi` fallback, are unverified here. The probe must degrade to "unknown" rather
  than report a wrong number.
- **`curl` on the target machine.** The runner already depends on it and it ships with
  Windows 10 and later; the target machine has not been checked.
- **The release binary without a CUDA toolkit.** The PTX is loaded through the driver at
  runtime, so the toolkit should not be needed; this has not been checked for this
  binary.
- **The calibration measurement.** How long a calibration run takes, and how much VRAM a
  candidate context needs on the real card, is unknown.
- **The division line.** Its text is unknown and blocks the release gate.

## 15. Proposals

Design choices the approved constraints do not cover. Each is a proposal with a
trade-off, and the owner may overrule any of them.

| # | Proposal | Trade-off |
|---|---|---|
| P-1 | The root package gains a library target; `crates/barracuda` depends on it by path | A fourth shared crate would be tidier but is outside the approved two-crate layout; duplication would let the resolver and the digest rule drift apart |
| P-2 | An in-tree minimal JSON module, used for the listing response and the settings file | More code to own than adding `serde_json`, which the dependency list does not allow; it follows the repository's in-tree SHA-256 precedent |
| P-3 | `crates/barracuda` is one package with a library and a binary named `barracuda`; the binary is both the GUI and a small headless tool (`fetch`, `probe`, `legal-check`, `version`) | One artefact with two modes; the alternative is a second binary or PowerShell duplication of the download logic |
| P-4 | Traces are tabs in one window, not separate native OS windows | The constraint allows either; tabs need no viewport support from the `glow` backend, which is unverified here |
| P-5 | The tuner's calibration measures decode throughput over a fixed prompt and token count and selects the fastest fitting candidate from a fixed list | Slower than assuming a configuration, and the candidate list is fixed rather than searched |
| P-6 | A curated table of well-known repository ids to file and digest is consulted before the network listing | The table must be maintained, and it wins over the live listing for the ids it holds |
| P-7 | Settings are JSON under `%APPDATA%\Barracuda\settings.json`; trace logs are JSON Lines under `%LOCALAPPDATA%\Barracuda\traces\` | A second file format next to the in-tree JSON module; the locations are per-user, so no elevation is needed |
| P-8 | The trace log is bounded, and the number of dropped events is reported | A very long session loses its earliest events; the count is shown so the loss is never silent |
| P-9 | `install.ps1` lives at the repository root and builds from source with the pinned MSVC toolchain | Requires Rust on the target machine; the alternative is a prebuilt binary, which needs a release pipeline this repository does not have |
| P-10 | The installer calls `barracuda.exe fetch` for model acquisition | The installer depends on the binary it just built; the alternative is a second implementation of the resolver in PowerShell |
| P-11 | `barracuda.exe legal-check` is the release gate and exits non-zero while a legal line is a placeholder | The build is not shippable until the owner supplies the division line; that is the point |
| P-12 | Host memory is read through a direct `GlobalMemoryStatusEx` declaration | Raw FFI in one place, rather than adding a `windows` crate for one call |
| P-13 | The UI logic lives in an egui-free view model, with the egui layer painting it | An extra layer, in exchange for UI logic that can be unit tested without a display |

## 16. Later sub-projects

- Native OS windows instead of tabs, if the owner prefers them (P-4).
- The `wgpu`/DX12 renderer, deferred at the owner's decision.
- MoE and the Qwen4 hybrid architecture: Gated DeltaNet linear attention, sparse
  attention with an indexer, n-gram embedding, gated residual, MTP.
- q8_0 KV cache, batched prefill, CUDA graphs, weight streaming.
- A model manager: several models, a search over installed files, a per-model settings
  profile.
- Streaming a trace to a file while a session runs, and a trace export format for
  sharing a run with somebody else.
