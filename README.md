# Barracuda AI Systems Accelerator

A native Windows desktop application that loads a GGUF model on the local
NVIDIA GPU, records every load and every call as a trace with a tab of its own,
and serves an OpenAI-compatible endpoint from the same process.

There is no browser, no webview and no llama.cpp in it: the product loads the
model, runs the calls and serves the endpoint itself.

Copyright (c) 2026 Tico Internet LLC. Licensed under the Apache License, 2.0.

---

## Requirements

| Need | Why |
|---|---|
| Windows 11, x64 | the product is Windows-only |
| Rust `stable-x86_64-pc-windows-msvc` | pinned by `rust-toolchain.toml`; do not override it |
| An NVIDIA GPU and its driver | the measured path runs on CUDA. Without a card the CPU reference backend still runs, far slower |
| A GGUF model this build runs | attention plus a feed-forward, dense or a mixture of experts, and the `qwen4exp` hybrid. Anything else is detected and refused with the reason |

The built-in default model is `unsloth/Qwen3-0.6B-GGUF:Qwen3-0.6B-IQ4_XS.gguf`.

---

## Quick start

```powershell
# 1. Build the release binary.
cargo build --release --locked -p barracuda

# 2. Resolve the model. A model that is already on the machine is never
#    downloaded a second time.
.\target\release\barracuda.exe fetch --model unsloth/Qwen3-0.6B-GGUF

# 3. Open the window. It loads the model, gives every load a tab of its own and
#    starts the endpoint.
.\target\release\barracuda.exe
```

The base URL of the endpoint is in the top bar of the window and in
`%LOCALAPPDATA%\Barracuda\endpoint.txt`. Query it from anywhere on the machine:

```powershell
$base = (Get-Content "$env:LOCALAPPDATA\Barracuda\endpoint.txt" -Raw).Trim() -replace '/v1$',''
$body = '{"model":"Qwen3-0.6B-IQ4_XS","messages":[{"role":"user","content":"Name three colours."}],"max_tokens":256}'
Invoke-WebRequest -Uri "$base/v1/chat/completions" -Method POST -ContentType 'application/json' -Body $body -UseBasicParsing
```

Give `max_tokens` room. This model thinks before it answers, and a reply that
uses its whole budget comes back with `"finish_reason": "length"` — cut off, not
whole.

---

## The ways to run it

| Command | What it does | Exit codes |
|---|---|---|
| `barracuda.exe` or `barracuda.exe gui` | The desktop window. Loads the model of the settings and starts the endpoint. | 0, or 4 when the window cannot be opened |
| `barracuda.exe serve` | Headless. Loads the model and serves the endpoint until the process is interrupted. The base URL is the first line it prints. | 0, or 4 when the address cannot be bound |
| `barracuda.exe fetch --model <ref> [--models-dir <dir>] [--sha256 <digest>]` | Resolves a model, downloads it only when it is missing, and prints its path. | 0, or 3 for a model, reference or download error |
| `barracuda.exe probe` | Prints the hardware probe. It never fails: what it cannot read is printed as `unknown`. | 0, or 4 |
| `barracuda.exe legal-check` | Prints the legal lines and the version line. | 0, or 6 while a line is still a placeholder |
| `barracuda.exe version` | Prints the version line: version, build date and commit. | 0 |
| `barracuda.exe --help` | The commands above. | 0 |

Exit codes across the modes: **0** success, **2** a usage error, **3** a model,
reference or download error, **4** a GPU or hardware error (including a window
that cannot be opened and an address that cannot be bound), **5** a verification
mismatch (no mode ends in 5 today), **6** the legal-line gate.

---

## Install, unattended

```powershell
powershell -NoProfile -NonInteractive -ExecutionPolicy Bypass -File .\install.ps1 -Model unsloth/Qwen3-0.6B-GGUF
```

The installer takes exactly one parameter and asks nothing. It checks the
platform and PowerShell, builds the release binary, installs it, fetches the
model, probes the hardware, prints the legal lines, writes a launcher and a
Start-menu shortcut, and prints a summary.

| It writes | Where |
|---|---|
| the binary | `%LOCALAPPDATA%\Programs\Barracuda\barracuda.exe` |
| the launcher | `%LOCALAPPDATA%\Programs\Barracuda\barracuda.cmd` |
| the log | `%LOCALAPPDATA%\Barracuda\install.log` |

Its refusals: **2** wrong platform, PowerShell older than 5.1, or no
`Cargo.toml` next to the script; **3** no cargo, or a toolchain that is not
`x86_64-pc-windows-msvc`; **4** the build failed; **5** the model could not be
resolved or transferred; **6** the hardware probe failed. A legal line that is
still a placeholder does not fail the installation: the installer exits 0 and
prints `RELEASE GATE: not passed`.

---

## The endpoint

The endpoint speaks the dialect of the OpenAI API. It serves the session that
is ready, and every answer comes from the runtime of the product.

| Path | What it answers |
|---|---|
| `GET /health` | whether the endpoint is alive and whether a model is loaded |
| `GET /v1/models` | the model the endpoint serves |
| `POST /v1/chat/completions` | a chat completion; `stream: true` streams it |
| `POST /v1/completions` | a completion of a prompt |
| `GET /v1/stats`, `GET /stats` | the measurements of the session that is running |

Things worth knowing before you call it:

- **The model name.** Name the model `/v1/models` lists, or leave `model` out. A
  name the endpoint does not serve is refused with 404 and the reason.
- **The budget.** A `max_tokens` above the context that is left is refused with
  400 and the reason, instead of being cut silently.
- **Why a reply ended.** `finish_reason` is `stop` or `length`. `length` means
  the reply was cut off by its budget or by the context.
- **The numbers.** `usage` and `timings` carry the prompt tokens, the
  completion tokens and the two phases of the call, prefill and decode, in
  milliseconds and in tokens per second. A number that was not measured is
  `null`, never a zero.
- **A stream.** `stream: true` answers with `text/event-stream`; every chunk is
  a `data:` line and the stream ends with `data: [DONE]`. The last chunk carries
  the usage and the timings.
- **No authentication.** The endpoint has none. It binds the loopback address by
  default; binding it to an address other machines can reach puts an open model
  server on your network.

---

## Models

A model reference is one of four things:

| Form | Example |
|---|---|
| a local path | `G:\models\Qwen3-0.6B-IQ4_XS.gguf` |
| a file name | `Qwen3-0.6B-IQ4_XS.gguf` |
| a repository id | `unsloth/Qwen3-0.6B-GGUF` |
| a file in a repository | `unsloth/Qwen3-0.6B-GGUF:Qwen3-0.6B-IQ4_XS.gguf` |

Where models are kept, in order: `BARRACUDA_MODELS_DIR`, then
`QWEN_SM89_MODELS`, then `G:\models`. `fetch --models-dir <dir>` names a
directory for one call, and `fetch --sha256 <digest>` refuses a file whose
digest is not the one named.

A bare file name is looked for where it was written first and then in that
directory, so a model that is already downloaded is found by its name alone. A
reference that carries a directory is used exactly as it is, and a bare name
that is nowhere says which two places were looked at.

A file that is already in that directory is used as it is and never fetched
again, and no network call is made for it. A file that is fetched from a
repository is checked against the digest Hugging Face publishes for it, and a
model that is split into shards is fetched whole, because its shards are opened
together. A repository that is private or gated needs a token: see
[The Hugging Face token](#the-hugging-face-token).

This build runs any model whose blocks are attention plus a feed-forward —
dense or a mixture of experts — whatever its architecture calls itself, and the
`qwen4exp` hybrid, whose hyper-connection mixers feed a mixture-of-experts
feed-forward and whose token mixer is attention or linear, with an indexer on
its attention layers and an n-gram embedding on the layer that carries one.
Either way the tensors must use `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`,
`Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ3_XXS`, `IQ3_S`,
`IQ4_NL` or `IQ4_XS`. What decides
whether a model runs is the tensor roles it carries, not the name in its
metadata: a model is detected from the header of its file and refused before
anything is opened, planned or moved onto the card, with the reason — what the
model is, which components this build does not run (with how many blocks carry
each and one tensor that carries it), which blocks are missing an attention
tensor, and what this build runs. The tensor headers are read whatever the type
of each tensor is, so a model that holds a quantisation this build does not
decode is still read, its roles are still checked, and the refusal names every
quantisation it holds — `IQ3_S`, `IQ1_M` — and never reports a bare id. A file
that was cut short is refused by the tensor that runs past its end, and a
tensor that is not a whole number of blocks is refused for that.

The one thing the tensors cannot say is how the queries and keys are rotated,
because llama.cpp decides that from the name of the architecture. This build
holds that table: it runs the **normal** convention (consecutive pairs, as
`llama`, `deepseek` and `granite` use), the **NeoX** convention (pairs half
the rotary width apart, as `qwen3`, `gptneox` and `gemma` use) and, for text
tokens alone, the interleaved multi-modal **IMROPE** convention that `qwen4exp`
asks for — a text token carries the position of the sequence on the first three
axes and zero on the fourth, so the sections of those three axes rotate by the
position of the token and the fourth does not rotate at all. It scales the
rotation linearly and by the attention factor when a model asks for it. A model
whose architecture needs a convention this build does not implement — `MROPE`,
or none at all — is refused by name, and so is a model that asks for YaRN or
LongRoPE scaling, and an architecture this build has never heard of. Guessing
would give wrong tokens and no error.

The tensors say nothing about what a model asks to be done to its scores,
so that is read from the metadata as well. This build attends over the whole
history, scales the scores by the reciprocal of the square root of the key
length, applies no cap and adds no bias; a model that asks for something else
is refused by name, with the key that asked for it — a sliding window
(`attention.sliding_window`), a per-layer rotary pattern
(`attention.rope_pattern`), a cap on its logits, its attention scores or its
routing scores (`final_logit_softcapping`, `final_logit_sigmoid_capping`,
`attn_logit_softcapping`, `router_logit_softcapping`), another attention scale
(`attention.scale`), a scale on its values or on its attention output
(`attention.value_scale`, `attention.output_scale`), attention that is not
causal (`attention.causal`) or a bias from relative position buckets
(`attention.relative_buckets_count`). A model that states the scale this build
already uses, or a scale of one, is not refused for it.

Every one of those decoders is checked against golden vectors produced by
ggml's own NumPy implementation (`gguf-py/gguf/quants.py`), which shares no code
with this repository, and every device kernel is checked bit for bit against the
CPU reference on a real card. `tools/verify/quant_golden.py` regenerates the
vectors, and `.scratch/gen_iq3.py` regenerates the codebooks of the IQ3
quantisations from `ggml/src/ggml-common.h`, so no table in this repository was
typed by hand.

A model that needs more memory than the machine has is not refused: the trace
says what the model needs and what the card, the system memory and the disk
have — `unknown` for anything the probe could not measure — and the load is
attempted anyway. When the weights do not fit, they are **streamed**: the
weights stay in the file, the ones a layer needs are moved onto the device
while that layer is computed and given back when the next layer needs the room,
and only the experts a token is routed to are moved at all. The answers are the
same either way, which the tests pin. A load that fails says that it failed,
with the reason the device gave.

Measured on this machine, in the release profile, on a 12 GB card, with a 4 GiB
weight budget so most of the weights stream:

| model | weights | prompt of 5 tokens | 16 tokens | rate |
| --- | --- | --- | --- | --- |
| `Qwen3-32B-IQ3_XS`, dense, 64 layers | 13,062 MiB | 32.0 s | 21.5 s | 0.74 tokens/s |
| `Qwen3-30B-A3B-Q4_K_M`, 48 layers, 128 experts, 8 used | 17,763 MiB | 19.0 s | 16.9 s | 0.95 tokens/s |

Both are larger than the card, and both answer. The mixture-of-experts model
moves only the experts a token is routed to. The first prompt of a model pays
for reading the file, so it is slower than the tokens after it; with the file
already in the page cache the same mixture-of-experts run measured 3.72
tokens/s. The measurement is the acceptance run:

```powershell
cargo test --release --test real_model_run -- --ignored --nocapture
```

`BARRACUDA_WEIGHT_BUDGET_MB` sets another budget and `BARRACUDA_REAL_MODEL`
another model; a machine without the file says so and the test passes.

`tests/profile_run.rs` says where the seconds of a token go, from counters the
device keeps rather than from an estimate:

```powershell
cargo test --release --test profile_run -- --ignored --nocapture
```

The kernels are measured on their own by `crates/kernels/tests/gemv_speed.rs`,
which reports the rate at which a GEMV reads its weights, so a change to a
kernel is judged by a number rather than by a feeling.

What the operating system keeps is decided in the **Run** window of the
application. A mode (`normal`, `balanced`, `performance`) is a policy: a share
of what the machine has, never below the floor of the mode, so a machine that
only runs AI can take more than one that is also doing other work and no mode
takes everything. The two sliders are a decision that replaces the policy for
the kind of memory they name — the card or the system memory — and they may be
dragged to nothing, because the machine belongs to the user. Choosing a mode
again forgets what the sliders asked for, and **Use the mode** says the same
thing in one click.

The reserve is a real budget, not a label: every candidate is planned against
the memory of the device it would run on, minus what the system keeps, so a
mode that leaves the system less lets a larger context fit and a reserve that
leaves nothing makes every candidate fail to fit. Every session records what it
left the system, and the settings file keeps the mode and the two numbers:

```json
"run_mode": "performance",
"os_vram_reserve_bytes": 7864320000,
"os_ram_reserve_bytes": null
```

A number is stored only when the user asked for one, so a machine whose totals
change is never pinned to a value computed for another machine. A session takes
the reserve that was in force when it started: a model that is already loaded
keeps what it started with, and the next load uses what the window says.

---

## Environment variables

| Variable | What it names |
|---|---|
| `BARRACUDA_PORT` | the port the endpoint binds. It is bound exactly: a port that is taken is an error, never a silent fall back |
| `BARRACUDA_BIND` | the address the endpoint binds. The loopback address is the default |
| `BARRACUDA_MODELS_DIR` | the directory the models are kept in |
| `QWEN_SM89_MODELS` | the runner's own models directory, used when `BARRACUDA_MODELS_DIR` is not set |
| `BARRACUDA_HF_TOKEN` | a Hugging Face access token, for a private or gated repository |
| `HF_TOKEN` | the token of the machine, used when `BARRACUDA_HF_TOKEN` is not set |
| `BARRACUDA_HOME` | the install directory, read by `install.ps1` only |

There is no variable that points the product at another server. The window asks
the endpoint the product itself serves.

Without `BARRACUDA_PORT` the operating system chooses a free port, so a machine
whose usual ports are taken still gets an endpoint. The port the listener really
bound is what the window shows, what `endpoint.txt` holds and what `serve`
prints.

---

## The Hugging Face token

A public repository needs no token. A private or a gated one does, and the
product reads it from the environment:

| Variable | |
|---|---|
| `BARRACUDA_HF_TOKEN` | the token of the product. It wins when both are set |
| `HF_TOKEN` | the token of the machine, used when `BARRACUDA_HF_TOKEN` is not set |

A variable that holds nothing but blanks counts as unset. A token that cannot
be sent in a header — one holding a quote, a backslash, a control character or
a byte outside ASCII — is refused with the name of the variable, and nothing is
fetched. A call that is refused with 401 or 403 and no token says so and names
both variables.

The token is handed to curl on its standard input, as a configuration line. It
is never an argument of a process, never part of a URL, never printed and never
written to a trace: a log line, a refusal and a panic message are all safe to
read. It is sent only to `huggingface.co`; a URL of another host is never given
it, and curl does not forward it when a download is redirected to another host.
A model that is already on this machine is used without reading a token at all.

To keep one for your user, without the token ever reaching a command line:

```powershell
[Environment]::SetEnvironmentVariable(
    'BARRACUDA_HF_TOKEN',
    (Get-Content 'C:\path\to\token.txt' -Raw).Trim(),
    'User')
```

A process that is already running does not see it; a new one does. To remove it,
set it to an empty string the same way.

---

## Files on disk

| File | Path |
|---|---|
| settings | `%APPDATA%\Barracuda\settings.json` |
| the base URL of the endpoint | `%LOCALAPPDATA%\Barracuda\endpoint.txt` |
| traces | `%LOCALAPPDATA%\Barracuda\traces` |
| install log | `%LOCALAPPDATA%\Barracuda\install.log` |

The settings hold the theme, the models that were loaded last, the size of the
window, the models directory and the calibration.

---

## What the window shows

- **The top bar**: the product, the state of the session, the model that is
  ready, the base URL of the endpoint and the model to load.
- **The sidebar**: one row per trace, newest first.
- **One tab per load**: three rows. The **Stats** of the session — what the
  detector found and the numbers of the last call with them — the conversation
  with the model; and, as the last row, the log that follows the newest line.
  The conversation stands above the log and each takes the whole width, so the
  log never pushes the conversation aside.
- **The stats**: titled `Stats`, and everything a session measured is on the
  screen at once — the panel takes the height its content needs and does not
  scroll. Every pair of facts takes the width it needs and no more, so the
  short facts of a session share a row and a session with four groups of facts
  is eleven rows rather than seventeen. The log is the only row of the tab that
  scrolls.
- **The log**: a terminal of whole rows. It shows rows from a first row and
  never part of one, at the top or at the bottom, and a row that would not fit
  whole is left out rather than cut. The wheel moves it by whole rows, and
  what a frame of the wheel turns short of a row is owed to the next frame, so
  a mouse wheel moves it by all it turned. While it follows the newest row it
  says `following`; a user that scrolls away is never fought with — the log
  stays where it was left and a **Follow** button appears to follow again.
- **The input of a conversation**: a box of text of three rows that grows with
  the message up to eight rows, and then scrolls inside itself. It takes the
  whole width of the panel; Send and Clear stand together under it at the
  right. Enter starts a new line; Ctrl+Enter sends, and the panel says so
  under the field.
- **How the height is shared**: the stats take the height they need, so the
  smallest window the product opens is 900 × 800 — measured, not guessed: at
  that width the stats of a session with every group need 394 px, and with the
  conversation, the floor of the log and the gaps the tab needs 678 px. Under
  the stats the conversation keeps the height it needs and the log is the row
  that gives way, so a session with many facts cannot squeeze the field a
  message is typed in off the bottom of the window. A monitor that cannot give
  the window that height gets a window as tall as it can give: there the stats
  scroll rather than push the conversation off the screen, which is the only
  case in which anything but the log scrolls.
- **The look**: one small radius for every widget, panels that are boxes with
  a line of their own, a cyan accent for whatever the pointer touches, and
  headings and buttons in the family a terminal writes in. The dark palette is
  a deep blue field; the light one is the same instrument in daylight.
- **Endpoints**: the base URL and every path, with a button to copy each.
- **Endpoint client**: the window asking the endpoint of the product over HTTP,
  the way any other client would, so the endpoint is exercised from inside the
  product.
- **About**: the version line and the legal lines.

---

## Tests

```powershell
cargo test --workspace
```

1206 passed, 0 failed, 169 ignored at the last code change. The ignored tests need
a card and the NVIDIA driver, the real 35B model, or the models directory of
this machine. Some of them can be run on purpose:
```powershell
cargo test -p model --test detect -- --ignored
cargo test -p model --test models_on_disk -- --ignored --nocapture
cargo test --release --test real_model_run -- --ignored --nocapture
cargo test --release -p barracuda --test real_model_experts -- --ignored --nocapture
cargo test --release -p barracuda --test hybrid_prompt_speed -- --ignored --nocapture
cargo test --release -p barracuda --test real_model_long_context -- --ignored --nocapture
```

The second reads every `.gguf` file under the models directory and holds that
each one is read and judged for a reason that names what is wrong. The third
runs a real model that is larger than the card, with its weights streamed. The
fourth reads real text through that model and prints what a window of tokens
would read together that a token at a time reads again. The fifth reads a
prompt of 256 tokens both ways through that model and prints the two rates, the
two counts of expert reads and the distance between the two sets of logits; it
asserts the logits and nothing about the speed. The sixth asks the same model
for a fact buried in the middle of a prompt of more than twenty thousand tokens
and holds that it answers as it answers when the fact is the whole prompt.

---

## Measured against llama.cpp

Both engines run the same 29.83 GiB file — `Qwen4-35B-A3B-UD-IQ4_XS`, 56.38 B
parameters — on the same RTX 4070 SUPER, in the same session, each back to back
with itself so that neither evicts the other's page cache. The model does not
fit the card, so both read from the file on every token.

| | Barracuda | llama.cpp |
|---|---|---|
| decode, median token of 2500 | 30.7 ms (32.6 t/s) | 45.4-45.7 t/s, median 45.5 |
| decode at 2048 and deeper | 43.5 ms a token | 45.4-45.7 t/s, median 45.5 |
| prompt processing | 230.5 / 229.2 t/s (256 tokens, windows of 512) | 413-491 t/s at 2048, 361-404 at 512 |
| launches a token, decode | 248 | — |
| launches a token, prompt | 60 (15 343 for 256 tokens) | — |

The Barracuda prompt and decode rows were measured again on the current
build; the llama.cpp column is the record of 2026-12-12 and has not been
measured again.

**The decode figure of 2026-12-12 — 40.9 t/s at depth, 41.4 t/s over 2500
tokens — is not a number to compare against, and this file no longer carries
it.** That run reported 2.1 MiB of uploads a token, about 1.3 expert misses.
A 2500-token sequence touches 6257 distinct experts and the slab of the card
holds 4650, so a correct cache cannot get near that: the slab ends the run
full, holding 4650 experts, and the run now uploads 65.6 MiB a token, 98.46% of
it expert misses. The policy that changed between the two runs, `b129c2a`,
says in its own message that the old one evicted an expert a fetch was about
to read and answered with another expert's weights. The old figure was fast
because it was reading the wrong experts. What the two runs agree on is the
work itself: 16.55 ms of device time a token then, 16.54 ms now.

The median token is the number to read, not the mean: two runs of the same
command gave medians of 30.67 and 30.71 ms, while their means were 30.86 and
41.22 ms, because a token occasionally stalls for over a second.

Decode is 1.4 times behind llama.cpp at the median token. Prompt
processing is 1.6 to 2.1 times behind on these numbers, which are not like
for like: the Barracuda row is 256 tokens and the llama.cpp rows are 512 and
2048. It was 3 to 4 times behind before the gather and the attention below
were measured. Of the
1360 ms the regions of a 256-token prompt account for, read in windows of
512: the mixture of experts is 265 ms, 19.5%; the qkvz projection of the 30
linear layers is 183 ms, 13.4%, and the scan over their recurrence 83 ms,
6.1%; the two mixers of a layer are 234 ms, 17.2%; the n-gram embedding is
84 ms, 6.2%, which reads the host for every token; the sparse attention of
the ten full layers is 127 ms, 9.4%, of which the attention over the cells
the host picks is 14 ms, because the cells of the whole window are gathered
into one list and answered in one launch a layer. A prompt no longer moves gigabytes of
experts onto the card: the experts a fetch has taken are held until the layer
that reads them is done, and of the rest the one read last leaves, so a
256-token prompt moves 80 MiB where it moved 2964 MiB. A window does share
what is around the trunk as well — the experts, the two mixers of a layer and
the projection of the vocabulary — and what that saves was measured with the
file already in memory and, before the mixers were batched, with the file
cache emptied. On the card, at the same budget of 9913 MiB, over the same
256 tokens read both ways, with the file cache emptied before each run by
reading 17 GiB of another model:

| | expert reads | cold file cache | the file already in memory |
|---|---|---|---|
| one token at a time, as the product read a prompt before | 81 920 | 43.660 s, 5.9 t/s | 4.839 s, 52.9 t/s |
| windows of 64 tokens | 10 495 | not measured again | 1.295 s, 197.7 t/s |
| windows of 512 tokens, as the product reads it now | 4 674 | not measured again | 1.174 s, 218.1 t/s |

The windows read 7.81 times fewer experts at 64 tokens and 17.5 times fewer
at 512, and the two paths give the same logits to the last bit in every
round. The cold column was measured before the mixers and the scatter of a
window were read for the whole window at once, and it has not been measured
again since; the warm column is the second round of the last run of
`hybrid_prompt_speed`, where the two paths are 4.12 times apart.
What a cold prompt costs does not follow the number of reads — 10 495 reads
and 81 920 reads cost within a tenth of each other — which reads as the rows
of the expert table that are touched for the first time costing the time,
and both paths touching the same experts. That last sentence is the reading
of the two cold numbers and not a measurement of its own.

In the code, the mixture of experts reads every expert the window routes to
once instead of once for every token, the projection of the vocabulary runs
for the last token of the window alone, the two mixers of a layer are two
batched passes over their weights for the whole window instead of one pass
a token, the scatter of a window is one launch, and a gated delta net reads
its projections once for the window and scans the recurrence over it in a
single launch. The 230.5 t/s in the table above is the engine's prompt path,
one call for the whole prompt, which is how the runtime reads a prompt of
the hybrid.

The note of 2026-12-12 argued from those bytes that a window would save little:
on 436 tokens of real text a window of 64 tokens needs 6.87 times fewer expert
reads than the same tokens one at a time, but the device already held 4650 of
the 5306 (layer, expert) pairs the prompt needed when the prompt was done, and a
token moves 6.2 MiB against the 520 MiB it would move if the device held no
expert at all, so the cost of a token would be its compute and not its bytes.
The measurement above does not bear that out: the windows read 17.5 times
fewer experts and are 4.12 times faster where the machine already holds the
file, and the next thing they shared — the mixers of a layer, then the whole
gated delta net — was worth more than the experts were. The bytes were not
what the time followed, and this file no longer argues from them.

Recording the per-layer launch sequences is what took the launches of a token
from 1698 to 248, and the sequence of 2500 tokens from 65.4 s to 60.4 s:

| plan | launches a token | every token | the sequence |
|---|---|---|---|
| `none` | 1698 | 26.15 ms | 65.4 s |
| `block+tail` | 648 | 24.91 ms | 62.3 s |
| `all` | 248 | 24.16 ms | 60.4 s |

Every plan gives the same logits. `BARRACUDA_PROFILE_RECORDING` picks the plan
for a profile run; a name that is not a plan stops the run rather than measuring
something else.

Two things move these numbers more than anything in the engine. The two engines
evict each other: a Barracuda run that follows the llama.cpp runs is 58% slower
(95.4 s against 60.4 s), because llama.cpp maps and touches the whole file. And
a prompt of 2048 tokens costs llama.cpp between 413 and 491 tokens a second
across three runs of the same command, because the 24 blocks of experts it
keeps on the CPU do not fit the memory this machine has free — 18 GiB when the
session of 2026-12-09 measured it.

The full record — the commands, every run, the buckets of position, what a
prompt reads and what was not measured — is in
`docs/superpowers/notes/2026-12-12-barracuda-against-llama-cpp.md`. The record
of the session before, whose command also asked llama.cpp to fit for itself and
so measured a larger context, is in
`docs/superpowers/notes/2026-12-09-barracuda-against-llama-cpp.md`.

---

## What four changes bought

The same 29.83 GiB file on the same RTX 4070 SUPER, in the release profile,
2500 tokens, warm, with the regions of a token recorded:

| change | 2500 tokens | ms a token | median | tokens/s |
|---|---|---|---|---|
| before | 98.2 s | 39.29 | — | 25.5 |
| the sparse attention of the ten layers on the device (`0c19cad`) | 75.0 s | 30.02 | 28.76 ms | 33.3 |
| wide GEMV kernels and the fused mixer (`cbe71ec`, `7c1c575`) | 63.6 s | 25.43 | 24.45 ms | 39.3 |
| the fused delta net (`7c1c575`) | 63 s | 25.09 | 24.06 ms | 39.9 |

That is 25.5 to 39.9 tokens/s, 56.6% more. The last row is 1.3% over the one
before it: the delta-net fusion was expected to buy more than the 0.34 ms a
token the runs give it.

By position, on the final tree:

| positions | ms a token |
|---|---|
| 0..32 | 84.91 |
| 32..128 | 29.52 |
| 128..512 | 23.54 |
| 512..1024 | 22.92 |
| 1024..1536 | 23.89 |
| 1536..2048 | 24.86 |
| 2048..4096 | 25.29 |

Where the time of a token goes now, from 300 tokens with the regions on:

| region | runs a token | ms a token |
|---|---|---|
| `tail:prepare` (host) | 40 | 11.953 |
| `tail` | 40 | 5.628 |
| `attention_linear` | 30 | 5.443 |
| `attention_full` (host) | 10 | 2.080 |
| `mix_ffn` | 40 | 1.914 |
| `mix_attn` | 40 | 1.889 |
| `head` | 1 | 1.657 |

The largest region left is the host `tail:prepare`. Measured apart it is
13.31 ms of a measured token over the first 300 tokens, and 12.74 ms of that
is `tail:fetch` — the experts a token routes to, moved from the file into the
slab the device keeps — against 0.33 ms for the router and 0.21 ms for the
shared expert. That figure is warm-up: over 2500 tokens the uploads it waits
for average 2.32 ms a token, so a long run pays far less for it than the
first few hundred tokens do. Measured before these changes, the head region
took 3.245 ms against 1.657 now, `attention_linear` 7.239 ms against 5.443 —
a figure that also carries the wide GEMV — and the two mixers 58.4 and 56.8 µs
a run against 47.8 and 47.2.

The kernels those changes touched, measured on their own in the release
profile:

| kernel | shape | before | after |
|---|---|---|---|
| head, `q6_k` | 248320 × 2048 | 3.181 ms, 122 GiB/s | 1.017 ms, 382 GiB/s |
| `attn_qkv_gate`, `q5_k` | 12288 × 2048 | 0.121 ms, 133 GiB/s | 0.050 ms, 323 GiB/s |
| `hc_up`, `q6_k` | 8192 × 256 | 0.016 ms, 98 GiB/s | 0.008 ms, 198 GiB/s |

None of it trades an answer for speed. A row of the wide kernel is bit
identical to the row the generic kernel computes, and the fused launches of
the mixer and of the delta net are bit identical on the card to the launches
they replace; `crates/kernels/tests/gemv_wide.rs`, `mixer_fused.rs` and
`gdn_fused.rs` hold those proofs.

Two cautions that belong with these numbers. A cold run of the same tree took
126 s for the same 2500 tokens, with 512 ms of upload in the first bucket, so
a run that follows an idle machine is not comparable with a warm one. And
these runs launch 248 kernels a token against the 222 of the recording table
above; that count was not re-measured change by change.

To measure it again:

```powershell
$env:BARRACUDA_PROFILE_TOKENS='2500'; $env:BARRACUDA_PROFILE_CTX='65536'
$env:BARRACUDA_PROFILE_BUDGET_MIB='9913'; $env:BARRACUDA_PROFILE_RECORDING='all'
cargo test --release -p barracuda --test real_model_profile the_time_of_one_token -- --ignored --nocapture
```

---

## Known limits

- **The division line is still a placeholder**, so `legal-check` exits 6 and a
  release may not be packaged. No substitute was invented.
- **A model whose blocks are anything else does not run, and says why.** Two
  real models were exercised and both run: the dense Qwen3-0.6B and the 35B
  hybrid mixture-of-experts `Qwen4-35B-A3B`. A model this build does not run is
  refused with the list of the components it does not carry — each with the
  number of blocks that carry it and one tensor that carries it — with what its
  blocks are short of, and, when its rotation is what stops it, with the
  convention it would need. A
  mixture-of-experts model whose blocks are attention plus experts is checked
  against a reference written from the arithmetic, on the CPU and on the card.
- **A prompt of the hybrid is read in windows of tokens, and the cells of the
  sparse attention are still chosen by the host.** A
  dense model reads its prompt in windows of 16 tokens: the projections of a
  layer are one launch for the window, so the weights are read once for it
  instead of once for every token of it. Measured on this machine, on the
  card, 512 tokens of `Qwen3-0.6B-IQ4_XS`: 2.267 s one token at a time, 225.9
  tokens/s, against 1.471 s in windows, 348.2 tokens/s — 1.54 times faster,
  and the same logits to the last bit. The hybrid reads its prompt in windows
  of 512 tokens, and on the same card, at 256 tokens and the same budget of
  9913 MiB, that is 1.174 s against 4.839 s one token at a time when the
  machine holds the file — 17.5 times fewer expert reads, the same logits to
  the last bit, 4.12 times faster from a warm cache. The width of the window
  was measured again on the 35B, on the synthetic prompt of
  `hybrid_prompt_speed` and not on text, with the same logits to the last bit
  in every round. At 1024 tokens the three widths were measured back to back
  and order cleanly: a window of 64 reads 39 396 experts and measures
  166.0 / 164.8 tokens/s, 256 reads 15 623 and 188.5 / 188.0, and 512 reads
  9 509 and 195.1 / 193.4. At 256 tokens they do not separate: a window of 64
  reads 10 495 experts and measures 197.7 / 196.7, 128 reads 7 001 and
  217.5 / 215.6, and the widths from 128 to 512 all read 4 674 and measured
  between 169 and 218 in the same session, which is the drift of the machine
  and not a property of the width. 512 is what the
  engine reads by default, which is the batch llama.cpp reads a prompt with;
  a stop is read between two windows, so a caller that has to answer a stop
  sooner asks for a smaller window. What a window shares is the experts, every
  one the window routes to read once instead of once for every token, the two
  mixers of a layer, whose two projections are two passes over their weights
  for the window, the scatter of the window, which is one launch, the
  projection of the vocabulary, which runs for the last token of the window
  alone, the gated delta net of the 30 linear layers, whose two big
  projections are read once for the window and whose recurrence is scanned
  over it in a single launch, and the sparse attention of the ten full layers,
  whose cells the host still picks but which are gathered into one list for
  the window and answered in one launch a layer. What a window cannot share is
  the n-gram embedding, which reads the host for every token and costs 6.2%
  of a prompt. The mixture of experts is 19.5%, the two mixers of a layer
  17.2% and the 30 linear layers 25.1%, and the prompt of the hybrid costs
  230 tokens a second at 256 tokens against the 361 to 491 llama.cpp
  measured on the same file at 512 and at 2048 tokens.
- **The first call after a load is several times slower than the ones after
  it.** In the window of the product, on the 35B at a context of 32768 tokens,
  the first call read a prompt of 116 tokens at 5.19 tokens a second and
  produced 89 tokens at 10.66 a second; the third call read 24 tokens at 17.2 a
  second and produced 64 at 23.3 a second. Every rate this file reports
  elsewhere was measured in a session that had already read the file. What
  part of the difference is the file cache, what part is a context of 32768
  tokens, and what part is the window repainting beside the model was not
  measured.
- **A process that is killed leaves `endpoint.txt` behind** until the next
  start. A clean exit removes it and a hard kill cannot, so between the kill
  and the next start the file can still name a port nothing serves. The next
  endpoint to start removes a file whose address nothing serves, and says which
  address it removed; a file whose address answers is never removed, and a file
  this build cannot read as an address is left alone.
- **The conversation panels do not paint the numbers of a reply.** They are the
  facts of the trace the call belongs to, in the tab of that trace. A reply that
  was cut short says so in the conversation; a whole one has no line under it.
- **The endpoint has no authentication**, as written above.

Deeper notes — the acceptance run, the installer run, the measurements on real
models — are in `docs/superpowers/notes/`.
