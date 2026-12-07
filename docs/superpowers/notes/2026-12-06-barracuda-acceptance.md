# Barracuda AI Systems Accelerator — the acceptance run

Date: 2026-12-07. Everything below was run on this machine and read from its
output. A number that was not measured is not here.

## The environment

| | |
|---|---|
| Machine | Windows 11, build 10.0.26300, x64 |
| Shell | PowerShell 7.6.10 for the commands of this note; the installer was run under Windows PowerShell 5.1 |
| Toolchain | `stable-x86_64-pc-windows-msvc`, pinned by `rust-toolchain.toml` |
| Card | NVIDIA GeForce RTX 4070 SUPER (sm_89), 12282 MiB total, driver 610.60 |
| Host | 28 logical cores, 20 physical, 32489 MiB total RAM |
| Model | `G:\models\Qwen3-0.6B-IQ4_XS.gguf`, 367 804 096 bytes, sha256 `dacc1fe1dc6f4799f366ac3385299f71c7e02c58b8702448a174f14d91b1c64d` |
| Second model | `G:\models\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (20 516 282 464 bytes), used only to prove the refusal |
| Commit | `e9f0963` |

The version line of the binary reads `commit e9f0963-dirty`. The tree was not
dirty in the sense of modified files: the build script asks
`git status --porcelain`, and the untracked file `qwen-sm89-runner-handoff.md`
makes that command print a line. The `-dirty` is the script refusing to claim a
clean tree.

## Step 1 — the automated suite

```
cargo test --workspace
```

**366 passed, 0 failed, 28 ignored, exit 0.**

The 28 ignored tests are the ones that need a card and the NVIDIA driver, the
real 35B model, or a display. One of them was run on purpose during this work —
`cargo test -p model --test detect -- --ignored` — and passed: it detects the
real 35B model from its header.

## Step 2 — the release build

```
cargo build --release --locked -p barracuda
```

Exit 0, and `target\release\barracuda.exe` exists.

## Step 3 — the headless modes

| Command | Exit | Output |
|---|---|---|
| `.\target\release\barracuda.exe version` | 0 | `Barracuda AI Systems Accelerator 0.1.0 (build 2026-12-07T05:18:28Z, commit e9f0963-dirty)` |
| `.\target\release\barracuda.exe probe` | 0 | `gpu 0 NVIDIA GeForce RTX 4070 SUPER (sm_89) total 12282 MiB free 7890 MiB \| cpu 28 logical cores, 20 physical, 32489 MiB total RAM` |
| `.\target\release\barracuda.exe legal-check` | **6** | the legal lines, then `barracuda: these lines are still placeholders: division line` |
| `.\target\release\barracuda.exe fetch --model unsloth/Qwen3-0.6B-GGUF` | 0 | `G:\models\Qwen3-0.6B-IQ4_XS.gguf` |

Exit 6 is the release gate, and it is red because the division line is still a
placeholder. Nothing in the product was changed to make it green.

## Step 4 — the installer, end to end

Run as the plan writes it, after `cargo clean -p barracuda` so that the
installer had to compile:

| Model argument | Exit |
|---|---|
| `G:\models\Qwen3-0.6B-IQ4_XS.gguf` | 0 |
| `unsloth/Qwen3-0.6B-GGUF` | 0 |
| `unsloth/Qwen3-0.6B-GGUF:Qwen3-0.6B-IQ4_XS.gguf` | 0 |
| `unsloth/Qwen3-0.6B-GGUF:does-not-exist.gguf` | 5 |

The first run of the installer failed with exit 1 — a defect in the installer,
found by this step and fixed in `e9f0963`. The commands, the probe line, the
legal lines as they were printed and what was not verified are in
`docs/superpowers/notes/2026-12-06-barracuda-installer.md`.

## Step 5 — the real model on the card

The release binary was launched with the real model.

**The probe the tuner used**

```
gpu 0 NVIDIA GeForce RTX 4070 SUPER (sm_89) total 12282 MiB free 7890 MiB | cpu 28 logical cores, 20 physical, 32489 MiB total RAM
```

**The candidates, as the trace reports them** (event 29, `chose cuda ctx 1024`)

| Candidate | Measured |
|---|---|
| cuda ctx 512 | 10.184311856868662 tok/s |
| **cuda ctx 1024** | **10.403422622008415 tok/s (chosen)** |
| cuda ctx 2048 | 10.399704180414588 tok/s |
| cuda ctx 4096 | 10.396310609272536 tok/s |
| cuda ctx 8192 | 10.370961515176736 tok/s |
| cuda ctx 12288 | 10.365638840152391 tok/s |
| cpu reference ctx 512 … 12288 | not measured — a CUDA candidate fits and was measured |

The chosen configuration: backend `cuda`, context 1024, 479 982 080 bytes on
the device. The calibration is 16 tokens per candidate, and the trace says so
in the reason.

**The events of the load, in order**

```
detected qwen3: a dense model
opened qwen3: 28 layers, iq4_xs, 367804096 bytes
plan needs … bytes, fits: true, largest context that fits: …
probe: gpu 0 NVIDIA GeForce RTX 4070 SUPER (sm_89) …
calibrating 12 candidates
measuring cuda ctx 512 (context 512) … measured cuda ctx 512: 10.18 tok/s over 16 calibration tokens in … s (release build)
…
chose cuda ctx 1024: fastest measured: 10.40 tok/s over 16 calibration tokens; …
backend: cuda
engine ready: context 1024, 479982080 bytes on the device
```

**One call**, sent to the endpoint of the product with the prompt
`Name three colours.` and `max_tokens: 64`:

| | |
|---|---|
| Prompt tokens | 12 |
| Tokens produced | 64 |
| Prefill | 1432.2 ms, 8.38 tok/s |
| Decode | 6171.5 ms, **10.37 tok/s** |
| Total | 7603.7 ms |
| `finish_reason` | `length` |

**Compared with the recorded figures.** The bench note records, on an RTX 4070
with the same model, a CUDA decode of 10.48 tok/s and a CUDA prefill of
9.97 tok/s; the briefing of 2026-12-06 records 10.44 tok/s decode and
9.90 tok/s prefill. This run measured **10.37 tok/s decode** and **8.38 tok/s
prefill**. The decode is 0.07–0.11 tok/s below the recorded figures; the
prefill is lower, and this call's prefill is 12 tokens, which is short enough
that the rate is noisy. The machine, the driver and the build differ from the
sessions that recorded those figures, and the plan says a different number is
not a failure. The number measured here is the number recorded here.

## Step 6 — the GUI checklist

The window was checked by captures on this machine; there is no automated GUI
test, as the plan says.

| # | Item | Result |
|---|---|---|
| 1 | The window opens and its title is `Barracuda AI Systems Accelerator` | Pass — the title bar reads exactly that. |
| 2 | Loading a model adds a tab, and each load adds its own tab | Pass — the real model loaded as one entry; a second load (the 35B model) added a second entry, `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf [Failed] 42 ms`, beside `Qwen3-0.6B-IQ4_XS.gguf [Ready]`. |
| 3 | The tab shows the timeline, the chosen configuration and the errors | Pass — the log holds one line per event, the Tuner group holds the chosen configuration and its reason, and the refusal of the 35B model is shown verbatim in red. |
| 4 | A call streams its tokens into the tab | Pass — the 64 tokens of the call appeared one per line while it ran, followed by `call 1 finished: 64 tokens in 6171 ms at 10.37 tok/s, cut off at the limit of the turn` and `call 1 measured: …`. |
| 5 | The About panel shows every legal line, verbatim, including the placeholder | Pass — the panel shows the product name, `DIVISION LINE — to be supplied by the owner; no substitute may be invented`, the copyright line of Tico Internet LLC, both Apache-2.0 paragraphs, the endpoint URL and the version line. |
| 6 | Closing and reopening restores the theme and the window size | Pass — the window was resized to 1200x800, closed with its own close button, and reopened at 1200x800 with the Dark theme. The settings file holds `1184x761`, the client area of that window. |

Two further behaviours were checked in the same session, because this work
changed them:

- **A call that arrives over the endpoint wakes the window.** A 300-token call
  was served while nothing touched the window; two captures taken during it,
  with no input at all, show the log at the newest event both times
  (`following` in the corner) and the elapsed time of the trace moving from
  39.537 s to 47.110 s.
- **A model this build cannot run is refused with the true reason.** The real
  35B model was refused in 42 ms, before any plan or calibration, with:
  `this is a hybrid model mixing 11 attention layers with 30 ssm layers, and a
  mixture-of-experts model (256 experts, 8 used per token) with architecture
  qwen4exp; this build runs dense qwen3 only`. The Detected group of the
  window shows the architecture, the kind, 41 layers, 16 heads (2 key-value),
  a key length of 256, a vocabulary of 248 320, `256 experts, 8 used per
  token` and `IQ4_XS, 59.8% of the weights`.

## What was checked after the acceptance run

The client of the endpoint was pointed at the endpoint of the product itself,
because the product runs everything and no llama-server is used. On this
machine, with the same model:

- **The panel holds no address of its own.** The Endpoint client tab showed
  `http://127.0.0.1:59156/v1`, the address the endpoint of the product bound
  and the same one the top bar shows.
- **Connect read the endpoint.** The state became `ok` with the model
  `Qwen3-0.6B-IQ4_XS`, and the model list held the same name: both came from
  `/health` and `/v1/models` of the product.
- **A message was answered through the endpoint.** `Name three colours.` was
  streamed back token by token and answered `Three common colors are:
  1. **Red** 2. **Blue** 3. **Green**`.
- **The call is in the trace of the session.** 12 prompt tokens, 138 decode
  tokens, prefill 1430.5 ms at 8.39 tok/s, decode 13457.2 ms at 10.25 tok/s,
  total 14887.7 ms, ended because the model ended the reply. The conversation
  showed no cut-short warning, which is what that reason means.

The workspace suite after this work: **380 passed, 0 failed, 28 ignored,
exit 0**.

## What was not verified

- **The division line.** It is still a placeholder, so `legal-check` exits 6
  and a release may not be packaged. No substitute was invented.
- **The numbers of a reply in a conversation.** Neither conversation panel
  paints the numbers of a reply: they are the facts of the trace the call
  belongs to, in the tab of that trace. A reply that was cut short says so in
  the conversation; a whole one has no line under it.
- **The 28 ignored tests**, apart from the one named above: the CUDA forward
  tests, the measured-path end-to-end test and the rest were not run.
- **The llama.cpp cross-check** was never run; no token of this product has
  been compared with another implementation's output.
- **`cargo clippy`** has never been run across the workspace, and
  `cargo fmt --check` fails on files that predate this work and were not
  reformatted.
- **Known unhardened spots**, unchanged by this work: the CPU
  `attention_decode` panics on a KV buffer shorter than the position, the
  `KvDType::F32` attention path is not implemented on CUDA, the GEMV runs one
  thread per row although `rayon` is in the workspace, and `serve` exits 4 on
  a bind failure.
- **The installer's other refusals** — no cargo, a toolchain that is not
  `x86_64-pc-windows-msvc`, a build failure, a probe failure — were not
  exercised, and neither were the `BARRACUDA_HOME` and `BARRACUDA_MODELS_DIR`
  overrides.
- **Only two models** were exercised: the dense Qwen3-0.6B, which runs, and the
  35B hybrid mixture-of-experts, which is detected and refused. No other
  architecture, quantisation or vocabulary was loaded.
- **The duplicate model copy** at `G:\models\Qwen3-0.6B\Qwen3-0.6B-IQ4_XS.gguf`
  is still there; it is outside the workspace and was left alone.
