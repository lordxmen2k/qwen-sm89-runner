# Barracuda against llama.cpp on the same file

Written 2026-12-12. Both engines run the same GGUF on the same card in the same
session, each back to back with itself so that neither evicts the other's page
cache. Every number here is one that was measured in this session; nothing is
carried over from the note of 2026-12-09, which is the record of that session.

## Environment

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 4070 SUPER, sm_89, 12282 MiB |
| Driver | 610.60 |
| CPU | 28 logical cores |
| Toolchain | `stable-x86_64-pc-windows-msvc`, release profile |
| Barracuda commit | `437e9cc` |
| llama.cpp | commit `0a59041`, CUDA |

## Model

```
G:\models\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
  + Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
29.83 GiB, 56.38 B parameters, "qwen4exp 35B.A3B IQ4_XS - 4.25 bpw"
256 experts a layer, 8 of them used, an indexer that keeps 2048 cells, 40 layers
```

The model does not fit: 29.83 GiB of weights against 12.28 GiB of VRAM and
31.7 GiB of RAM. Both engines read from the file on every token.

## The commands

Barracuda, 2500 tokens fed one at a time:

```powershell
$env:BARRACUDA_PROFILE_TOKENS='2500'; $env:BARRACUDA_PROFILE_CTX='65536'
$env:BARRACUDA_PROFILE_BUDGET_MIB='9913'; $env:BARRACUDA_PROFILE_RECORDING='all'
cargo test --release -p barracuda --test real_model_profile the_time_of_one_token -- --ignored --nocapture
```

Barracuda, a prompt of 256 tokens through the prompt path and through the decode
path:

```powershell
cargo test --release -p barracuda --test real_model_profile the_prompt_path -- --ignored --nocapture
```

llama.cpp, with the placement its own `llama-fit-params` printed for this card
and this context -- every layer on the GPU, the expert tensors of blocks 17 to
40 left on the CPU:

```powershell
llama-fit-params -m <the model> -c 4096
llama-bench -m <the model> -t 20 -ngl 42 -ot "<the 24 overrides, separated by semicolons>" `
  -p 2048,512 -n 256 -r 3
```

`llama-fit-params` prints its overrides separated by commas. `llama-bench` reads
a comma in `-ot` as the start of another configuration and a semicolon as
another override of the same one, so the fitted list has to be passed with
semicolons: passed with commas, one run measures 24 different placements.

## Barracuda in its own steady state

Two runs back to back with the plan `all`. The first followed the llama.cpp
runs and took 95.4 s; the second took 60.4 s and is the one below.

| positions | tokens | ms/token | upload ms | up MiB | down ms | down MiB | sync ms | host ms | launches | median ms | p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0..32 | 32 | 83.26 | 61.58 | 182.8 | 14.55 | 1.7 | 1.18 | 5.96 | 292 | 44.75 | 84.47 |
| 32..128 | 96 | 28.81 | 8.89 | 29.6 | 14.56 | 1.7 | 1.11 | 4.25 | 248 | 27.44 | 39.78 |
| 128..512 | 384 | 22.42 | 2.21 | 5.8 | 14.82 | 1.7 | 1.10 | 4.29 | 248 | 21.66 | 27.41 |
| 512..1024 | 512 | 22.09 | 1.04 | 2.6 | 15.65 | 1.7 | 1.10 | 4.30 | 248 | 21.81 | 23.63 |
| 1024..1536 | 512 | 22.90 | 0.86 | 2.3 | 16.64 | 1.7 | 1.10 | 4.31 | 248 | 22.72 | 24.17 |
| 1536..2048 | 512 | 23.97 | 0.79 | 2.2 | 17.69 | 1.7 | 1.10 | 4.40 | 248 | 23.83 | 24.96 |
| 2048..4096 | 452 | 24.46 | 0.75 | 2.1 | 18.19 | 1.7 | 1.11 | 4.42 | 248 | 24.27 | 25.58 |
| every token | 2500 | 24.16 | 2.15 | 6.2 | 16.55 | 1.7 | 1.10 | 4.36 | 248 | 23.20 | 27.36 |

2500 tokens in 60.4 s, which is 41.4 tokens a second. The device holds 2345 MiB
of the weights every token uses and 7567 MiB of experts.

The four columns of copies and waits add up to the token: 2.15 + 16.55 + 1.10 +
4.36 = 24.16 ms. The work of the device is queued, so the wait for it lands
inside the first copy back: that is why 16.55 ms is spent moving 1.7 MiB, and it
is the compute of the token showing up where it is first waited for. The bytes
that cross the bus the other way are 6.2 MiB a token, which took 2.15 ms.

## What recording is worth

Three plans, each run twice back to back, the second run of each below.

| plan | launches a token | every token | the sequence |
|---|---|---|---|
| `none` | 1698 | 26.15 ms | 65.4 s |
| `block+tail` | 648 | 24.91 ms | 62.3 s |
| `all` | 248 | 24.16 ms | 60.4 s |

Recording everything takes 7.6% off the sequence and 85.4% off the launches of a
token. Every plan gives the same logits: `every_capture_plan_gives_the_same_logits`
holds max |delta| at 0.000000000 for `tail`, `block+tail` and `all` against the
plan that records nothing, over the 31 tokens of its prompt.

## llama.cpp on the same file

`-p 2048,512 -n 256 -r 3`, three runs back to back, no fit flag:

| run | `pp2048` t/s | `pp512` t/s | `tg256` t/s |
|---|---|---|---|
| 1 | 491.32 ± 89.56 | 403.82 ± 135.83 | 45.38 ± 1.58 |
| 2 | 421.26 ± 114.14 | 370.85 ± 129.30 | 45.51 ± 0.74 |
| 3 | 413.42 ± 121.50 | 360.74 ± 123.90 | 45.74 ± 1.11 |

`tg256` follows the 2048-token prompt, so it is decode at positions 2048 to
2304. The prompt figures swing by a factor of two inside a single run, because
the page cache decides how much of the file is in memory; the decode figures do
not move.

## The comparison

| | Barracuda | llama.cpp |
|---|---|---|
| decode at 2048 and deeper | 40.9 t/s (24.46 ms a token) | 45.4-45.7 t/s, median 45.5 |
| decode at 512..1024 | 45.3 t/s (22.09 ms a token) | not measured at that depth |
| prompt processing | 49.0 t/s (256 tokens) | 413-491 t/s at 2048, 361-404 at 512 |
| launches a token | 248 | — |

Decode is 11% behind llama.cpp at depth, and the spread of llama.cpp's own three
runs (45.38 to 45.74) is far narrower than that gap, so this one is real rather
than noise. Prompt processing is 7 to 10 times behind, because Barracuda reads
a prompt one token at a time through the decode path.

## Why the numbers of 2026-12-09 were lower

The command of that session ended with `-fitc 4096`. With no `-fitt` beside it
that still makes `llama-bench` run its own fitter, because it fits whenever
either fit flag is not at its default, and the fit raises the context to 4096
tokens instead of `n_prompt + n_gen`. Measured that way, with the same
placement:

| run | `pp2048` t/s | `pp512` t/s | `tg256` t/s |
|---|---|---|---|
| with `-fitc 4096` | 438.23 ± 115.29 | 146.78 ± 22.56 | 35.05 ± 10.37 |

The placement is the same in both cases: `ngl 42` and the same 24 overrides on
blocks 17 to 40. A verbose run shows the fitter loading the whole model on the
CPU twice to measure it, and the benchmark itself loading 42 of 42 layers on the
GPU with those overrides applied. What was not established is why the larger
context costs that much: the placement, the layer count and the overrides are
identical, and the size of the context is the only difference that was observed.

## What a prompt reads

The prompt path costs what a token costs, so the question a batched path has to
answer is where that cost is. 436 tokens of real English were read through the
35B on the card with the experts of every token recorded.

| window | expert reads | distinct experts | reads per expert |
|---|---|---|---|
| 1 | 139520 | 139520 | 1.00 |
| 2 | 139520 | 106931 | 1.30 |
| 4 | 139520 | 82113 | 1.70 |
| 8 | 139520 | 62428 | 2.23 |
| 16 | 139520 | 45013 | 3.10 |
| 32 | 139520 | 30973 | 4.50 |
| 64 | 139520 | 20314 | 6.87 |
| 128 | 139520 | 13858 | 10.07 |
| 256 | 139520 | 8767 | 15.91 |
| 512 | 139520 | 5306 | 26.29 |

A window of 64 tokens needs 6.87 times fewer expert reads than the same tokens
one at a time, and the whole prompt needs 26.29 times fewer. That is the most a
window can save on the bytes, and the cache already takes most of it: the prompt
needed 5306 distinct (layer, expert) pairs and the device still held 4650 of
them, 7566 MiB, when the prompt was done. One expert is 1.63 MiB, so a token
reads 40 layers of 8 experts, which is 520 MiB if the device held nothing at
all, against the 6.2 MiB it really moves. The working set of a layer over the
whole prompt runs from 103 to 175 experts of its 256.

So the bytes are not what a window would buy. The compute is: 16.55 ms of a
24.16 ms token is the wait for the device, and 248 launches are made for one
token. A window cannot be read together at all until the gated delta net of the
30 linear layers is computed as a scan over the window -- its state is a
recurrence over tokens, so the layers of one token have to finish before the
input of the next token exists -- and that scan does not exist yet.

## What makes these numbers move

- **The page cache decides.** The first Barracuda run of the session, which
  followed the llama.cpp runs, took 95.4 s against 60.4 s for the same code
  warm: 58% slower. The first run of the recording sequence took 145.5 s
  against 65.4 s for the same plan warm: 122% slower.
- **The engines evict each other.** llama.cpp maps and touches the whole file,
  which is why the runs above are back to back with themselves and not
  interleaved.

## What was not measured

- No llama.cpp run longer than 256 generated tokens, and no llama.cpp decode at
  512..1024: its `tg256` follows a 2048-token prompt.
- No comparison of the answers the two engines produce; only Barracuda's logits
  are held against a reference.
- The mechanism of the `-fitc` slowdown, as written above.
- No batched path: none exists, so nothing here measures one. The numbers of
  "What a prompt reads" bound what one could save on the expert bytes; they do
  not say what it would cost to build.
- Barracuda's prompt figure is 256 tokens of token ids chosen by a formula, the
  way the profile tests feed a sequence; the expert measurement used 436 tokens
  of real text.
