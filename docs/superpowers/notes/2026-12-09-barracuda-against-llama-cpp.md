# Barracuda against llama.cpp on the same file

Written 2026-12-09. Both engines run the same GGUF on the same card in the same
session, each in its own steady state. Every number here is one that was
measured; nothing is carried over from an earlier note.

## Environment

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 4070 SUPER, sm_89, 12282 MiB |
| Driver | 610.60 |
| CPU | 28 logical cores |
| RAM | 31.7 GiB, about 18 GiB free during the runs |
| Toolchain | `stable-x86_64-pc-windows-msvc`, release profile |
| Commit | `578ba21` |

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
cargo test --release -p barracuda --test real_model_profile -- --ignored --nocapture
```

llama.cpp, with the placement its own `llama-fit-params` printed for this card
and this context -- every layer on the GPU, the expert tensors of blocks 17 to
40 left on the CPU:

```powershell
llama-bench -m <the model> -t 20 -fitc 4096 -ngl 42 -ot "<blocks 17..40 on CPU>" `
  -p 2048 -n 256 -r 2
```

`llama-bench`'s own `-fitt` fit puts the whole model on the CPU here (43.73 t/s
on `pp64` and 2.78 t/s on `tg8`), so it was not used.

## What recording is worth

Three rounds, the plans interleaved, the order turned every round, warm runs
only. The numbers are the median of each plan's runs.

| plan | launches a token | every token | the sequence | 2048..4096 |
|---|---|---|---|---|
| `none` | 2361 | 35.66 ms | 89.2 s | 37.70 ms |
| `block+tail` | 1102 | 33.78 ms | 84.5 s | 35.47 ms |
| `all` | 222 | 32.53 ms | 81.3 s | 34.29 ms |

Recording everything takes 8.9% off the sequence and 90.6% off the launches of
a token. Every plan gives the same logits: `every_capture_plan_gives_the_same_logits`
holds max \|delta\| at 0 over 248,320 logits.

## Barracuda in its own steady state

Two runs back to back; the second is the one below. The first, which followed a
llama.cpp run, took 43.98 ms a token.

| positions | ms/token | upload ms | down ms | sync ms | host ms | launches |
|---|---|---|---|---|---|---|
| 0..32 | 87.53 | 61.19 | 17.20 | 2.95 | 6.18 | 287 |
| 32..128 | 34.28 | 8.85 | 17.53 | 2.89 | 5.02 | 222 |
| 128..512 | 28.32 | 2.02 | 17.29 | 2.89 | 6.11 | 222 |
| 512..1024 | 29.36 | 0.98 | 17.15 | 2.89 | 8.34 | 222 |
| 1024..1536 | 31.47 | 0.92 | 17.04 | 2.89 | 10.62 | 222 |
| 1536..2048 | 33.12 | 0.88 | 17.05 | 2.89 | 12.31 | 222 |
| 2048..4096 | 34.12 | 0.84 | 17.01 | 2.89 | 13.38 | 222 |
| every token | 32.19 | 2.15 | 17.12 | 2.89 | 10.03 | 222 |

2500 tokens in 80.5 s, which is 31.1 tokens a second. The device holds 2345 MiB
of the weights every token uses and 7567 MiB of experts.

## llama.cpp on the same file

`-p 2048 -n 256 -r 2`, five runs: three back to back, two in an interleaved
round with Barracuda.

| run | `pp2048` t/s | `tg256` t/s |
|---|---|---|
| back to back 1 | 462.87 ± 131.13 | 31.44 ± 8.32 |
| back to back 2 | 862.51 ± 33.78 | 32.15 ± 4.78 |
| back to back 3 | 415.55 ± 128.76 | 29.42 ± 11.55 |
| interleaved 1 | 482.60 ± 110.85 | 30.49 ± 6.28 |
| interleaved 2 | 456.00 ± 104.18 | 30.82 ± 6.98 |

`-p 512 -n 256 -r 2`, two runs: `pp512` 205.11 ± 61.24 and 420.42 ± 26.89 t/s,
`tg256` 33.52 ± 11.86 and 38.30 ± 3.18 t/s.

## The comparison

| | Barracuda | llama.cpp |
|---|---|---|
| decode at 2048 and deeper | 29.3 t/s (34.12 ms) | 29.4-32.2 t/s, median 30.8 |
| decode at 512..1024 | 34.1 t/s (29.36 ms) | 38.3 t/s after a 512-token prompt |
| prompt processing | about 31 t/s | 415-863 t/s at 2048, 205-420 t/s at 512 |

Decode is at parity: llama.cpp's own spread (29.42 to 32.15 t/s, with a
standard deviation of 4.8 to 11.6 inside single runs) is wider than the gap to
Barracuda, so at depth the difference is inside the noise and a few percent at
most. At 512..1024 the edge is larger, about 12%, and it rests on one llama.cpp
run.

Prompt processing is the real gap, 13 to 28 times. Barracuda reads a prompt one
token at a time through the decode path, so a prompt costs it decode speed.

## What makes these numbers move

- **The page cache decides.** A cold Barracuda run of the same code is 63%
  slower (58.34 against 35.66 ms a token), and the whole penalty is in reading
  the expert bytes: the same 6.3 MiB of uploads a token took 15.10 ms cold
  against 2.12 ms warm, the p95 token was 114 ms and one token took 2.03 s.
- **The two engines evict each other.** llama.cpp maps and touches the whole
  file, so a Barracuda run that follows one is 37% slower (43.98 against
  32.19 ms), with uploads rising from 2.15 to 6.20 ms and host time from 10.03
  to 17.94 ms. Interleaving them is therefore not a neutral protocol; each
  engine was measured back to back with itself instead.
- **llama.cpp is reading from disk too.** 18 GiB of free RAM cannot hold the
  24 blocks of experts it keeps on the CPU, which is why `pp2048` went 463,
  863 and 415 t/s across three runs of the same command.

## What was not measured

- No llama.cpp run longer than 256 generated tokens; the deep figure covers
  positions 2048 to 2304, and Barracuda's covers 2048 to 2500.
- No comparison of the answers the two engines produce; only Barracuda's logits
  are held against a reference.
- No prompt-processing measurement of Barracuda as a separate path, because it
  has none: a prompt goes through the decode path one token at a time.
