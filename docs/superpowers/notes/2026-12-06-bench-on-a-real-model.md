# Bench on a real model

Written 2026-12-06, Task 16. What the sm_89 runner does with the published
Qwen3-0.6B IQ4_XS model, measured on an RTX 4070 and on the CPU reference
backend, with the same flags on both.

## Environment

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 4070, sm_89, 12282 MiB |
| Driver | 610.60 (CUDA UMD 13.3) |
| Toolchain | `stable-x86_64-pc-windows-msvc`, release profile |
| Commits | Tasks 12-16 on `feat/cuda-backend` |

## Model

```
unsloth/Qwen3-0.6B-GGUF  ->  Qwen3-0.6B-IQ4_XS.gguf
size    367,804,096 bytes
sha256  dacc1fe1dc6f4799f366ac3385299f71c7e02c58b8702448a174f14d91b1c64d
```

## The command

```
qwen-sm89-runner bench G:\models\Qwen3-0.6B-IQ4_XS.gguf \
  --prompt "The capital of France is" --ctx 2048 --decode-tokens 64 \
  --vram-mb 12282 --backend cuda
```

The prompt is 5 tokens. The same command with `--backend cpu` was run against
the CPU reference backend.

## Result: CUDA

```
backend       : cuda
load          :   0.121 s
prefill       :      5 tokens in   0.502 s (   9.97 tok/s)
decode        :     64 tokens in   6.108 s (  10.48 tok/s,   95.44 ms/token)
device bytes  :   569.7 MiB

note: decode time includes the per-step logits download to the host,
      and prefill runs one token at a time through the decode path.
```

Exit code 0.

## Result: CPU reference

```
backend       : cpu
load          :   0.157 s
prefill       :      5 tokens in   3.402 s (   1.47 tok/s)
decode        :     64 tokens in  43.968 s (   1.46 tok/s,  687.00 ms/token)
device bytes  :     0.0 MiB (the cpu reference backend holds its buffers in host memory)

note: decode time includes the per-step logits download to the host,
      and prefill runs one token at a time through the decode path.
```

Exit code 0.

`bench` with **no model argument at all** resolved the built-in default to the
same file on disk and ran the same measurement without a transfer.

## What the numbers include

- **`load`** is engine construction: every weight uploaded to the device, the
  KV cache allocated for the whole context and the scratch buffers. It does not
  include opening and memory-mapping the GGUF file, which happens before the
  timer starts.
- **`prefill`** runs the prompt one token at a time through the same decode
  path, so it is a per-token cost and not a batched-prefill number. The plan
  defers batched prefill.
- **`decode`** is one full forward pass per token, including the download of
  the 151936 logits (about 594 KiB) to the host, which the greedy sampler needs.
  A sampler that stays on the device would not pay that.
- **`device bytes`** is the CUDA backend's allocation tally, which is never
  decremented. In slice 1 every weight is uploaded once and never freed, so the
  bound is tight: 569.7 MiB is the whole model plus the KV cache for 2048
  positions plus the scratch buffers.

## Reading the numbers

The CUDA path is about 7 times faster than the CPU reference on this model, and
both are far below what the hardware can do. The GEMV kernel launches one
thread per output row and reads the whole weight matrix from global memory, so
each token streams the entire 368 MB model across the bus. Shared-memory
staging of the activation vector and warp-per-row reductions are the first
items in the deferred list, and they are what the next slice has to change.

The CPU reference is slow for a different reason: it dequantizes the whole
weight matrix on every GEMV, on one thread, with no reuse.

## Not verified

- The bench has not been run on any model other than this one. There is no
  8B Q4_K_M on this machine, so the plan's Step 7 expectation of "tens of
  tokens per second" for a 4070 has not been checked against a larger model.
- The rates were measured three times on the CPU backend and twice on the CUDA
  backend during the session, and they agree to within a percent (CUDA decode
  6.109 s and 6.108 s; CPU decode 43.728 s, 43.943 s and 43.968 s). There is
  still no warm-up run, no fixed repetition protocol and no variance estimate.
- `--chat` is not a bench flag: the prompt is encoded as plain text.
- The bench measures one prompt. It says nothing about behaviour on long
  contexts, where the attention kernel is still capped at 12288 positions.
