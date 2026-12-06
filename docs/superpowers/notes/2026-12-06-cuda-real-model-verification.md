# CUDA verification on a real model

Written 2026-12-06. This is the proof the GPU half of slice 1 existed to produce:
the CUDA backend produces the same tokens as the CPU reference on a published
model, on real sm_89 hardware.

## Environment

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 4070, sm_89, 12282 MiB |
| Driver | 610.60 (CUDA UMD 13.3) |
| nvcc | CUDA 12.8, V12.8.61 — PTX is `.version 8.7`, `.target sm_89` |
| Host compiler | VS 2022 Build Tools, MSVC 14.41.34120 (found by `xtask` through vswhere) |
| Toolchain | `stable-x86_64-pc-windows-msvc` |
| Commits | Tasks 12-15 on `feat/cuda-backend` |

## Model

```
unsloth/Qwen3-0.6B-GGUF  ->  Qwen3-0.6B-IQ4_XS.gguf
size    367,804,096 bytes
sha256  dacc1fe1dc6f4799f366ac3385299f71c7e02c58b8702448a174f14d91b1c64d
```

Fetched with the new `fetch` subcommand and hash-verified both by the OS
(`Get-FileHash`) and by the in-tree SHA-256, which agree.

## Result: `verify`, CPU reference against CUDA

```
qwen-sm89-runner verify --prompt "The capital of France is" \
  --ctx 512 --steps 4 --vram-mb 7906
```

```
prefill 0    token 785     argmax 18702   max|diff| 0.000049
prefill 1    token 6722    argmax 315     max|diff| 0.002789
prefill 2    token 315     argmax 279     max|diff| 0.002579
prefill 3    token 9625    argmax 374     max|diff| 0.002626
prefill 4    token 374     argmax 12095   max|diff| 0.004466
decode  0    token 12095   argmax 13      max|diff| 0.002568
decode  1    token 13      argmax 576     max|diff| 0.003278
decode  2    token 576     argmax 6722    max|diff| 0.003037
decode  3    token 6722    argmax 315     max|diff| 0.003804
max abs logit diff : 0.004466 (threshold 0.1)
PASS: argmax identical at every step
```

Exit code 0. The run was repeated with **no model argument at all**, which
resolves the built-in default model; the output was identical line for line.

The continuation is coherent greedy decoding: `The capital of France is` →
`Paris`, then `The capital of ...`, which matches the CPU-only run recorded in
`2026-12-06-real-model-verification.md`.

## Where the 0.004466 comes from

The GPU GEMV, norm, RoPE, attention and SwiGLU kernels were each measured
against the CPU reference in isolation during Tasks 13 and 14:

| operation | worst CPU↔GPU deviation |
|---|---|
| quantised element decode (768 values, 3 types) | bit-identical |
| `add`, `gather_row`, KV cache write | bit-identical |
| softmax | 1.2e-9 |
| silu_mul | 1.5e-8 |
| rmsnorm | 6.0e-8 |
| rmsnorm_heads | 1.8e-7 |
| attention over 512 positions | 2.7e-7 |
| RoPE | 8.1e-6 |

RoPE is the largest single-op deviation because the device uses CUDA
`powf`/`sinf`/`cosf` while the host uses libm. Accumulated over 28 layers and a
growing KV cache, 8.1e-6 per RoPE call is consistent with the 4.5e-3 end-to-end
figure. The argmax never moved.

## Test evidence behind it

- 25 kernel-level GPU tests pass on the card (`cuda_smoke`, `cuda_gemv`,
  `cuda_ops`).
- The end-to-end engine test on the seeded tiny fixture reports
  `max abs logit diff over 6 steps: 0.0000000041909516`.
- The quantized element test decodes each element on its own (one-hot
  activation) and compares to the CPU reference: 768 of 768 bit-identical. The
  CPU dequantiser was itself verified bit-for-bit against upstream ggml in
  Tasks 4 and 5, so the chain to ggml is closed on both sides.

## Model acquisition

The `fetch` behaviour was exercised end to end:

| step | result |
|---|---|
| `fetch` (model absent at the default path) | downloaded 350.7 MiB in 8 s, printed the path, exit 0 |
| `fetch` again | returned in 15 ms, **no transfer** |
| `fetch --sha256 <correct>` | hashed the existing 367 MB file in 0.99 s, no transfer, exit 0 |
| `fetch --sha256 <wrong>` | refused with `sha256 mismatch`, exit 3 |
| `info` with no model argument | resolved the default model, exit 0 |

## Not verified

- **Exit code 5** (`CliError::Verify`) has never been observed end to end; it
  needs a genuine CPU/CUDA disagreement. It is covered by unit tests only.
- The llama.cpp cross-check planned for Task 15 has not been run.
- Only this one model has gone through the CUDA path. The 35B MoE in
  `G:\models\UD-IQ4_XS` is rejected by `ArchConfig` (it accepts `qwen3` dense
  only), is deferred MoE work, and would not fit in 12 GB of VRAM.
- The CPU reference `attention_decode` still panics on a short KV buffer; the
  CUDA path returns `KernelError::BadSize` instead.
- `KvDType::F32` attention is unimplemented on CUDA, which is consistent with
  slice 1 being f16-only.
