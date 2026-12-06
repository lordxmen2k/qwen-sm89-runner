# Real-model verification, 2026-12-06

The engine had only been exercised against synthetic GGUFs written by a test
generator. This note records the first run against a real published model.

## Model

| | |
|---|---|
| file | `Qwen3-0.6B-IQ4_XS.gguf` from `unsloth/Qwen3-0.6B-GGUF` |
| size | 367,804,096 bytes |
| sha256 | `dacc1fe1dc6f4799f366ac3385299f71c7e02c58b8702448a174f14d91b1c64d` (matches the Hugging Face LFS object id) |
| quant | IQ4_XS for the 196 projection tensors, Q6_K for `token_embd.weight`, F32 for the 113 norm tensors |

IQ4_XS was chosen deliberately: it is the quantisation of the user's own
32 GB model, so the same dequantisation path is exercised.

## What passed

**GGUF parsing and architecture detection.** `info` reports 28 layers,
embedding 1024, FFN 3072, 16 query heads over 8 KV heads, head dim 128/128,
RoPE dims 128, **RoPE theta 1000000**, RMS epsilon 1e-6, vocabulary 151936,
QK norm present, tied output, 310 tensors. The RoPE base is the value the
Task 10 fix was written for; a model that omitted the key would have printed
10000.

**Planner.** `plan --ctx 512 --vram-mb 7906` reports weights 345.09 MiB, KV
56.00 MiB, activations 2.90 MiB, CUDA context 512.00 MiB, reserve 395.30 MiB,
total 1311.29 MiB, fits, with a maximum context of 60806 at that budget.

**Generation, greedy.** Prompt `The capital of France is`, 32 tokens:

> Paris. The capital of the United States is Washington, D.C. The capital of
> the United Kingdom is London. The capital of the United States is also
> Washington

**Chat mode.** With the ChatML template the model opens a `<think>` block and
reasons about the question, which is the expected Qwen3 behaviour.

**Determinism.** Two identical greedy runs produced byte-identical output.

**Sampling.** `--temperature 0.8 --top-k 40 --top-p 0.95 --seed 7` produced a
different but coherent continuation, so the sampling path is live.

**Longer context.** A 25-token prompt at `--ctx 512` produced a coherent
continuation, exercising attention over more positions than the unit tests do.

**Tokenizer, against the reference implementation.** 231 inputs (hand-written
edge cases plus 200 seeded random strings over ASCII, whitespace, Latin, CJK,
Cyrillic, Thai and emoji) were encoded by both this crate and Hugging Face
`tokenizers` 0.23.3 reading the official `tokenizer.json`. **Zero
disagreements.**

**Forward pass, against an independent implementation.** `tools/verify/np_forward_ref.py`
parses the GGUF itself, dequantises IQ4_XS and Q6_K from the block layout and
runs the transformer in NumPy with an f16 KV cache. Over 17 sampled logits
(the engine's top 12 plus five spread across the vocabulary):

| | |
|---|---|
| worst absolute difference | 0.00183 |
| worst relative difference | 0.00104 |
| top token | 12095 in both |
| ranking over the sampled ids | identical |

The residual is what float32 accumulation-order differences produce: the Rust
engine sums a row sequentially, NumPy uses BLAS.

## A correction worth recording

The first independent tokenizer I wrote disagreed with the crate on three
whitespace-heavy inputs. The crate was right and my reference was wrong: it
mis-handled the `\s+(?!\S)` alternative, which must leave the final whitespace
character behind when the run is followed by a non-space. Hugging Face's own
tokenizer confirms the crate's behaviour. The lesson is that a hand-written
reference is only as good as its author; where an authoritative implementation
was obtainable (the `tokenizers` wheel, via a PyPI mirror) it was used instead.

## Not covered

- **The CUDA path.** Tasks 12 through 16 remain unexecuted; this run is the CPU
  reference backend only.
- **Q4_K.** This model does not use it. Q4_K dequantisation is covered by the
  bit-exact comparison against upstream ggml, not by this run.
- **Performance.** Roughly 0.3 to 0.6 tokens per second on two CPU cores with
  the naive single-threaded reference GEMV. This is a correctness harness, not a
  speed measurement.
- **Split shards.** The user's model is 32 GB across two files; this model is a
  single file, so shard assembly is still only covered by the unit tests.
