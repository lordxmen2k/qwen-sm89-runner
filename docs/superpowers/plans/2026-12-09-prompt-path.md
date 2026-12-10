# A prompt path that reads a prompt faster

Written 2026-12-09. Where the time of a prompt goes, what the first slice of a
prompt path bought, and the two levers that are left.

## What was measured

A token of the 35B costs 32.19 ms in the steady state (2500 tokens, window
65536, budget 9913 MiB, every sequence recorded). The profile now prints how
many bytes come back from the card as well as how long they took:

| | per token |
|---|---|
| upload | 2.15 ms, 2.3 MiB |
| download | 17.12 ms, **1.9 MiB** |
| sync | 2.89 ms |
| host | 10.03 ms |

1.9 MiB in 17.12 ms is not bandwidth -- at 10 GB/s it would take 0.2 ms. The
copies are blocking, so the time they report is the GPU finishing the work that
was queued before them. The download column is where the GPU time of a token
shows up, not a cost of copying.

## The first slice: a prompt path

`Qwen4ExpEngine::forward_prompt(tokens, start)` reads a whole prompt one token
at a time and brings back the logits of the last token alone. Everything else is
the work `forward` does for each token, so the answers are the same:
`a_prompt_gives_the_logits_of_its_last_token` holds max |delta| at 0 over
248,320 logits, and refuses a prompt of no tokens and a prompt that runs past
the window.

What it is worth, 256 tokens read twice through each path:

| round | decode path | prompt path | difference |
|---|---|---|---|
| 1 (cold) | 10.95 s, 23.4 t/s | 7.14 s, 35.9 t/s | 34.8% |
| 2 (warm) | 7.21 s, 35.5 t/s | 7.06 s, 36.2 t/s | 2.0% |

Warm, the prompt path saves 0.6 ms a token. The wait for the device is not
saved by leaving it out -- the work still has to be done, it is only done once
at the end instead of once a token. The round 1 difference is the page cache,
not the path.

So the prompt path is a correct API and a small win. It is not the answer to the
13 to 28 times gap against llama.cpp.

## What the gap needs

llama.cpp reads a prompt at 415 to 863 tokens a second because it computes a
whole batch of tokens against each weight at once: the weights are read once for
the batch instead of once a token. Nothing in this engine does that yet. A
prompt of B tokens here costs B times what one token costs, minus the 0.6 ms a
token the prompt path saves.

Two levers are left, and they are not the same size.

### Batched kernels

Every weight-reading kernel grows a batch dimension: `gemv` becomes a gemm over
`batch` vectors, the gather of the experts becomes a gather over `batch * used`
rows, and the elementwise kernels take `batch` rows. The recurrent part of the
gated delta net stays a loop over tokens. The weight reads then amortize across
the batch, which is where the 13 to 28 times lives.

This is prompt-only work. Decode reads one token at a time and gains nothing
from it.

### The attention round trip

The sparse attention keeps its keys and values on the host and brings the
indexer scores back to the host, so a token is cut into pieces by blocking
copies. That is the 17 ms column above: 1.9 MiB is small, and the time is the
GPU being drained ten times a token. Keeping the keys, the values and the
selection on the device would remove those copies.

This is not measured yet -- the profile cannot tell a copy that waits for the
GPU from a copy that stalls the pipeline. It is the hypothesis the 1.9 MiB
against 17.12 ms suggests, and it would help decode as well as prompts.

## What to do next

Measure before building either one:

1. Time the kernels. The backend counts launches; it does not time them. CUDA
   events around each launch would say how much of the 19 ms of GPU time is the
   weight reads and how much is the small kernels around them.
2. Time one token with the attention copies made asynchronous, which needs no
   change to the maths, to see how much of the 17 ms is the stall.

Then choose. If the stall is most of the 17 ms, the attention is the first
work; if the weight reads are, the batched kernels are.
