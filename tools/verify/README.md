# Verification tools

Optional developer scripts. They are not part of the Cargo workspace, they are
not needed to build or run the engine, and they add no Rust dependencies.

They exist so that a claim about the engine can be re-checked by someone else
on a real model instead of being taken on trust.

## tokenizer_diff.py

Encodes a fixed set of edge cases plus 200 seeded random strings with both this
repository's tokenizer and Hugging Face's `tokenizers` library, and reports any
disagreement.

Requires the `tokenizers` wheel (set `TOKENIZERS_PATH` if it is not installed
into the default location) and the official `tokenizer.json` for the model.

```bash
python3 tools/verify/tokenizer_diff.py \
  target/release/qwen-sm89-runner \
  /path/to/model.gguf \
  /path/to/tokenizer.json
```

## np_forward_ref.py

An independent Qwen3 forward pass in NumPy. It parses the GGUF itself,
dequantises IQ4_XS and Q6_K from the raw block layout, and runs the transformer
one position at a time with an f16 KV cache. Nothing is shared with the Rust
crates.

```bash
# 1. dump this engine's logits for a prompt
target/release/qwen-sm89-runner logits /path/to/model.gguf \
  --prompt "The capital of France is" --ctx 64 --out /tmp/rust-logits.bin

# 2. pick the ids to compare: the engine's top 12 plus a spread
python3 - <<'PY'
import numpy as np
v = np.fromfile('/tmp/rust-logits.bin', dtype='<f4')
ids = [int(i) for i in np.argsort(-v)[:12]] + [100, 5000, 50000, 100000, 151643]
open('/tmp/sample-ids.txt', 'w').write(' '.join(map(str, ids)))
PY

# 3. run the reference on the same prompt ids and sampled ids
python3 tools/verify/np_forward_ref.py /path/to/model.gguf \
  "785 6722 315 9625 374" "$(cat /tmp/sample-ids.txt)"
```

The script prints one JSON object of logit values; compare it against the
dumped file. Expect agreement to a few thousandths in absolute terms, which is
float32 accumulation-order noise, and an identical top token.

`PROMPT_IDS` are the token ids of the prompt, which
`qwen-sm89-runner tokenize` prints.
