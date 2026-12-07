# The speed of the CPU reference backend

Written 2026-12-06. Why a calibration of the CPU reference backend read about
twenty times slower than the number recorded for the same backend, and what the
measurement says.

## The question

The tuner of Barracuda measured this on the real model:

```
cpu reference ctx 512: 0.07 tok/s over 16 calibration tokens in 302.5 s
```

The bench note of the same day records `1.46 tok/s` for the same backend, the
same model and the same kind of work. One of the two numbers is wrong, or the
two were taken under different conditions, and a product that reports a
measurement it did not take is not acceptable — so the conditions were found
out rather than guessed.

## Environment

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 4070 SUPER, sm_89, 12282 MiB |
| Driver | 610.60 |
| Toolchain | `stable-x86_64-pc-windows-msvc` |
| Model | `G:\models\Qwen3-0.6B-IQ4_XS.gguf`, 367,804,096 bytes |

## What was different

The calibration was taken by `target\debug\barracuda.exe` — a debug build. The
bench note states its profile: "release profile". The debug profile of this
workspace turns off optimisation for the whole dequantise-and-multiply path of
the CPU reference backend, which is the whole of its work.

## The measurement

The same backend, the same model and the same shape of work, in a release
build of the runner:

```
qwen-sm89-runner bench --backend cpu --ctx 2048 --decode-tokens 64 --prompt "Hello"
```

```
backend       : cpu
load          :   0.166 s
prefill       :      1 tokens in   0.679 s (   1.47 tok/s)
decode        :     64 tokens in  44.180 s (   1.45 tok/s,  690.31 ms/token)
device bytes  :   0.0 MiB (the cpu reference backend holds its buffers in host memory)
```

`1.45 tok/s` against the recorded `1.46 tok/s`: the backend did not get slower.
The `0.07 tok/s` was a debug build measuring a release number's work.

## What this means for the product

- There is no regression in the CPU reference backend.
- A measurement taken by a debug build says nothing about the speed of the
  product. The trace of a calibration now names the profile it was taken in, so
  a slow number can never be read as a slow backend.
- On this machine the tuner does not measure a CPU candidate when a CUDA
  candidate was measured, and it records that it did not. The CPU number above
  was taken with the runner's own bench, which is not the product's tuner.

## What was not done

The CPU reference backend runs on one thread: during the calibration exactly
one core was busy while the machine was 3% loaded. `rayon` is a declared
workspace dependency and no code in the workspace uses it. Parallelising the
GEMV of the CPU reference backend is a real opportunity and it was not taken
here: this note records what the measurement says, and nothing was changed in
the backend.

The CPU reference backend is the oracle of the product — it is what the CUDA
backend is checked against — so its speed is not a product requirement. Its
correctness is.
