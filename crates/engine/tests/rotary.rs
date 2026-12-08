//! A dense model of an architecture that uses each rotary convention, checked
//! against a reference written from the arithmetic.
//!
//! The reference shares no code with the engine: it reads the same weights out
//! of the same file and computes the forward pass with plain loops, with its
//! own KV cache per layer. A build that rotates the wrong pairs, forgets the
//! scale a model asks for, or reads the wrong head produces different logits
//! and this test says so.
//!
//! The fixture is built here, with weights of order one, because a model whose
//! attention scores are all but equal cannot tell the two conventions apart:
//! the rotation of a pair cancels in the dot product of a query and a key
//! rotated by the same angle, so a weak model hides a wrong pairing.

use std::fs;
use std::path::{Path, PathBuf};

use engine::{sample_greedy, Engine};
use gguf::{GgufModel, Value};
use half::f16;
use kernels::CpuRefBackend;
use model::{validate, ArchConfig};
use tempfile::tempdir;
use testutil::{gguf_bytes_with_data, TensorSpec};

/// Which pairs of a head the reference rotates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Convention {
    /// Consecutive pairs.
    Normal,
    /// Pairs half the rotary width apart.
    NeoX,
}

/// The shape of the fixture: two blocks, hidden 8, two query heads of 8, one
/// key-value head of 8, a feed-forward of 8, a vocabulary of 4.
const HIDDEN: u64 = 8;
const HEAD_DIM: u64 = 8;
const Q_HEADS: u64 = 2;
const KV_HEADS: u64 = 1;
const FFN: u64 = 8;
const VOCAB: u64 = 4;
const BLOCKS: u64 = 2;

/// A tensor of the fixture, filled with values of order one.
fn spec(name: &str, dims: &[u64], seed: u64) -> TensorSpec {
    let count: u64 = dims.iter().product();
    let mut state = seed | 1;
    let mut data = Vec::with_capacity((count * 4) as usize);
    for _ in 0..count {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let unit = ((state >> 11) as f32) / ((1u64 << 53) as f32);
        data.extend_from_slice(&((unit * 2.0 - 1.0) * 0.8).to_le_bytes());
    }
    TensorSpec {
        name: name.to_owned(),
        dims: dims.to_vec(),
        ty: 0,
        data,
    }
}

/// A dense model of `arch`, with the extra metadata keys it is given.
fn fixture(arch: &str, extra: &[(&str, Value)]) -> Vec<u8> {
    let key = |suffix: &str| -> String { format!("{arch}.{suffix}") };
    let mut kv: Vec<(String, Value)> = vec![
        (
            "general.architecture".to_owned(),
            Value::String(arch.to_owned()),
        ),
        ("general.alignment".to_owned(), Value::U32(32)),
        (key("block_count"), Value::U32(BLOCKS as u32)),
        (key("embedding_length"), Value::U32(HIDDEN as u32)),
        (key("feed_forward_length"), Value::U32(FFN as u32)),
        (key("attention.head_count"), Value::U32(Q_HEADS as u32)),
        (
            key("attention.head_count_kv"),
            Value::U32(KV_HEADS as u32),
        ),
        (key("attention.key_length"), Value::U32(HEAD_DIM as u32)),
        (key("attention.value_length"), Value::U32(HEAD_DIM as u32)),
        (key("rope.dimension_count"), Value::U32(HEAD_DIM as u32)),
        (
            key("attention.layer_norm_rms_epsilon"),
            Value::F32(1e-6),
        ),
    ];
    for (name, value) in extra {
        kv.push(((*name).to_owned(), value.clone()));
    }

    let q_dim = Q_HEADS * HEAD_DIM;
    let kv_dim = KV_HEADS * HEAD_DIM;
    let mut specs = vec![spec("token_embd.weight", &[HIDDEN, VOCAB], 101)];
    for i in 0..BLOCKS {
        let seed = 1000 + i * 100;
        specs.push(spec(&format!("blk.{i}.attn_norm.weight"), &[HIDDEN], seed + 1));
        specs.push(spec(
            &format!("blk.{i}.attn_q.weight"),
            &[HIDDEN, q_dim],
            seed + 2,
        ));
        specs.push(spec(
            &format!("blk.{i}.attn_k.weight"),
            &[HIDDEN, kv_dim],
            seed + 3,
        ));
        specs.push(spec(
            &format!("blk.{i}.attn_v.weight"),
            &[HIDDEN, kv_dim],
            seed + 4,
        ));
        specs.push(spec(
            &format!("blk.{i}.attn_q_norm.weight"),
            &[HEAD_DIM],
            seed + 5,
        ));
        specs.push(spec(
            &format!("blk.{i}.attn_k_norm.weight"),
            &[HEAD_DIM],
            seed + 6,
        ));
        specs.push(spec(
            &format!("blk.{i}.attn_output.weight"),
            &[q_dim, HIDDEN],
            seed + 7,
        ));
        specs.push(spec(&format!("blk.{i}.ffn_norm.weight"), &[HIDDEN], seed + 8));
        specs.push(spec(
            &format!("blk.{i}.ffn_gate.weight"),
            &[HIDDEN, FFN],
            seed + 9,
        ));
        specs.push(spec(
            &format!("blk.{i}.ffn_up.weight"),
            &[HIDDEN, FFN],
            seed + 10,
        ));
        specs.push(spec(
            &format!("blk.{i}.ffn_down.weight"),
            &[FFN, HIDDEN],
            seed + 11,
        ));
    }
    specs.push(spec("output_norm.weight", &[HIDDEN], 201));
    specs.push(spec("output.weight", &[HIDDEN, VOCAB], 202));

    let kv_ref: Vec<(&str, Value)> = kv.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    gguf_bytes_with_data(&kv_ref, &specs, 32)
}

fn write(bytes: Vec<u8>) -> (tempfile::TempDir, PathBuf) {
    let dir = tempdir().unwrap();
    let path = dir.path().join("dense.gguf");
    fs::write(&path, bytes).unwrap();
    (dir, path)
}

fn tensor(model: &GgufModel, name: &str) -> Vec<f32> {
    let t = model
        .tensor(name)
        .unwrap()
        .unwrap_or_else(|| panic!("the fixture has no tensor {name}"));
    t.data
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    (0..rows)
        .map(|r| (0..cols).map(|c| w[r * cols + c] * x[c]).sum::<f32>())
        .collect()
}

fn rmsnorm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let mean = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (mean + eps).sqrt();
    x.iter()
        .zip(weight.iter())
        .map(|(v, w)| v * inv * w)
        .collect()
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

/// The rotation of ggml, written out again.
#[allow(clippy::too_many_arguments)]
fn rope(
    x: &mut [f32],
    convention: Convention,
    heads: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    base: f32,
    freq_scale: f32,
    mscale: f32,
) {
    let pairs = rope_dim / 2;
    for h in 0..heads {
        let head = h * head_dim;
        for j in 0..pairs {
            let (a_at, b_at) = match convention {
                Convention::Normal => (head + 2 * j, head + 2 * j + 1),
                Convention::NeoX => (head + j, head + j + pairs),
            };
            let theta = pos as f32 * base.powf(-((2 * j) as f32) / rope_dim as f32) * freq_scale;
            let (s, c) = (theta.sin() * mscale, theta.cos() * mscale);
            let a = x[a_at];
            let b = x[b_at];
            x[a_at] = a * c - b * s;
            x[b_at] = a * s + b * c;
        }
    }
}

/// The whole forward pass, in plain loops, with one KV cache per layer.
#[allow(clippy::too_many_arguments)]
fn reference(
    path: &Path,
    arch: &str,
    convention: Convention,
    freq_scale: f32,
    mscale: f32,
    token: u32,
    pos: usize,
    cache: &mut Vec<Vec<(Vec<f32>, Vec<f32>)>>,
) -> Vec<f32> {
    let model = GgufModel::open(path).unwrap();
    let md = model.metadata();
    let hidden = md.u32(&format!("{arch}.embedding_length")).unwrap() as usize;
    let blocks = md.u32(&format!("{arch}.block_count")).unwrap() as usize;
    let q_heads = md.u32(&format!("{arch}.attention.head_count")).unwrap() as usize;
    let kv_heads = md
        .u32(&format!("{arch}.attention.head_count_kv"))
        .unwrap() as usize;
    let head_dim = md.u32(&format!("{arch}.attention.key_length")).unwrap() as usize;
    let rope_dim = md.u32(&format!("{arch}.rope.dimension_count")).unwrap() as usize;
    let eps = md
        .f32(&format!("{arch}.attention.layer_norm_rms_epsilon"))
        .unwrap();
    let theta = md.f32_or(&format!("{arch}.rope.freq_base"), 10_000.0);
    let ffn = md.u32(&format!("{arch}.feed_forward_length")).unwrap() as usize;
    let vocab = model
        .tensor("output.weight")
        .unwrap()
        .expect("the fixture has an output matrix")
        .info
        .dims[1] as usize;

    let q_dim = q_heads * head_dim;
    let kv_dim = kv_heads * head_dim;

    let emb = tensor(&model, "token_embd.weight");
    let mut x: Vec<f32> = emb[token as usize * hidden..(token as usize + 1) * hidden].to_vec();

    while cache.len() < blocks {
        cache.push(Vec::new());
    }

    for (i, layer_cache) in cache.iter_mut().enumerate().take(blocks) {
        let xb = rmsnorm(&x, &tensor(&model, &format!("blk.{i}.attn_norm.weight")), eps);

        let mut q = matvec(
            &tensor(&model, &format!("blk.{i}.attn_q.weight")),
            q_dim,
            hidden,
            &xb,
        );
        let mut k = matvec(
            &tensor(&model, &format!("blk.{i}.attn_k.weight")),
            kv_dim,
            hidden,
            &xb,
        );
        let v = matvec(
            &tensor(&model, &format!("blk.{i}.attn_v.weight")),
            kv_dim,
            hidden,
            &xb,
        );

        let q_norm = tensor(&model, &format!("blk.{i}.attn_q_norm.weight"));
        let k_norm = tensor(&model, &format!("blk.{i}.attn_k_norm.weight"));
        for h in 0..q_heads {
            let off = h * head_dim;
            let normed = rmsnorm(&q[off..off + head_dim], &q_norm, eps);
            q[off..off + head_dim].copy_from_slice(&normed);
        }
        for h in 0..kv_heads {
            let off = h * head_dim;
            let normed = rmsnorm(&k[off..off + head_dim], &k_norm, eps);
            k[off..off + head_dim].copy_from_slice(&normed);
        }

        rope(
            &mut q,
            convention,
            q_heads,
            head_dim,
            rope_dim,
            pos,
            theta,
            freq_scale,
            mscale,
        );
        rope(
            &mut k,
            convention,
            kv_heads,
            head_dim,
            rope_dim,
            pos,
            theta,
            freq_scale,
            mscale,
        );

        // The engine keeps the cache in f16, so the reference does too.
        let k: Vec<f32> = k.iter().map(|v| f16::from_f32(*v).to_f32()).collect();
        let v: Vec<f32> = v.iter().map(|v| f16::from_f32(*v).to_f32()).collect();
        while layer_cache.len() <= pos {
            layer_cache.push((Vec::new(), Vec::new()));
        }
        layer_cache[pos] = (k, v);

        let group = q_heads / kv_heads;
        let mut attn = vec![0.0f32; q_dim];
        for h in 0..q_heads {
            let kv_h = h / group;
            let mut scores = Vec::with_capacity(pos + 1);
            for (keys, _) in layer_cache.iter().take(pos + 1) {
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q[h * head_dim + d] * keys[kv_h * head_dim + d];
                }
                scores.push(dot / (head_dim as f32).sqrt());
            }
            let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f32 = exps.iter().sum();
            for d in 0..head_dim {
                let mut acc = 0.0f32;
                for t in 0..=pos {
                    acc += exps[t] / sum * layer_cache[t].1[kv_h * head_dim + d];
                }
                attn[h * head_dim + d] = acc;
            }
        }

        let proj = matvec(
            &tensor(&model, &format!("blk.{i}.attn_output.weight")),
            hidden,
            q_dim,
            &attn,
        );
        for (x, p) in x.iter_mut().zip(proj.iter()) {
            *x += p;
        }

        let xb = rmsnorm(&x, &tensor(&model, &format!("blk.{i}.ffn_norm.weight")), eps);
        let gate = matvec(
            &tensor(&model, &format!("blk.{i}.ffn_gate.weight")),
            ffn,
            hidden,
            &xb,
        );
        let up = matvec(
            &tensor(&model, &format!("blk.{i}.ffn_up.weight")),
            ffn,
            hidden,
            &xb,
        );
        let hidden_state: Vec<f32> = gate
            .iter()
            .zip(up.iter())
            .map(|(g, u)| silu(*g) * u)
            .collect();
        let down = matvec(
            &tensor(&model, &format!("blk.{i}.ffn_down.weight")),
            hidden,
            ffn,
            &hidden_state,
        );
        for (x, d) in x.iter_mut().zip(down.iter()) {
            *x += d;
        }
    }

    let xb = rmsnorm(&x, &tensor(&model, "output_norm.weight"), eps);
    matvec(&tensor(&model, "output.weight"), vocab, hidden, &xb)
}

fn engine_for(path: &Path, ctx: usize) -> Engine<CpuRefBackend> {
    let model = GgufModel::open(path).unwrap();
    let cfg = ArchConfig::from_metadata(model.metadata(), &model).unwrap();
    let map = validate(&model, &cfg).unwrap();
    Engine::new(CpuRefBackend::new(), &model, &cfg, &map, ctx).unwrap()
}

/// Runs a model against the reference at every position of a short decode.
fn check(
    arch: &str,
    extra: &[(&str, Value)],
    convention: Convention,
    freq_scale: f32,
    mscale: f32,
) -> Vec<f32> {
    let (_dir, path) = write(fixture(arch, extra));
    let mut engine = engine_for(&path, 16);
    let mut cache = Vec::new();

    let mut token = 1u32;
    let mut last = Vec::new();
    for pos in 0..6 {
        let expected = reference(
            &path,
            arch,
            convention,
            freq_scale,
            mscale,
            token,
            pos,
            &mut cache,
        );
        let got = engine.forward(token, pos).unwrap();
        assert_eq!(got.len(), expected.len(), "{arch}: logit count");
        for (index, (a, b)) in got.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "{arch} position {pos} logit {index}: the engine gave {a} and the reference {b}"
            );
        }
        token = sample_greedy(&expected);
        last = expected;
    }
    last
}

/// The convention this build has always run: a qwen3 model pairs the elements
/// half the rotary width apart.
#[test]
fn a_neox_model_matches_the_reference_at_every_position() {
    check("qwen3", &[], Convention::NeoX, 1.0, 1.0);
}

/// A model of an architecture that rotates consecutive pairs is rotated that
/// way.
#[test]
fn a_normal_model_matches_the_reference_at_every_position() {
    check("llama", &[], Convention::Normal, 1.0, 1.0);
}

/// The two conventions are not interchangeable: the same model, over the same
/// tokens, rotated the other way gives different logits, so the two tests
/// above have teeth.
#[test]
fn the_two_conventions_do_not_agree_on_the_same_model() {
    let (_dir, path) = write(fixture("llama", &[]));
    let tokens = [1u32, 2, 3, 1];

    let run = |convention: Convention| {
        let mut cache = Vec::new();
        let mut last = Vec::new();
        for (pos, token) in tokens.iter().enumerate() {
            last = reference(&path, "llama", convention, 1.0, 1.0, *token, pos, &mut cache);
        }
        last
    };
    let normal = run(Convention::Normal);
    let neox = run(Convention::NeoX);
    assert!(
        normal
            .iter()
            .zip(neox.iter())
            .any(|(a, b)| (a - b).abs() > 1e-4),
        "the reference must tell the two conventions apart on this fixture"
    );

    // And the engine follows the convention of the architecture, not the other
    // one.
    let mut engine = engine_for(&path, 16);
    let mut got = Vec::new();
    for (pos, token) in tokens.iter().enumerate() {
        got = engine.forward(*token, pos).unwrap();
    }
    for (index, (a, b)) in got.iter().zip(normal.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-4,
            "logit {index}: the engine gave {a} and the reference {b}"
        );
    }
    assert!(
        got.iter()
            .zip(neox.iter())
            .any(|(a, b)| (a - b).abs() > 1e-4),
        "the engine followed the wrong convention"
    );
}

/// A model that stretches its context scales every rotary angle: a factor of
/// two in the file is a frequency scale of one half.
#[test]
fn a_model_that_scales_linearly_matches_the_reference() {
    check(
        "llama",
        &[("llama.rope.scaling.factor", Value::F32(2.0))],
        Convention::Normal,
        0.5,
        1.0,
    );
}

/// The attention factor scales the sine and cosine of every pair.
#[test]
fn a_model_that_scales_the_magnitude_matches_the_reference() {
    check(
        "llama",
        &[("llama.rope.scaling.attn_factor", Value::F32(1.25))],
        Convention::Normal,
        1.0,
        1.25,
    );
}

/// Both scales at once, on the other convention.
#[test]
fn a_neox_model_with_both_scales_matches_the_reference() {
    check(
        "qwen3",
        &[
            ("qwen3.rope.scaling.type", Value::String("linear".into())),
            ("qwen3.rope.scaling.factor", Value::F32(4.0)),
            ("qwen3.rope.scaling.attn_factor", Value::F32(0.75)),
        ],
        Convention::NeoX,
        0.25,
        0.75,
    );
}

/// The scales are not decoration: a model that asks for no scaling and a model
/// that asks for some give different logits.
#[test]
fn a_scale_changes_the_logits() {
    let plain = check("llama", &[], Convention::Normal, 1.0, 1.0);
    let scaled = check(
        "llama",
        &[("llama.rope.scaling.factor", Value::F32(2.0))],
        Convention::Normal,
        0.5,
        1.0,
    );
    assert!(
        plain
            .iter()
            .zip(scaled.iter())
            .any(|(a, b)| (a - b).abs() > 1e-4),
        "the frequency scale must change the logits"
    );
}

/// The same model on the card: the device has to rotate the same pairs by the
/// same angles as the host.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn both_conventions_on_the_card_match_the_host() {
    use kernels::CudaBackend;

    for arch in ["qwen3", "llama"] {
        let (_dir, path) = write(fixture(arch, &[]));
        let model = GgufModel::open(&path).unwrap();
        let cfg = ArchConfig::from_metadata(model.metadata(), &model).unwrap();
        let map = validate(&model, &cfg).unwrap();

        let mut cpu = Engine::new(CpuRefBackend::new(), &model, &cfg, &map, 16).unwrap();
        let mut gpu = Engine::new(CudaBackend::new().unwrap(), &model, &cfg, &map, 16).unwrap();

        let mut token = 1u32;
        let mut worst = 0.0f32;
        for pos in 0..4 {
            let expected = cpu.forward(token, pos).unwrap();
            let got = gpu.forward(token, pos).unwrap();
            for (a, b) in expected.iter().zip(got.iter()) {
                worst = worst.max((a - b).abs());
            }
            assert_eq!(
                sample_greedy(&expected),
                sample_greedy(&got),
                "{arch}: the card chose a different token at position {pos}"
            );
            token = sample_greedy(&expected);
        }
        assert!(worst < 1e-2, "{arch}: the logits drifted by {worst}");
    }
}
