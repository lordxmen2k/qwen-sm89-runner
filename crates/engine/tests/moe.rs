//! A mixture-of-experts model, checked against a reference written straight
//! from the arithmetic.
//!
//! The reference below does not share a line of code with the engine: it reads
//! the same weights out of the same file and computes the forward pass with
//! plain loops. If the engine routes a token to the wrong experts, weights them
//! wrongly, forgets the shared expert or mislays an expert's rows, the logits
//! differ and this test says so.

use std::fs;
use std::path::{Path, PathBuf};

use engine::{sample_greedy, Engine, EngineError};
use gguf::GgufModel;
use half::f16;
use kernels::CpuRefBackend;
use model::{validate, ArchConfig};
use quant::GgmlType;
use tempfile::tempdir;
use testutil::{
    moe_fixture_seeded, moe_fixture_seeded_with_dominant_experts,
    moe_fixture_seeded_with_quantised_down_experts, moe_fixture_seeded_without_shared_expert,
    MOE_EXPERTS_USED, MOE_EXPERT_FFN, MOE_HIDDEN, MOE_VOCAB,
};

fn write(bytes: Vec<u8>) -> (tempfile::TempDir, PathBuf) {
    let dir = tempdir().unwrap();
    let path = dir.path().join("moe.gguf");
    fs::write(&path, bytes).unwrap();
    (dir, path)
}

/// The weights of a model, by tensor name, as f32 values in file order.
struct Weights {
    model: GgufModel,
}

impl Weights {
    /// The values of a tensor, whatever type the file holds it in.
    ///
    /// A model of one quantisation and a model of several are read the same
    /// way here, so the reference below does not change with the fixture.
    fn tensor(&self, name: &str) -> Vec<f32> {
        let t = self
            .model
            .tensor(name)
            .unwrap()
            .unwrap_or_else(|| panic!("the fixture has no tensor {name}"));
        let count: usize = t.info.dims.iter().map(|d| *d as usize).product();
        let ty = GgmlType::from_id(t.info.ggml_type).expect("a type this build decodes");
        let mut out = vec![0.0f32; count];
        quant::dequantize(ty, t.data, &mut out).expect("the tensor decodes");
        out
    }

    fn dims(&self, name: &str) -> Vec<usize> {
        self.model
            .tensor(name)
            .unwrap()
            .unwrap_or_else(|| panic!("the fixture has no tensor {name}"))
            .info
            .dims
            .iter()
            .map(|d| *d as usize)
            .collect()
    }
}

/// `y[r] = sum_c w[r * cols + c] * x[c]`, with `w` laid out row-major.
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

/// The softmax over every expert, the top `used` of them, and the weights the
/// routing gives them -- llama.cpp's contract, written out again.
fn route(scores: &[f32], used: usize, scale: f32) -> Vec<(usize, f32)> {
    let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
    let total: f32 = exps.iter().sum();
    let probabilities: Vec<f32> = exps.iter().map(|e| e / total).collect();

    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|a, b| {
        probabilities[*b]
            .partial_cmp(&probabilities[*a])
            .unwrap()
            .then(a.cmp(b))
    });
    order.truncate(used);
    let sum: f32 = order.iter().map(|e| probabilities[*e]).sum();
    let divisor = sum.max(6.103_515_6e-5);
    order
        .into_iter()
        .map(|e| (e, probabilities[e] / divisor * scale))
        .collect()
}

fn rope_neox(x: &mut [f32], heads: usize, head_dim: usize, rope_dim: usize, pos: usize, base: f32) {
    let half = rope_dim / 2;
    for h in 0..heads {
        let off = h * head_dim;
        for i in 0..half {
            let freq = 1.0 / base.powf((2 * i) as f32 / rope_dim as f32);
            let angle = pos as f32 * freq;
            let (s, c) = angle.sin_cos();
            let a = x[off + i];
            let b = x[off + i + half];
            x[off + i] = a * c - b * s;
            x[off + i + half] = a * s + b * c;
        }
    }
}

/// The whole forward pass, in plain loops, with one KV cache per layer.
fn reference(
    path: &Path,
    token: u32,
    pos: usize,
    cache: &mut Vec<Vec<(Vec<f32>, Vec<f32>)>>,
) -> Vec<f32> {
    let weights = Weights {
        model: GgufModel::open(path).unwrap(),
    };
    let md = weights.model.metadata().clone();
    let arch = "qwen3moe";
    let hidden = md.u32(&format!("{arch}.embedding_length")).unwrap() as usize;
    let blocks = md.u32(&format!("{arch}.block_count")).unwrap() as usize;
    let q_heads = md.u32(&format!("{arch}.attention.head_count")).unwrap() as usize;
    let kv_heads = md.u32(&format!("{arch}.attention.head_count_kv")).unwrap() as usize;
    let head_dim = md.u32(&format!("{arch}.attention.key_length")).unwrap() as usize;
    let rope_dim = md.u32(&format!("{arch}.rope.dimension_count")).unwrap() as usize;
    let eps = md
        .f32(&format!("{arch}.attention.layer_norm_rms_epsilon"))
        .unwrap();
    let theta = md.f32_or(&format!("{arch}.rope.freq_base"), 10_000.0);
    let experts = md.u32(&format!("{arch}.expert_count")).unwrap() as usize;
    let used = md.u32(&format!("{arch}.expert_used_count")).unwrap() as usize;
    let expert_ffn = md
        .u32(&format!("{arch}.expert_feed_forward_length"))
        .unwrap() as usize;
    let scale = md.f32_or(&format!("{arch}.expert_weights_scale"), 1.0);
    let has_shared = md
        .get(&format!("{arch}.expert_shared_feed_forward_length"))
        .is_some();

    let q_dim = q_heads * head_dim;
    let kv_dim = kv_heads * head_dim;

    let emb = weights.tensor("token_embd.weight");
    let mut x: Vec<f32> = emb[token as usize * hidden..(token as usize + 1) * hidden].to_vec();

    while cache.len() < blocks {
        cache.push(Vec::new());
    }

    for (i, layer_cache) in cache.iter_mut().enumerate().take(blocks) {
        let xb = rmsnorm(
            &x,
            &weights.tensor(&format!("blk.{i}.attn_norm.weight")),
            eps,
        );

        let mut q = matvec(
            &weights.tensor(&format!("blk.{i}.attn_q.weight")),
            q_dim,
            hidden,
            &xb,
        );
        let mut k = matvec(
            &weights.tensor(&format!("blk.{i}.attn_k.weight")),
            kv_dim,
            hidden,
            &xb,
        );
        let v = matvec(
            &weights.tensor(&format!("blk.{i}.attn_v.weight")),
            kv_dim,
            hidden,
            &xb,
        );

        let q_norm = weights.tensor(&format!("blk.{i}.attn_q_norm.weight"));
        let k_norm = weights.tensor(&format!("blk.{i}.attn_k_norm.weight"));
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

        rope_neox(&mut q, q_heads, head_dim, rope_dim, pos, theta);
        rope_neox(&mut k, kv_heads, head_dim, rope_dim, pos, theta);

        // The engine keeps the cache in f16, so the reference does too.
        let k: Vec<f32> = k.iter().map(|v| f16::from_f32(*v).to_f32()).collect();
        let v: Vec<f32> = v.iter().map(|v| f16::from_f32(*v).to_f32()).collect();
        // One cache per layer: a layer reads its own keys and values, never
        // another layer's.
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
                    let (_, ref values) = layer_cache[t];
                    acc += exps[t] / sum * values[kv_h * head_dim + d];
                }
                attn[h * head_dim + d] = acc;
            }
        }

        let proj = matvec(
            &weights.tensor(&format!("blk.{i}.attn_output.weight")),
            hidden,
            q_dim,
            &attn,
        );
        for (x, p) in x.iter_mut().zip(proj.iter()) {
            *x += p;
        }

        let xb = rmsnorm(
            &x,
            &weights.tensor(&format!("blk.{i}.ffn_norm.weight")),
            eps,
        );

        // The mixture of experts.
        let scores = matvec(
            &weights.tensor(&format!("blk.{i}.ffn_gate_inp.weight")),
            experts,
            hidden,
            &xb,
        );
        let gate_all = weights.tensor(&format!("blk.{i}.ffn_gate_exps.weight"));
        let up_all = weights.tensor(&format!("blk.{i}.ffn_up_exps.weight"));
        let down_all = weights.tensor(&format!("blk.{i}.ffn_down_exps.weight"));
        let per = hidden * expert_ffn;

        let mut moe = vec![0.0f32; hidden];
        for (expert, weight) in route(&scores, used, scale) {
            let gate = matvec(
                &gate_all[expert * per..(expert + 1) * per],
                expert_ffn,
                hidden,
                &xb,
            );
            let up = matvec(
                &up_all[expert * per..(expert + 1) * per],
                expert_ffn,
                hidden,
                &xb,
            );
            let hidden_state: Vec<f32> = gate
                .iter()
                .zip(up.iter())
                .map(|(g, u)| silu(*g) * u)
                .collect();
            let down = matvec(
                &down_all[expert * per..(expert + 1) * per],
                hidden,
                expert_ffn,
                &hidden_state,
            );
            for (m, d) in moe.iter_mut().zip(down.iter()) {
                *m += weight * d;
            }
        }

        if has_shared {
            let gate_input = weights.tensor(&format!("blk.{i}.ffn_gate_inp_shexp.weight"));
            let gate_value: f32 = gate_input
                .iter()
                .zip(xb.iter())
                .map(|(w, v)| w * v)
                .sum::<f32>();
            let shared_gate = 1.0 / (1.0 + (-gate_value).exp());
            let shared_ffn = weights.dims(&format!("blk.{i}.ffn_gate_shexp.weight"))[1];
            let gate = matvec(
                &weights.tensor(&format!("blk.{i}.ffn_gate_shexp.weight")),
                shared_ffn,
                hidden,
                &xb,
            );
            let up = matvec(
                &weights.tensor(&format!("blk.{i}.ffn_up_shexp.weight")),
                shared_ffn,
                hidden,
                &xb,
            );
            let hidden_state: Vec<f32> = gate
                .iter()
                .zip(up.iter())
                .map(|(g, u)| silu(*g) * u)
                .collect();
            let down = matvec(
                &weights.tensor(&format!("blk.{i}.ffn_down_shexp.weight")),
                hidden,
                shared_ffn,
                &hidden_state,
            );
            for (m, d) in moe.iter_mut().zip(down.iter()) {
                *m += shared_gate * d;
            }
        }

        for (x, m) in x.iter_mut().zip(moe.iter()) {
            *x += m;
        }
    }

    let xb = rmsnorm(&x, &weights.tensor("output_norm.weight"), eps);
    matvec(
        &weights.tensor("output.weight"),
        MOE_VOCAB as usize,
        hidden,
        &xb,
    )
}

fn engine_for(path: &Path, ctx: usize) -> Engine<CpuRefBackend> {
    let model = GgufModel::open(path).unwrap();
    let cfg = ArchConfig::from_metadata(model.metadata(), &model).unwrap();
    let map = validate(&model, &cfg).unwrap();
    Engine::new(CpuRefBackend::new(), &model, &cfg, &map, ctx).unwrap()
}

#[test]
fn a_mixture_of_experts_model_matches_the_reference_at_every_position() {
    let (_dir, path) = write(moe_fixture_seeded(7));
    let mut engine = engine_for(&path, 16);
    let mut cache = Vec::new();

    let mut token = 3u32;
    for pos in 0..5 {
        let expected = reference(&path, token, pos, &mut cache);
        let got = engine.forward(token, pos).unwrap();
        assert_eq!(got.len(), expected.len());
        for (index, (a, b)) in got.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-3,
                "position {pos} logit {index}: the engine gave {a} and the reference {b}"
            );
        }
        token = sample_greedy(&expected);
    }
}

/// A model whose three expert tensors are not all of one type.
///
/// A real mixture-of-experts model is quantised this way, and the experts a
/// token uses are gathered into one buffer, so the place each group of experts
/// starts in that buffer has to suit the type of the group that starts there.
/// A build that packs them back to back reads the down projection from an
/// offset that is not a whole number of its blocks.
#[test]
fn a_model_whose_experts_are_of_different_types_matches_the_reference() {
    let (_dir, path) = write(moe_fixture_seeded_with_quantised_down_experts(11));
    let mut engine = engine_for(&path, 16);
    let mut cache = Vec::new();

    let mut token = 3u32;
    for pos in 0..5 {
        let expected = reference(&path, token, pos, &mut cache);
        let got = engine.forward(token, pos).unwrap();
        assert_eq!(got.len(), expected.len());
        for (index, (a, b)) in got.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-3,
                "position {pos} logit {index}: the engine gave {a} and the reference {b}"
            );
        }
        token = sample_greedy(&expected);
    }
}

/// A model whose experts carry the answer.
///
/// Every expert of a layer is multiplied by its own activation: the down
/// projection of the second expert is the second expert's SwiGLU output, never
/// the first's. In the plain fixture the routed experts are a thousandth of
/// the residual stream, so that mistake moves the logits by 2e-6 and an
/// absolute tolerance of 1e-3 cannot see it. Here the experts dominate, and the
/// same mistake moves the logits by more than the tolerance by a wide margin.
#[test]
fn a_model_whose_experts_dominate_matches_the_reference() {
    let (_dir, path) = write(moe_fixture_seeded_with_dominant_experts(7));
    let mut engine = engine_for(&path, 16);
    let mut cache = Vec::new();

    let mut token = 3u32;
    for pos in 0..5 {
        let expected = reference(&path, token, pos, &mut cache);
        let got = engine.forward(token, pos).unwrap();
        assert_eq!(got.len(), expected.len());
        for (index, (a, b)) in got.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-3,
                "position {pos} logit {index}: the engine gave {a} and the reference {b}"
            );
        }
        token = sample_greedy(&expected);
    }
}

#[test]
fn a_model_without_a_shared_expert_matches_the_reference() {
    let (_dir, path) = write(moe_fixture_seeded_without_shared_expert(9));
    let mut engine = engine_for(&path, 16);
    let mut cache = Vec::new();

    let expected = reference(&path, 5, 0, &mut cache);
    let got = engine.forward(5, 0).unwrap();
    for (index, (a, b)) in got.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-3,
            "logit {index}: the engine gave {a} and the reference {b}"
        );
    }
}

#[test]
fn a_mixture_of_experts_model_streams_the_same_answers_under_a_small_budget() {
    let (_dir, path) = write(moe_fixture_seeded(7));
    let model = GgufModel::open(&path).unwrap();
    let cfg = ArchConfig::from_metadata(model.metadata(), &model).unwrap();
    let map = validate(&model, &cfg).unwrap();

    let mut whole = Engine::new(CpuRefBackend::new(), &model, &cfg, &map, 16).unwrap();
    // Room for a couple of tensors and for the two experts a token uses of one
    // layer, against a model several times that size: every layer has to give
    // its weights and its experts back before the next one takes theirs.
    let mut streamed = Engine::with_budgets(
        CpuRefBackend::new(),
        &model,
        &cfg,
        &map,
        16,
        Some(96 * 1024),
        Some(2 * one_expert_bytes()),
    )
    .unwrap();

    for pos in 0..3 {
        let expected = whole.forward(2, pos).unwrap();
        let got = streamed.forward(2, pos).unwrap();
        assert_eq!(
            expected, got,
            "streaming changed the logits of position {pos}"
        );
    }
}

/// The bytes of one expert of the fixture: a gate, an up and a down projection
/// of f32 values.
fn one_expert_bytes() -> usize {
    (MOE_HIDDEN * MOE_EXPERT_FFN) as usize * 4 * 3
}

/// A token routes to the same experts when it is computed again, and the device
/// keeps them, so nothing crosses the bus a second time.
#[test]
fn an_expert_the_device_already_holds_is_not_uploaded_again() {
    let (_dir, path) = write(moe_fixture_seeded(7));
    let mut engine = engine_for(&path, 16);

    engine.forward(3, 0).unwrap();
    let held = engine.resident_experts();
    assert_eq!(
        held,
        2 * MOE_EXPERTS_USED as usize,
        "two layers of {} experts each are on the device",
        MOE_EXPERTS_USED
    );
    assert_eq!(engine.resident_expert_bytes(), held * one_expert_bytes());

    engine.forward(3, 0).unwrap();
    assert_eq!(
        engine.resident_experts(),
        held,
        "the same token routes to the same experts, and they were already there"
    );
}

/// The device is never handed more experts than its budget allows, and giving
/// them back changes nothing about the answer.
#[test]
fn a_budget_for_two_experts_evicts_and_still_matches_the_reference() {
    let (_dir, path) = write(moe_fixture_seeded(7));
    let model = GgufModel::open(&path).unwrap();
    let cfg = ArchConfig::from_metadata(model.metadata(), &model).unwrap();
    let map = validate(&model, &cfg).unwrap();

    let budget = 2 * one_expert_bytes();
    let mut engine = Engine::with_budgets(
        CpuRefBackend::new(),
        &model,
        &cfg,
        &map,
        16,
        None,
        Some(budget),
    )
    .unwrap();
    assert_eq!(engine.expert_budget(), Some(budget));

    let mut cache = Vec::new();
    let mut token = 3u32;
    for pos in 0..5 {
        let expected = reference(&path, token, pos, &mut cache);
        let got = engine.forward(token, pos).unwrap();
        for (index, (a, b)) in got.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-3,
                "position {pos} logit {index}: the engine gave {a} and the reference {b}"
            );
        }
        assert!(
            engine.resident_experts() <= 2,
            "position {pos} left {} experts on a device that holds 2",
            engine.resident_experts()
        );
        assert!(engine.resident_expert_bytes() <= budget);
        token = sample_greedy(&expected);
    }
}

/// A budget that cannot hold one expert can never work, whatever is evicted, so
/// the model is refused when it is loaded rather than at the first token.
#[test]
fn a_budget_that_cannot_hold_one_expert_is_refused_and_says_so() {
    let (_dir, path) = write(moe_fixture_seeded(7));
    let model = GgufModel::open(&path).unwrap();
    let cfg = ArchConfig::from_metadata(model.metadata(), &model).unwrap();
    let map = validate(&model, &cfg).unwrap();

    let err = Engine::with_budgets(
        CpuRefBackend::new(),
        &model,
        &cfg,
        &map,
        16,
        None,
        Some(1024),
    )
    .err()
    .expect("a budget of 1024 bytes cannot hold an expert of 24576 bytes");

    match err {
        EngineError::WeightTooLarge {
            name,
            bytes,
            budget,
        } => {
            assert!(
                name.contains("expert"),
                "the refusal names the expert: {name}"
            );
            assert_eq!(bytes, one_expert_bytes());
            assert_eq!(budget, 1024);
        }
        other => panic!("expected an expert that is too large, got {other}"),
    }
}

/// One budget for the whole device, split between the weights that stream and
/// the experts that stay: the split is stated, and the answers do not change.
#[test]
fn a_total_budget_is_split_between_the_weights_and_the_experts() {
    let (_dir, path) = write(moe_fixture_seeded(7));
    let model = GgufModel::open(&path).unwrap();
    let cfg = ArchConfig::from_metadata(model.metadata(), &model).unwrap();
    let map = validate(&model, &cfg).unwrap();

    let mut whole = Engine::new(CpuRefBackend::new(), &model, &cfg, &map, 16).unwrap();
    let mut engine =
        Engine::with_weight_budget(CpuRefBackend::new(), &model, &cfg, &map, 16, 512 * 1024)
            .unwrap();

    let weights = engine.weight_budget().expect("a budget was given");
    let experts = engine
        .expert_budget()
        .expect("a mixture of experts gets an expert budget");
    assert_eq!(
        weights + experts,
        512 * 1024,
        "the two shares together are the budget the device was given"
    );

    for pos in 0..3 {
        let expected = whole.forward(2, pos).unwrap();
        let got = engine.forward(2, pos).unwrap();
        assert_eq!(
            expected, got,
            "the split budget changed the logits of position {pos}"
        );
    }
    assert!(
        engine.resident_bytes() + engine.resident_expert_bytes() <= 512 * 1024,
        "the device holds {} weight bytes and {} expert bytes",
        engine.resident_bytes(),
        engine.resident_expert_bytes()
    );
}

/// The same model on the card. The expert weights are addressed inside one
/// device buffer by byte offset, so this is the test that says the device and
/// the host read the same bytes.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn a_mixture_of_experts_model_on_the_card_matches_the_cpu_reference() {
    use kernels::CudaBackend;

    let (_dir, path) = write(moe_fixture_seeded(7));
    let model = GgufModel::open(&path).unwrap();
    let cfg = ArchConfig::from_metadata(model.metadata(), &model).unwrap();
    let map = validate(&model, &cfg).unwrap();

    let mut cpu = Engine::new(CpuRefBackend::new(), &model, &cfg, &map, 16).unwrap();
    let mut gpu = Engine::new(CudaBackend::new().unwrap(), &model, &cfg, &map, 16).unwrap();

    let mut token = 3u32;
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
            "the card chose a different token at position {pos}"
        );
        token = sample_greedy(&expected);
    }
    assert!(worst < 1e-2, "the logits drifted by {worst}");
}

/// The model whose experts carry the answer, on the card, against the
/// reference written from the arithmetic.
///
/// The card test above compares the card with the CPU reference backend, and
/// both of them run the same engine: a mistake in the way the engine calls its
/// kernels is shared by the two and cannot be seen there. This one compares the
/// card with a reference that shares no code with the engine at all, on a
/// model where a wrong mixture of experts moves the logits by more than the
/// tolerance.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn a_model_whose_experts_dominate_on_the_card_matches_the_reference() {
    use kernels::CudaBackend;

    let (_dir, path) = write(moe_fixture_seeded_with_dominant_experts(7));
    let model = GgufModel::open(&path).unwrap();
    let cfg = ArchConfig::from_metadata(model.metadata(), &model).unwrap();
    let map = validate(&model, &cfg).unwrap();

    let mut gpu = Engine::new(CudaBackend::new().unwrap(), &model, &cfg, &map, 16).unwrap();

    let mut cache = Vec::new();
    let mut token = 3u32;
    let mut worst = 0.0f32;
    for pos in 0..4 {
        let expected = reference(&path, token, pos, &mut cache);
        let got = gpu.forward(token, pos).unwrap();
        for (a, b) in expected.iter().zip(got.iter()) {
            worst = worst.max((a - b).abs());
        }
        assert_eq!(
            sample_greedy(&expected),
            sample_greedy(&got),
            "the card chose a different token at position {pos}"
        );
        token = sample_greedy(&expected);
    }
    assert!(
        worst < 1e-2,
        "the logits drifted from the reference by {worst}"
    );
}

/// The card counts the bytes that cross the bus, so this is the measurement
/// that says an expert the device holds is not uploaded again.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn an_expert_the_card_already_holds_is_not_uploaded_again() {
    use kernels::CudaBackend;

    let (_dir, path) = write(moe_fixture_seeded(7));
    let model = GgufModel::open(&path).unwrap();
    let cfg = ArchConfig::from_metadata(model.metadata(), &model).unwrap();
    let map = validate(&model, &cfg).unwrap();

    let mut gpu = Engine::new(CudaBackend::new().unwrap(), &model, &cfg, &map, 16).unwrap();

    gpu.reset_stats();
    gpu.forward(3, 0).unwrap();
    let first = gpu.stats().expect("the card measures its uploads");
    let held = gpu.resident_experts();
    let expert_bytes = (held * one_expert_bytes()) as u64;
    assert!(
        first.upload_bytes >= expert_bytes,
        "the first pass uploaded {} bytes and the experts alone are {expert_bytes}",
        first.upload_bytes
    );

    gpu.reset_stats();
    gpu.forward(3, 0).unwrap();
    let second = gpu.stats().expect("the card measures its uploads");
    assert_eq!(gpu.resident_experts(), held);
    assert!(
        second.upload_bytes < expert_bytes,
        "the second pass uploaded {} bytes, and the experts it already held are {expert_bytes}",
        second.upload_bytes
    );
}
