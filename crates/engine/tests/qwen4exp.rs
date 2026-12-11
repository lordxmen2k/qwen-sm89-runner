//! The forward pass of a qwen4exp model, against a reference written in plain
//! loops that shares no code with the engine.
//!
//! The reference reads the weights of the fixture itself, decodes them with the
//! quantiser and computes every step of the architecture with the arithmetic of
//! the reference implementation, one loop at a time. A test that compared two
//! paths through the engine could not see a mistake both of them share, which is
//! why the reference here is written from the formulas rather than from the
//! engine's helpers.

use std::collections::HashMap;

use engine::qwen4exp_model::Qwen4ExpEngine;
use gguf::GgufModel;
use kernels::{Backend, CpuRefBackend};
use model::qwen4exp::{validate, Qwen4ExpConfig};
use quant::{dequantize, GgmlType};
use testutil::{qwen4exp_fixture_scaled, QWEN4EXP_VOCAB};

/// The fixture on disk, opened the way a real model is opened.
fn open(bytes: &[u8]) -> (tempfile::NamedTempFile, GgufModel) {
    let file = tempfile::NamedTempFile::new().expect("a temporary file");
    std::fs::write(file.path(), bytes).expect("the fixture is written");
    let model = GgufModel::open(file.path()).expect("the fixture opens");
    (file, model)
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn softmax(values: &[f32]) -> Vec<f32> {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = values.iter().map(|v| (v - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

/// Every tensor of the fixture, decoded to f32, with the shape the file gives it.
struct Weights {
    tensors: HashMap<String, (Vec<u64>, Vec<f32>)>,
}

impl Weights {
    fn load(model: &GgufModel) -> Weights {
        let mut tensors = HashMap::new();
        for t in model.tensors().expect("the tensors of the fixture") {
            let ty = GgmlType::from_id(t.info.ggml_type).expect("a type this build decodes");
            let count = t.info.element_count() as usize;
            let mut values = vec![0.0f32; count];
            dequantize(ty, t.data, &mut values).expect("the tensor decodes");
            tensors.insert(t.info.name.clone(), (t.info.dims.clone(), values));
        }
        Weights { tensors }
    }

    fn entry(&self, name: &str) -> &(Vec<u64>, Vec<f32>) {
        self.tensors
            .get(name)
            .unwrap_or_else(|| panic!("the fixture has no tensor named {name}"))
    }

    fn values(&self, name: &str) -> &[f32] {
        &self.entry(name).1
    }

    /// `y[r] = Σ_c w[r][c]·x[c]` for a two-dimensional tensor, whose first
    /// dimension is the fastest in the file.
    fn matvec(&self, name: &str, x: &[f32]) -> Vec<f32> {
        let (dims, w) = self.entry(name);
        let cols = dims[0] as usize;
        let rows = dims[1] as usize;
        assert_eq!(x.len(), cols, "{name} reads {cols} columns");
        (0..rows)
            .map(|r| (0..cols).map(|c| w[r * cols + c] * x[c]).sum())
            .collect()
    }

    /// The same for one expert of a tensor that stacks experts.
    fn matvec_expert(&self, name: &str, expert: usize, x: &[f32]) -> Vec<f32> {
        let (dims, w) = self.entry(name);
        let cols = dims[0] as usize;
        let rows = dims[1] as usize;
        let at = expert * cols * rows;
        assert_eq!(x.len(), cols, "{name} reads {cols} columns");
        (0..rows)
            .map(|r| (0..cols).map(|c| w[at + r * cols + c] * x[c]).sum())
            .collect()
    }

    /// One row of a two-dimensional tensor.
    fn row(&self, name: &str, row: usize) -> Vec<f32> {
        let (dims, w) = self.entry(name);
        let cols = dims[0] as usize;
        w[row * cols..(row + 1) * cols].to_vec()
    }
}

/// A reference model: the weights of the fixture and the state a forward pass
/// keeps between tokens.
struct Reference {
    w: Weights,
    cfg: Qwen4ExpConfig,
    output: String,
    /// When true the attention reads every cell and the indexer is not used.
    dense: bool,
    /// The convolution history of every linear layer, oldest sample first.
    conv: Vec<Vec<f32>>,
    /// The state of every linear layer, one matrix per value head.
    ssm: Vec<Vec<f32>>,
    /// The keys and the values of every attention layer, one row per cell.
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    /// The raw indexer keys of every attention layer, one row per cell.
    raw: Vec<Vec<f32>>,
    /// The pooled indexer keys of every attention layer.
    pools: Vec<Vec<Vec<f32>>>,
    /// The convolution history of the n-gram embedding, oldest sample first.
    ple_history: Vec<f32>,
    /// The tokens of the sequence, which the n-gram window reads.
    tokens: Vec<u32>,
}

impl Reference {
    fn new(
        model: &GgufModel,
        cfg: &Qwen4ExpConfig,
        map: &model::Qwen4ExpMap,
        ctx: usize,
    ) -> Reference {
        let w = Weights::load(model);
        let trunk = cfg.trunk_layers;
        let conv_dim = cfg.conv_dim();
        let history = cfg.ssm_conv_kernel - 1;
        let kv_dim = cfg.head_count_kv * cfg.key_length;
        let state = cfg.ssm_state;
        let ple_history = (cfg.ple_conv_kernel.saturating_sub(1)) * cfg.ple_ngram * cfg.hc_dim();
        Reference {
            w,
            cfg: cfg.clone(),
            output: map.output.clone(),
            dense: false,
            conv: vec![vec![0.0; history * conv_dim]; trunk],
            ssm: vec![vec![0.0; cfg.ssm_dt_rank * state * state]; trunk],
            keys: vec![vec![0.0; ctx * kv_dim]; trunk],
            values: vec![vec![0.0; ctx * kv_dim]; trunk],
            raw: vec![vec![0.0; ctx * cfg.indexer_dim]; trunk],
            pools: vec![Vec::new(); trunk],
            ple_history: vec![0.0; ple_history],
            tokens: Vec::new(),
        }
    }

    /// The rotary embedding of the architecture, for a text token: the pairs
    /// whose section falls on the fourth axis are left alone and every other
    /// pair is rotated by the position of the token.
    fn rope(&self, x: &mut [f32], heads: usize, head_dim: usize, pos: usize) {
        let rope_dim = self.cfg.rope_dimension_count.min(head_dim);
        let half = rope_dim / 2;
        let sections = self.cfg.rope_sections;
        let sect_dims: i64 = sections.iter().sum();
        let theta_scale = self.cfg.rope_theta.powf(-2.0 / rope_dim as f32);
        for h in 0..heads {
            let off = h * head_dim;
            for i in 0..half {
                let sector = (i as i64) % sect_dims;
                let axis = if sector % 3 == 1 && sector < 3 * sections[1] {
                    1
                } else if sector % 3 == 2 && sector < 3 * sections[2] {
                    2
                } else if sector % 3 == 0 && sector < 3 * sections[0] {
                    0
                } else {
                    3
                };
                let position = if axis == 3 { 0.0 } else { pos as f32 };
                let angle = position * theta_scale.powi(i as i32);
                let (s, c) = (angle.sin(), angle.cos());
                let (a_at, b_at) = (off + i, off + i + half);
                let (a, b) = (x[a_at], x[b_at]);
                x[a_at] = a * c - b * s;
                x[b_at] = a * s + b * c;
            }
        }
    }

    /// A root-mean-square norm over every group of `group_len` elements, times
    /// the weights of the group.
    fn grouped_norm(
        &self,
        x: &[f32],
        weight_name: &str,
        groups: usize,
        group_len: usize,
    ) -> Vec<f32> {
        let eps = self.cfg.rms_norm_eps;
        let weight = self.w.values(weight_name);
        let mut out = vec![0.0f32; x.len()];
        for g in 0..groups {
            let off = g * group_len;
            let sum: f32 = x[off..off + group_len].iter().map(|v| v * v).sum();
            let inv = 1.0 / (sum / group_len as f32 + eps).sqrt();
            for i in 0..group_len {
                out[off + i] = x[off + i] * inv * weight[off + i];
            }
        }
        out
    }

    /// A root-mean-square norm over every head, times one weight per element of
    /// a head.
    fn head_norm(&self, x: &[f32], weight_name: &str, heads: usize, head_dim: usize) -> Vec<f32> {
        let eps = self.cfg.rms_norm_eps;
        let weight = self.w.values(weight_name);
        let mut out = vec![0.0f32; x.len()];
        for h in 0..heads {
            let off = h * head_dim;
            let sum: f32 = x[off..off + head_dim].iter().map(|v| v * v).sum();
            let inv = 1.0 / (sum / head_dim as f32 + eps).sqrt();
            for d in 0..head_dim {
                out[off + d] = x[off + d] * inv * weight[d];
            }
        }
        out
    }

    /// The hyper-connection mixer: the collapse of the parallel streams into the
    /// one stream a block reads, and the weights that scatter its output back.
    fn hc_mix(&self, x: &[f32], norm: &str, down: &str, up: &str) -> (Vec<f32>, Vec<f32>) {
        let hc = self.cfg.hc_count;
        let h = self.cfg.embedding_length;
        let low_rank = self.cfg.hc_low_rank;
        let xn = self.grouped_norm(x, norm, hc, h);
        let mut merged = self.w.matvec(down, &xn);
        for value in merged.iter_mut() {
            *value /= hc as f32;
        }
        let (low, inject) = merged.split_at(low_rank);
        let activated: Vec<f32> = low.iter().map(|v| silu(*v)).collect();
        let gate = self.w.matvec(up, &activated);
        let mut mixed = vec![0.0f32; h];
        for s in 0..hc {
            for i in 0..h {
                mixed[i] += xn[s * h + i] * sigmoid(gate[s * h + i]);
            }
        }
        for value in mixed.iter_mut() {
            *value /= hc as f32;
        }
        (mixed, inject.to_vec())
    }

    /// The scatter of a block output back into the parallel streams.
    fn hc_combine(&self, residual: &[f32], block: &[f32], inject: &[f32]) -> Vec<f32> {
        let hc = self.cfg.hc_count;
        let h = self.cfg.embedding_length;
        let mut out = residual.to_vec();
        for s in 0..hc {
            let w = 2.0 * sigmoid(inject[s]);
            for i in 0..h {
                out[s * h + i] += block[i] * w;
            }
        }
        out
    }

    /// A gated delta net layer.
    fn linear(&mut self, cur: &[f32], layer: usize) -> Vec<f32> {
        let state = self.cfg.ssm_state;
        let k_heads = self.cfg.ssm_group_count;
        let v_heads = self.cfg.ssm_dt_rank;
        let key_dim = self.cfg.key_dim();
        let value_dim = self.cfg.value_dim();
        let conv_dim = self.cfg.conv_dim();
        let taps = self.cfg.ssm_conv_kernel;
        let eps = self.cfg.rms_norm_eps;

        let qkvz = self
            .w
            .matvec(&format!("blk.{layer}.attn_qkv_gate.weight"), cur);
        let (qkv, z) = qkvz.split_at(conv_dim);

        let ba = self
            .w
            .matvec(&format!("blk.{layer}.ssm_beta_alpha.weight"), cur);
        let (beta_logits, alpha) = ba.split_at(v_heads);
        let beta: Vec<f32> = beta_logits.iter().map(|v| sigmoid(*v)).collect();
        let dt = self.w.values(&format!("blk.{layer}.ssm_dt.bias")).to_vec();
        let a = self.w.values(&format!("blk.{layer}.ssm_a")).to_vec();
        let gate: Vec<f32> = (0..v_heads)
            .map(|i| {
                let x = alpha[i] + dt[i];
                let softplus = if x > 20.0 { x } else { x.exp().ln_1p() };
                (softplus * a[i]).exp()
            })
            .collect();

        // The depthwise convolution over the history and the new sample.
        let history = taps - 1;
        let mut window = vec![0.0f32; taps * conv_dim];
        window[..history * conv_dim].copy_from_slice(&self.conv[layer]);
        window[history * conv_dim..].copy_from_slice(qkv);
        let kernel = self
            .w
            .values(&format!("blk.{layer}.ssm_conv1d.weight"))
            .to_vec();
        let mut convolved = vec![0.0f32; conv_dim];
        for c in 0..conv_dim {
            let mut acc = 0.0f32;
            for t in 0..taps {
                acc += window[t * conv_dim + c] * kernel[c * taps + t];
            }
            convolved[c] = silu(acc);
        }
        self.conv[layer] = window[conv_dim..].to_vec();

        let mut q = convolved[..key_dim].to_vec();
        let mut k = convolved[key_dim..2 * key_dim].to_vec();
        let v = convolved[2 * key_dim..].to_vec();
        for buffer in [&mut q, &mut k] {
            for head in 0..k_heads {
                let off = head * state;
                let sum: f32 = buffer[off..off + state].iter().map(|x| x * x).sum();
                let inv = 1.0 / (sum + eps).sqrt();
                for d in 0..state {
                    buffer[off + d] *= inv;
                }
            }
        }

        // The delta rule: decay, predict, correct, read.
        let mut out = vec![0.0f32; value_dim];
        let ssm = &mut self.ssm[layer];
        for head in 0..v_heads {
            let key_head = head % k_heads;
            let base = head * state * state;
            let g = gate[head];
            let b = beta[head];
            for i in 0..state * state {
                ssm[base + i] *= g;
            }
            for d in 0..state {
                let row = base + d * state;
                let mut prediction = 0.0f32;
                for e in 0..state {
                    prediction += ssm[row + e] * k[key_head * state + e];
                }
                let delta = b * (v[head * state + d] - prediction);
                for e in 0..state {
                    ssm[row + e] += delta * k[key_head * state + e];
                }
            }
            for d in 0..state {
                let row = base + d * state;
                let mut acc = 0.0f32;
                for e in 0..state {
                    acc += ssm[row + e] * q[key_head * state + e];
                }
                out[head * state + d] = acc / (state as f32).sqrt();
            }
        }

        // The gated norm: a norm over one head, times the sigmoid of the gate.
        let norm = self
            .w
            .values(&format!("blk.{layer}.ssm_norm.weight"))
            .to_vec();
        let mut gated = vec![0.0f32; value_dim];
        for head in 0..v_heads {
            let off = head * state;
            let sum: f32 = out[off..off + state].iter().map(|x| x * x).sum();
            let inv = 1.0 / (sum / state as f32 + eps).sqrt();
            for d in 0..state {
                gated[off + d] = out[off + d] * inv * norm[d] * sigmoid(z[off + d]);
            }
        }
        self.w
            .matvec(&format!("blk.{layer}.ssm_out.weight"), &gated)
    }
    /// A sparse attention layer, with the indexer that picks the cells it reads.
    fn attention(&mut self, cur: &[f32], layer: usize, pos: usize) -> Vec<f32> {
        let head_dim = self.cfg.key_length;
        let heads = self.cfg.head_count;
        let kv_heads = self.cfg.head_count_kv;
        let idx_dim = self.cfg.indexer_dim;
        let idx_heads = self.cfg.indexer_heads;
        let kpool = self.cfg.indexer_kpool;
        let eps = self.cfg.rms_norm_eps;

        // The indexer reads the same block input as the projections do.
        let k_raw = self
            .w
            .matvec(&format!("blk.{layer}.indexer.k_proj.weight"), cur);
        self.raw[layer][pos * idx_dim..(pos + 1) * idx_dim].copy_from_slice(&k_raw);
        let n_pool = (pos + 1) / kpool;
        if (pos + 1) % kpool == 0 && !self.dense {
            let pool = n_pool - 1;
            let mut pooled = vec![0.0f32; idx_dim];
            for cell in pool * kpool..(pool + 1) * kpool {
                for d in 0..idx_dim {
                    pooled[d] += self.raw[layer][cell * idx_dim + d];
                }
            }
            for value in pooled.iter_mut() {
                *value /= kpool as f32;
            }
            let mut pooled = self.head_norm(
                &pooled,
                &format!("blk.{layer}.indexer.k_norm.weight"),
                1,
                idx_dim,
            );
            self.rope(&mut pooled, 1, idx_dim, pool * kpool);
            self.pools[layer].push(pooled);
        }

        let q_idx = self
            .w
            .matvec(&format!("blk.{layer}.indexer.q_proj.weight"), cur);
        let mut q_idx = self.head_norm(
            &q_idx,
            &format!("blk.{layer}.indexer.q_norm.weight"),
            idx_heads,
            idx_dim,
        );
        self.rope(&mut q_idx, idx_heads, idx_dim, pos);

        let cells: Vec<usize> = if self.dense {
            (0..=pos).collect()
        } else {
            let n_pool = self.pools[layer].len();
            let mut scores = vec![0.0f32; n_pool];
            for p in 0..n_pool {
                let mut acc = 0.0f32;
                for head in 0..idx_heads {
                    let dot: f32 = (0..idx_dim)
                        .map(|d| q_idx[head * idx_dim + d] * self.pools[layer][p][d])
                        .sum();
                    acc += dot.max(0.0);
                }
                scores[p] = acc / (idx_dim as f32).sqrt();
            }
            let n_top = n_pool.min(self.cfg.indexer_top_k / kpool);
            let mut order: Vec<usize> = (0..n_pool).collect();
            order.sort_by(|left, right| {
                scores[*right]
                    .total_cmp(&scores[*left])
                    .then(left.cmp(right))
            });
            order.truncate(n_top);
            let mut cells: Vec<usize> = order
                .iter()
                .flat_map(|p| (p * kpool..(p + 1) * kpool).collect::<Vec<usize>>())
                .collect();
            for cell in n_pool * kpool..=pos {
                cells.push(cell);
            }
            cells
        };

        // The query projection holds the query and the gate of a head one after
        // the other.
        let full = self.w.matvec(&format!("blk.{layer}.attn_q.weight"), cur);
        let mut q = vec![0.0f32; head_dim * heads];
        let mut gate = vec![0.0f32; head_dim * heads];
        for head in 0..heads {
            for d in 0..head_dim {
                q[head * head_dim + d] = full[head * 2 * head_dim + d];
                gate[head * head_dim + d] = full[head * 2 * head_dim + head_dim + d];
            }
        }
        let mut q = self.head_norm(
            &q,
            &format!("blk.{layer}.attn_q_norm.weight"),
            heads,
            head_dim,
        );
        let k = self.w.matvec(&format!("blk.{layer}.attn_k.weight"), cur);
        let mut k = self.head_norm(
            &k,
            &format!("blk.{layer}.attn_k_norm.weight"),
            kv_heads,
            head_dim,
        );
        let v = self.w.matvec(&format!("blk.{layer}.attn_v.weight"), cur);
        self.rope(&mut q, heads, head_dim, pos);
        self.rope(&mut k, kv_heads, head_dim, pos);

        let kv_dim = kv_heads * head_dim;
        self.keys[layer][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&k);
        self.values[layer][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&v);

        let group = heads / kv_heads;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut out = vec![0.0f32; head_dim * heads];
        for head in 0..heads {
            let kv_head = head / group;
            let scores: Vec<f32> = cells
                .iter()
                .map(|cell| {
                    let at = cell * kv_dim + kv_head * head_dim;
                    let dot: f32 = (0..head_dim)
                        .map(|d| q[head * head_dim + d] * self.keys[layer][at + d])
                        .sum();
                    dot * scale
                })
                .collect();
            let weights = softmax(&scores);
            for d in 0..head_dim {
                let mut acc = 0.0f32;
                for (weight, cell) in weights.iter().zip(cells.iter()) {
                    acc += weight * self.values[layer][cell * kv_dim + kv_head * head_dim + d];
                }
                out[head * head_dim + d] = acc * sigmoid(gate[head * head_dim + d]);
            }
        }
        let _ = eps;
        self.w
            .matvec(&format!("blk.{layer}.attn_output.weight"), &out)
    }

    /// A mixture-of-experts feed-forward with its shared expert.
    fn moe(&self, cur: &[f32], layer: usize) -> Vec<f32> {
        let h = self.cfg.embedding_length;
        let scores = self
            .w
            .matvec(&format!("blk.{layer}.ffn_gate_inp.weight"), cur);
        let probabilities = softmax(&scores);
        let used = self.cfg.expert_used_count;
        let mut order: Vec<usize> = (0..probabilities.len()).collect();
        order.sort_by(|left, right| {
            probabilities[*right]
                .total_cmp(&probabilities[*left])
                .then(left.cmp(right))
        });
        order.truncate(used);
        let sum: f32 = order.iter().map(|e| probabilities[*e]).sum();
        let divisor = sum.max(6.103_515_6e-5);

        let mut out = vec![0.0f32; h];
        for expert in &order {
            let weight = probabilities[*expert] / divisor * self.cfg.expert_weights_scale;
            let gate =
                self.w
                    .matvec_expert(&format!("blk.{layer}.ffn_gate_exps.weight"), *expert, cur);
            let up = self
                .w
                .matvec_expert(&format!("blk.{layer}.ffn_up_exps.weight"), *expert, cur);
            let activated: Vec<f32> = gate
                .iter()
                .zip(up.iter())
                .map(|(g, u)| silu(*g) * u)
                .collect();
            let down = self.w.matvec_expert(
                &format!("blk.{layer}.ffn_down_exps.weight"),
                *expert,
                &activated,
            );
            for i in 0..h {
                out[i] += weight * down[i];
            }
        }

        let gate_input = self
            .w
            .values(&format!("blk.{layer}.ffn_gate_inp_shexp.weight"));
        let shared_gate = sigmoid(gate_input.iter().zip(cur.iter()).map(|(w, x)| w * x).sum());
        let gate = self
            .w
            .matvec(&format!("blk.{layer}.ffn_gate_shexp.weight"), cur);
        let up = self
            .w
            .matvec(&format!("blk.{layer}.ffn_up_shexp.weight"), cur);
        let activated: Vec<f32> = gate
            .iter()
            .zip(up.iter())
            .map(|(g, u)| silu(*g) * u)
            .collect();
        let down = self
            .w
            .matvec(&format!("blk.{layer}.ffn_down_shexp.weight"), &activated);
        for i in 0..h {
            out[i] += shared_gate * down[i];
        }
        out
    }

    /// The n-gram embedding of the layer that carries one.
    fn ple(&mut self, hidden: &[f32], layer: usize, token: u32) -> Vec<f32> {
        let hc = self.cfg.hc_count;
        let h = self.cfg.embedding_length;
        let ngram = self.cfg.ple_ngram;
        let per_gram = self.cfg.ple_heads_per_ngram;
        let heads = self.cfg.ple_heads;
        let dim = self.cfg.ple_head_dim;
        let eos = self.cfg.ple_eos;

        // The window of the n-gram, cut by an end-of-sequence token. The
        // sequence already holds this token, so the predecessor s positions
        // back sits at `len - 1 - s`.
        let pos = self.tokens.len() - 1;
        let mut window = vec![eos as u64; ngram];
        window[0] = token as u64;
        let mut cut = false;
        for s in 1..ngram {
            let previous = if cut || s > pos {
                None
            } else {
                Some(self.tokens[pos - s])
            };
            cut = cut || previous.is_none() || previous == Some(eos);
            window[s] = match previous {
                Some(token) if !cut => token as u64,
                _ => eos as u64,
            };
        }

        let mut rows = vec![0u64; heads];
        for n in 2..=ngram {
            let mut mixed = window[0].wrapping_mul(self.cfg.ple_multipliers[0]);
            for j in 1..n {
                mixed ^= window[j].wrapping_mul(self.cfg.ple_multipliers[j]);
            }
            let base = (n - 2) * per_gram;
            for g in 0..per_gram {
                let head = base + g;
                rows[head] =
                    mixed % self.cfg.ple_head_vocab_sizes[head] + self.cfg.ple_head_offsets[head];
            }
        }

        let mut emb = Vec::with_capacity(dim * heads);
        for row in &rows {
            emb.extend(self.w.row("per_layer_token_embd.weight", *row as usize));
        }

        let key = self.w.matvec(&format!("blk.{layer}.ple_key.weight"), &emb);
        let value = self
            .w
            .matvec(&format!("blk.{layer}.ple_value.weight"), &emb);
        let key = self.grouped_norm(&key, &format!("blk.{layer}.ple_norm_key.weight"), hc, h);
        let query = self.grouped_norm(hidden, &format!("blk.{layer}.ple_norm_query.weight"), hc, h);

        let mut gate = vec![0.0f32; hc];
        for s in 0..hc {
            let dot: f32 = (0..h).map(|i| key[s * h + i] * query[s * h + i]).sum();
            let scaled = dot / (h as f32).sqrt();
            let magnitude = scaled.abs().max(1e-6).sqrt();
            let signed = if scaled > 0.0 {
                magnitude
            } else if scaled < 0.0 {
                -magnitude
            } else {
                0.0
            };
            gate[s] = sigmoid(signed);
        }

        let mut gated = vec![0.0f32; hc * h];
        for s in 0..hc {
            for i in 0..h {
                gated[s * h + i] = value[i] * gate[s];
            }
        }
        let normalized =
            self.grouped_norm(&gated, &format!("blk.{layer}.ple_norm_conv.weight"), hc, h);

        // A causal depthwise convolution, dilated by the size of the n-gram.
        let taps = self.cfg.ple_conv_kernel;
        let dilation = ngram;
        let history = (taps - 1) * dilation;
        let kernel = self
            .w
            .values(&format!("blk.{layer}.ple_conv1d.weight"))
            .to_vec();
        let hc_dim = hc * h;
        let mut convolved = vec![0.0f32; hc_dim];
        for c in 0..hc_dim {
            let mut acc = 0.0f32;
            for k in 0..taps {
                let back = (taps - 1 - k) * dilation;
                let sample = if back == 0 {
                    normalized[c]
                } else {
                    self.ple_history[(history - back) * hc_dim + c]
                };
                acc += kernel[c * taps + k] * sample;
            }
            convolved[c] = silu(acc);
        }
        let mut next = vec![0.0f32; history * hc_dim];
        for t in 1..history {
            next[(t - 1) * hc_dim..t * hc_dim]
                .copy_from_slice(&self.ple_history[t * hc_dim..(t + 1) * hc_dim]);
        }
        next[(history - 1) * hc_dim..].copy_from_slice(&normalized);
        self.ple_history = next;

        let mut out = hidden.to_vec();
        for i in 0..hc_dim {
            out[i] += gated[i] + convolved[i];
        }
        out
    }

    /// One token, at one position.
    fn forward(&mut self, token: u32, pos: usize) -> Vec<f32> {
        assert_eq!(
            pos,
            self.tokens.len(),
            "the reference runs one token at a time"
        );
        self.tokens.push(token);
        let hc = self.cfg.hc_count;
        let h = self.cfg.embedding_length;
        let emb = self.w.row("token_embd.weight", token as usize);
        let mut residual = vec![0.0f32; hc * h];
        for s in 0..hc {
            residual[s * h..(s + 1) * h].copy_from_slice(&emb);
        }

        for layer in 0..self.cfg.trunk_layers {
            if self.cfg.ple_layer == Some(layer) {
                residual = self.ple(&residual, layer, token);
            }
            let (cur, inject) = self.hc_mix(
                &residual,
                &format!("blk.{layer}.hc_attn_norm.weight"),
                &format!("blk.{layer}.hc_attn_down_inject.weight"),
                &format!("blk.{layer}.hc_attn_up.weight"),
            );
            let cur = if self.cfg.is_recurrent(layer) {
                self.linear(&cur, layer)
            } else {
                self.attention(&cur, layer, pos)
            };
            residual = self.hc_combine(&residual, &cur, &inject);

            let (cur, inject) = self.hc_mix(
                &residual,
                &format!("blk.{layer}.hc_ffn_norm.weight"),
                &format!("blk.{layer}.hc_ffn_down_inject.weight"),
                &format!("blk.{layer}.hc_ffn_up.weight"),
            );
            let cur = self.moe(&cur, layer);
            residual = self.hc_combine(&residual, &cur, &inject);
        }

        let normed = self.grouped_norm(&residual, "output_hc_norm.weight", hc, h);
        let mut low = self.w.matvec("output_hc_down.weight", &normed);
        for value in low.iter_mut() {
            *value /= hc as f32;
        }
        let activated: Vec<f32> = low.iter().map(|v| silu(*v)).collect();
        let gate = self.w.matvec("output_hc_up.weight", &activated);
        let mut mixed = vec![0.0f32; h];
        for s in 0..hc {
            for i in 0..h {
                mixed[i] += normed[s * h + i] * sigmoid(gate[s * h + i]);
            }
        }
        for value in mixed.iter_mut() {
            *value /= hc as f32;
        }
        self.w.matvec(&self.output, &mixed)
    }
}

/// The largest difference between two lists of logits.
fn distance(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(
        left.len(),
        right.len(),
        "the two lists hold the same vocabulary"
    );
    left.iter()
        .zip(right.iter())
        .map(|(l, r)| (l - r).abs())
        .fold(0.0f32, f32::max)
}

/// How far from zero the weights of the fixture reach.
///
/// A forward pass is a chain of products, so a fixture whose weights are all
/// tiny leaves the deep blocks of the architecture contributing almost nothing
/// to the answer, and a test of the whole model then passes whatever those
/// blocks compute. A mutation of the engine that dropped the exponential of the
/// gate of the delta net went unseen at an amplitude of 0.05, which is what
/// this number is for.
const AMPLITUDE: f32 = 0.5;

/// The difference two lists of logits may have, for a list of this size: a
/// relative one, so the comparison does not depend on how large the answers of
/// a fixture happen to be.
fn tolerance(want: &[f32]) -> f32 {
    let scale = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    1e-4 * scale.max(1e-3)
}

/// The fixture, its configuration and its tensor map.
fn fixture(
    seed: u32,
) -> (
    tempfile::NamedTempFile,
    GgufModel,
    Qwen4ExpConfig,
    model::Qwen4ExpMap,
) {
    let (keep, model) = open(&qwen4exp_fixture_scaled(
        seed,
        AMPLITUDE,
        |_kv, _tensors| {},
    ));
    let cfg = Qwen4ExpConfig::from_metadata(model.metadata(), &model).expect("the configuration");
    let map = validate(&model, &cfg).expect("every tensor the forward pass reads");
    (keep, model, cfg, map)
}

#[test]
fn the_engine_answers_what_a_reference_written_in_plain_loops_answers() {
    let ctx = 32;
    let (_keep, model, cfg, map) = fixture(11);
    let mut engine = Qwen4ExpEngine::new(CpuRefBackend::new(), &model, &cfg, &map, ctx)
        .expect("the engine is built");
    let mut reference = Reference::new(&model, &cfg, &map, ctx);

    let tokens = [
        3u32, 7, 11, 2, 5, 9, 13, 17, 19, 23, 4, 6, 8, 10, 12, 14, 16, 18,
    ];
    for (pos, token) in tokens.iter().enumerate() {
        let want = reference.forward(*token, pos);
        let got = engine.forward(*token, pos).expect("the forward pass");
        let worst = distance(&want, &got);
        assert!(
            worst < tolerance(&want),
            "token {token} at position {pos}: the logits differ by {worst}, and {} is allowed",
            tolerance(&want)
        );
    }
}

#[test]
fn a_cache_that_grows_keeps_the_cells_it_held() {
    // The keys and the values are held by the device and the cache grows as
    // the sequence does, so a cell the indexer kept hundreds of tokens ago has
    // to survive being copied into a larger buffer. A sequence long enough to
    // grow twice is read against the reference written in plain loops, which
    // holds its own cache in one piece and never grows it.
    let ctx = 1024;
    let (_keep, model, cfg, map) = fixture(11);
    let mut engine = Qwen4ExpEngine::new(CpuRefBackend::new(), &model, &cfg, &map, ctx)
        .expect("the engine is built");
    let mut reference = Reference::new(&model, &cfg, &map, ctx);

    // The first attention layer of the fixture, and the layer that is not one.
    let attention = (0..cfg.trunk_layers)
        .find(|layer| !cfg.is_recurrent(*layer))
        .expect("the fixture has an attention layer");
    let recurrent = (0..cfg.trunk_layers)
        .find(|layer| cfg.is_recurrent(*layer))
        .expect("the fixture has a linear layer");
    assert_eq!(
        engine.kv_rows(attention),
        0,
        "nothing is held before a token"
    );
    assert_eq!(
        engine.kv_rows(recurrent),
        0,
        "a linear layer holds no cache"
    );

    let tokens: Vec<u32> = (0..600).map(|at| (at * 7 % 23 + 2) as u32).collect();
    for (pos, token) in tokens.iter().enumerate() {
        let want = reference.forward(*token, pos);
        let got = engine.forward(*token, pos).expect("the forward pass");
        let worst = distance(&want, &got);
        assert!(
            worst < tolerance(&want),
            "token {token} at position {pos}: the logits differ by {worst}, and {} is allowed",
            tolerance(&want)
        );
    }

    // The cache of the layer grew twice, and never past the window.
    let rows = engine.kv_rows(attention);
    assert_eq!(
        rows, 1024,
        "a window of 1024 cells holds 1024 cells at most"
    );
    assert_eq!(engine.kv_rows(recurrent), 0);

    // Giving the sequence back gives the caches back.
    engine.reset();
    assert_eq!(engine.kv_rows(attention), 0);
}

#[test]
fn the_indexer_keeps_only_the_pools_it_picked() {
    // With four cells to a pool and a budget of eight cells, a sequence long
    // enough to fill five pools can only read two of them plus its tail. An
    // engine that ignored the indexer and read every cell would answer what the
    // dense reference answers, so the two references are told apart here.
    let ctx = 32;
    let (_keep, model, cfg, map) = fixture(11);
    let mut engine = Qwen4ExpEngine::new(CpuRefBackend::new(), &model, &cfg, &map, ctx)
        .expect("the engine is built");
    let mut sparse = Reference::new(&model, &cfg, &map, ctx);
    let mut dense = Reference::new(&model, &cfg, &map, ctx);
    dense.dense = true;

    let tokens = [
        3u32, 7, 11, 2, 5, 9, 13, 17, 19, 23, 4, 6, 8, 10, 12, 14, 16, 18,
    ];
    let mut differed = false;
    for (pos, token) in tokens.iter().enumerate() {
        let want = sparse.forward(*token, pos);
        let got = engine.forward(*token, pos).expect("the forward pass");
        assert!(
            distance(&want, &got) < tolerance(&want),
            "token {token} at position {pos} does not match the sparse reference"
        );
        let everything = dense.forward(*token, pos);
        if pos >= 15 && distance(&everything, &want) > tolerance(&want) / 100.0 {
            differed = true;
        }
    }
    assert!(
        differed,
        "a dense attention and a sparse one answered the same, so the indexer was never applied"
    );
}

#[test]
fn the_state_of_a_linear_layer_carries_from_one_token_to_the_next() {
    let ctx = 16;
    let (_keep, model, cfg, map) = fixture(11);
    let mut engine = Qwen4ExpEngine::new(CpuRefBackend::new(), &model, &cfg, &map, ctx)
        .expect("the engine is built");
    let mut reference = Reference::new(&model, &cfg, &map, ctx);

    let first = engine.forward(5, 0).expect("the first token");
    let second = engine.forward(6, 1).expect("the second token");
    assert!(
        distance(&first, &reference.forward(5, 0)) < tolerance(&first),
        "the first token is the reference's first token"
    );
    assert!(
        distance(&second, &reference.forward(6, 1)) < tolerance(&second),
        "the second token carries the state of the first"
    );

    // A fresh engine that reads the same token at position one, without the
    // token before it, cannot answer the same: the state and the window of the
    // n-gram embedding both belong to the sequence.
    let mut fresh = Qwen4ExpEngine::new(CpuRefBackend::new(), &model, &cfg, &map, ctx)
        .expect("a second engine");
    let alone = fresh.forward(6, 1).expect("the token on its own");
    assert!(
        distance(&alone, &second) > tolerance(&second) / 100.0,
        "a token read without the one before it answered the same, so no state is kept"
    );
}

#[test]
fn a_position_outside_the_context_is_refused() {
    let ctx = 8;
    let (_keep, model, cfg, map) = fixture(11);
    let mut engine = Qwen4ExpEngine::new(CpuRefBackend::new(), &model, &cfg, &map, ctx)
        .expect("the engine is built");
    let refused = engine.forward(3, ctx);
    let reason = match refused {
        Err(err) => err.to_string(),
        Ok(logits) => panic!(
            "a position outside the context was accepted: {} logits",
            logits.len()
        ),
    };
    assert!(
        reason.contains("context"),
        "the refusal names the context: {reason}"
    );
}

#[test]
fn a_token_outside_the_vocabulary_is_refused() {
    let ctx = 8;
    let (_keep, model, cfg, map) = fixture(11);
    let mut engine = Qwen4ExpEngine::new(CpuRefBackend::new(), &model, &cfg, &map, ctx)
        .expect("the engine is built");
    let refused = engine.forward(QWEN4EXP_VOCAB as u32, 0);
    let reason = match refused {
        Err(err) => err.to_string(),
        Ok(logits) => panic!(
            "a token outside the vocabulary was accepted: {} logits",
            logits.len()
        ),
    };
    assert!(
        reason.contains("vocabulary") || reason.contains("token"),
        "the refusal names the token: {reason}"
    );
}

#[test]
fn a_budget_that_cannot_hold_one_expert_is_refused_by_name() {
    let ctx = 8;
    let (_keep, model, cfg, map) = fixture(11);
    let refused = Qwen4ExpEngine::with_budgets(
        CpuRefBackend::new(),
        &model,
        &cfg,
        &map,
        ctx,
        None,
        Some(64),
    );
    let reason = match refused {
        Err(err) => err.to_string(),
        Ok(_) => panic!("a budget that holds no expert was accepted"),
    };
    assert!(
        reason.contains("expert"),
        "the refusal names the expert: {reason}"
    );
}

#[test]
fn a_streamed_engine_answers_what_an_engine_that_keeps_everything_answers() {
    // A budget too small for the weights of the model makes the engine stream
    // them from the file, and the answers must not change with where a weight
    // lives.
    let ctx = 16;
    let (_keep, model, cfg, map) = fixture(11);
    let mut whole = Qwen4ExpEngine::new(CpuRefBackend::new(), &model, &cfg, &map, ctx)
        .expect("the engine that keeps everything");
    let mut streamed = Qwen4ExpEngine::with_budgets(
        CpuRefBackend::new(),
        &model,
        &cfg,
        &map,
        ctx,
        Some(16384),
        Some(16384),
    )
    .expect("the engine that streams");
    for (pos, token) in [3u32, 7, 11, 2].iter().enumerate() {
        let want = whole.forward(*token, pos).expect("the forward pass");
        let got = streamed.forward(*token, pos).expect("the forward pass");
        assert!(
            distance(&want, &got) < tolerance(&want),
            "token {token} at position {pos} differs when the weights are streamed"
        );
    }
}

#[test]
fn one_budget_for_the_whole_device_answers_the_same_and_is_split() {
    // The runtime hands the engine one number: what is left of the device after
    // the cache and the activations. The engine splits it between the weights
    // every token uses and the experts a token routes to, and the split must
    // not change an answer.
    let ctx = 16;
    let (_keep, model, cfg, map) = fixture(11);
    let mut whole = Qwen4ExpEngine::new(CpuRefBackend::new(), &model, &cfg, &map, ctx)
        .expect("the engine that keeps everything");
    let mut split =
        Qwen4ExpEngine::with_weight_budget(CpuRefBackend::new(), &model, &cfg, &map, ctx, 65536)
            .expect("the engine that was given the budget of the device");

    let weights = split.weight_budget().expect("the weights have a budget");
    let experts = split.expert_budget().expect("the experts have a budget");
    assert_eq!(
        weights + experts,
        65536,
        "the two budgets are the budget of the device, and nothing is invented"
    );
    for (pos, token) in [3u32, 7, 11, 2].iter().enumerate() {
        let want = whole.forward(*token, pos).expect("the forward pass");
        let got = split.forward(*token, pos).expect("the forward pass");
        assert!(
            distance(&want, &got) < tolerance(&want),
            "token {token} at position {pos} differs when the budget is split"
        );
    }
    assert!(
        split.resident_bytes() <= weights,
        "the device never holds more of the weights than its budget"
    );
    assert!(
        split.resident_bytes() < whole.resident_bytes(),
        "a budget smaller than the weights makes the engine stream them: {} against {}",
        split.resident_bytes(),
        whole.resident_bytes()
    );
}

#[test]
fn the_plan_is_never_below_what_the_engine_really_takes() {
    // A plan that promises less room than the engine allocates is a plan that
    // fails on a machine that was told it fits. The planner counts the buffers
    // of `Qwen4ExpEngine::build` from the configuration, and this holds the two
    // together.
    for ctx in [16usize, 512] {
        let (_keep, model, cfg, map) = fixture(11);
        let mut engine = Qwen4ExpEngine::new(CpuRefBackend::new(), &model, &cfg, &map, ctx)
            .expect("the engine is built");
        // One token, so every weight the forward pass touches is on the device
        // and every expert slot has been used.
        engine.forward(3, 0).expect("the forward pass");
        let taken = engine.backend().device_bytes();

        let plan = model::plan_qwen4exp(&model, &cfg, &map, ctx, 8 * 1024 * 1024 * 1024)
            .expect("the plan");
        let planned =
            plan.device.weights_bytes + plan.device.kv_bytes + plan.device.activation_bytes;
        assert!(
            planned >= taken,
            "at a context of {ctx} the plan holds {planned} bytes and the engine took {taken}"
        );
    }
}

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn the_card_answers_what_the_reference_answers() {
    // The kernels of this architecture run on the card through the same
    // backend trait, so the whole forward pass does too. The card sums in a
    // different order than the CPU reference does, so the tolerance here is
    // wider than the one the reference comparison uses.
    let ctx = 32;
    let (_keep, model, cfg, map) = fixture(11);
    let cuda = kernels::CudaBackend::new().expect("the card is opened");
    let mut engine =
        Qwen4ExpEngine::new(cuda, &model, &cfg, &map, ctx).expect("the engine on the card");
    let mut reference = Reference::new(&model, &cfg, &map, ctx);

    let tokens = [
        3u32, 7, 11, 2, 5, 9, 13, 17, 19, 23, 4, 6, 8, 10, 12, 14, 16, 18,
    ];
    for (pos, token) in tokens.iter().enumerate() {
        let want = reference.forward(*token, pos);
        let got = engine.forward(*token, pos).expect("the forward pass");
        let worst = distance(&want, &got);
        let allowed = tolerance(&want) * 10.0;
        assert!(
            worst < allowed,
            "token {token} at position {pos}: the card differs by {worst}, and {allowed} is allowed"
        );
    }
}

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn the_card_never_takes_more_than_the_plan_promised() {
    // The planner counts the keys and the values of the attention as buffers
    // of the device, and a cache that grows holds the buffer it grew from
    // while it copies. A plan that promised less room than the card takes is a
    // plan that fails on a machine that was told it fits, so the two are held
    // together on the card, where the bytes are real.
    let ctx = 1024;
    let (_keep, model, cfg, map) = fixture(11);
    let cuda = kernels::CudaBackend::new().expect("the card is opened");
    let mut engine =
        Qwen4ExpEngine::new(cuda, &model, &cfg, &map, ctx).expect("the engine on the card");
    for pos in 0..600 {
        engine
            .forward((pos * 7 % 23 + 2) as u32, pos)
            .expect("the forward pass");
    }
    let taken = engine.backend().device_bytes();

    let plan =
        model::plan_qwen4exp(&model, &cfg, &map, ctx, 8 * 1024 * 1024 * 1024).expect("the plan");
    let planned = plan.device.weights_bytes + plan.device.kv_bytes + plan.device.activation_bytes;
    assert!(
        planned >= taken,
        "the plan holds {planned} bytes and the card took {taken}"
    );
}

#[test]
fn the_best_pools_are_the_ones_a_sort_of_every_pool_would_keep() {
    // Ties, so that the tie-break by the pool itself is exercised: two pools
    // with the same score are told apart by their number, and the answer must
    // be the one a sort of the whole list gives.
    let scores = [0.5f32, 0.9, 0.9, 0.1, 0.7, 0.9, 0.2, 0.7, -1.0, 0.0];
    for n_top in 0..=scores.len() {
        let mut sorted: Vec<usize> = (0..scores.len()).collect();
        sorted.sort_by(|left, right| {
            scores[*right]
                .total_cmp(&scores[*left])
                .then(left.cmp(right))
        });
        sorted.truncate(n_top);
        assert_eq!(
            engine::qwen4exp_model::best_pools(&scores, scores.len(), n_top),
            sorted,
            "the best {n_top} pools"
        );
    }
    // A window that is shorter than the list of scores reads the pools that
    // exist and no other.
    assert_eq!(
        engine::qwen4exp_model::best_pools(&scores, 3, 2),
        vec![1, 2],
        "the third pool is not read"
    );
    // A budget of no pool at all keeps no pool.
    assert!(engine::qwen4exp_model::best_pools(&scores, scores.len(), 0).is_empty());
}

#[test]
fn a_second_sequence_after_a_reset_answers_what_the_first_one_answered() {
    // A session answers one call after another, and every call is a sequence of
    // its own. An engine that kept what the first sequence left behind would
    // answer the second one with the memory of the first.
    let ctx = 16;
    let (_keep, model, cfg, map) = fixture(11);
    let mut engine = Qwen4ExpEngine::new(CpuRefBackend::new(), &model, &cfg, &map, ctx)
        .expect("the engine is built");

    let tokens = [3u32, 7, 11, 2, 5, 9];
    let first: Vec<Vec<f32>> = tokens
        .iter()
        .enumerate()
        .map(|(pos, token)| engine.forward(*token, pos).expect("the first sequence"))
        .collect();

    engine.reset();

    for (pos, token) in tokens.iter().enumerate() {
        let again = engine.forward(*token, pos).expect("the second sequence");
        let worst = distance(&first[pos], &again);
        assert!(
            worst < tolerance(&first[pos]),
            "token {token} at position {pos} of the second sequence differs by {worst}, and the \
             first sequence is the answer it must repeat"
        );
    }
}

#[test]
fn a_sequence_read_without_a_reset_carries_the_one_before_it() {
    // The other half of the rule: the state is real, so the test above is not
    // passing because nothing is ever kept. Reading the same tokens again
    // without a reset answers something else.
    let ctx = 16;
    let (_keep, model, cfg, map) = fixture(11);
    let mut engine = Qwen4ExpEngine::new(CpuRefBackend::new(), &model, &cfg, &map, ctx)
        .expect("the engine is built");

    let tokens = [3u32, 7, 11, 2, 5, 9];
    let mut first = Vec::new();
    for (pos, token) in tokens.iter().enumerate() {
        first.push(engine.forward(*token, pos).expect("the first sequence"));
    }

    let mut carried = false;
    for (pos, token) in tokens.iter().enumerate() {
        let again = engine.forward(*token, pos).expect("the same tokens again");
        if distance(&first[pos], &again) > tolerance(&first[pos]) {
            carried = true;
        }
    }
    assert!(
        carried,
        "the same tokens read twice in a row answered the same, so the engine keeps no state and \
         a reset would change nothing"
    );
}
