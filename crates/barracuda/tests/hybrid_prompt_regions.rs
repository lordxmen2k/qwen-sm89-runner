//! Where the time of a prompt read in windows goes, region by region.
//!
//! This is a measurement and not a check: the regions are printed and nothing
//! is asserted about them. A measured run is slower than one that is not
//! measured — every device region is made idle before it and waited for after
//! it — so the numbers say what each region costs on its own and not what a
//! prompt costs in the product.
//!
//! It is ignored because it needs the 35B of this machine and a free NVIDIA
//! GPU:
//!
//! ```powershell
//! cargo test --release -p barracuda --test hybrid_prompt_regions -- --ignored --nocapture
//! ```
//!
//! | variable | default | meaning |
//! |---|---|---|
//! | `BARRACUDA_QWEN4EXP_MODEL` | the 35B of `G:\models\UD-IQ4_XS` | the model that is read |
//! | `BARRACUDA_HYBRID_TOKENS` | `256` | the tokens of the prompt |
//! | `BARRACUDA_HYBRID_WINDOW` | `64` | the tokens a window holds |
//! | `BARRACUDA_PROFILE_BUDGET_MIB` | `9913` | the bytes of weights the device may hold |

use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::Instant;

use engine::qwen4exp_model::Qwen4ExpEngine;
use gguf::GgufModel;
use kernels::{Backend, CudaBackend};
use model::qwen4exp::{validate, Qwen4ExpConfig};

/// The card, which the tests of this file may only use one at a time.
static CARD: Mutex<()> = Mutex::new(());

fn card() -> MutexGuard<'static, ()> {
    CARD.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn real_model() -> Option<PathBuf> {
    for name in [
        "BARRACUDA_QWEN4EXP_MODEL",
        "BARRACUDA_REAL_MODEL",
        "QWEN_SM89_REAL_MODEL",
    ] {
        if let Ok(value) = std::env::var(name) {
            let path = PathBuf::from(value);
            if path.is_file() {
                return Some(path);
            }
        }
    }
    let path = PathBuf::from(r"G:\models\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf");
    path.is_file().then_some(path)
}

fn number(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(default)
}

/// What one layer reads for one token, tensor by tensor: the shapes and the
/// types decide whether a part of a layer is worth reading for a whole window
/// at once, so this is printed before anything is measured.
///
/// It reads the header of the model and nothing else, so it needs neither the
/// card nor the weights.
///
/// ```powershell
/// cargo test --release -p barracuda --test hybrid_prompt_regions -- --ignored --nocapture the_weights_of_a_layer
/// ```
#[test]
#[ignore = "needs the local 35B model; run with --ignored"]
fn the_weights_of_a_layer_are_named() {
    let Some(path) = real_model() else {
        println!("no qwen4exp model on this machine: nothing was named");
        return;
    };
    let model = GgufModel::open(&path).expect("the model opens");
    let cfg = Qwen4ExpConfig::from_metadata(model.metadata(), &model).expect("the configuration");
    let map = validate(&model, &cfg).expect("the tensor map");
    let tensors = model.tensors().expect("the tensors are listed");
    println!(
        "embedding_length {} hc_count {} hc_dim {} hc_low_rank {} trunk_layers {}",
        cfg.embedding_length,
        cfg.hc_count,
        cfg.hc_dim(),
        cfg.hc_low_rank,
        cfg.trunk_layers
    );
    // The mixture of experts is the largest part of the model and the part a
    // window reads the most: how many experts there are, how many a token uses
    // and how wide one is decide whether the experts of a window are worth
    // holding from one window to the next.
    println!(
        "experts {} used {} expert_ffn {} shared_expert_ffn {}",
        cfg.expert_count,
        cfg.expert_used_count,
        cfg.expert_ffn_length,
        cfg.shared_expert_ffn_length
    );
    let mut names: Vec<String> = Vec::new();
    for (i, layer) in map.layers.iter().enumerate() {
        if i > 1 {
            break;
        }
        names.push(layer.hc_attn_norm.clone());
        names.push(layer.hc_attn_down_inject.clone());
        names.push(layer.hc_attn_up.clone());
        names.push(layer.hc_ffn_norm.clone());
        names.push(layer.hc_ffn_down_inject.clone());
        names.push(layer.hc_ffn_up.clone());
        match &layer.attention {
            model::qwen4exp::Qwen4ExpAttention::Linear {
                qkv_gate,
                beta_alpha,
                conv,
                out,
                norm,
                ..
            } => {
                names.push(qkv_gate.clone());
                names.push(beta_alpha.clone());
                names.push(conv.clone());
                names.push(out.clone());
                names.push(norm.clone());
            }
            model::qwen4exp::Qwen4ExpAttention::Full {
                q, k, v, output, ..
            } => {
                names.push(q.clone());
                names.push(k.clone());
                names.push(v.clone());
                names.push(output.clone());
            }
        }
        // The experts of the first layer, so that the bytes of one expert and
        // the bytes of a whole layer can be read from the shapes.
        if i == 0 {
            names.push(layer.moe.router.clone());
            names.push(layer.moe.gate_experts.clone());
            names.push(layer.moe.up_experts.clone());
            names.push(layer.moe.down_experts.clone());
            for shared in [
                layer.moe.shared_gate_input.clone(),
                layer.moe.shared_gate.clone(),
                layer.moe.shared_up.clone(),
                layer.moe.shared_down.clone(),
            ]
            .into_iter()
            .flatten()
            {
                names.push(shared);
            }
        }
    }
    for name in &names {
        match tensors.iter().find(|t| t.info.name == *name) {
            Some(t) => println!("{} | {:?} | {:?}", name, t.info.dims, t.info.ggml_type),
            None => println!("{name} | missing"),
        }
    }
    // The first sparse attention layer, with every tensor its projections and
    // its indexer read: the shapes of these decide what a window of them costs,
    // and the first two layers of this model are both linear.
    println!(
        "attention: heads {} kv_heads {} head_dim {} rope_dim {} sections {:?}",
        cfg.head_count,
        cfg.head_count_kv,
        cfg.key_length,
        cfg.rope_dimension_count,
        cfg.rope_sections
    );
    println!(
        "indexer: dim {} heads {} kpool {} top_k {}",
        cfg.indexer_dim, cfg.indexer_heads, cfg.indexer_kpool, cfg.indexer_top_k
    );
    for (i, layer) in map.layers.iter().enumerate() {
        let model::qwen4exp::Qwen4ExpAttention::Full {
            q,
            k,
            v,
            q_norm,
            k_norm,
            output,
            index_q,
            index_k,
            index_q_norm,
            index_k_norm,
        } = &layer.attention
        else {
            continue;
        };
        println!("the first attention layer is layer {i}");
        for name in [
            q,
            k,
            v,
            q_norm,
            k_norm,
            output,
            index_q,
            index_k,
            index_q_norm,
            index_k_norm,
        ] {
            match tensors.iter().find(|t| t.info.name == *name) {
                Some(t) => println!("{} | {:?} | {:?}", name, t.info.dims, t.info.ggml_type),
                None => println!("{name} | missing"),
            }
        }
        break;
    }
}

#[test]
#[ignore = "needs the local 35B model and a free NVIDIA GPU; run with --ignored"]
fn the_regions_of_a_prompt_read_in_windows_are_measured() {
    let Some(path) = real_model() else {
        println!("no qwen4exp model on this machine: nothing was measured");
        return;
    };
    let _card = card();
    let tokens = number("BARRACUDA_HYBRID_TOKENS", 256);
    let window = number("BARRACUDA_HYBRID_WINDOW", 64);
    let budget_mib = number("BARRACUDA_PROFILE_BUDGET_MIB", 9913);
    let ctx = tokens + 64;

    let model = GgufModel::open(&path).expect("the model opens");
    let cfg = Qwen4ExpConfig::from_metadata(model.metadata(), &model).expect("the configuration");
    let map = validate(&model, &cfg).expect("the tensor map");
    let backend = CudaBackend::new().expect("the card opens");
    let mut engine = Qwen4ExpEngine::with_weight_budget(
        backend,
        &model,
        &cfg,
        &map,
        ctx,
        budget_mib * 1024 * 1024,
    )
    .expect("the engine is built");
    // The window this test measures is the one it was asked for, and not the
    // one the engine would read by default: a reader who sets the variable
    // and reads the table has to be measuring what they set.
    engine.set_prompt_window(window);
    println!("model: {}", path.display());
    println!(
        "tokens: {tokens}, window: {window}, device budget: {budget_mib} MiB, recording: {}",
        engine.capture_plan().name()
    );

    let vocab = cfg.vocab_size as u32;
    let prompt: Vec<u32> = (0..tokens as u32)
        .map(|t| 100 + (t * 7) % (vocab - 100).max(1))
        .collect();

    // A first reading of the prompt, so that what is measured is not the page
    // cache of the file and the first upload of every weight.
    engine
        .forward_prompt(&prompt, 0)
        .expect("the warm-up reads");
    engine.reset();

    engine.set_region_timing(true);
    engine.record_expert_use(true);
    engine.reset_stats();
    let start = Instant::now();
    engine
        .forward_prompt(&prompt, 0)
        .expect("the prompt is read");
    let wall = start.elapsed();
    // The times are read before the timer is stopped: stopping it forgets them.
    let regions = engine.region_times();
    engine.set_region_timing(false);
    let measured: u64 = regions.iter().map(|(_, _, nanos)| *nanos).sum();
    println!(
        "the measured prompt took {:.3} s of wall time and {:.3} s inside the regions",
        wall.as_secs_f64(),
        measured as f64 / 1e9
    );
    println!("region | calls | total ms | ms a call | share");
    for (name, calls, nanos) in &regions {
        let total = *nanos as f64 / 1e6;
        let each = total / (*calls).max(1) as f64;
        let share = if measured == 0 {
            0.0
        } else {
            100.0 * *nanos as f64 / measured as f64
        };
        println!("{name} | {calls} | {total:.1} | {each:.3} | {share:.1}%");
    }
    println!("the prompt is {tokens} tokens in windows of {window}");

    // What the expert cache could hold, beside what the prompt asked it to
    // hold. A prompt that touches more distinct experts than the slab has slots
    // asks for some of them again, and the uploads above are the price of that.
    println!(
        "expert cache: {} slots of {} bytes, holding {} experts, budget {:?}",
        engine.expert_slots(),
        engine.expert_slot_bytes(),
        engine.resident_experts(),
        engine.expert_budget().map(|bytes| bytes / (1024 * 1024))
    );
    if let Some(record) = engine.expert_use() {
        let mut distinct = 0usize;
        let mut widest = 0usize;
        for layer in 0..cfg.trunk_layers {
            let mut seen = std::collections::BTreeSet::new();
            for experts in record.layer(layer) {
                seen.extend(experts.iter().copied());
            }
            distinct += seen.len();
            widest = widest.max(seen.len());
        }
        println!(
            "the prompt touched {distinct} distinct experts of the {} layers, at most {widest} in one layer",
            cfg.trunk_layers
        );

        // What the gather of the experts streams. A kernel reads a matrix once
        // for every slice of tokens routed to it, so the bytes are the passes
        // times the size of the matrix and not the distinct experts times it: a
        // group of seventeen tokens is one pass of twenty and three of eight.
        // The width of a slice belongs to the kernel, and it is not the same
        // for every matrix of an expert.
        let tensors = model.tensors().expect("the tensors are listed");
        let mut matrices: Vec<(usize, usize)> = Vec::new();
        for name in [
            &map.layers[0].moe.gate_experts,
            &map.layers[0].moe.up_experts,
            &map.layers[0].moe.down_experts,
        ] {
            let tensor = tensors
                .iter()
                .find(|t| t.info.name == *name)
                .expect("the tensor of the experts is there");
            let cols = tensor.info.dims[0] as u64;
            let rows = tensor.info.dims[1] as usize;
            let bytes = rows
                * quant::byte_len(tensor.info.ggml_type, cols)
                    .expect("the type of the experts has a size") as usize;
            let ty = quant::GgmlType::from_id(tensor.info.ggml_type)
                .expect("the type of the experts is known");
            matrices.push((bytes, kernels::cuda::gather_vectors_per_pass(ty)));
        }
        let one_expert: usize = matrices.iter().map(|(bytes, _)| *bytes).sum();
        let mut passes_of = vec![0usize; matrices.len()];
        for layer in 0..cfg.trunk_layers {
            for chunk in record.layer(layer).chunks(window.max(1)) {
                let mut tokens_of = std::collections::BTreeMap::new();
                for experts in chunk {
                    for expert in experts {
                        *tokens_of.entry(*expert).or_insert(0usize) += 1;
                    }
                }
                for (at, (_, per_pass)) in matrices.iter().enumerate() {
                    passes_of[at] += tokens_of
                        .values()
                        .map(|n| n.div_ceil(*per_pass))
                        .sum::<usize>();
                }
            }
        }
        let streamed: usize = matrices
            .iter()
            .zip(passes_of.iter())
            .map(|((bytes, _), passes)| bytes * passes)
            .sum();
        let experts_ms = regions
            .iter()
            .find(|(name, _, _)| name == "window_tail:experts")
            .map(|(_, _, nanos)| *nanos as f64 / 1e6)
            .unwrap_or(0.0);
        println!(
            "the gather streamed {} MiB of weights, {:.1} GB/s over {experts_ms:.1} ms, of {one_expert} bytes an expert",
            streamed / (1024 * 1024),
            if experts_ms > 0.0 {
                streamed as f64 / 1e9 / (experts_ms / 1e3)
            } else {
                0.0
            }
        );
        println!(
            "  passes: {}",
            matrices
                .iter()
                .zip(passes_of.iter())
                .map(|((bytes, per_pass), passes)| format!(
                    "{passes} of {bytes} bytes in slices of {per_pass}"
                ))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    engine.record_expert_use(false);

    // What the device was asked to do for the whole prompt, whatever the
    // regions measured: a launch the regions do not name is still a launch.
    if let Some(stats) = engine.stats() {
        // The time of the uploads is printed beside their size, because the
        // size alone does not say what they cost: a weight that is uploaded
        // once a prompt is cheap, and the same weight uploaded once a window
        // is most of the prompt.
        let upload_ms = stats.upload_nanos as f64 / 1e6;
        let upload_mib = stats.upload_bytes as f64 / (1024.0 * 1024.0);
        println!(
            "\nuploads: {} MiB in {:.1} ms ({:.2} GiB/s), downloads: {} MiB in {:.1} ms, launches: {}",
            stats.upload_bytes / (1024 * 1024),
            upload_ms,
            if upload_ms > 0.0 {
                upload_mib / 1024.0 / (upload_ms / 1e3)
            } else {
                0.0
            },
            stats.download_bytes / (1024 * 1024),
            stats.download_nanos as f64 / 1e6,
            stats.launches
        );
    }
    if let Some(mut sites) = engine.backend().upload_sites() {
        sites.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.name.cmp(&b.name)));
        println!("upload site | calls | MiB | ms | GiB/s");
        for site in &sites {
            let mib = site.bytes as f64 / (1024.0 * 1024.0);
            let ms = site.nanos as f64 / 1e6;
            println!(
                "{} | {} | {mib:.1} | {ms:.1} | {:.2}",
                site.name,
                site.calls,
                if ms > 0.0 {
                    mib / 1024.0 / (ms / 1e3)
                } else {
                    0.0
                }
            );
        }
    }
    if let Some(mut names) = engine.backend().launch_histogram() {
        names.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        println!("kernel | launches | per token");
        for (name, count) in &names {
            println!("{name} | {count} | {:.1}", *count as f64 / tokens as f64);
        }
    }
}
