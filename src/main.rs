mod generate;

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use engine::{sample_greedy, sample_top_k_top_p, Engine, Rng};
use gguf::GgufModel;
use kernels::{Backend, CpuRefBackend, CudaBackend, VERIFY_MAX_ABS_LOGIT_DIFF};
use model::{plan, validate, ArchConfig, LayerMap};
use qwen_sm89_runner::model_ref;
use quant::GgmlType;
use tokenizer::Tokenizer;

use generate::GenerateArgs;

#[derive(Parser)]
#[command(name = "qwen-sm89-runner", about = "Qwen GGUF inference on sm_89")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

/// How a subcommand names the model it should use.
///
/// The positional argument is optional: with no model given, the built-in test
/// model is used. A reference that is already on disk is never downloaded
/// again, so the first run fetches and every later run reuses.
#[derive(clap::Args, Clone, Debug)]
struct ModelArgs {
    /// A local path, owner/name:file.gguf or owner/name on Hugging Face, or an https URL.
    /// Defaults to unsloth/Qwen3-0.6B-GGUF:Qwen3-0.6B-IQ4_XS.gguf
    model: Option<String>,
    /// Directory a downloaded model is written to (default: G:\models)
    #[arg(long)]
    models_dir: Option<PathBuf>,
    /// Expected sha256 of the model file; verified whenever it is given
    #[arg(long)]
    sha256: Option<String>,
}

#[derive(Subcommand)]
enum Command {
    /// Print architecture, dimensions, tensor and quant summary
    Info {
        #[command(flatten)]
        model: ModelArgs,
    },
    /// Print the VRAM budget for a context length without allocating anything
    Plan {
        #[command(flatten)]
        model: ModelArgs,
        #[arg(long, default_value_t = 4096)]
        ctx: usize,
        #[arg(long, default_value_t = 12282)]
        vram_mb: usize,
    },
    /// Print the token ids for a piece of text and the detokenized round trip
    Tokenize {
        #[command(flatten)]
        model: ModelArgs,
        /// The text to tokenize; give it positionally after the model, or with
        /// --text when the model is left to its default
        text: Option<String>,
        /// The text to tokenize, as a flag
        #[arg(long = "text")]
        text_flag: Option<String>,
        /// Wrap the text in the Qwen ChatML template before encoding
        #[arg(long)]
        chat: bool,
    },
    /// Run the prompt and write the final-position logits as little-endian f32
    Logits {
        #[command(flatten)]
        model: ModelArgs,
        #[arg(long, default_value = "The capital of France is")]
        prompt: String,
        #[arg(long)]
        chat: bool,
        #[arg(long, default_value_t = 512)]
        ctx: usize,
        /// Destination file for the raw f32 logits
        #[arg(long)]
        out: PathBuf,
    },
    /// Run the model on the CPU reference backend and print the continuation
    Generate {
        #[command(flatten)]
        model: ModelArgs,
        /// The prompt text
        #[arg(long, default_value = "The capital of France is")]
        prompt: String,
        /// Wrap the prompt in the Qwen ChatML template
        #[arg(long)]
        chat: bool,
        /// Maximum number of tokens to generate
        #[arg(long, default_value_t = 32)]
        n_predict: usize,
        #[arg(long, default_value_t = 512)]
        ctx: usize,
        /// Sampling temperature; 0 selects greedy decoding
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 40)]
        top_k: usize,
        #[arg(long, default_value_t = 0.95)]
        top_p: f32,
        #[arg(long, default_value_t = 0)]
        seed: u64,
    },
    /// Generate text and stream it to stdout
    Run {
        #[command(flatten)]
        model: ModelArgs,
        #[arg(long, default_value = "Hello")]
        prompt: String,
        #[arg(long, default_value_t = 4096)]
        ctx: usize,
        #[arg(long, default_value_t = 64)]
        max_tokens: usize,
        #[arg(long, default_value_t = 0.0)]
        temp: f32,
        #[arg(long, default_value_t = 0)]
        top_k: usize,
        #[arg(long, default_value_t = 1.0)]
        top_p: f32,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Wrap the prompt in the ChatML template
        #[arg(long)]
        chat: bool,
        #[arg(long, default_value = "cuda")]
        backend: String,
        #[arg(long, default_value_t = 12282)]
        vram_mb: usize,
        /// Print the generated token ids to stderr
        #[arg(long)]
        print_tokens: bool,
    },
    /// Compare the CPU reference against CUDA on the same prompt
    Verify {
        #[command(flatten)]
        model: ModelArgs,
        #[arg(long, default_value = "Hello")]
        prompt: String,
        #[arg(long, default_value_t = 512)]
        ctx: usize,
        #[arg(long, default_value_t = 4)]
        steps: usize,
        #[arg(long, default_value_t = 12282)]
        vram_mb: usize,
    },
    /// Measure prefill and decode throughput
    Bench {
        #[command(flatten)]
        model: ModelArgs,
        #[arg(long, default_value = "Hello")]
        prompt: String,
        #[arg(long, default_value_t = 2048)]
        ctx: usize,
        #[arg(long, default_value_t = 64)]
        decode_tokens: usize,
        #[arg(long, default_value = "cuda")]
        backend: String,
        #[arg(long, default_value_t = 12282)]
        vram_mb: usize,
    },
    /// Download the model if it is missing, then print the path it resolved to
    Fetch {
        #[command(flatten)]
        model: ModelArgs,
    },
}

/// Exit codes: 3 model or format, 4 GPU, 5 verification mismatch.
#[derive(Debug)]
enum CliError {
    Model(String),
    Gpu(String),
    Verify(String),
}

impl CliError {
    fn code(&self) -> u8 {
        match self {
            CliError::Model(_) => 3,
            CliError::Gpu(_) => 4,
            CliError::Verify(_) => 5,
        }
    }
}

impl std::fmt::Display for CliError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CliError::Model(m) | CliError::Gpu(m) | CliError::Verify(m) => write!(f, "{m}"),
        }
    }
}

/// Which backend a subcommand should run on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BackendChoice {
    Cuda,
    Cpu,
}

impl BackendChoice {
    fn parse(name: &str) -> Result<BackendChoice, CliError> {
        match name {
            "cuda" => Ok(BackendChoice::Cuda),
            "cpu" => Ok(BackendChoice::Cpu),
            other => Err(CliError::Model(format!(
                "unknown backend {other}; expected cuda or cpu"
            ))),
        }
    }
}

fn quant_histogram(types: &[u32]) -> BTreeMap<String, usize> {
    let mut out: BTreeMap<String, usize> = BTreeMap::new();
    for t in types {
        let name = match GgmlType::from_id(*t) {
            Ok(ty) => format!("{ty:?}"),
            Err(_) => format!("unsupported({t})"),
        };
        *out.entry(name).or_insert(0) += 1;
    }
    out
}

fn mib(bytes: usize) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

/// Turn a model reference into a path on disk, downloading it only when it is
/// not already there. With no reference given, the built-in test model is used.
fn resolve_model(args: &ModelArgs) -> Result<PathBuf, CliError> {
    let spec = args.model.as_deref().unwrap_or(model_ref::DEFAULT_MODEL);
    let dir = args
        .models_dir
        .clone()
        .unwrap_or_else(model_ref::default_models_dir);
    model_ref::resolve(spec, &dir, args.sha256.as_deref()).map_err(CliError::Model)
}

/// Returns (argmax, max absolute difference) when both backends agree on the
/// argmax, and an error describing the mismatch when they do not.
fn compare_logits(cpu: &[f32], gpu: &[f32]) -> Result<(u32, f32), String> {
    if cpu.len() != gpu.len() {
        return Err(format!(
            "cpu produced {} logits, cuda produced {}",
            cpu.len(),
            gpu.len()
        ));
    }
    if cpu.is_empty() {
        return Err("both backends produced no logits to compare".to_owned());
    }
    let mut worst = 0.0f32;
    for (a, b) in cpu.iter().zip(gpu.iter()) {
        worst = worst.max((a - b).abs());
    }
    let c = sample_greedy(cpu);
    let g = sample_greedy(gpu);
    if c != g {
        return Err(format!(
            "argmax mismatch: cpu {c}, cuda {g}, max abs diff {worst}"
        ));
    }
    Ok((c, worst))
}

/// Opens the model and reads its architecture. This does not validate the
/// tensor roles, so `info` and `plan` still work on a model the engine could
/// not run.
fn with_model<T>(
    path: &Path,
    f: impl FnOnce(&GgufModel, &ArchConfig) -> Result<T, CliError>,
) -> Result<T, CliError> {
    let model = GgufModel::open(path).map_err(|e| CliError::Model(e.to_string()))?;
    let cfg = ArchConfig::from_metadata(model.metadata(), &model)
        .map_err(|e| CliError::Model(e.to_string()))?;
    f(&model, &cfg)
}

/// Opens the model and maps its tensor roles, which the engine needs.
fn with_layer_map<T>(
    path: &Path,
    f: impl FnOnce(&GgufModel, &ArchConfig, &LayerMap) -> Result<T, CliError>,
) -> Result<T, CliError> {
    with_model(path, |m, cfg| {
        let map = validate(m, cfg).map_err(|e| CliError::Model(e.to_string()))?;
        f(m, cfg, &map)
    })
}

fn require_fit(
    model: &GgufModel,
    cfg: &ArchConfig,
    ctx: usize,
    vram_mb: usize,
) -> Result<(), CliError> {
    let available = vram_mb.saturating_mul(1024 * 1024);
    let p = plan(model, cfg, ctx, available).map_err(|e| CliError::Model(e.to_string()))?;
    if !p.fits {
        return Err(CliError::Model(format!(
            "the model does not fit in {vram_mb} MiB at context {ctx}; \
             weights {:.0} MiB, kv {:.0} MiB, total {:.0} MiB",
            mib(p.weights_bytes),
            mib(p.kv_bytes),
            mib(p.total_bytes)
        )));
    }
    Ok(())
}

struct RunOpts {
    prompt_ids: Vec<u32>,
    ctx: usize,
    max_tokens: usize,
    temp: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
    print_tokens: bool,
}

fn run_with<B: Backend>(
    backend: B,
    model: &GgufModel,
    cfg: &ArchConfig,
    map: &LayerMap,
    tk: &Tokenizer,
    opts: &RunOpts,
) -> Result<(), String> {
    if opts.prompt_ids.is_empty() {
        return Err("the prompt produced no tokens".to_owned());
    }
    if opts.prompt_ids.len() >= opts.ctx {
        return Err(format!(
            "the prompt is {} tokens and the context is {}",
            opts.prompt_ids.len(),
            opts.ctx
        ));
    }
    let mut engine =
        Engine::new(backend, model, cfg, map, opts.ctx).map_err(|e| e.to_string())?;

    let mut pos = 0usize;
    let mut logits = Vec::new();
    for id in &opts.prompt_ids {
        logits = engine.forward(*id, pos).map_err(|e| e.to_string())?;
        pos += 1;
    }

    let mut rng = Rng::new(opts.seed);
    let mut generated: Vec<u32> = Vec::new();
    let mut printed = 0usize;
    let mut stdout = std::io::stdout();

    for _ in 0..opts.max_tokens {
        if pos >= opts.ctx {
            break;
        }
        let next = if opts.temp <= 0.0 {
            sample_greedy(&logits)
        } else {
            sample_top_k_top_p(&logits, opts.top_k, opts.top_p, opts.temp, &mut rng)
        };
        if Some(next) == tk.eos() {
            break;
        }
        generated.push(next);

        // Decode the whole sequence and print only the new suffix. A token that
        // ends mid UTF-8 sequence makes decode fail, so nothing is printed until
        // the sequence is complete.
        if let Ok(full) = tk.decode(&generated) {
            if full.len() > printed && full.is_char_boundary(printed) {
                let _ = stdout.write_all(full[printed..].as_bytes());
                let _ = stdout.flush();
                printed = full.len();
            }
        }

        logits = engine.forward(next, pos).map_err(|e| e.to_string())?;
        pos += 1;
    }
    let _ = writeln!(stdout);

    if opts.print_tokens {
        eprintln!("tokens: {generated:?}");
    }
    Ok(())
}

fn verify_with(
    model: &GgufModel,
    cfg: &ArchConfig,
    map: &LayerMap,
    prompt_ids: &[u32],
    ctx: usize,
    steps: usize,
) -> Result<(), CliError> {
    if prompt_ids.len() + steps >= ctx {
        return Err(CliError::Model(format!(
            "prompt {} + steps {steps} does not fit in context {ctx}",
            prompt_ids.len()
        )));
    }
    let mut cpu = Engine::new(CpuRefBackend::new(), model, cfg, map, ctx)
        .map_err(|e| CliError::Model(e.to_string()))?;
    let gpu_backend = CudaBackend::new().map_err(|e| CliError::Gpu(e.to_string()))?;
    let mut gpu = Engine::new(gpu_backend, model, cfg, map, ctx)
        .map_err(|e| CliError::Gpu(e.to_string()))?;
    verify_pair(&mut cpu, &mut gpu, prompt_ids, steps)
}

/// Runs the same prompt through two engines and compares them step by step.
/// The two backends are generic so the comparison logic can be exercised
/// without a card.
fn verify_pair<A: Backend, B: Backend>(
    cpu: &mut Engine<A>,
    gpu: &mut Engine<B>,
    prompt_ids: &[u32],
    steps: usize,
) -> Result<(), CliError> {
    let mut max_diff = 0.0f32;
    let mut token = 0u32;

    for (i, id) in prompt_ids.iter().enumerate() {
        let lc = cpu.forward(*id, i).map_err(|e| CliError::Model(e.to_string()))?;
        let lg = gpu.forward(*id, i).map_err(|e| CliError::Gpu(e.to_string()))?;
        let (next, diff) = compare_logits(&lc, &lg)
            .map_err(|e| CliError::Verify(format!("prefill step {i} (token {id}): {e}")))?;
        println!("prefill {i:<4} token {id:<7} argmax {next:<7} max|diff| {diff:.6}");
        max_diff = max_diff.max(diff);
        token = next;
    }

    let mut pos = prompt_ids.len();
    for s in 0..steps {
        let lc = cpu.forward(token, pos).map_err(|e| CliError::Model(e.to_string()))?;
        let lg = gpu.forward(token, pos).map_err(|e| CliError::Gpu(e.to_string()))?;
        let (next, diff) = compare_logits(&lc, &lg)
            .map_err(|e| CliError::Verify(format!("decode step {s} (token {token}): {e}")))?;
        println!("decode  {s:<4} token {token:<7} argmax {next:<7} max|diff| {diff:.6}");
        max_diff = max_diff.max(diff);
        token = next;
        pos += 1;
    }

    println!("max abs logit diff : {max_diff:.6} (threshold {VERIFY_MAX_ABS_LOGIT_DIFF})");
    if max_diff > VERIFY_MAX_ABS_LOGIT_DIFF {
        return Err(CliError::Verify(format!(
            "max abs logit diff {max_diff} exceeds the threshold {VERIFY_MAX_ABS_LOGIT_DIFF}. \
             Do not raise the threshold: run the per-op tests in crates/kernels/tests/cuda_ops.rs \
             to find which kernel drifts."
        )));
    }
    println!("PASS: argmax identical at every step");
    Ok(())
}

fn run(cli: Cli) -> Result<(), CliError> {
    match cli.command {
        Command::Info { model } => {
            let path = resolve_model(&model)?;
            with_model(&path, |m, cfg| {
                let tensors = m.tensors().map_err(|e| CliError::Model(e.to_string()))?;
                println!("file            : {}", path.display());
                println!("architecture    : {}", cfg.arch);
                println!("layers          : {}", cfg.block_count);
                println!("embedding       : {}", cfg.embedding_length);
                println!("ffn             : {}", cfg.feed_forward_length);
                println!("heads q/kv      : {} / {}", cfg.head_count, cfg.head_count_kv);
                println!("head dim k/v    : {} / {}", cfg.key_length, cfg.value_length);
                println!("rope dims       : {}", cfg.rope_dimension_count);
                println!("rope theta      : {}", cfg.rope_theta);
                println!("rms eps         : {:e}", cfg.rms_norm_eps);
                println!("vocab           : {}", cfg.vocab_size);
                println!("qk norm         : {}", cfg.has_qk_norm);
                println!("tied output     : {}", cfg.tied_output);
                println!("tensors         : {}", tensors.len());

                let types: Vec<u32> = tensors.iter().map(|t| t.info.ggml_type).collect();
                let total: usize = tensors.iter().map(|t| t.data.len()).sum();
                println!("weights on disk : {:.2} GiB", mib(total) / 1024.0);
                println!("quant histogram :");
                for (name, count) in quant_histogram(&types) {
                    println!("  {name:<18} {count}");
                }
                Ok(())
            })
        }

        Command::Plan {
            model,
            ctx,
            vram_mb,
        } => {
            let path = resolve_model(&model)?;
            with_model(&path, |m, cfg| {
                let available = vram_mb.saturating_mul(1024 * 1024);
                let p = plan(m, cfg, ctx, available).map_err(|e| CliError::Model(e.to_string()))?;
                println!("context         : {ctx}");
                println!("available VRAM  : {:.2} MiB", mib(available));
                println!("weights         : {:.2} MiB", mib(p.weights_bytes));
                println!("kv cache        : {:.2} MiB", mib(p.kv_bytes));
                println!("activations     : {:.2} MiB", mib(p.activation_bytes));
                println!("cuda context    : {:.2} MiB", mib(p.context_allowance_bytes));
                println!("reserve         : {:.2} MiB", mib(p.reserve_bytes));
                println!("total           : {:.2} MiB", mib(p.total_bytes));
                println!("fits            : {}", p.fits);
                match p.max_ctx_that_fits {
                    Some(max) => println!("max ctx at this VRAM : {max}"),
                    None if p.weights_bytes >= available => {
                        println!("max ctx at this VRAM : none, the weights alone exceed the budget")
                    }
                    None => println!(
                        "max ctx at this VRAM : none, the fixed overhead does not fit \
                         ({:.0} MiB cuda context + {:.0} MiB reserve)",
                        mib(p.context_allowance_bytes),
                        mib(p.reserve_bytes)
                    ),
                }
                if !p.fits {
                    return Err(CliError::Model(format!(
                        "model does not fit at context {ctx}"
                    )));
                }
                Ok(())
            })
        }

        Command::Tokenize {
            model,
            text,
            text_flag,
            chat,
        } => {
            let text = text.or(text_flag).ok_or_else(|| {
                CliError::Model(
                    "no text to tokenize; pass it after the model, or use --text when the \
                     model is left to its default"
                        .to_string(),
                )
            })?;
            let path = resolve_model(&model)?;
            with_model(&path, |m, _| {
                let tok = Tokenizer::from_metadata(m.metadata())
                    .map_err(|e| CliError::Model(e.to_string()))?;
                let rendered = generate::build_prompt(&tok, &text, chat);
                let ids = tok.encode(&rendered).map_err(|e| CliError::Model(e.to_string()))?;
                println!("tokens   : {}", ids.len());
                println!(
                    "ids      : {}",
                    ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" ")
                );
                println!(
                    "roundtrip: {}",
                    tok.decode(&ids).map_err(|e| CliError::Model(e.to_string()))?
                );
                Ok(())
            })
        }

        Command::Logits {
            model,
            prompt,
            chat,
            ctx,
            out,
        } => {
            let path = resolve_model(&model)?;
            generate::dump_logits(
                &GenerateArgs {
                    model: path,
                    prompt,
                    chat,
                    n_predict: 0,
                    ctx,
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 0.0,
                    seed: 0,
                },
                &out,
            )
            .map_err(CliError::Model)
        }

        Command::Generate {
            model,
            prompt,
            chat,
            n_predict,
            ctx,
            temperature,
            top_k,
            top_p,
            seed,
        } => {
            let path = resolve_model(&model)?;
            generate::run(&GenerateArgs {
                model: path,
                prompt,
                chat,
                n_predict,
                ctx,
                temperature,
                top_k,
                top_p,
                seed,
            })
            .map_err(CliError::Model)
        }

        Command::Run {
            model,
            prompt,
            ctx,
            max_tokens,
            temp,
            top_k,
            top_p,
            seed,
            chat,
            backend,
            vram_mb,
            print_tokens,
        } => {
            // The backend name is checked before the model is opened so a typo
            // is reported immediately.
            let choice = BackendChoice::parse(&backend)?;
            let path = resolve_model(&model)?;
            with_layer_map(&path, |m, cfg, map| {
                let tk = Tokenizer::from_metadata(m.metadata())
                    .map_err(|e| CliError::Model(e.to_string()))?;
                let text = generate::build_prompt(&tk, &prompt, chat);
                let prompt_ids = tk.encode(&text).map_err(|e| CliError::Model(e.to_string()))?;
                let opts = RunOpts {
                    prompt_ids,
                    ctx,
                    max_tokens,
                    temp,
                    top_k,
                    top_p,
                    seed,
                    print_tokens,
                };
                match choice {
                    BackendChoice::Cuda => {
                        require_fit(m, cfg, ctx, vram_mb)?;
                        let b = CudaBackend::new().map_err(|e| CliError::Gpu(e.to_string()))?;
                        run_with(b, m, cfg, map, &tk, &opts).map_err(CliError::Gpu)
                    }
                    BackendChoice::Cpu => {
                        run_with(CpuRefBackend::new(), m, cfg, map, &tk, &opts)
                            .map_err(CliError::Model)
                    }
                }
            })
        }

        Command::Verify {
            model,
            prompt,
            ctx,
            steps,
            vram_mb,
        } => {
            let path = resolve_model(&model)?;
            with_layer_map(&path, |m, cfg, map| {
                require_fit(m, cfg, ctx, vram_mb)?;
                let tk = Tokenizer::from_metadata(m.metadata())
                    .map_err(|e| CliError::Model(e.to_string()))?;
                let prompt_ids = tk.encode(&prompt).map_err(|e| CliError::Model(e.to_string()))?;
                verify_with(m, cfg, map, &prompt_ids, ctx, steps)
            })
        }

        Command::Fetch { model } => {
            let path = resolve_model(&model)?;
            println!("{}", path.display());
            Ok(())
        }

        Command::Bench {
            model,
            prompt,
            ctx,
            decode_tokens,
            backend,
            vram_mb,
        } => {
            // The backend name is checked before the model is opened so a typo
            // is reported immediately.
            let choice = BackendChoice::parse(&backend)?;
            let path = resolve_model(&model)?;
            with_layer_map(&path, |m, cfg, map| {
                let tk = Tokenizer::from_metadata(m.metadata())
                    .map_err(|e| CliError::Model(e.to_string()))?;
                let prompt_ids = tk
                    .encode(&prompt)
                    .map_err(|e| CliError::Model(e.to_string()))?;
                println!("backend       : {backend}");
                match choice {
                    BackendChoice::Cuda => {
                        require_fit(m, cfg, ctx, vram_mb)?;
                        let b = CudaBackend::new().map_err(|e| CliError::Gpu(e.to_string()))?;
                        bench_with(b, m, cfg, map, &prompt_ids, ctx, decode_tokens)
                            .map_err(CliError::Gpu)
                    }
                    BackendChoice::Cpu => bench_with(
                        CpuRefBackend::new(),
                        m,
                        cfg,
                        map,
                        &prompt_ids,
                        ctx,
                        decode_tokens,
                    )
                    .map_err(CliError::Model),
                }
            })
        }
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(e.code())
        }
    }
}

/// What a bench run measured. Every field is a measurement, not an estimate.
struct BenchReport {
    load_s: f64,
    prefill_tokens: usize,
    prefill_s: f64,
    decode_tokens: usize,
    decode_s: f64,
    device_bytes: usize,
}

impl BenchReport {
    fn prefill_line(&self) -> String {
        let rate = self.prefill_tokens as f64 / self.prefill_s.max(1e-9);
        format!(
            "prefill       : {:>6} tokens in {:>7.3} s ({:>7.2} tok/s)",
            self.prefill_tokens, self.prefill_s, rate
        )
    }

    fn decode_line(&self) -> String {
        let rate = self.decode_tokens as f64 / self.decode_s.max(1e-9);
        let ms = self.decode_s * 1000.0 / self.decode_tokens.max(1) as f64;
        format!(
            "decode        : {:>6} tokens in {:>7.3} s ({:>7.2} tok/s, {:>7.2} ms/token)",
            self.decode_tokens, self.decode_s, rate, ms
        )
    }
}

/// Runs a prompt through the engine and measures what it costs.
///
/// The measurement covers the whole decode path: every token is a full forward
/// pass, and the logits are downloaded to the host on every step, so the
/// numbers include the transfer.
fn bench_with<B: Backend>(
    backend: B,
    model: &GgufModel,
    cfg: &ArchConfig,
    map: &LayerMap,
    prompt_ids: &[u32],
    ctx: usize,
    decode_tokens: usize,
) -> Result<(), String> {
    if prompt_ids.is_empty() {
        return Err("the prompt produced no tokens".to_owned());
    }
    if decode_tokens == 0 {
        return Err("nothing to decode; --decode-tokens must be at least 1".to_owned());
    }
    if prompt_ids.len() + decode_tokens > ctx {
        return Err(format!(
            "prompt {} + decode {decode_tokens} does not fit in context {ctx}",
            prompt_ids.len()
        ));
    }

    let t_load = std::time::Instant::now();
    let mut engine = Engine::new(backend, model, cfg, map, ctx).map_err(|e| e.to_string())?;
    let load_s = t_load.elapsed().as_secs_f64();

    let t_pre = std::time::Instant::now();
    let mut logits = Vec::new();
    for (i, id) in prompt_ids.iter().enumerate() {
        logits = engine.forward(*id, i).map_err(|e| e.to_string())?;
    }
    let prefill_s = t_pre.elapsed().as_secs_f64();

    let mut pos = prompt_ids.len();
    let t_dec = std::time::Instant::now();
    for _ in 0..decode_tokens {
        let next = sample_greedy(&logits);
        logits = engine.forward(next, pos).map_err(|e| e.to_string())?;
        pos += 1;
    }
    let decode_s = t_dec.elapsed().as_secs_f64();

    let report = BenchReport {
        load_s,
        prefill_tokens: prompt_ids.len(),
        prefill_s,
        decode_tokens,
        decode_s,
        device_bytes: engine.backend().device_bytes(),
    };

    println!("load          : {:>7.3} s", report.load_s);
    println!("{}", report.prefill_line());
    println!("{}", report.decode_line());
    if report.device_bytes == 0 {
        println!(
            "device bytes  : {:>7.1} MiB (the cpu reference backend holds its buffers in host memory)",
            0.0
        );
    } else {
        println!("device bytes  : {:>7.1} MiB", mib(report.device_bytes));
    }
    println!();
    println!("note: decode time includes the per-step logits download to the host,");
    println!("      and prefill runs one token at a time through the decode path.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;

    use clap::Parser;
    use engine::Engine;
    use gguf::GgufModel;
    use kernels::CpuRefBackend;
    use model::{validate, ArchConfig, LayerMap};
    use tokenizer::Tokenizer;

    use super::{
        bench_with, compare_logits, quant_histogram, resolve_model, run_with, verify_pair,
        BackendChoice, BenchReport, Cli, CliError, Command, ModelArgs, RunOpts,
    };
    use qwen_sm89_runner::sha256;

    #[test]
    fn histogram_counts_by_type_name() {
        let h = quant_histogram(&[12, 12, 14, 0, 99]);
        assert_eq!(h.get("Q4K"), Some(&2));
        assert_eq!(h.get("Q6K"), Some(&1));
        assert_eq!(h.get("F32"), Some(&1));
        assert_eq!(h.get("unsupported(99)"), Some(&1));
    }

    #[test]
    fn compare_logits_accepts_a_matching_argmax() {
        let cpu = vec![0.1f32, 5.0, 2.0];
        let gpu = vec![0.2f32, 4.9, 2.1];
        let (argmax, diff) = compare_logits(&cpu, &gpu).unwrap();
        assert_eq!(argmax, 1);
        assert!((diff - 0.1).abs() < 1e-6, "diff was {diff}");
    }

    #[test]
    fn compare_logits_rejects_a_different_argmax() {
        let cpu = vec![0.1f32, 5.0, 2.0];
        let gpu = vec![0.1f32, 4.0, 4.5];
        let err = compare_logits(&cpu, &gpu).unwrap_err();
        assert!(err.contains("argmax"), "unexpected error: {err}");
    }

    #[test]
    fn compare_logits_rejects_a_length_mismatch() {
        let err = compare_logits(&[1.0, 2.0], &[1.0]).unwrap_err();
        assert!(err.contains("logits"), "unexpected error: {err}");
    }

    #[test]
    fn compare_logits_rejects_empty_logits() {
        let err = compare_logits(&[], &[]).unwrap_err();
        assert!(err.contains("logits"), "unexpected error: {err}");
    }

    #[test]
    fn bench_report_formats_rates() {
        use super::BenchReport;
        let r = BenchReport {
            load_s: 1.0,
            prefill_tokens: 10,
            prefill_s: 0.5,
            decode_tokens: 20,
            decode_s: 2.0,
            device_bytes: 512 * 1024 * 1024,
        };
        let line = r.decode_line();
        assert!(line.contains("10.00 tok/s"), "unexpected line: {line}");
        assert!(line.contains("100.00 ms/token"), "unexpected line: {line}");
    }

    #[test]
    fn bench_report_formats_the_prefill_rate() {
        let r = BenchReport {
            load_s: 1.0,
            prefill_tokens: 10,
            prefill_s: 0.5,
            decode_tokens: 20,
            decode_s: 2.0,
            device_bytes: 512 * 1024 * 1024,
        };
        let line = r.prefill_line();
        assert!(line.contains("20.00 tok/s"), "unexpected line: {line}");
    }

    #[test]
    fn bench_with_measures_the_cpu_backend() {
        let (_dir, model, cfg, map) = tiny_model();
        bench_with(CpuRefBackend::new(), &model, &cfg, &map, &[3u32], 64, 3)
            .expect("the bench run should succeed");
    }

    #[test]
    fn bench_with_refuses_an_empty_prompt() {
        let (_dir, model, cfg, map) = tiny_model();
        let err = bench_with(CpuRefBackend::new(), &model, &cfg, &map, &[], 64, 3).unwrap_err();
        assert!(err.contains("no tokens"), "unexpected error: {err}");
    }

    #[test]
    fn bench_with_refuses_a_run_that_does_not_fit_the_context() {
        let (_dir, model, cfg, map) = tiny_model();
        let err = bench_with(CpuRefBackend::new(), &model, &cfg, &map, &[1u32], 4, 8).unwrap_err();
        assert!(err.contains("context"), "unexpected error: {err}");
    }

    #[test]
    fn bench_with_accepts_a_run_that_fills_the_context_exactly() {
        let (_dir, model, cfg, map) = tiny_model();
        // One prompt token and four decode tokens fill a context of five: the
        // last forward sits at position 4, which is still inside the context.
        bench_with(CpuRefBackend::new(), &model, &cfg, &map, &[3u32], 5, 4)
            .expect("a run that fills the context exactly should succeed");
    }

    #[test]
    fn cli_error_exit_codes_are_the_documented_ones() {
        assert_eq!(CliError::Model("x".to_owned()).code(), 3);
        assert_eq!(CliError::Gpu("x".to_owned()).code(), 4);
        assert_eq!(CliError::Verify("x".to_owned()).code(), 5);
    }

    #[test]
    fn an_unknown_backend_is_refused_before_the_model_is_opened() {
        let err = BackendChoice::parse("opencl").unwrap_err();
        assert_eq!(err.code(), 3);
        assert!(err.to_string().contains("unknown backend"), "{err}");
        assert_eq!(BackendChoice::parse("cuda").unwrap(), BackendChoice::Cuda);
        assert_eq!(BackendChoice::parse("cpu").unwrap(), BackendChoice::Cpu);
    }

    /// Writes the tiny synthetic model to a temporary file and loads it. The
    /// directory is returned so the mapping stays alive for the test.
    fn tiny_model() -> (tempfile::TempDir, GgufModel, ArchConfig, LayerMap) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tiny.gguf");
        fs::write(&path, testutil::qwen3_fixture_seeded(7)).unwrap();
        let model = GgufModel::open(&path).unwrap();
        let cfg = ArchConfig::from_metadata(model.metadata(), &model).unwrap();
        let map = validate(&model, &cfg).unwrap();
        (dir, model, cfg, map)
    }

    /// A tokenizer with one entry per vocabulary slot. The fixture carries no
    /// tokenizer metadata, so the tests build one directly.
    fn dummy_tokenizer(vocab: usize) -> Tokenizer {
        let tokens: Vec<String> = (0..vocab).map(|_| "a".to_owned()).collect();
        let types = vec![1i32; vocab];
        Tokenizer::new(tokens, Vec::new(), types, None, None).unwrap()
    }

    #[test]
    fn run_with_generates_on_the_cpu_backend() {
        let (_dir, model, cfg, map) = tiny_model();
        let tk = dummy_tokenizer(cfg.vocab_size);
        let opts = RunOpts {
            prompt_ids: vec![3],
            ctx: 64,
            max_tokens: 3,
            temp: 0.0,
            top_k: 0,
            top_p: 1.0,
            seed: 0,
            print_tokens: false,
        };
        run_with(CpuRefBackend::new(), &model, &cfg, &map, &tk, &opts)
            .expect("the greedy run should succeed");
    }

    #[test]
    fn run_with_samples_when_the_temperature_is_above_zero() {
        let (_dir, model, cfg, map) = tiny_model();
        let tk = dummy_tokenizer(cfg.vocab_size);
        let opts = RunOpts {
            prompt_ids: vec![3],
            ctx: 64,
            max_tokens: 4,
            temp: 0.7,
            top_k: 8,
            top_p: 0.9,
            seed: 11,
            print_tokens: false,
        };
        run_with(CpuRefBackend::new(), &model, &cfg, &map, &tk, &opts)
            .expect("the sampled run should succeed");
    }

    #[test]
    fn run_with_refuses_a_prompt_that_does_not_fit_the_context() {
        let (_dir, model, cfg, map) = tiny_model();
        let tk = dummy_tokenizer(cfg.vocab_size);
        let opts = RunOpts {
            prompt_ids: vec![1, 2, 3],
            ctx: 2,
            max_tokens: 1,
            temp: 0.0,
            top_k: 0,
            top_p: 1.0,
            seed: 0,
            print_tokens: false,
        };
        let err = run_with(CpuRefBackend::new(), &model, &cfg, &map, &tk, &opts).unwrap_err();
        assert!(err.contains("context"), "unexpected error: {err}");
    }

    #[test]
    fn run_with_refuses_an_empty_prompt() {
        let (_dir, model, cfg, map) = tiny_model();
        let tk = dummy_tokenizer(cfg.vocab_size);
        let opts = RunOpts {
            prompt_ids: Vec::new(),
            ctx: 64,
            max_tokens: 1,
            temp: 0.0,
            top_k: 0,
            top_p: 1.0,
            seed: 0,
            print_tokens: false,
        };
        let err = run_with(CpuRefBackend::new(), &model, &cfg, &map, &tk, &opts).unwrap_err();
        assert!(err.contains("no tokens"), "unexpected error: {err}");
    }

    #[test]
    fn verify_pair_accepts_two_identical_backends() {
        let (_dir, model, cfg, map) = tiny_model();
        let mut a = Engine::new(CpuRefBackend::new(), &model, &cfg, &map, 64).unwrap();
        let mut b = Engine::new(CpuRefBackend::new(), &model, &cfg, &map, 64).unwrap();
        verify_pair(&mut a, &mut b, &[3u32], 3).expect("two identical backends must agree");
    }

    #[test]
    fn every_subcommand_parses_with_its_documented_flags() {
        let cli = Cli::try_parse_from(["qwen-sm89-runner", "info", "m.gguf"])
            .expect("info should parse");
        assert!(matches!(cli.command, Command::Info { .. }));

        let cli = Cli::try_parse_from([
            "qwen-sm89-runner",
            "plan",
            "m.gguf",
            "--ctx",
            "128",
            "--vram-mb",
            "4096",
        ])
        .expect("plan should parse");
        match cli.command {
            Command::Plan { ctx, vram_mb, .. } => {
                assert_eq!(ctx, 128);
                assert_eq!(vram_mb, 4096);
            }
            _ => panic!("expected the plan subcommand"),
        }

        let cli = Cli::try_parse_from(["qwen-sm89-runner", "tokenize", "m.gguf", "hello", "--chat"])
            .expect("tokenize should parse");
        match cli.command {
            Command::Tokenize { text, chat, .. } => {
                assert_eq!(text.as_deref(), Some("hello"));
                assert!(chat);
            }
            _ => panic!("expected the tokenize subcommand"),
        }

        let cli = Cli::try_parse_from([
            "qwen-sm89-runner",
            "logits",
            "m.gguf",
            "--prompt",
            "hi",
            "--ctx",
            "64",
            "--out",
            "l.bin",
        ])
        .expect("logits should parse");
        match cli.command {
            Command::Logits { ctx, out, .. } => {
                assert_eq!(ctx, 64);
                assert_eq!(out, PathBuf::from("l.bin"));
            }
            _ => panic!("expected the logits subcommand"),
        }

        let cli = Cli::try_parse_from([
            "qwen-sm89-runner",
            "generate",
            "m.gguf",
            "--prompt",
            "hi",
            "--n-predict",
            "8",
            "--ctx",
            "64",
            "--temperature",
            "0.5",
            "--top-k",
            "20",
            "--top-p",
            "0.9",
            "--seed",
            "7",
        ])
        .expect("generate should parse");
        match cli.command {
            Command::Generate {
                n_predict,
                temperature,
                top_k,
                top_p,
                seed,
                ..
            } => {
                assert_eq!(n_predict, 8);
                assert!((temperature - 0.5).abs() < 1e-6);
                assert_eq!(top_k, 20);
                assert!((top_p - 0.9).abs() < 1e-6);
                assert_eq!(seed, 7);
            }
            _ => panic!("expected the generate subcommand"),
        }

        let cli = Cli::try_parse_from([
            "qwen-sm89-runner",
            "run",
            "m.gguf",
            "--prompt",
            "hi",
            "--ctx",
            "128",
            "--max-tokens",
            "8",
            "--temp",
            "0.7",
            "--top-k",
            "20",
            "--top-p",
            "0.9",
            "--seed",
            "3",
            "--chat",
            "--backend",
            "cpu",
            "--vram-mb",
            "4096",
            "--print-tokens",
        ])
        .expect("run should parse");
        match cli.command {
            Command::Run {
                max_tokens,
                temp,
                top_k,
                top_p,
                seed,
                chat,
                backend,
                vram_mb,
                print_tokens,
                ..
            } => {
                assert_eq!(max_tokens, 8);
                assert!((temp - 0.7).abs() < 1e-6);
                assert_eq!(top_k, 20);
                assert!((top_p - 0.9).abs() < 1e-6);
                assert_eq!(seed, 3);
                assert!(chat);
                assert_eq!(backend, "cpu");
                assert_eq!(vram_mb, 4096);
                assert!(print_tokens);
            }
            _ => panic!("expected the run subcommand"),
        }

        let cli = Cli::try_parse_from([
            "qwen-sm89-runner",
            "verify",
            "m.gguf",
            "--prompt",
            "hi",
            "--ctx",
            "512",
            "--steps",
            "4",
            "--vram-mb",
            "7906",
        ])
        .expect("verify should parse");
        match cli.command {
            Command::Verify { ctx, steps, vram_mb, .. } => {
                assert_eq!(ctx, 512);
                assert_eq!(steps, 4);
                assert_eq!(vram_mb, 7906);
            }
            _ => panic!("expected the verify subcommand"),
        }

        let cli = Cli::try_parse_from([
            "qwen-sm89-runner",
            "bench",
            "m.gguf",
            "--prompt",
            "hi",
            "--ctx",
            "2048",
            "--decode-tokens",
            "64",
            "--backend",
            "cpu",
            "--vram-mb",
            "12282",
        ])
        .expect("bench should parse");
        match cli.command {
            Command::Bench {
                ctx,
                decode_tokens,
                backend,
                vram_mb,
                ..
            } => {
                assert_eq!(ctx, 2048);
                assert_eq!(decode_tokens, 64);
                assert_eq!(backend, "cpu");
                assert_eq!(vram_mb, 12282);
            }
            _ => panic!("expected the bench subcommand"),
        }
    }

    #[test]
    fn the_model_argument_is_optional_on_every_subcommand() {
        // tokenize is excluded: it takes a second positional, so it needs text.
        for args in [
            vec!["qwen-sm89-runner", "info"],
            vec!["qwen-sm89-runner", "plan"],
            vec!["qwen-sm89-runner", "logits", "--out", "l.bin"],
            vec!["qwen-sm89-runner", "generate"],
            vec!["qwen-sm89-runner", "run"],
            vec!["qwen-sm89-runner", "verify"],
            vec!["qwen-sm89-runner", "bench"],
            vec!["qwen-sm89-runner", "fetch"],
            vec!["qwen-sm89-runner", "tokenize", "--text", "hello"],
        ] {
            let subcommand = args[1];
            let cli = Cli::try_parse_from(&args)
                .unwrap_or_else(|e| panic!("{subcommand} should parse with no model: {e}"));
            let model = match cli.command {
                Command::Info { model }
                | Command::Plan { model, .. }
                | Command::Logits { model, .. }
                | Command::Generate { model, .. }
                | Command::Run { model, .. }
                | Command::Verify { model, .. }
                | Command::Bench { model, .. }
                | Command::Fetch { model }
                | Command::Tokenize { model, .. } => model,
            };
            assert!(
                model.model.is_none(),
                "{subcommand} should default the model"
            );
        }
    }

    #[test]
    fn tokenize_takes_its_text_either_positionally_or_as_a_flag() {
        let cli = Cli::try_parse_from(["qwen-sm89-runner", "tokenize", "m.gguf", "hello"])
            .expect("positional text should parse");
        match cli.command {
            Command::Tokenize {
                model,
                text,
                text_flag,
                ..
            } => {
                assert_eq!(model.model.as_deref(), Some("m.gguf"));
                assert_eq!(text.as_deref(), Some("hello"));
                assert!(text_flag.is_none());
            }
            _ => panic!("expected the tokenize subcommand"),
        }

        let cli = Cli::try_parse_from(["qwen-sm89-runner", "tokenize", "--text", "hello"])
            .expect("flag text should parse");
        match cli.command {
            Command::Tokenize {
                model,
                text,
                text_flag,
                ..
            } => {
                assert!(model.model.is_none());
                assert!(text.is_none());
                assert_eq!(text_flag.as_deref(), Some("hello"));
            }
            _ => panic!("expected the tokenize subcommand"),
        }
    }

    #[test]
    fn the_download_flags_parse_on_a_subcommand() {
        let cli = Cli::try_parse_from([
            "qwen-sm89-runner",
            "fetch",
            "unsloth/Qwen3-0.6B-GGUF:Qwen3-0.6B-IQ4_XS.gguf",
            "--models-dir",
            r"D:\models",
            "--sha256",
            &"a".repeat(64),
        ])
        .expect("fetch should parse");
        match cli.command {
            Command::Fetch { model } => {
                assert_eq!(
                    model.model.as_deref(),
                    Some("unsloth/Qwen3-0.6B-GGUF:Qwen3-0.6B-IQ4_XS.gguf")
                );
                assert_eq!(model.models_dir, Some(PathBuf::from(r"D:\models")));
                assert_eq!(model.sha256.as_deref(), Some("a".repeat(64).as_str()));
            }
            _ => panic!("expected the fetch subcommand"),
        }
    }

    #[test]
    fn resolve_model_uses_a_path_that_already_exists() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf");
        fs::write(&path, b"weights").unwrap();

        let args = ModelArgs {
            model: Some(path.to_string_lossy().into_owned()),
            models_dir: None,
            sha256: None,
        };
        assert_eq!(resolve_model(&args).unwrap(), path);
    }

    #[test]
    fn resolve_model_refuses_a_missing_path_without_reaching_the_network() {
        let args = ModelArgs {
            model: Some("definitely-not-here.gguf".to_owned()),
            models_dir: None,
            sha256: None,
        };
        let err = resolve_model(&args).unwrap_err();
        assert_eq!(err.code(), 3);
        assert!(
            err.to_string().contains("no model file at"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn resolve_model_checks_a_digest_it_is_given() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf");
        fs::write(&path, b"weights").unwrap();
        // The digest helper of the library is test-only, so the streaming
        // state is used here instead.
        let mut hasher = sha256::Sha256::new();
        hasher.update(b"weights");
        let good = sha256::to_hex(&hasher.finish());

        let args = ModelArgs {
            model: Some(path.to_string_lossy().into_owned()),
            models_dir: None,
            sha256: Some(good),
        };
        assert_eq!(resolve_model(&args).unwrap(), path);

        let args = ModelArgs {
            model: Some(path.to_string_lossy().into_owned()),
            models_dir: None,
            sha256: Some("0".repeat(64)),
        };
        let err = resolve_model(&args).unwrap_err();
        assert!(
            err.to_string().contains("sha256 mismatch"),
            "unexpected error: {err}"
        );
    }
}
