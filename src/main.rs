mod generate;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use generate::GenerateArgs;
use gguf::GgufModel;
use model::{plan, ArchConfig};
use quant::GgmlType;
use tokenizer::Tokenizer;

#[derive(Parser)]
#[command(name = "qwen-sm89-runner", about = "Qwen GGUF inference on sm_89")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Print architecture, dimensions, tensor and quant summary
    Info { model: PathBuf },
    /// Print the VRAM budget for a context length without allocating anything
    Plan {
        model: PathBuf,
        #[arg(long, default_value_t = 4096)]
        ctx: usize,
        #[arg(long, default_value_t = 12282)]
        vram_mb: usize,
    },
    /// Print the token ids for a piece of text and the detokenized round trip
    Tokenize {
        model: PathBuf,
        text: String,
        /// Wrap the text in the Qwen ChatML template before encoding
        #[arg(long)]
        chat: bool,
    },
    /// Run the prompt and write the final-position logits as little-endian f32
    Logits {
        model: PathBuf,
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
        model: PathBuf,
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

fn run(cli: Cli) -> Result<(), String> {
    match cli.command {
        Command::Info { model } => {
            let m = GgufModel::open(&model).map_err(|e| e.to_string())?;
            let cfg = ArchConfig::from_metadata(m.metadata(), &m).map_err(|e| e.to_string())?;
            let tensors = m.tensors().map_err(|e| e.to_string())?;

            println!("file            : {}", model.display());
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
        }
        Command::Plan { model, ctx, vram_mb } => {
            let m = GgufModel::open(&model).map_err(|e| e.to_string())?;
            let cfg = ArchConfig::from_metadata(m.metadata(), &m).map_err(|e| e.to_string())?;
            let available = vram_mb * 1024 * 1024;
            let p = plan(&m, &cfg, ctx, available).map_err(|e| e.to_string())?;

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
                return Err(format!("model does not fit at context {ctx}"));
            }
            Ok(())
        }
        Command::Tokenize { model, text, chat } => {
            let m = GgufModel::open(&model).map_err(|e| e.to_string())?;
            let tok = Tokenizer::from_metadata(m.metadata()).map_err(|e| e.to_string())?;
            let rendered = generate::build_prompt(&tok, &text, chat);
            let ids = tok.encode(&rendered).map_err(|e| e.to_string())?;
            println!("tokens   : {}", ids.len());
            println!("ids      : {}", ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "));
            println!("roundtrip: {}", tok.decode(&ids).map_err(|e| e.to_string())?);
            Ok(())
        }
        Command::Logits { model, prompt, chat, ctx, out } => generate::dump_logits(
            &GenerateArgs {
                model,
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
        ),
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
        } => generate::run(&GenerateArgs {
            model,
            prompt,
            chat,
            n_predict,
            ctx,
            temperature,
            top_k,
            top_p,
            seed,
        }),
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::from(3)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::quant_histogram;

    #[test]
    fn histogram_counts_by_type_name() {
        let h = quant_histogram(&[12, 12, 14, 0, 99]);
        assert_eq!(h.get("Q4K"), Some(&2));
        assert_eq!(h.get("Q6K"), Some(&1));
        assert_eq!(h.get("F32"), Some(&1));
        assert_eq!(h.get("unsupported(99)"), Some(&1));
    }
}
