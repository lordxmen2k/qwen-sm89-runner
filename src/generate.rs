//! Text generation on the CPU reference backend.
//!
//! This is the end-to-end path: GGUF -> ArchConfig -> LayerMap -> Engine ->
//! sampler -> detokenizer. It exists so a real model can be exercised on a
//! machine without a GPU. The CUDA backend swaps in through the same
//! Backend trait, so nothing here is CPU-specific except the constructor.

use std::path::PathBuf;
use std::time::Instant;

use engine::{sample_greedy, sample_top_k_top_p, Engine, Rng};
use gguf::GgufModel;
use kernels::CpuRefBackend;
use model::{validate, ArchConfig};
use tokenizer::Tokenizer;

#[derive(Debug, Clone)]
pub struct GenerateArgs {
    pub model: PathBuf,
    pub prompt: String,
    pub chat: bool,
    pub n_predict: usize,
    pub ctx: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
}

/// Prints the detokenized text as it grows, without ever emitting a partial
/// UTF-8 sequence. A single token can carry half of a multi-byte character, so
/// the whole generated id list is detokenized each step and only the unseen
/// suffix is written.
struct Streamer {
    printed: usize,
}

impl Streamer {
    fn new() -> Self {
        Streamer { printed: 0 }
    }

    fn push(&mut self, text: &str) {
        // text is always a prefix-extension of the previous value, so the byte
        // offset of what has already been printed stays valid.
        if text.len() > self.printed && text.is_char_boundary(self.printed) {
            print!("{}", &text[self.printed..]);
            self.printed = text.len();
        }
    }
}

/// Builds the text that is actually fed to the model.
///
/// The chat form is the template of the runner: [`Tokenizer::render_chatml`]
/// reaches the one template of the workspace, the same one the endpoint of the
/// product and the window of the product build their prompt with.
pub fn build_prompt(tok: &Tokenizer, prompt: &str, chat: bool) -> String {
    if chat {
        tok.render_chatml(&[("user".to_owned(), prompt.to_owned())])
    } else {
        prompt.to_owned()
    }
}

pub fn run(args: &GenerateArgs) -> Result<(), String> {
    if args.prompt.is_empty() {
        return Err("the prompt is empty".to_owned());
    }
    if args.ctx == 0 {
        return Err("the context length must be at least 1".to_owned());
    }

    let m = GgufModel::open(&args.model).map_err(|e| e.to_string())?;
    let cfg = ArchConfig::from_metadata(m.metadata(), &m).map_err(|e| e.to_string())?;
    let map = validate(&m, &cfg).map_err(|e| e.to_string())?;
    let tok = Tokenizer::from_metadata(m.metadata()).map_err(|e| e.to_string())?;

    let text = build_prompt(&tok, &args.prompt, args.chat);
    let prompt_ids = tok.encode(&text).map_err(|e| e.to_string())?;
    if prompt_ids.is_empty() {
        return Err("the prompt produced no tokens".to_owned());
    }
    if prompt_ids.len() >= args.ctx {
        return Err(format!(
            "the prompt is {} tokens but the context is {}; raise --ctx",
            prompt_ids.len(),
            args.ctx
        ));
    }

    let budget = args.n_predict.min(args.ctx - prompt_ids.len());
    eprintln!(
        "model    : {}\nbackend  : cpu reference\ncontext  : {}\nprompt   : {} tokens\n",
        args.model.display(),
        args.ctx,
        prompt_ids.len()
    );

    let t_load = Instant::now();
    let mut engine = Engine::new(CpuRefBackend::new(), &m, &cfg, &map, args.ctx)
        .map_err(|e| e.to_string())?;
    eprintln!("load     : {:.2} s", t_load.elapsed().as_secs_f64());

    let mut rng = Rng::new(args.seed);
    let mut generated: Vec<u32> = Vec::with_capacity(budget);
    let mut streamer = Streamer::new();
    let eos = tok.eos();

    let t_prefill = Instant::now();
    let mut logits = Vec::new();
    for (pos, id) in prompt_ids.iter().enumerate() {
        logits = engine.forward(*id, pos).map_err(|e| e.to_string())?;
    }
    let prefill = t_prefill.elapsed().as_secs_f64();
    eprintln!(
        "prefill  : {:.2} s ({:.2} tok/s)\n",
        prefill,
        prompt_ids.len() as f64 / prefill.max(1e-9)
    );

    let t_decode = Instant::now();
    let mut pos = prompt_ids.len();
    let mut produced = 0usize;
    while produced < budget {
        let next = if args.temperature <= 0.0 {
            sample_greedy(&logits)
        } else {
            sample_top_k_top_p(&logits, args.top_k, args.top_p, args.temperature, &mut rng)
        };
        if Some(next) == eos {
            break;
        }
        generated.push(next);
        produced += 1;
        let decoded = tok.decode(&generated).map_err(|e| e.to_string())?;
        streamer.push(&decoded);

        if produced >= budget || pos + 1 >= args.ctx {
            break;
        }
        logits = engine.forward(next, pos).map_err(|e| e.to_string())?;
        pos += 1;
    }
    let decode = t_decode.elapsed().as_secs_f64();
    println!();
    eprintln!(
        "\ngenerated: {} tokens in {:.2} s ({:.2} tok/s)",
        produced,
        decode,
        produced as f64 / decode.max(1e-9)
    );
    Ok(())
}

/// Runs the prompt through the engine and writes the logits of the final
/// position to the given path as little-endian f32. Used to compare this
/// engine against an independent implementation.
pub fn dump_logits(args: &GenerateArgs, out: &std::path::Path) -> Result<(), String> {
    let m = GgufModel::open(&args.model).map_err(|e| e.to_string())?;
    let cfg = ArchConfig::from_metadata(m.metadata(), &m).map_err(|e| e.to_string())?;
    let map = validate(&m, &cfg).map_err(|e| e.to_string())?;
    let tok = Tokenizer::from_metadata(m.metadata()).map_err(|e| e.to_string())?;

    let text = build_prompt(&tok, &args.prompt, args.chat);
    let prompt_ids = tok.encode(&text).map_err(|e| e.to_string())?;
    if prompt_ids.is_empty() {
        return Err("the prompt produced no tokens".to_owned());
    }
    if prompt_ids.len() > args.ctx {
        return Err(format!(
            "the prompt is {} tokens but the context is {}; raise --ctx",
            prompt_ids.len(),
            args.ctx
        ));
    }

    let mut engine = Engine::new(CpuRefBackend::new(), &m, &cfg, &map, args.ctx)
        .map_err(|e| e.to_string())?;
    let mut logits = Vec::new();
    for (pos, id) in prompt_ids.iter().enumerate() {
        logits = engine.forward(*id, pos).map_err(|e| e.to_string())?;
    }

    let mut bytes = Vec::with_capacity(logits.len() * 4);
    for v in &logits {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(out, &bytes).map_err(|e| format!("cannot write {}: {e}", out.display()))?;
    eprintln!(
        "wrote {} logits for {} prompt tokens to {}",
        logits.len(),
        prompt_ids.len(),
        out.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streamer_only_emits_the_new_suffix() {
        let mut s = Streamer::new();
        s.push("Hel");
        s.push("Hello");
        s.push("Hello, wor");
        s.push("Hello, world");
        assert_eq!(s.printed, "Hello, world".len());
    }

    #[test]
    fn streamer_ignores_a_repeated_prefix() {
        let mut s = Streamer::new();
        s.push("abc");
        s.push("abc");
        assert_eq!(s.printed, 3);
    }

    #[test]
    fn build_prompt_wraps_chat_turns_only_in_chat_mode() {
        let tok = Tokenizer::new(
            vec!["a".to_owned(), "<|im_start|>".to_owned(), "<|im_end|>".to_owned()],
            vec![],
            vec![1, 3, 3],
            None,
            None,
        )
        .expect("tokenizer");
        assert_eq!(build_prompt(&tok, "hi", false), "hi");
        let chat = build_prompt(&tok, "hi", true);
        assert!(chat.starts_with("<|im_start|>user\nhi<|im_end|>\n"));
        assert!(chat.ends_with("<|im_start|>assistant\n"));
    }
}
