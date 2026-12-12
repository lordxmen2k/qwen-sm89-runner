//! The prompt of a dense model on the card, read as windows of tokens and read
//! one token at a time.
//!
//! This is a measurement, not a check of speed: the two rates are printed and
//! nothing is asserted about them. What is asserted is that the two paths give
//! the same logits, which is what makes the comparison mean anything.
//!
//! It is ignored because it needs a dense model of this machine and a free
//! NVIDIA GPU:
//!
//! ```powershell
//! cargo test --release -p barracuda --test dense_prompt_speed -- --ignored --nocapture
//! ```
//!
//! | variable | default | meaning |
//! |---|---|---|
//! | `BARRACUDA_DENSE_MODEL` | `G:\models\Qwen3-0.6B-IQ4_XS.gguf` | the model that is read |
//! | `BARRACUDA_DENSE_TOKENS` | `512` | the tokens of the prompt |
//! | `BARRACUDA_DENSE_CTX` | `2048` | the window the engine is built at |
//! | `BARRACUDA_DENSE_WINDOW` | `16` | the tokens a window holds, `1` being the path of a single token |

use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::Instant;

use engine::Engine;
use gguf::GgufModel;
use kernels::CudaBackend;
use model::{validate, ArchConfig};

/// The card, which the tests of this file may only use one at a time.
static CARD: Mutex<()> = Mutex::new(());

fn card() -> MutexGuard<'static, ()> {
    CARD.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn dense_model() -> Option<PathBuf> {
    let path = std::env::var("BARRACUDA_DENSE_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(r"G:\models\Qwen3-0.6B-IQ4_XS.gguf"));
    path.is_file().then_some(path)
}

fn number(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .unwrap_or(default)
}

#[test]
#[ignore = "requires a dense model of this machine and a free NVIDIA GPU"]
fn a_prompt_read_as_windows_is_measured_against_the_same_prompt_one_token_at_a_time() {
    let Some(path) = dense_model() else {
        println!("no dense model on this machine: nothing was measured");
        return;
    };
    let _card = card();
    let tokens = number("BARRACUDA_DENSE_TOKENS", 512);
    let ctx = number("BARRACUDA_DENSE_CTX", 2048).max(tokens + 1);

    let model = GgufModel::open(&path).expect("the model opens");
    let cfg = ArchConfig::from_metadata(model.metadata(), &model).expect("the model is read");
    let map = validate(&model, &cfg).expect("the model is one this build runs");
    let mut engine = Engine::new(
        CudaBackend::new().expect("the card"),
        &model,
        &cfg,
        &map,
        ctx,
    )
    .expect("the engine");

    // Tokens of the vocabulary, in no order a reader would recognise: what is
    // measured is the cost of reading a prompt, not the answer it gives.
    let vocab = cfg.vocab_size as u32;
    let prompt: Vec<u32> = (0..tokens as u32).map(|t| (t * 7 + 3) % vocab).collect();

    // A warm-up, so the first measurement does not pay for the page cache of
    // the file and the first upload of every weight.
    engine
        .forward_prompt(&prompt[..prompt.len().min(32)], 0)
        .expect("the warm-up reads");

    let start = Instant::now();
    let mut want = Vec::new();
    for (pos, token) in prompt.iter().enumerate() {
        want = engine.forward(*token, pos).expect("the token is read");
    }
    let one_at_a_time = start.elapsed();

    let start = Instant::now();
    let got = engine
        .forward_prompt(&prompt, 0)
        .expect("the prompt is read");
    let windowed = start.elapsed();

    let single_rate = prompt.len() as f64 / one_at_a_time.as_secs_f64();
    let window_rate = prompt.len() as f64 / windowed.as_secs_f64();
    println!("model: {}", path.display());
    println!("tokens: {}", prompt.len());
    println!(
        "one token at a time: {:.3} s, {single_rate:.1} tokens/s",
        one_at_a_time.as_secs_f64()
    );
    println!(
        "windows of tokens:   {:.3} s, {window_rate:.1} tokens/s",
        windowed.as_secs_f64()
    );
    println!(
        "the windows are {:.2} times faster",
        window_rate / single_rate
    );

    assert_eq!(
        got, want,
        "the two paths are the same computation and must give the same logits"
    );
}
