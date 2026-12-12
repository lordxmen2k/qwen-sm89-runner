//! The prompt of the hybrid model on the card, read as windows of tokens and
//! read one token at a time.
//!
//! This is a measurement, not a check of speed: the times are printed and
//! nothing is asserted about them. What is asserted is that the two paths give
//! the same logits, which is what makes the comparison mean anything.
//!
//! The path that reads one token at a time is what the product used before the
//! runtime asked the engine for the size of its window: the runtime handed the
//! engine one token per call, so the projection of the vocabulary ran for every
//! token of the prompt. The window path is what the product reads now, a window
//! of tokens at a time.
//!
//! The two paths are read twice each, in the same order, and every time is
//! printed. A path that reads the table of experts out of the file costs what
//! the machine lets it cost at that moment: over the runs of this file the
//! path of one token at a time took 35.961 s, 35.999 s, 6.899 s, 6.792 s,
//! 6.900 s and 5.350 s for the same 81 920 expert reads, and the window path
//! stayed between 4.952 s and 5.575 s when it was read second. One round of
//! one process cannot tell that apart from a property of the code, which is
//! why both rounds are printed, why the order of a round can be changed, and
//! why nothing is said about a ratio of times.
//!
//! It is ignored because it needs the 35B of this machine and a free NVIDIA
//! GPU:
//!
//! ```powershell
//! cargo test --release -p barracuda --test hybrid_prompt_speed -- --ignored --nocapture
//! ```
//!
//! | variable | default | meaning |
//! |---|---|---|
//! | `BARRACUDA_QWEN4EXP_MODEL` | the 35B of `G:\models\UD-IQ4_XS` | the model that is read |
//! | `BARRACUDA_HYBRID_TOKENS` | `256` | the tokens of the prompt |
//! | `BARRACUDA_HYBRID_WINDOW` | `64` | the tokens a window holds |
//! | `BARRACUDA_HYBRID_ORDER` | `token-first` | which path of a round is read first |
//! | `BARRACUDA_PROFILE_BUDGET_MIB` | `9913` | the bytes of weights the device may hold |

use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use engine::qwen4exp_model::Qwen4ExpEngine;
use gguf::GgufModel;
use kernels::CudaBackend;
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

/// One reading of the prompt both ways, in one process.
struct Round {
    /// The seconds the prompt took one token at a time.
    single: Duration,
    /// The seconds the prompt took in windows.
    windowed: Duration,
    /// The experts the prompt read one token at a time.
    reads_single: usize,
    /// The experts the prompt read in windows.
    reads_window: usize,
    /// The logits of the last token, one token at a time.
    single_logits: Vec<f32>,
    /// The logits of the last token, in windows.
    window_logits: Vec<f32>,
}

/// The seconds, the expert reads and the logits of a prompt read one token at
/// a time.
fn read_one_at_a_time<B: kernels::Backend>(
    engine: &mut Qwen4ExpEngine<B>,
    prompt: &[u32],
) -> (Duration, usize, Vec<f32>) {
    engine.reset();
    engine.set_prompt_window(1);
    let before = engine.expert_reads();
    let start = Instant::now();
    let mut logits = Vec::new();
    for (pos, token) in prompt.iter().enumerate() {
        logits = engine
            .forward_prompt(std::slice::from_ref(token), pos)
            .expect("the token is read");
    }
    (start.elapsed(), engine.expert_reads() - before, logits)
}

/// The seconds, the expert reads and the logits of a prompt read in windows.
fn read_in_windows<B: kernels::Backend>(
    engine: &mut Qwen4ExpEngine<B>,
    prompt: &[u32],
    window: usize,
) -> (Duration, usize, Vec<f32>) {
    engine.reset();
    engine.set_prompt_window(window);
    let before = engine.expert_reads();
    let start = Instant::now();
    let logits = engine
        .forward_prompt(prompt, 0)
        .expect("the prompt is read");
    (start.elapsed(), engine.expert_reads() - before, logits)
}

/// Reads `prompt` both ways and keeps what each of the two cost and answered.
fn round<B: kernels::Backend>(
    engine: &mut Qwen4ExpEngine<B>,
    prompt: &[u32],
    window: usize,
    window_first: bool,
) -> Round {
    if window_first {
        let (windowed, reads_window, window_logits) = read_in_windows(engine, prompt, window);
        let (single, reads_single, single_logits) = read_one_at_a_time(engine, prompt);
        Round {
            single,
            windowed,
            reads_single,
            reads_window,
            single_logits,
            window_logits,
        }
    } else {
        let (single, reads_single, single_logits) = read_one_at_a_time(engine, prompt);
        let (windowed, reads_window, window_logits) = read_in_windows(engine, prompt, window);
        Round {
            single,
            windowed,
            reads_single,
            reads_window,
            single_logits,
            window_logits,
        }
    }
}

/// The largest distance between two sets of logits.
fn distance(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
#[ignore = "needs the local 35B model and a free NVIDIA GPU; run with --ignored"]
fn a_prompt_read_as_windows_is_measured_against_the_same_prompt_one_token_at_a_time() {
    let Some(path) = real_model() else {
        println!("no qwen4exp model on this machine: nothing was measured");
        return;
    };
    let _card = card();
    let tokens = number("BARRACUDA_HYBRID_TOKENS", 256);
    let window = number("BARRACUDA_HYBRID_WINDOW", 64);
    let budget_mib = number("BARRACUDA_PROFILE_BUDGET_MIB", 9913);
    let window_first = std::env::var("BARRACUDA_HYBRID_ORDER")
        .map(|value| value.trim() == "window-first")
        .unwrap_or(false);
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
    println!("model: {}", path.display());
    println!(
        "tokens: {tokens}, window: {window}, device budget: {budget_mib} MiB, recording: {}, \
         first path of a round: {}",
        engine.capture_plan().name(),
        if window_first { "windows" } else { "one token" }
    );

    // Tokens of the vocabulary, in no order a reader would recognise: what is
    // measured is the cost of reading a prompt, not the answer it gives.
    let vocab = cfg.vocab_size as u32;
    let prompt: Vec<u32> = (0..tokens as u32)
        .map(|t| 100 + (t * 7) % (vocab - 100).max(1))
        .collect();

    // A warm-up, so neither measurement of the first round pays for the page
    // cache of the file and the first upload of every weight.
    engine
        .forward_prompt(&prompt[..prompt.len().min(16)], 0)
        .expect("the warm-up reads");
    engine.reset();

    let rounds = [
        round(&mut engine, &prompt, window, window_first),
        round(&mut engine, &prompt, window, window_first),
    ];
    for (i, r) in rounds.iter().enumerate() {
        let single_rate = prompt.len() as f64 / r.single.as_secs_f64();
        let window_rate = prompt.len() as f64 / r.windowed.as_secs_f64();
        println!("round {}:", i + 1);
        println!(
            "  one token at a time: {:.3} s, {single_rate:.1} tokens/s, {} expert reads",
            r.single.as_secs_f64(),
            r.reads_single
        );
        println!(
            "  windows of {window} tokens: {:.3} s, {window_rate:.1} tokens/s, {} expert reads",
            r.windowed.as_secs_f64(),
            r.reads_window
        );
        println!(
            "  max |delta| between the two paths: {}",
            distance(&r.window_logits, &r.single_logits)
        );
    }
    println!(
        "max |delta| between the two rounds, windows: {}",
        distance(&rounds[0].window_logits, &rounds[1].window_logits)
    );

    for (i, r) in rounds.iter().enumerate() {
        assert_eq!(
            r.window_logits,
            r.single_logits,
            "round {}: the two paths are the same computation and must give the same logits",
            i + 1
        );
    }
    assert_eq!(
        rounds[0].window_logits, rounds[1].window_logits,
        "the window path answered differently the second time it read the same prompt"
    );
}
