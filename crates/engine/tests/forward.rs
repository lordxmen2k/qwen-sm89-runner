use std::fs;

use engine::{sample_greedy, Engine};
use gguf::GgufModel;
use kernels::CpuRefBackend;
use model::{validate, ArchConfig};
use tempfile::tempdir;
use testutil::{qwen3_fixture, qwen3_fixture_seeded};

fn load(bytes: Vec<u8>, ctx: usize) -> (tempfile::TempDir, Engine<CpuRefBackend>) {
    let dir = tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    fs::write(&path, bytes).unwrap();
    let model = GgufModel::open(&path).unwrap();
    let cfg = ArchConfig::from_metadata(model.metadata(), &model).unwrap();
    let map = validate(&model, &cfg).unwrap();
    let engine = Engine::new(CpuRefBackend::new(), &model, &cfg, &map, ctx).unwrap();
    (dir, engine)
}

#[test]
fn zero_weights_produce_zero_logits() {
    let (_dir, mut engine) = load(qwen3_fixture(), 64);
    let logits = engine.forward(0, 0).unwrap();
    assert_eq!(logits.len(), 32);
    assert!(logits.iter().all(|v| *v == 0.0), "expected all zero, got {logits:?}");
    assert_eq!(sample_greedy(&logits), 0);
}

#[test]
fn seeded_model_is_finite_and_deterministic() {
    let (_dir, mut a) = load(qwen3_fixture_seeded(7), 64);
    let (_dir2, mut b) = load(qwen3_fixture_seeded(7), 64);
    let la = a.forward(3, 0).unwrap();
    let lb = b.forward(3, 0).unwrap();
    assert!(la.iter().all(|v| v.is_finite()), "non-finite logits: {la:?}");
    assert_eq!(la, lb);
}

#[test]
fn greedy_decode_is_stable_and_respects_context() {
    let (_dir, mut engine) = load(qwen3_fixture_seeded(11), 8);
    let mut tokens = Vec::new();
    for pos in 0..8 {
        let logits = engine.forward(*tokens.last().unwrap_or(&0), pos).unwrap();
        tokens.push(sample_greedy(&logits));
    }
    assert_eq!(tokens.len(), 8);
    assert!(engine.forward(0, 8).is_err(), "position 8 should exceed ctx 8");
}

#[test]
fn positions_change_the_logits() {
    let (_dir, mut engine) = load(qwen3_fixture_seeded(5), 16);
    // The same token at two different positions over the same history. The
    // cached key and value of position 0 and the RoPE rotation at each position
    // must change the attention mix, so the two logits cannot be equal.
    engine.forward(7, 0).unwrap();
    let first = engine.forward(1, 1).unwrap();
    let second = engine.forward(1, 2).unwrap();
    assert_ne!(first, second, "RoPE and the KV cache must make the logits depend on the position");
}

/// The prompt read as a window gives what reading it one token at a time
/// gives: the same logits of the last token, to the last bit.
#[test]
fn a_window_of_tokens_gives_the_logits_of_its_last_token() {
    let tokens = [3u32, 7, 1, 9, 4];

    let (_dir, mut one_at_a_time) = load(qwen3_fixture_seeded(7), 64);
    let mut want = Vec::new();
    for (pos, token) in tokens.iter().enumerate() {
        want = one_at_a_time.forward(*token, pos).unwrap();
    }

    let (_dir2, mut window) = load(qwen3_fixture_seeded(7), 64);
    let got = window.forward_prompt(&tokens, 0).unwrap();

    assert_eq!(
        got.len(),
        want.len(),
        "the window answers with the whole vocabulary"
    );
    for (i, (a, b)) in got.iter().zip(&want).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "logit {i} of the window is {a} and of the single tokens is {b}"
        );
    }
}

/// A window that starts after other tokens continues the same conversation:
/// the state a prompt leaves behind is the state the tokens left behind.
#[test]
fn a_window_that_starts_after_a_prompt_continues_it() {
    let tokens = [3u32, 7, 1, 9, 4, 2];

    let (_dir, mut one_at_a_time) = load(qwen3_fixture_seeded(13), 64);
    let mut want = Vec::new();
    for (pos, token) in tokens.iter().enumerate() {
        want = one_at_a_time.forward(*token, pos).unwrap();
    }

    let (_dir2, mut window) = load(qwen3_fixture_seeded(13), 64);
    window.forward_prompt(&tokens[..2], 0).unwrap();
    let got = window.forward_prompt(&tokens[2..], 2).unwrap();

    for (i, (a, b)) in got.iter().zip(&want).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "logit {i} of the second window is {a} and of the single tokens is {b}"
        );
    }
}

/// A prompt longer than the vectors one launch holds is read in several
/// windows, and the answer is the answer of the whole prompt.
#[test]
fn a_prompt_longer_than_one_window_is_read_in_several_windows() {
    // More tokens than the 16 vectors a batched launch holds.
    let tokens: Vec<u32> = (0..20u32).map(|t| (t * 7 + 3) % 31).collect();

    let (_dir, mut one_at_a_time) = load(qwen3_fixture_seeded(17), 64);
    let mut want = Vec::new();
    for (pos, token) in tokens.iter().enumerate() {
        want = one_at_a_time.forward(*token, pos).unwrap();
    }

    let (_dir2, mut window) = load(qwen3_fixture_seeded(17), 64);
    let got = window.forward_prompt(&tokens, 0).unwrap();

    for (i, (a, b)) in got.iter().zip(&want).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "logit {i} of the long prompt is {a} and of the single tokens is {b}"
        );
    }
}

/// A prompt that runs past the context is refused with the position that
/// does not fit, exactly as a single token is.
#[test]
fn a_prompt_that_runs_past_the_context_is_refused() {
    let (_dir, mut engine) = load(qwen3_fixture_seeded(3), 4);
    let tokens = [0u32, 1, 2, 3, 4];
    let error = engine.forward_prompt(&tokens, 0).unwrap_err();
    assert!(
        format!("{error}").contains("exceeds context"),
        "the refusal names the context: {error}"
    );
}

/// A prompt of no tokens has no logits to give.
#[test]
fn a_prompt_of_no_tokens_is_refused() {
    let (_dir, mut engine) = load(qwen3_fixture_seeded(3), 8);
    let error = engine.forward_prompt(&[], 0).unwrap_err();
    assert!(
        format!("{error}").contains("no tokens"),
        "the refusal says why: {error}"
    );
}
