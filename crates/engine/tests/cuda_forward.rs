use std::fs;

use engine::{sample_greedy, Engine};
use gguf::GgufModel;
use kernels::{CpuRefBackend, CudaBackend};
use model::{validate, ArchConfig};
use tempfile::tempdir;
use testutil::qwen3_fixture_seeded;

/// The whole graph on the GPU, on a model small enough to need no download.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn cuda_matches_the_cpu_reference_on_the_seeded_fixture() {    let dir = tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    fs::write(&path, qwen3_fixture_seeded(7)).unwrap();
    let model = GgufModel::open(&path).unwrap();
    let cfg = ArchConfig::from_metadata(model.metadata(), &model).unwrap();
    let map = validate(&model, &cfg).unwrap();

    let mut cpu = Engine::new(CpuRefBackend::new(), &model, &cfg, &map, 64).unwrap();
    let mut gpu = Engine::new(CudaBackend::new().unwrap(), &model, &cfg, &map, 64).unwrap();

    let mut token = 3u32;
    let mut worst = 0.0f32;
    for pos in 0..6usize {
        let lc = cpu.forward(token, pos).unwrap();
        let lg = gpu.forward(token, pos).unwrap();
        assert_eq!(lc.len(), lg.len());
        for (a, b) in lc.iter().zip(lg.iter()) {
            worst = worst.max((a - b).abs());
        }
        let c = sample_greedy(&lc);
        let g = sample_greedy(&lg);
        assert_eq!(c, g, "argmax mismatch at position {pos}");
        token = c;
    }
    println!("max abs logit diff over 6 steps: {worst}");
    assert!(worst < 1e-2, "logits drifted by {worst}");
}

/// The prompt read as windows on the card gives what the same prompt gives
/// when it is read one token at a time on the card: the batched projections of
/// the device and the single projections of the device agree to the last bit,
/// and everything else is the same launch at the same position.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn cuda_reads_a_prompt_as_windows_what_it_reads_token_by_token() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    fs::write(&path, qwen3_fixture_seeded(7)).unwrap();
    let model = GgufModel::open(&path).unwrap();
    let cfg = ArchConfig::from_metadata(model.metadata(), &model).unwrap();
    let map = validate(&model, &cfg).unwrap();

    // More tokens than one window holds, so the prompt is read in several.
    let tokens: Vec<u32> = (0..20u32).map(|t| (t * 7 + 3) % 31).collect();

    let mut one_at_a_time =
        Engine::new(CudaBackend::new().unwrap(), &model, &cfg, &map, 64).unwrap();
    let mut want = Vec::new();
    for (pos, token) in tokens.iter().enumerate() {
        want = one_at_a_time.forward(*token, pos).unwrap();
    }

    let mut window = Engine::new(CudaBackend::new().unwrap(), &model, &cfg, &map, 64).unwrap();
    let got = window.forward_prompt(&tokens, 0).unwrap();

    assert_eq!(got.len(), want.len());
    let mut worst = 0.0f32;
    for (a, b) in got.iter().zip(&want) {
        worst = worst.max((a - b).abs());
    }
    println!("max abs logit diff of the windowed prompt: {worst}");
    assert_eq!(
        got, want,
        "the windowed prompt and the tokens one at a time are the same computation"
    );
}
