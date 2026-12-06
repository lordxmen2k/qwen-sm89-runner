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
