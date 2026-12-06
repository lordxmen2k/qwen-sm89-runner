use std::fs;

use gguf::GgufModel;
use model::{plan, ArchConfig};
use tempfile::tempdir;
use testutil::qwen3_fixture;

fn fixture() -> (tempfile::TempDir, GgufModel) {
    let dir = tempdir().unwrap();
    let path = dir.path().join("tiny.gguf");
    fs::write(&path, qwen3_fixture()).unwrap();
    let model = GgufModel::open(&path).unwrap();
    (dir, model)
}

#[test]
fn computes_a_budget_that_fits() {
    let (_dir, model) = fixture();
    let cfg = ArchConfig::from_metadata(model.metadata(), &model).unwrap();
    let p = plan(&model, &cfg, 512, 8 * 1024 * 1024 * 1024).unwrap();

    // f16 KV: ctx * layers * (kv_heads*key + kv_heads*value) * 2 bytes
    let expected_kv = 512 * 2 * (2 * 16 + 2 * 16) * 2;
    assert_eq!(p.kv_bytes, expected_kv);
    assert_eq!(p.context_allowance_bytes, 512 * 1024 * 1024);
    assert!(p.fits);
    assert!(p.total_bytes < 8 * 1024 * 1024 * 1024);
    assert!(p.max_ctx_that_fits.unwrap() >= 512);
}

#[test]
fn refuses_and_reports_the_largest_fitting_context() {
    let (_dir, model) = fixture();
    let cfg = ArchConfig::from_metadata(model.metadata(), &model).unwrap();
    // The fixed overhead is the 512 MiB context allowance plus the 256 MiB
    // minimum reserve, so 700 MiB leaves no room for any context at all and
    // there is no largest fitting context to report. 900 MiB leaves room for
    // a real context while still refusing one million tokens.
    let tiny_vram = 900 * 1024 * 1024;
    let p = plan(&model, &cfg, 1_000_000, tiny_vram).unwrap();
    assert!(!p.fits);
    let max_ctx = p.max_ctx_that_fits.expect("should report a max ctx");
    assert!(max_ctx < 1_000_000);
    let ok = plan(&model, &cfg, max_ctx, tiny_vram).unwrap();
    assert!(ok.fits);
}

#[test]
fn kv_bytes_scale_linearly_with_context() {
    let (_dir, model) = fixture();
    let cfg = ArchConfig::from_metadata(model.metadata(), &model).unwrap();
    let a = plan(&model, &cfg, 1024, 8 * 1024 * 1024 * 1024).unwrap();
    let b = plan(&model, &cfg, 2048, 8 * 1024 * 1024 * 1024).unwrap();
    assert_eq!(b.kv_bytes, a.kv_bytes * 2);
}
