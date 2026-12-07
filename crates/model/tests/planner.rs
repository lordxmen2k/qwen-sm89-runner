use std::fs;

use gguf::GgufModel;
use model::{overage_note, plan, ArchConfig, MachineMemory, RunMode};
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

// ---------------------------------------------------------------------
// The run modes and what each of them leaves for the operating system.
// ---------------------------------------------------------------------

const GIB: u64 = 1024 * 1024 * 1024;

#[test]
fn every_mode_is_named_and_read_back() {
    for mode in RunMode::ALL {
        assert_eq!(RunMode::parse(mode.as_str()), Some(mode));
        assert_eq!(mode.as_str().parse::<RunMode>(), Ok(mode));
    }
    assert_eq!(RunMode::parse("turbo"), None);
    assert_eq!(RunMode::parse(""), None);
    assert!("turbo".parse::<RunMode>().is_err());
}

/// A machine that only runs AI still needs an operating system: no mode takes
/// everything, and the modes are ordered by how much they leave.
#[test]
fn no_mode_takes_everything_and_the_modes_are_ordered() {
    let (vram, ram) = (Some(12 * GIB), Some(64 * GIB));
    let normal = RunMode::Normal.reserve(vram, ram);
    let balanced = RunMode::Balanced.reserve(vram, ram);
    let performance = RunMode::Performance.reserve(vram, ram);

    assert!(normal.vram_bytes > 0 && normal.ram_bytes > 0);
    assert!(normal.vram_bytes >= balanced.vram_bytes);
    assert!(balanced.vram_bytes >= performance.vram_bytes);
    assert!(normal.ram_bytes >= balanced.ram_bytes);
    assert!(balanced.ram_bytes >= performance.ram_bytes);
    assert!(performance.ram_bytes >= 2 * GIB as usize);
    assert!(performance.vram_bytes >= 512 * 1024 * 1024);
    assert!(normal.ram_bytes < 64 * GIB as usize);
}

/// A machine whose totals could not be read still gets a reserve: the floor of
/// the mode, which is a policy and not a measurement.
#[test]
fn an_unmeasured_machine_gets_the_floor_of_the_mode() {
    for mode in RunMode::ALL {
        let reserve = mode.reserve(None, None);
        assert!(reserve.ram_bytes >= 2 * GIB as usize, "{mode:?}");
        assert!(reserve.vram_bytes >= 512 * 1024 * 1024, "{mode:?}");
    }
}

#[test]
fn the_note_names_what_is_needed_and_what_the_machine_has() {
    let machine = MachineMemory {
        vram_free_bytes: Some(5 * GIB),
        vram_total_bytes: Some(12 * GIB),
        ram_free_bytes: Some(40 * GIB),
        ram_total_bytes: Some(64 * GIB),
        disk_free_bytes: Some(800 * GIB),
    };
    let note = overage_note(31 * GIB as usize, &machine, RunMode::Balanced);

    assert!(note.contains("31"), "the note names what is needed: {note}");
    assert!(note.contains("5"), "the note names the free card memory: {note}");
    assert!(note.contains("40"), "the note names the free system memory: {note}");
    assert!(note.contains("balanced"), "the note names the mode: {note}");
    assert!(
        note.contains("may not run properly"),
        "the note says what the user is deciding: {note}"
    );
}

/// A number that was not measured is never printed as one.
#[test]
fn a_machine_that_was_not_measured_is_reported_as_unknown() {
    let machine = MachineMemory {
        vram_free_bytes: None,
        vram_total_bytes: None,
        ram_free_bytes: None,
        ram_total_bytes: None,
        disk_free_bytes: None,
    };
    let note = overage_note(31 * GIB as usize, &machine, RunMode::Performance);
    assert_eq!(
        note.matches("unknown").count(),
        3,
        "card, system memory and disk are each unknown: {note}"
    );
}
