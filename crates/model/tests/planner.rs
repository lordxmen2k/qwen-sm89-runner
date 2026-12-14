use std::fs;

use gguf::GgufModel;
use model::{overage_note, plan, reserve_note, ArchConfig, MachineMemory, OsReserve, RunMode};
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

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;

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

/// A card has to keep memory free for a large allocation to stay resident, and
/// no mode may leave it less than that.
///
/// Measured on a 12,282 MiB card, one build and one model: a token took 21.8 ms
/// with 1,442 MiB left free, 38.3 ms with 1,307 MiB, 60.3 ms with 1,129 MiB and
/// 82.2 ms with 788 MiB. Below about a tenth of the card the driver stops
/// keeping the allocation resident and the token pays for it, so the mode a
/// user picks is not a say in how little the card is left.
#[test]
fn every_mode_keeps_what_a_card_needs_to_keep_an_allocation_resident() {
    for mode in RunMode::ALL {
        let reserve = mode.reserve(Some(12 * GIB), Some(64 * GIB));
        assert!(
            reserve.vram_bytes as u64 >= 12 * GIB / 100 * 15,
            "{mode:?} keeps {} bytes of a 12 GiB card",
            reserve.vram_bytes
        );
    }
}

/// What a card keeps is a share of the card, so a bigger card keeps more.
#[test]
fn a_bigger_card_keeps_more_of_itself_free() {
    let small = RunMode::Balanced.reserve(Some(8 * GIB), None).vram_bytes as u64;
    let large = RunMode::Balanced.reserve(Some(24 * GIB), None).vram_bytes as u64;
    assert_eq!(small, 8 * GIB / 100 * 15);
    assert_eq!(large, 24 * GIB / 100 * 15);
}

/// A card whose size could not be read keeps the least that keeps an
/// allocation resident, which is a policy and not a guess at the card.
#[test]
fn a_card_of_unknown_size_keeps_the_least_that_keeps_an_allocation_resident() {
    for mode in RunMode::ALL {
        let reserve = mode.reserve(None, None);
        assert!(reserve.vram_bytes as u64 >= GIB, "{mode:?}");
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
    let note = overage_note(
        31 * GIB as usize,
        &machine,
        OsReserve::for_mode(RunMode::Balanced),
    );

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
    let note = overage_note(
        31 * GIB as usize,
        &machine,
        OsReserve::for_mode(RunMode::Performance),
    );
    assert_eq!(
        note.matches("unknown").count(),
        3,
        "card, system memory and disk are each unknown: {note}"
    );
}

// ---------------------------------------------------------------------
// What the user asked the system to keep.
// ---------------------------------------------------------------------

/// A mode is a policy. What the user asks for is a decision, and it replaces
/// the policy for the kind of memory it names.
#[test]
fn a_reserve_without_anything_asked_for_is_the_reserve_of_the_mode() {
    for mode in RunMode::ALL {
        let reserve = OsReserve::for_mode(mode);
        assert_eq!(reserve.mode(), mode);
        assert!(!reserve.vram_chosen_by_user(), "{mode:?}");
        assert!(!reserve.ram_chosen_by_user(), "{mode:?}");
        assert_eq!(
            reserve.vram_bytes(Some(12 * GIB)),
            mode.reserve(Some(12 * GIB), None).vram_bytes as u64,
            "{mode:?}"
        );
        assert_eq!(
            reserve.ram_bytes(Some(64 * GIB)),
            mode.reserve(None, Some(64 * GIB)).ram_bytes as u64,
            "{mode:?}"
        );
    }
}

#[test]
fn a_reserve_the_user_asked_for_replaces_the_one_of_the_mode() {
    let reserve = OsReserve::for_mode(RunMode::Performance)
        .with_vram_bytes(3 * GIB)
        .with_ram_bytes(9 * GIB);
    assert_eq!(reserve.vram_bytes(Some(12 * GIB)), 3 * GIB);
    assert_eq!(reserve.ram_bytes(Some(64 * GIB)), 9 * GIB);
    assert!(reserve.vram_chosen_by_user());
    assert!(reserve.ram_chosen_by_user());
    assert_eq!(
        reserve.mode(),
        RunMode::Performance,
        "asking for a reserve does not change the mode"
    );
}

/// The machine belongs to the user: a reserve of nothing is a reserve.
#[test]
fn a_reserve_the_user_asked_for_may_be_nothing() {
    let reserve = OsReserve::for_mode(RunMode::Normal)
        .with_vram_bytes(0)
        .with_ram_bytes(0);
    assert_eq!(reserve.vram_bytes(Some(12 * GIB)), 0);
    assert_eq!(reserve.ram_bytes(Some(64 * GIB)), 0);
}

/// A number the user typed is kept whatever the probe could or could not read:
/// it is a decision, not a measurement.
#[test]
fn a_reserve_the_user_asked_for_is_kept_on_a_machine_that_was_not_measured() {
    let reserve = OsReserve::for_mode(RunMode::Normal)
        .with_vram_bytes(7)
        .with_ram_bytes(9);
    assert_eq!(reserve.vram_bytes(None), 7);
    assert_eq!(reserve.ram_bytes(None), 9);
}

#[test]
fn asking_for_one_kind_of_memory_leaves_the_other_with_the_mode() {
    let reserve = OsReserve::for_mode(RunMode::Balanced).with_vram_bytes(GIB);
    assert_eq!(reserve.vram_bytes(Some(12 * GIB)), GIB);
    assert!(reserve.vram_chosen_by_user());
    assert!(!reserve.ram_chosen_by_user());
    assert_eq!(
        reserve.ram_bytes(Some(64 * GIB)),
        RunMode::Balanced.reserve(None, Some(64 * GIB)).ram_bytes as u64
    );
}

#[test]
fn choosing_a_mode_again_forgets_what_the_user_asked_for() {
    let asked = OsReserve::for_mode(RunMode::Normal).with_vram_bytes(0);
    let again = OsReserve::for_mode(asked.mode());
    assert_eq!(again, OsReserve::for_mode(RunMode::Normal));
    assert!(!again.vram_chosen_by_user());
}

/// The trace says what the system was left, so a run can be explained.
#[test]
fn the_note_says_what_the_system_keeps() {
    let machine = MachineMemory {
        vram_free_bytes: Some(5 * GIB),
        vram_total_bytes: Some(12 * GIB),
        ram_free_bytes: Some(40 * GIB),
        ram_total_bytes: Some(64 * GIB),
        disk_free_bytes: Some(800 * GIB),
    };
    let reserve = OsReserve::for_mode(RunMode::Balanced)
        .with_vram_bytes(768 * MIB)
        .with_ram_bytes(4 * GIB);
    let note = overage_note(31 * GIB as usize, &machine, reserve);
    assert!(
        note.contains("the system keeps 768 MiB of the card and 4096 MiB of system memory"),
        "the note names what the system keeps: {note}"
    );
}

/// Every session says what it left the system, whether or not the model fits.
#[test]
fn the_reserve_note_names_the_mode_and_what_the_system_keeps() {
    let machine = MachineMemory {
        vram_free_bytes: None,
        vram_total_bytes: Some(12 * GIB),
        ram_free_bytes: None,
        ram_total_bytes: Some(64 * GIB),
        disk_free_bytes: None,
    };
    let note = reserve_note(OsReserve::for_mode(RunMode::Performance), &machine);
    assert!(note.contains("mode performance"), "the mode is named: {note}");
    assert!(
        note.contains(&format!(
            "the system keeps {} MiB of the card",
            12 * GIB / 100 * 15 / MIB
        )),
        "what a card needs to keep an allocation resident is what is kept: {note}"
    );
    assert!(
        note.contains(&format!(
            "{} MiB of system memory",
            64 * GIB / 100 * 8 / MIB
        )),
        "the share of the mode is what is kept: {note}"
    );
    assert!(
        !note.contains("unknown"),
        "a reserve is a policy and always has a number: {note}"
    );
}
