//! What a forward pass spends in each of its regions.
//!
//! A region is a named stretch of a token: the embedding, a mixer, a token
//! mixer, the experts, the head. The engine measures them only when it is asked
//! to, because measuring a device region costs a wait before it and a wait
//! after it. A timer that is off reports nothing at all: a region that was
//! never measured must not read as a region that took no time.
//!
//! The measurements must not change what the engine answers, which is the other
//! half of what is held here.

use engine::qwen4exp_model::{Qwen4ExpEngine, RegionTimer};
use gguf::GgufModel;
use kernels::CpuRefBackend;
use model::qwen4exp::{validate, Qwen4ExpConfig};
use testutil::qwen4exp_fixture_scaled;

/// The amplitude the fixture is scaled to, as the other engine tests use it.
const AMPLITUDE: f32 = 0.5;

/// The fixture on disk, opened the way a real model is opened.
fn open(bytes: &[u8]) -> (tempfile::NamedTempFile, GgufModel) {
    let file = tempfile::NamedTempFile::new().expect("a temporary file");
    std::fs::write(file.path(), bytes).expect("the fixture is written");
    let model = GgufModel::open(file.path()).expect("the fixture opens");
    (file, model)
}

/// The fixture, its configuration and its tensor map.
fn fixture(
    seed: u32,
) -> (
    tempfile::NamedTempFile,
    GgufModel,
    Qwen4ExpConfig,
    model::Qwen4ExpMap,
) {
    let (keep, model) = open(&qwen4exp_fixture_scaled(
        seed,
        AMPLITUDE,
        |_kv, _tensors| {},
    ));
    let cfg = Qwen4ExpConfig::from_metadata(model.metadata(), &model).expect("the configuration");
    let map = validate(&model, &cfg).expect("every tensor the forward pass reads");
    (keep, model, cfg, map)
}

/// A timer that was never started measures nothing.
#[test]
fn a_timer_that_is_off_reports_no_region() {
    let mut timer = RegionTimer::default();
    assert!(!timer.is_on(), "a timer that was never started is off");
    timer.add("tail", 1_000);
    assert!(
        timer.times().is_empty(),
        "a timer that is off counted a region: {:?}",
        timer.times()
    );
}

/// A region is counted with the number of times it ran and the time it took.
#[test]
fn a_region_is_counted_with_its_runs_and_its_time() {
    let mut timer = RegionTimer::default();
    timer.start();
    timer.add("tail", 1_000);
    timer.add("tail", 2_500);
    timer.add("head", 10);

    let times = timer.times();
    assert_eq!(times.len(), 2, "two regions were measured: {times:?}");
    let tail = times
        .iter()
        .find(|(name, _, _)| name == "tail")
        .expect("the tail was measured");
    assert_eq!(tail.1, 2, "the tail ran twice: {tail:?}");
    assert_eq!(
        tail.2, 3_500,
        "the tail took the time of its two runs: {tail:?}"
    );
    assert_eq!(
        times[0].0, "tail",
        "the regions come longest first: {times:?}"
    );
}

/// Starting a timer forgets what it measured before, so a measurement starts
/// from zero.
#[test]
fn starting_a_timer_forgets_what_it_measured_before() {
    let mut timer = RegionTimer::default();
    timer.start();
    timer.add("tail", 1_000);
    assert_eq!(
        timer.times().len(),
        1,
        "the first measurement holds a region"
    );

    timer.start();
    assert!(
        timer.times().is_empty(),
        "starting the timer again kept what it measured before: {:?}",
        timer.times()
    );

    timer.stop();
    timer.add("tail", 1_000);
    assert!(
        timer.times().is_empty(),
        "a timer that was stopped still counted a region: {:?}",
        timer.times()
    );
}

/// An engine that was not asked to measure reports no region, however many
/// tokens it read.
#[test]
fn an_engine_that_is_not_measuring_reports_no_region() {
    let ctx = 16;
    let (_keep, model, cfg, map) = fixture(11);
    let mut engine = Qwen4ExpEngine::new(CpuRefBackend::new(), &model, &cfg, &map, ctx)
        .expect("the engine is built");
    for (pos, token) in [3u32, 7, 11].iter().enumerate() {
        engine.forward(*token, pos).expect("the forward pass");
    }
    assert!(
        engine.region_times().is_empty(),
        "an engine that measures nothing reported regions: {:?}",
        engine.region_times()
    );
}

/// A measured token reports the regions it ran, and a region that runs once a
/// layer is counted once a layer for every token.
#[test]
fn a_measured_token_reports_the_regions_it_ran() {
    let ctx = 16;
    let (_keep, model, cfg, map) = fixture(11);
    let mut engine = Qwen4ExpEngine::new(CpuRefBackend::new(), &model, &cfg, &map, ctx)
        .expect("the engine is built");
    engine.set_region_timing(true);

    let tokens = [3u32, 7];
    for (pos, token) in tokens.iter().enumerate() {
        engine.forward(*token, pos).expect("the forward pass");
    }

    let times = engine.region_times();
    assert!(!times.is_empty(), "a measured token reported no region");
    for (name, calls, _) in &times {
        assert!(*calls > 0, "the region {name} was counted no times");
    }
    // A region that does almost nothing can fall between two ticks of the
    // clock and measure no time at all, so what is asserted is that the token
    // as a whole took time, not that each one of its regions did.
    let total: u64 = times.iter().map(|(_, _, nanos)| *nanos).sum();
    assert!(total > 0, "a measured token took no time at all: {times:?}");
    let calls = |wanted: &str| {
        times
            .iter()
            .find(|(name, _, _)| name == wanted)
            .map(|(_, calls, _)| *calls)
            .unwrap_or_else(|| panic!("the region {wanted} was not measured: {times:?}"))
    };
    assert_eq!(
        calls("tail"),
        tokens.len() as u64 * cfg.trunk_layers as u64,
        "the experts of every layer of every token were not measured once each: {times:?}"
    );
    assert_eq!(
        calls("head"),
        tokens.len() as u64,
        "the head was not measured once a token: {times:?}"
    );
    assert_eq!(
        calls("embed"),
        tokens.len() as u64,
        "the embedding was not measured once a token: {times:?}"
    );
}

/// Measuring the regions must not change what the engine answers.
#[test]
fn measuring_the_regions_does_not_change_the_answer() {
    let ctx = 16;
    let (_keep, model, cfg, map) = fixture(11);
    let mut plain = Qwen4ExpEngine::new(CpuRefBackend::new(), &model, &cfg, &map, ctx)
        .expect("the engine that measures nothing");
    let mut measured = Qwen4ExpEngine::new(CpuRefBackend::new(), &model, &cfg, &map, ctx)
        .expect("the engine that measures");
    measured.set_region_timing(true);

    for (pos, token) in [3u32, 7, 11, 2].iter().enumerate() {
        let want = plain.forward(*token, pos).expect("the plain forward pass");
        let got = measured
            .forward(*token, pos)
            .expect("the measured forward pass");
        assert_eq!(
            got, want,
            "the token at position {pos} answered differently when the regions were measured"
        );
    }
}
