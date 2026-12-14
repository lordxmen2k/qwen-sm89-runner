//! Where the time of one token goes on the real model.
//!
//! The speed of the model is a number; this is the breakdown that says which
//! part of a token that number is made of. The card already counts what it
//! copies and how long the host waits for it, so nothing here guesses: every
//! column is either a counter of the backend or a wall clock around a whole
//! token, and the last column is what is left of the token once the copies and
//! the waits are taken out.
//!
//! One sequence is fed token by token, because the cost of a token on this
//! architecture grows with the position: the sparse attention reads as many
//! cells as the indexer keeps, up to its budget, and the budget is reached
//! only deep into a sequence. The rows are buckets of position, so the growth
//! is visible and the flat part is visible too.
//!
//! It is ignored because it needs the model of this machine and a free NVIDIA
//! GPU:
//!
//! ```powershell
//! cargo test --release -p barracuda --test real_model_profile -- --ignored --nocapture
//! ```
//!
//! | variable | default | meaning |
//! |---|---|---|
//! | `BARRACUDA_PROFILE_TOKENS` | `7000` | how many tokens the sequence is |
//! | `BARRACUDA_PROFILE_CTX` | `65536` | the window the engine is built at |
//! | `BARRACUDA_PROFILE_BUDGET_MIB` | `9913` | the bytes of weights the device may hold |
//! | `BARRACUDA_PROFILE_RECORDING` | `all` | which sequences are recorded: `none`, `tail`, `block+tail`, `all` |
//! | `BARRACUDA_PROFILE_EACH` | unset | print one line a token: where a slow token went |
//!
//! A name that is not a plan stops the run: a measurement of one configuration
//! that quietly ran another is a number that says nothing.
//!
//! The model is `BARRACUDA_QWEN4EXP_MODEL`, then `BARRACUDA_REAL_MODEL`, then
//! `QWEN_SM89_REAL_MODEL`, then the 35B of `G:\models\UD-IQ4_XS`.

use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::Instant;

use engine::graph_plan::CapturePlan;
use engine::qwen4exp_model::Qwen4ExpEngine;
use gguf::GgufModel;
use kernels::{Backend, BackendStats, CudaBackend};
use model::qwen4exp::{validate, Qwen4ExpConfig};

/// The card, which the tests of this file may only use one at a time.
///
/// Each test here builds an engine of its own, and an engine of this model asks
/// the card for most of what it has. The harness runs the tests of one binary
/// at the same time, so two engines at once ask for more than the card holds and
/// the second one fails to allocate. A test takes this lock before it opens the
/// card and keeps it until its engine is gone.
static CARD: Mutex<()> = Mutex::new(());

/// The lock that keeps two real-model engines off the card at once.
///
/// A test that failed while it held the lock leaves it poisoned, and the next
/// test takes it anyway: the lock is here to keep the engines apart, not to
/// report that a test failed.
fn card() -> MutexGuard<'static, ()> {
    CARD.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The edges of the buckets of position, in tokens.
///
/// The buckets reach past the 2048 cells the indexer keeps, because the cost
/// that grows with the context does not stop there: the indexer scores every
/// pool of the window and the whole score buffer comes back to the host, which
/// is a cost of the window and not of the position.
const BUCKETS: [usize; 9] = [0, 32, 128, 512, 1024, 1536, 2048, 4096, 7000];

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

/// What one bucket of positions adds up.
#[derive(Default, Clone)]
struct Bucket {
    tokens: u64,
    nanos: u64,
    upload_bytes: u64,
    upload_nanos: u64,
    download_bytes: u64,
    download_nanos: u64,
    sync_nanos: u64,
    syncs: u64,
    launches: u64,
    /// How long every token of the bucket took, so a bucket whose mean is high
    /// can be told apart from a bucket that holds a few slow tokens.
    each: Vec<u64>,
}

impl Bucket {
    fn add(&mut self, nanos: u64, before: BackendStats, after: BackendStats) {
        self.tokens += 1;
        self.nanos += nanos;
        self.each.push(nanos);
        self.upload_bytes += after.upload_bytes - before.upload_bytes;
        self.upload_nanos += after.upload_nanos - before.upload_nanos;
        self.download_bytes += after.download_bytes - before.download_bytes;
        self.download_nanos += after.download_nanos - before.download_nanos;
        self.sync_nanos += after.sync_nanos - before.sync_nanos;
        self.syncs += after.syncs - before.syncs;
        self.launches += after.launches - before.launches;
    }

    /// The mean of one column, per token, in milliseconds.
    fn ms_per_token(&self, nanos: u64) -> f64 {
        if self.tokens == 0 {
            return 0.0;
        }
        nanos as f64 / self.tokens as f64 / 1_000_000.0
    }

    /// The token of this bucket at this quantile of the times, in milliseconds.
    ///
    /// `q` runs from 0, the fastest token, to 1, the slowest one.
    fn quantile_ms(&self, q: f64) -> f64 {
        if self.each.is_empty() {
            return 0.0;
        }
        let mut sorted = self.each.clone();
        sorted.sort_unstable();
        let at = ((sorted.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
        sorted[at.min(sorted.len() - 1)] as f64 / 1_000_000.0
    }

    /// What is left of a token once the copies and the waits are taken out:
    /// the work the host does on its own.
    fn host_ms_per_token(&self) -> f64 {
        let counted = self.upload_nanos + self.download_nanos + self.sync_nanos;
        self.ms_per_token(self.nanos.saturating_sub(counted))
    }
}

#[test]
#[ignore = "needs the local 35B model and a free NVIDIA GPU; run with --ignored"]
fn the_time_of_one_token_is_split_into_what_it_is_made_of() {
    let _card = card();
    let Some(path) = real_model() else {
        println!("no qwen4exp model on this machine: nothing to profile");
        return;
    };
    let tokens = number("BARRACUDA_PROFILE_TOKENS", 7000);
    let ctx = number("BARRACUDA_PROFILE_CTX", 65_536);
    let budget_mib = number("BARRACUDA_PROFILE_BUDGET_MIB", 9913);
    let recording = std::env::var("BARRACUDA_PROFILE_RECORDING").unwrap_or_else(|_| "all".to_owned());
    let Some(plan) = CapturePlan::from_name(recording.trim()) else {
        panic!(
            "BARRACUDA_PROFILE_RECORDING is {recording:?}, which is not a plan: \
             write none, tail, block+tail or all"
        );
    };
    println!("model: {}", path.display());
    println!("tokens: {tokens}, window: {ctx}, device budget: {budget_mib} MiB");
    println!("recording: {}", plan.name());
    println!(
        "this machine has {} logical cores, and a token of this engine is computed on the one \
         thread of its session",
        std::thread::available_parallelism().map_or(0, |cores| cores.get())
    );

    let model = GgufModel::open(&path).expect("the model opens");
    let cfg = Qwen4ExpConfig::from_metadata(model.metadata(), &model).expect("the configuration");
    let map = validate(&model, &cfg).expect("the tensor map");
    println!(
        "the model states {} experts a layer and uses {} of them, an indexer that keeps {} cells, \
         and {} layers",
        cfg.expert_count, cfg.expert_used_count, cfg.indexer_top_k, cfg.trunk_layers
    );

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
    engine.set_capture_plan(plan);
    println!(
        "the device holds {} MiB of weights every token uses and {} MiB of experts",
        engine.weight_budget().unwrap_or(0) / (1024 * 1024),
        engine.expert_budget().unwrap_or(0) / (1024 * 1024)
    );
    // The counters start here, so the histogram of the run is the histogram of
    // the tokens and of nothing else.
    engine.reset_stats();

    // The regions of a token are measured only when they are asked for: a device
    // region costs a wait before it and a wait after it, so a measured run is
    // slower than a run that is not measured, and the table of the buckets above
    // would be a table of a different run.
    let regions = std::env::var("BARRACUDA_PROFILE_REGIONS").is_ok();
    if regions {
        engine.set_region_timing(true);
        println!(
            "the regions of a token are measured: the buckets below are slower than an \
             unmeasured run, and the region table at the end is what to read"
        );
    }

    // One line a token, when it is asked for: the table below adds a bucket up,
    // and a bucket cannot say which of its tokens was the slow one.
    let each = std::env::var("BARRACUDA_PROFILE_EACH").is_ok();
    if each {
        let epoch = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0.0, |since| since.as_secs_f64());
        println!(
            "one line a token: its position, then total, upload, download, sync and host in ms, \
             then the launches it made"
        );
        println!("the sequence starts at epoch {epoch:.3} seconds");
    }

    // Every bucket is printed the moment it is complete, so a sequence that is
    // stopped before its end still leaves the rows it did reach.
    let header = || {
        println!(
            "\n{:>12}  {:>8}  {:>9}  {:>9}  {:>9}  {:>9}  {:>9}  {:>9}  {:>9}  {:>7}  {:>7}  {:>9}  {:>9}  {:>9}",
            "positions",
            "tokens",
            "ms/token",
            "upload ms",
            "up MiB",
            "down ms",
            "down MiB",
            "sync ms",
            "host ms",
            "syncs",
            "launches",
            "median ms",
            "p95 ms",
            "max ms"
        );
    };
    let row = |label: String, bucket: &Bucket| {
        println!(
            "{:>12}  {:>8}  {:>9.2}  {:>9.2}  {:>9.1}  {:>9.2}  {:>9.1}  {:>9.2}  {:>9.2}  {:>7.1}  {:>7.0}  {:>9.2}  {:>9.2}  {:>9.2}",
            label,
            bucket.tokens,
            bucket.ms_per_token(bucket.nanos),
            bucket.ms_per_token(bucket.upload_nanos),
            bucket.upload_bytes as f64 / bucket.tokens as f64 / 1048576.0,
            bucket.ms_per_token(bucket.download_nanos),
            bucket.download_bytes as f64 / bucket.tokens as f64 / 1048576.0,
            bucket.ms_per_token(bucket.sync_nanos),
            bucket.host_ms_per_token(),
            bucket.syncs as f64 / bucket.tokens as f64,
            bucket.launches as f64 / bucket.tokens as f64,
            bucket.quantile_ms(0.5),
            bucket.quantile_ms(0.95),
            bucket.quantile_ms(1.0),
        );
    };

    header();
    let mut current = 0usize;
    let mut bucket = Bucket::default();
    let mut total = Bucket::default();
    let vocab = cfg.vocab_size as u32;
    let sequence = Instant::now();
    for pos in 0..tokens {
        // A token that is inside the vocabulary and changes from step to step,
        // so the routing of one position is not the routing of the last.
        let token = 100 + (pos as u32 * 7) % (vocab - 100).max(1);
        let before = engine.backend().stats().unwrap_or_default();
        let started = Instant::now();
        engine.forward(token, pos).expect("the forward pass");
        let nanos = started.elapsed().as_nanos() as u64;
        let after = engine.backend().stats().unwrap_or_default();

        let index = BUCKETS.iter().rposition(|edge| pos >= *edge).unwrap_or(0);
        if index != current {
            row(format!("{}..{}", BUCKETS[current], BUCKETS[index]), &bucket);
            bucket = Bucket::default();
            current = index;
        }
        bucket.add(nanos, before, after);
        total.add(nanos, before, after);
        if each {
            // One line a token, so a token that stalls says where it stalled.
            // The host column is what is left of the token once the copies and
            // the waits are taken out, which is the same number the table adds
            // up over a bucket.
            let up = after.upload_nanos - before.upload_nanos;
            let down = after.download_nanos - before.download_nanos;
            let sync = after.sync_nanos - before.sync_nanos;
            let host = nanos.saturating_sub(up + down + sync);
            println!(
                "tok {:>6}  at {:>9.3}  total {:>9.2}  up {:>9.2}  down {:>9.2}  sync {:>9.2}  host {:>9.2}  launches {:>5}",
                pos,
                sequence.elapsed().as_secs_f64(),
                nanos as f64 / 1_000_000.0,
                up as f64 / 1_000_000.0,
                down as f64 / 1_000_000.0,
                sync as f64 / 1_000_000.0,
                host as f64 / 1_000_000.0,
                after.launches - before.launches,
            );
        }
        if pos % 500 == 499 {
            println!(
                "  ... {pos} tokens in {:.0} s, the last one took {:.1} ms",
                sequence.elapsed().as_secs_f64(),
                nanos as f64 / 1_000_000.0
            );
        }
    }
    let last = BUCKETS.get(current + 1).copied().unwrap_or(tokens);
    row(format!("{}..{}", BUCKETS[current], last), &bucket);
    row("every token".to_string(), &total);

    // The launches of one token, by the kernel they were spent on. The counters
    // were forgotten before the first token and are never forgotten inside the
    // run, so the histogram of the run divided by its tokens is the mean of one
    // token.
    if let Some(mut names) = engine.backend().launch_histogram() {
        names.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        println!("\nthe launches of one token, by kernel:");
        println!("{:>28}  {:>10}  {:>7}", "kernel", "launches", "share");
        for (name, count) in &names {
            println!(
                "{:>28}  {:>10.2}  {:>6.2}%",
                name,
                *count as f64 / total.tokens.max(1) as f64,
                100.0 * *count as f64 / total.launches.max(1) as f64
            );
        }
        let counted: u64 = names.iter().map(|(_, count)| *count).sum();
        println!(
            "the names add up to {counted} launches and the counter of the tokens holds {}",
            total.launches
        );
    }

    // The downloads of one token, by the site that made them. The counters were
    // forgotten before the first token and are never forgotten inside the run,
    // so the counts of the run divided by its tokens are the mean of one token,
    // and they add up to the download columns of the table above.
    if let Some(mut sites) = engine.backend().download_sites() {
        sites.sort_by(|a, b| b.nanos.cmp(&a.nanos).then_with(|| a.name.cmp(&b.name)));
        println!("\nthe downloads of one token, by the site that made them:");
        println!(
            "{:>20}  {:>9}  {:>10}  {:>10}  {:>7}",
            "site", "copies", "ms", "KiB", "share"
        );
        for site in &sites {
            println!(
                "{:>20}  {:>9.2}  {:>10.3}  {:>10.1}  {:>6.2}%",
                site.name,
                site.calls as f64 / total.tokens.max(1) as f64,
                site.nanos as f64 / total.tokens.max(1) as f64 / 1_000_000.0,
                site.bytes as f64 / total.tokens.max(1) as f64 / 1024.0,
                100.0 * site.nanos as f64 / total.download_nanos.max(1) as f64,
            );
        }
        let bytes: u64 = sites.iter().map(|site| site.bytes).sum();
        let nanos: u64 = sites.iter().map(|site| site.nanos).sum();
        println!(
            "the sites add up to {bytes} bytes and {:.1} ms, and the counter of the tokens holds \
             {} bytes and {:.1} ms",
            nanos as f64 / 1e6,
            total.download_bytes,
            total.download_nanos as f64 / 1e6
        );
        assert_eq!(
            bytes, total.download_bytes,
            "the bytes of the sites do not add up to the download counter of the tokens"
        );
        assert_eq!(
            nanos, total.download_nanos,
            "the time of the sites does not add up to the download counter of the tokens"
        );
    }

    // The uploads of one token, by the site that made them, and what the slab
    // of experts holds at the end of the run. The upload columns of the table
    // above say how many bytes a token moved onto the card; this says whose
    // they were, which is the difference between a cache of experts that
    // stopped converging and a cache of dense weights that never held.
    if let Some(mut sites) = engine.backend().upload_sites() {
        sites.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.name.cmp(&b.name)));
        println!("\nthe uploads of one token, by the site that made them:");
        println!(
            "{:>20}  {:>9}  {:>10}  {:>10}  {:>7}",
            "site", "copies", "ms", "KiB", "share"
        );
        for site in &sites {
            println!(
                "{:>20}  {:>9.2}  {:>10.3}  {:>10.1}  {:>6.2}%",
                site.name,
                site.calls as f64 / total.tokens.max(1) as f64,
                site.nanos as f64 / total.tokens.max(1) as f64 / 1_000_000.0,
                site.bytes as f64 / total.tokens.max(1) as f64 / 1024.0,
                100.0 * site.bytes as f64 / total.upload_bytes.max(1) as f64,
            );
        }
        let bytes: u64 = sites.iter().map(|site| site.bytes).sum();
        let nanos: u64 = sites.iter().map(|site| site.nanos).sum();
        // The sites do not add up to the counter, and the difference is not
        // noise: `upload_bytes` adds to the totals without naming a site, so
        // every upload made through it is counted and attributed to nobody.
        // The downloads above do add up, because nothing makes a download
        // without naming its site.
        println!(
            "the sites add up to {bytes} bytes and {:.1} ms, and the counter of the tokens holds \
             {} bytes and {:.1} ms: {} bytes a token were counted and attributed to no site",
            nanos as f64 / 1e6,
            total.upload_bytes,
            total.upload_nanos as f64 / 1e6,
            total.upload_bytes.saturating_sub(bytes) / total.tokens.max(1),
        );
    }
    println!(
        "\nexpert cache: {} slots of {} bytes, holding {} experts, {} in use",
        engine.expert_slots(),
        engine.expert_slot_bytes(),
        engine.resident_experts(),
        engine.experts_in_use(),
    );

    // What one token spends in each region of the engine, when the regions were
    // measured. A device region is the work the device did, with the device idle
    // before it and waited for after it; a host region is whatever the host
    // spent in it, the copies and the waits included.
    if regions {
        let times = engine.region_times();
        let total_nanos: u64 = times.iter().map(|(_, _, nanos)| *nanos).sum();
        println!("\nthe regions of one token:");
        println!(
            "{:>22}  {:>9}  {:>10}  {:>10}  {:>7}",
            "region", "runs", "ms/token", "us/run", "share"
        );
        for (name, calls, nanos) in &times {
            println!(
                "{:>22}  {:>9.2}  {:>10.3}  {:>10.1}  {:>6.2}%",
                name,
                *calls as f64 / total.tokens.max(1) as f64,
                *nanos as f64 / total.tokens.max(1) as f64 / 1_000_000.0,
                *nanos as f64 / (*calls).max(1) as f64 / 1_000.0,
                100.0 * *nanos as f64 / total_nanos.max(1) as f64,
            );
        }
        println!(
            "the regions add up to {:.2} ms a token, and the tokens of this measured run took \
             {:.2} ms each",
            total_nanos as f64 / total.tokens.max(1) as f64 / 1_000_000.0,
            total.ms_per_token(total.nanos)
        );
    }

    println!(
        "\nthe whole sequence of {tokens} tokens took {:.1} s",
        total.nanos as f64 / 1e9
    );
}

/// What the prompt path is worth: the same tokens read one at a time through
/// the decode path, and through the prompt path.
///
/// The two do the same work for every token. What the prompt path leaves out is
/// the wait for the device and the copy of the logits, for every token but the
/// last. Each path is run twice and both runs are printed, because the first
/// run of a pair pays for whatever the page cache does not hold yet.
#[test]
#[ignore = "needs the local 35B model and a free NVIDIA GPU; run with --ignored"]
fn the_prompt_path_is_measured_against_the_decode_path() {
    let _card = card();
    let Some(path) = real_model() else {
        println!("no qwen4exp model on this machine: nothing to profile");
        return;
    };
    let count = number("BARRACUDA_PROFILE_PROMPT_TOKENS", 256);
    let ctx = number("BARRACUDA_PROFILE_CTX", 65_536);
    let budget_mib = number("BARRACUDA_PROFILE_BUDGET_MIB", 9913);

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

    let vocab = cfg.vocab_size as u32;
    let tokens: Vec<u32> = (0..count)
        .map(|pos| 100 + (pos as u32 * 7) % (vocab - 100).max(1))
        .collect();
    println!("a prompt of {count} tokens, read twice through each path");

    for round in 1..=2 {
        engine.reset();
        let started = Instant::now();
        for (pos, token) in tokens.iter().enumerate() {
            engine.forward(*token, pos).expect("the forward pass");
        }
        let decode = started.elapsed().as_secs_f64();

        engine.reset();
        let started = Instant::now();
        engine.forward_prompt(&tokens, 0).expect("the prompt pass");
        let prompt = started.elapsed().as_secs_f64();

        println!(
            "  round {round}: decode path {decode:.2} s ({:.1} t/s), prompt path {prompt:.2} s \
             ({:.1} t/s), the prompt path is {:.1}% faster",
            count as f64 / decode,
            count as f64 / prompt,
            100.0 * (decode - prompt) / decode
        );
    }
}
