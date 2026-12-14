//! What each choice of the expert that leaves would upload.
//!
//! A token of the 35B moves 65.6 MiB of experts onto the card and spends about
//! 8 ms of its 30 ms doing it, and every byte of that is a miss: an expert the
//! routing asked for that the slab did not hold. Which expert leaves when the
//! slab is full decides how many of those there are. Those figures were
//! measured when the engine left the one asked for last; it now leaves the one
//! asked for longest ago, which uploads 7.6 MiB a token in 2.29 ms.
//!
//! That reasoning is about a slab larger than the experts a run touches. It is
//! not about this card: the slab holds 4,650 experts and a run of 2,500 tokens
//! touches 6,257, so the slab is always smaller than the working set and every
//! choice of victim misses on something.
//!
//! This runs the model, writes down the experts every token of every layer
//! routed to, and replays that trace against the policies below at the size of
//! the real slab. Nothing here runs a kernel: the trace is what the model
//! routed, and a policy changes only which bytes cross the bus, never what a
//! token computes. The trace is the same whichever policy is replayed, so the
//! policies are compared on the same run.
//!
//! The policy the engine uses is replayed beside the misses the card measured:
//! a simulation that does not reproduce the engine it models says nothing
//! about a policy the engine does not use.
//!
//! It is ignored because it needs the model of this machine and a free NVIDIA
//! GPU:
//!
//! ```powershell
//! cargo test --release -p barracuda --test expert_policy -- --ignored --nocapture
//! ```

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};

use engine::qwen4exp_model::Qwen4ExpEngine;
use gguf::GgufModel;
use kernels::{Backend, CudaBackend};
use model::qwen4exp::{validate, Qwen4ExpConfig};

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

/// One expert of one layer, as the trace names it.
type Key = (usize, usize);

/// One ask: the layer, and the experts the routing of one token chose, in the
/// order the routing ordered them.
type Ask = (usize, Vec<usize>);

/// What a policy leaves when the slab is full.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Policy {
    /// The one asked for last.
    MostRecent,
    /// The one asked for longest ago.
    LeastRecent,
    /// The one asked for least often over the run so far.
    LeastOften,
    /// The one asked for least often, with the counts halved every few
    /// hundred tokens so an expert that was busy long ago stops being kept.
    LeastOftenAged,
    /// The one that is asked for again farthest in the future, which no
    /// running engine can do: the bound the other policies are read against.
    FarthestAway,
}

impl Policy {
    fn name(self) -> &'static str {
        match self {
            Policy::MostRecent => "the one asked for last",
            Policy::LeastRecent => "the one asked for longest ago",
            Policy::LeastOften => "the one asked for least often",
            Policy::LeastOftenAged => "the one asked for least often, aged",
            Policy::FarthestAway => "the one asked for farthest in the future",
        }
    }
}

/// The order a policy keeps its experts in. The map is ordered, so its first
/// key is the expert that leaves.
struct Order {
    ranks: BTreeMap<(u64, u64, Key), ()>,
    held: HashMap<Key, (u64, u64)>,
}

impl Order {
    fn new() -> Order {
        Order {
            ranks: BTreeMap::new(),
            held: HashMap::new(),
        }
    }

    fn set(&mut self, key: Key, rank: (u64, u64)) {
        if let Some(old) = self.held.insert(key, rank) {
            self.ranks.remove(&(old.0, old.1, key));
        }
        self.ranks.insert((rank.0, rank.1, key), ());
    }

    fn remove(&mut self, key: Key) {
        if let Some(old) = self.held.remove(&key) {
            self.ranks.remove(&(old.0, old.1, key));
        }
    }

    fn len(&self) -> usize {
        self.held.len()
    }

    fn holds(&self, key: Key) -> bool {
        self.held.contains_key(&key)
    }

    /// The first expert that may leave, which is the first one the policy
    /// ranks lowest and no fetch is reading.
    fn victim(&self, pinned: &HashSet<Key>) -> Key {
        self.ranks
            .keys()
            .map(|(_, _, key)| *key)
            .find(|key| !pinned.contains(key))
            .expect("a slab larger than one fetch always has a slot to give")
    }
}

/// For every read of the run, the next read that asks for the same expert, or
/// the end of the run when nothing asks for it again. Only the offline policy
/// reads this, and it is the whole reason that policy cannot be run for real.
fn next_reads(trace: &[Ask]) -> Vec<usize> {
    let reads: usize = trace.iter().map(|(_, experts)| experts.len()).sum();
    let mut next = vec![usize::MAX; reads];
    let mut last: HashMap<Key, usize> = HashMap::new();
    let mut at = reads;
    for (layer, experts) in trace.iter().rev() {
        for expert in experts.iter().rev() {
            at -= 1;
            let key = (*layer, *expert);
            if let Some(seen) = last.get(&key) {
                next[at] = *seen;
            }
            last.insert(key, at);
        }
    }
    next
}

/// Replays the asks of a run against a slab of `slots` experts under one
/// policy, and returns how many experts the run had to upload.
fn misses_of(policy: Policy, slots: usize, trace: &[Ask]) -> usize {
    let next = next_reads(trace);
    let mut order = Order::new();
    let mut counts: HashMap<Key, u64> = HashMap::new();
    let mut ticks: HashMap<Key, u64> = HashMap::new();
    let mut pinned: HashSet<Key> = HashSet::new();
    let mut misses = 0usize;
    let mut tick = 0u64;
    let mut read = 0usize;

    for (layer, experts) in trace {
        for expert in experts {
            let key = (*layer, *expert);
            tick += 1;
            *counts.entry(key).or_insert(0) += 1;
            ticks.insert(key, tick);

            let rank = match policy {
                // The one asked for last leaves: the highest tick is the
                // lowest rank.
                Policy::MostRecent => (u64::MAX - tick, 0),
                Policy::LeastRecent => (tick, 0),
                Policy::LeastOften | Policy::LeastOftenAged => (counts[&key], ticks[&key]),
                Policy::FarthestAway => (u64::MAX - next[read] as u64, 0),
            };
            read += 1;

            if order.holds(key) {
                pinned.insert(key);
                order.set(key, rank);
                continue;
            }

            misses += 1;
            if order.len() >= slots {
                let leaving = order.victim(&pinned);
                order.remove(leaving);
                counts.remove(&leaving);
                ticks.remove(&leaving);
            }
            pinned.insert(key);
            order.set(key, rank);
        }
        pinned.clear();

        if policy == Policy::LeastOftenAged && read % (320 * 256) == 0 {
            // Every 256 tokens the counts are halved, so an expert that was busy
            // long ago stops being kept for it.
            for count in counts.values_mut() {
                *count /= 2;
            }
            let held: Vec<Key> = order.held.keys().copied().collect();
            let mut aged = Order::new();
            for key in held {
                aged.set(key, (counts[&key], ticks[&key]));
            }
            order = aged;
        }
    }
    misses
}

#[test]
#[ignore = "needs the local 35B model and a free NVIDIA GPU; run with --ignored"]
fn what_each_choice_of_the_expert_that_leaves_would_upload() {
    let _card = card();
    let Some(path) = real_model() else {
        println!("no qwen4exp model on this machine: nothing to replay");
        return;
    };
    let tokens = number("BARRACUDA_PROFILE_TOKENS", 2500);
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
    engine.record_expert_use(true);

    let vocab = cfg.vocab_size as u32;
    // The tokens of the run. `BARRACUDA_PROFILE_SEQUENCE` picks a second
    // sequence whose tokens have nothing to do with the first, so a routing
    // skew that belongs to one sequence and not to the model is told apart
    // from one that belongs to the model.
    let sequence = std::env::var("BARRACUDA_PROFILE_SEQUENCE").unwrap_or_default();
    let token_at = |pos: usize| -> u32 {
        match sequence.as_str() {
            "scatter" => {
                // A multiplicative hash of the position, so no two positions
                // of the run read neighbouring tokens.
                let hashed = (pos as u64).wrapping_mul(2_654_435_761) % (vocab as u64 - 100);
                100 + hashed as u32
            }
            _ => 100 + (pos as u32 * 7) % (vocab - 100).max(1),
        }
    };
    let mut uploaded = 0u64;
    let mut upload_nanos = 0u64;
    for pos in 0..tokens {
        let token = token_at(pos);
        let before = engine.backend().stats().unwrap_or_default();
        engine.forward(token, pos).expect("the forward pass");
        let after = engine.backend().stats().unwrap_or_default();
        uploaded += after.upload_bytes - before.upload_bytes;
        upload_nanos += after.upload_nanos - before.upload_nanos;
    }

    let slots = engine.expert_slots();
    let slot_bytes = engine.expert_slot_bytes();
    let record = engine.expert_use().expect("the run recorded its experts");
    let layers = record.layers();

    let mut trace: Vec<Ask> = Vec::new();
    let mut reads = 0usize;
    let mut distinct: HashSet<Key> = HashSet::new();
    for at in 0..record.tokens() {
        for layer in 0..layers {
            if let Some(experts) = record.layer(layer).get(at) {
                reads += experts.len();
                for expert in experts {
                    distinct.insert((layer, *expert));
                }
                trace.push((layer, experts.clone()));
            }
        }
    }

    let measured_misses = uploaded as f64 / slot_bytes as f64;
    let seconds_per_byte = upload_nanos as f64 / 1e9 / uploaded.max(1) as f64;
    println!(
        "{tokens} tokens of the sequence {:?}, {layers} layers that route, {reads} expert reads, \
         {} distinct experts, a slab of {slots} slots of {slot_bytes} bytes",
        if sequence.is_empty() {
            "walk"
        } else {
            &sequence
        },
        distinct.len()
    );
    println!(
        "the card uploaded {:.1} MiB a token in {:.2} ms a token, which is {:.1} experts a token",
        uploaded as f64 / tokens as f64 / 1048576.0,
        upload_nanos as f64 / tokens as f64 / 1e6,
        measured_misses / tokens as f64
    );

    println!("\nthe uploads of one token, by the policy that leaves:");
    println!(
        "{:>46}  {:>9}  {:>10}  {:>9}",
        "policy", "misses", "MiB/token", "ms/token"
    );
    for policy in [
        Policy::MostRecent,
        Policy::LeastRecent,
        Policy::LeastOften,
        Policy::LeastOftenAged,
        Policy::FarthestAway,
    ] {
        let misses = misses_of(policy, slots, &trace);
        let bytes = misses as f64 * slot_bytes as f64 / tokens as f64;
        println!(
            "{:>46}  {:>9.1}  {:>10.1}  {:>9.2}",
            policy.name(),
            misses as f64 / tokens as f64,
            bytes / 1048576.0,
            bytes * seconds_per_byte * 1e3
        );
    }
    println!(
        "\nthe engine measured {:.1} misses a token; it leaves the one asked for longest ago, \
         which is the second row",
        measured_misses / tokens as f64
    );

    // What a cache of the bytes on the host could answer. An upload whose
    // expert was uploaded before is answered by a host cache that still holds
    // it, and the distance says how large that cache has to be; an upload of an
    // expert the run never uploaded before is answered by nothing, because the
    // bytes have to come from the file whatever the host holds.
    println!("\nwhat a cache of the bytes on the host could answer:");
    for policy in [Policy::MostRecent, Policy::LeastRecent] {
        let distances = upload_distances(policy, slots, &trace);
        let first = distances.iter().filter(|at| **at == usize::MAX).count();
        println!(
            "\n{}: {} uploads, {} of them the first time the run asked for that expert",
            policy.name(),
            distances.len(),
            first
        );
        for held in [256usize, 512, 1024, 2048, 4096, 8192] {
            let served = distances.iter().filter(|at| **at < held).count();
            println!(
                "  a host cache of {:>5} experts ({:>5.1} GiB) answers {:>5.1}% of the uploads",
                held,
                held as f64 * slot_bytes as f64 / 1073741824.0,
                100.0 * served as f64 / distances.len() as f64
            );
        }
    }
}

/// For every expert a replay had to upload, how many uploads came between it
/// and the last upload of the same expert, or `usize::MAX` when the run had
/// never uploaded that expert before.
///
/// The distance is what a cache of the bytes on the host has to span: a cache
/// that keeps the last `h` uploaded experts answers an upload whose distance is
/// under `h`, and answers none of the first uploads.
fn upload_distances(policy: Policy, slots: usize, trace: &[Ask]) -> Vec<usize> {
    let next = next_reads(trace);
    let mut order = Order::new();
    let mut counts: HashMap<Key, u64> = HashMap::new();
    let mut ticks: HashMap<Key, u64> = HashMap::new();
    let mut pinned: HashSet<Key> = HashSet::new();
    let mut uploaded_at: HashMap<Key, usize> = HashMap::new();
    let mut uploads = 0usize;
    let mut tick = 0u64;
    let mut read = 0usize;
    let mut distances = Vec::new();

    for (layer, experts) in trace {
        for expert in experts {
            let key = (*layer, *expert);
            tick += 1;
            *counts.entry(key).or_insert(0) += 1;
            ticks.insert(key, tick);

            let rank = match policy {
                Policy::MostRecent => (u64::MAX - tick, 0),
                Policy::LeastRecent => (tick, 0),
                Policy::LeastOften | Policy::LeastOftenAged => (counts[&key], ticks[&key]),
                Policy::FarthestAway => (u64::MAX - next[read] as u64, 0),
            };
            read += 1;

            if order.holds(key) {
                pinned.insert(key);
                order.set(key, rank);
                continue;
            }

            distances.push(
                uploaded_at
                    .get(&key)
                    .map_or(usize::MAX, |seen| uploads - *seen),
            );
            uploaded_at.insert(key, uploads);
            uploads += 1;

            if order.len() >= slots {
                let leaving = order.victim(&pinned);
                order.remove(leaving);
                counts.remove(&leaving);
                ticks.remove(&leaving);
            }
            pinned.insert(key);
            order.set(key, rank);
        }
        pinned.clear();
    }
    distances
}
