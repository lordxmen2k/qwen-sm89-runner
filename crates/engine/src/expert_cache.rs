//! The experts a device holds between tokens.
//!
//! A mixture-of-experts model routes each token to a few of many experts, and
//! which experts those are changes from token to token. Moving every expert a
//! token uses onto the device and giving it back at the end of the token means
//! the same bytes cross the bus again and again; a device that has room keeps
//! them instead.
//!
//! The cache is one slab of device memory cut into slots of the size of the
//! largest expert, with a list of the slots in the order they were last asked
//! for: an expert that is asked for again is not uploaded twice. One slab
//! rather than one buffer per expert matters twice over: the device allocator
//! is not asked for thousands of small buffers, and the experts a token routes
//! to can be read by one kernel each, because a kernel can be handed their
//! offsets in the slab. That is what takes a layer from a launch per expert
//! down to a launch per projection.
//!
//! Two things decide which expert gives its slot away when the slab is full,
//! and both of them are about what a forward pass is about to do.
//!
//! An expert a fetch has taken is in use: the fetch wrote down where its bytes
//! are, and the launches that follow read them there. Giving that slot away
//! would hand those launches the bytes of another expert, so an expert in use
//! never leaves. A fetch that needs more experts at once than the slab has
//! slots is refused by name rather than answered with another expert's weights.
//!
//! Of the experts nobody is reading, the one asked for longest ago is the one
//! that leaves. A slab larger than the experts a run touches can do better by
//! leaving the one asked for *last*: a forward pass reads its layers in the
//! same order every token, so the expert it read last is the farthest from
//! being asked for again. That is not the slab this model has. The budget of
//! this card leaves 4,650 slots and a run of 2,500 tokens touches 6,257
//! experts, so the slab is always smaller than the working set, and the expert
//! asked for last is then one of the busiest there is: leaving it misses on
//! the asks that follow.
//!
//! Which of the two is right is a question about the run and not about the
//! cache, so it was measured rather than argued. `cargo test -p barracuda
//! --test expert_policy -- --ignored --nocapture` replays the routing of a run
//! against both choices at the size of the real slab: leaving the one asked
//! for last uploads 40.4 experts a token, leaving the one asked for longest ago
//! uploads 3.2, and the best a policy that knows the whole run could do is 2.7.
//! A second sequence of tokens whose ids have nothing to do with the first
//! gives 45.8, 3.6 and 2.7, so the difference belongs to the model and not to
//! the tokens the profile happens to feed it.
//!
//! Nothing here changes what a forward pass computes: the same bytes reach the
//! same kernels whether an expert was held or freshly uploaded, which the
//! engine's tests pin by comparing the logits of a run with a cache and a run
//! without one.

use std::collections::{BTreeMap, HashMap, HashSet};

use kernels::Backend;

use crate::error::EngineError;

/// One expert of one layer, as a key.
pub type ExpertKey = (usize, usize);

/// Where one expert the device holds is, and when it was last asked for.
struct Held {
    /// The slot of the slab the bytes are in.
    slot: usize,
    /// The moment of the last ask, which is the place of the expert in the
    /// list.
    tick: u64,
}

/// The device slab of the experts, under a budget.
pub struct ExpertCache<B: Backend> {
    budget: Option<usize>,
    /// The bytes of one slot: the largest expert of the model.
    slot_bytes: usize,
    /// How many slots the budget holds.
    slots: usize,
    /// The slab. It is allocated when the first expert is asked for, so a
    /// model whose experts never reach the device never pays for it.
    slab: Option<B::Buf>,
    /// The slot of every expert the device holds.
    entries: HashMap<ExpertKey, Held>,
    /// The keys the device holds, least recent first: the moment each was last
    /// asked for. A moment is never given twice, so the order is total.
    order: BTreeMap<u64, ExpertKey>,
    /// The keys a fetch has taken and the launches after it have yet to read.
    /// None of them may give its slot away.
    pinned: HashSet<ExpertKey>,
    /// The bytes of the slab the held experts take.
    used: usize,
    /// The moment of the last ask, which the next ask is later than.
    tick: u64,
}

impl<B: Backend> ExpertCache<B> {
    /// A cache that may hold `budget` bytes of experts, or every expert of the
    /// model when there is no budget.
    ///
    /// `slot_bytes` is the size of the largest expert and `all_bytes` the size
    /// of every expert of the model, which is what a cache without a budget
    /// has to be able to hold.
    pub fn new(budget: Option<usize>, slot_bytes: usize, all_bytes: usize) -> ExpertCache<B> {
        let room = budget.unwrap_or(all_bytes);
        let slots = if slot_bytes == 0 {
            0
        } else {
            room / slot_bytes
        };
        ExpertCache {
            budget,
            slot_bytes,
            slots,
            slab: None,
            entries: HashMap::new(),
            order: BTreeMap::new(),
            pinned: HashSet::new(),
            used: 0,
            tick: 0,
        }
    }

    /// The bytes of experts the device holds right now.
    pub fn used(&self) -> usize {
        self.used
    }

    /// How many experts the device holds right now.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the device holds no expert at all.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The budget this cache was given.
    pub fn budget(&self) -> Option<usize> {
        self.budget
    }

    /// How many experts the slab can hold at once: the size of the budget in
    /// slots. A run that touches more distinct experts than this asks for them
    /// again, and a reader who wants to know why a prompt moved bytes onto the
    /// card needs this number beside the number of experts the prompt touched.
    pub fn slots(&self) -> usize {
        self.slots
    }

    /// The bytes of one slot, which is the size of the largest expert of the
    /// model.
    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    /// Whether the device holds this expert already.
    pub fn holds(&self, layer: usize, expert: usize) -> bool {
        self.entries.contains_key(&(layer, expert))
    }

    /// The slab the experts live in, once the first one has been asked for.
    pub fn slab(&self) -> Option<&B::Buf> {
        self.slab.as_ref()
    }

    /// The slot of one expert in the slab, filling it with `fill` when the
    /// device does not hold the expert yet.
    ///
    /// `fill` is given the empty buffer of the slab and the byte offset of the
    /// slot, and puts the bytes of the expert there; the cache does not know
    /// how an expert is laid out.
    ///
    /// The expert is in use from here until [`ExpertCache::release`] is called:
    /// the caller writes down where the bytes are and the launches that follow
    /// read them there, so no other ask may take this slot. A caller that takes
    /// several experts before it reads any of them has to hold them all at
    /// once, and a slab with fewer slots than that is refused by name.
    ///
    /// When one expert is larger than the whole budget no eviction can make
    /// room for it, and the caller is told which expert and how large it is
    /// rather than being handed a device that cannot hold it.
    pub fn take(
        &mut self,
        backend: &B,
        layer: usize,
        expert: usize,
        bytes: usize,
        fill: impl FnOnce(&mut B::Buf, usize) -> Result<(), EngineError>,
    ) -> Result<usize, EngineError> {
        let key = (layer, expert);
        if let Some(slot) = self.entries.get(&key).map(|held| held.slot) {
            self.touch(key);
            self.pinned.insert(key);
            return Ok(slot * self.slot_bytes);
        }

        if bytes > self.slot_bytes {
            return Err(EngineError::WeightTooLarge {
                name: format!("one expert of layer {layer}"),
                bytes,
                budget: self.slot_bytes,
            });
        }
        if self.slots == 0 {
            return Err(EngineError::WeightTooLarge {
                name: format!("one expert of layer {layer}"),
                bytes,
                budget: self.budget.unwrap_or(0),
            });
        }

        if self.slab.is_none() {
            self.slab = Some(backend.alloc(self.slots * self.slot_bytes)?);
        }

        let slot = if self.order.len() >= self.slots {
            self.evict(layer)?
        } else {
            self.order.len()
        };
        self.tick += 1;
        let tick = self.tick;
        self.order.insert(tick, key);
        self.entries.insert(key, Held { slot, tick });
        self.pinned.insert(key);
        self.used += self.slot_bytes;

        let filled = {
            let slab = self
                .slab
                .as_mut()
                .ok_or_else(|| EngineError::MissingTensor("the expert slab".to_string()))?;
            fill(slab, slot * self.slot_bytes)
        };
        if let Err(err) = filled {
            // The slot holds nothing anyone may read, so nothing claims it. An
            // expert the device half holds would be answered as a hit, and the
            // launches would read whatever the failed upload left behind.
            self.entries.remove(&key);
            self.pinned.remove(&key);
            self.order.remove(&tick);
            self.used -= self.slot_bytes;
            return Err(err);
        }
        Ok(slot * self.slot_bytes)
    }

    /// The slot of the expert that gives it away, when every slot is taken.
    ///
    /// The experts in use are passed over: the launches that follow the fetch
    /// that took them read them where they are, and a slot given away would
    /// hand those launches the bytes of another expert. Of the others, the one
    /// asked for longest ago leaves, which is the front of the list: a fetch
    /// reads its experts together and touches them as it takes them, so the
    /// experts in use are the last ones in the list and the front is free
    /// unless the slab is smaller than a fetch.
    fn evict(&mut self, layer: usize) -> Result<usize, EngineError> {
        let in_use = self.pinned.len();
        let mut passed_over: Vec<(u64, ExpertKey)> = Vec::new();
        let leaving = loop {
            match self.order.pop_first() {
                Some((tick, key)) if self.pinned.contains(&key) => passed_over.push((tick, key)),
                Some((_, key)) => break key,
                None => {
                    // Every slot is in use. Nothing can be given away without
                    // handing the launches that are about to run the bytes of
                    // another expert, so the fetch is refused by name.
                    for (tick, key) in passed_over {
                        self.order.insert(tick, key);
                    }
                    return Err(EngineError::WeightTooLarge {
                        name: format!("the {in_use} experts of layer {layer} read at once"),
                        bytes: in_use * self.slot_bytes,
                        budget: self.slots * self.slot_bytes,
                    });
                }
            }
        };
        // The experts passed over go back where they were, which their moment
        // says: the list is ordered by it, so nothing has to be remembered
        // about the order they were taken out in.
        for (tick, key) in passed_over {
            self.order.insert(tick, key);
        }
        let slot = self.entries.remove(&leaving).ok_or_else(|| {
            EngineError::MissingTensor(format!("expert {} of layer {}", leaving.1, leaving.0))
        })?;
        self.used -= self.slot_bytes;
        Ok(slot.slot)
    }

    /// Lets go of every expert in use: the launches that read the experts of a
    /// fetch have run, so their slots may be given away again.
    ///
    /// A caller that takes experts and then stops without reading them has to
    /// call this before it takes any more, or the slab fills with experts
    /// nothing will ever read.
    pub fn release(&mut self) {
        self.pinned.clear();
    }

    /// How many experts are in use right now.
    pub fn in_use(&self) -> usize {
        self.pinned.len()
    }

    /// Marks an expert as used now.
    fn touch(&mut self, key: ExpertKey) {
        let Some(was) = self.entries.get(&key).map(|held| held.tick) else {
            return;
        };
        self.tick += 1;
        let now = self.tick;
        self.order.remove(&was);
        self.order.insert(now, key);
        if let Some(held) = self.entries.get_mut(&key) {
            held.tick = now;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ExpertCache;
    use crate::EngineError;
    use kernels::{Backend, CpuBuf, CpuRefBackend};

    fn backend() -> CpuRefBackend {
        CpuRefBackend::new()
    }

    /// A cache of four slots of 16 bytes, whatever the budget says.
    fn cache(slots: usize) -> ExpertCache<CpuRefBackend> {
        ExpertCache::new(Some(slots * 16), 16, 4 * 16)
    }

    /// The fill of one expert: sixteen bytes of `value` at the slot it is
    /// given.
    macro_rules! put {
        ($b:expr, $value:expr) => {
            |buf: &mut CpuBuf, at: usize| {
                $b.upload_at(buf, at, &[$value; 16])
                    .map_err(EngineError::Kernel)
            }
        };
    }

    #[test]
    fn an_expert_that_is_asked_for_twice_is_uploaded_once() {
        let b = backend();
        let mut cache = cache(4);
        let mut fills = 0;
        for _ in 0..2 {
            cache
                .take(&b, 0, 3, 16, |buf, at| {
                    fills += 1;
                    b.upload_at(buf, at, &[7u8; 16])
                        .map_err(EngineError::Kernel)
                })
                .unwrap();
        }
        assert_eq!(fills, 1, "the second ask must not upload again");
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.used(), 16);
    }

    /// Of the experts nobody is reading, the one asked for longest ago is the
    /// one that leaves. This is the choice the measurements in the module
    /// documentation are about, so it is pinned here as well.
    #[test]
    fn the_expert_read_longest_ago_is_the_one_that_leaves_when_the_slab_is_full() {
        let b = backend();
        let mut cache = cache(2);
        cache.take(&b, 0, 0, 16, put!(b, 1)).unwrap();
        cache.take(&b, 0, 1, 16, put!(b, 2)).unwrap();
        cache.release();
        // Expert 0 is read again, so of the two it is the one read last.
        cache.take(&b, 0, 0, 16, put!(b, 1)).unwrap();
        cache.release();
        cache.take(&b, 0, 2, 16, put!(b, 3)).unwrap();

        assert!(cache.holds(0, 0), "the expert read last stays");
        assert!(!cache.holds(0, 1), "the expert read longest ago leaves");
        assert!(cache.holds(0, 2));
        assert_eq!(cache.used(), 32);
    }

    /// An expert a fetch has taken is read by the launches that follow it, so
    /// it never gives its slot away: the fetch wrote down where its bytes are,
    /// and a slot given away would hand those launches another expert's bytes.
    /// A fetch that needs more experts at once than the slab has slots is
    /// refused by name, and nothing it took is given away.
    #[test]
    fn an_expert_a_fetch_has_taken_is_never_the_one_that_leaves() {
        let b = backend();
        let mut cache = cache(2);
        cache.take(&b, 0, 0, 16, put!(b, 1)).unwrap();
        cache.take(&b, 0, 1, 16, put!(b, 2)).unwrap();
        let refused = cache.take(&b, 0, 2, 16, put!(b, 3));
        let reason = match refused {
            Err(err) => err.to_string(),
            Ok(_) => panic!("an expert in use must not be given away"),
        };
        assert!(
            reason.contains("layer 0") && reason.contains("2 experts"),
            "{reason}"
        );
        assert!(cache.holds(0, 0), "nothing in use left");
        assert!(cache.holds(0, 1), "nothing in use left");
        assert!(!cache.holds(0, 2), "the refused expert is not held");
        assert_eq!(cache.used(), 32);
        assert_eq!(cache.in_use(), 2);
    }

    /// An expert the device already holds is in use again when it is asked for
    /// again, so it is not the one that has to leave.
    #[test]
    fn an_expert_that_is_read_again_is_in_use_again() {
        let b = backend();
        let mut cache = cache(2);
        cache.take(&b, 0, 0, 16, put!(b, 1)).unwrap();
        cache.take(&b, 0, 1, 16, put!(b, 2)).unwrap();
        cache.release();
        // Expert 0 is asked for again and is in use, so expert 1 has to leave.
        cache.take(&b, 0, 0, 16, put!(b, 1)).unwrap();
        cache.take(&b, 0, 2, 16, put!(b, 3)).unwrap();

        assert!(cache.holds(0, 0), "the expert in use stays");
        assert!(!cache.holds(0, 1), "the expert nobody reads leaves");
        assert!(cache.holds(0, 2));
    }

    /// Letting go is what makes a slot available again: a caller that takes
    /// experts and never reads them would fill the slab with experts nothing
    /// will ever read.
    #[test]
    fn release_lets_an_expert_be_given_away_again() {
        let b = backend();
        let mut cache = cache(1);
        cache.take(&b, 0, 0, 16, put!(b, 1)).unwrap();
        assert!(
            cache.take(&b, 0, 1, 16, put!(b, 2)).is_err(),
            "the one slot is in use"
        );
        cache.release();
        cache.take(&b, 0, 1, 16, put!(b, 2)).unwrap();

        assert!(!cache.holds(0, 0));
        assert!(cache.holds(0, 1));
        assert_eq!(cache.in_use(), 1);
    }

    /// A fill that fails leaves a slot nobody may read, so nothing claims it: an
    /// expert the device half holds would be answered as a hit, and the
    /// launches would read whatever the failed upload left behind.
    #[test]
    fn a_fill_that_fails_leaves_no_expert_behind() {
        let b = backend();
        let mut cache = cache(2);
        let refused = cache.take(&b, 0, 0, 16, |_, _| {
            Err(EngineError::MissingTensor(
                "the file ended early".to_string(),
            ))
        });
        assert!(refused.is_err());
        assert!(cache.is_empty(), "nothing is held");
        assert_eq!(cache.used(), 0);
        assert_eq!(cache.in_use(), 0);

        // The slot is free, so the next ask fills it and the expert is held.
        let at = cache.take(&b, 0, 0, 16, put!(b, 7)).unwrap();
        assert!(cache.holds(0, 0));
        let mut out = vec![0u8; 32];
        b.download(cache.slab().expect("the slab is there"), &mut out)
            .unwrap();
        assert_eq!(&out[at..at + 16], &[7u8; 16]);
    }

    /// The reason for the choice of the expert that leaves, in the regime this
    /// model is in: a run whose working set is larger than the slab, and whose
    /// reads are skewed, so a few experts are asked for over and over and the
    /// rest are asked for once.
    ///
    /// The first round reads eight experts of a layer, four at a time, and the
    /// slab holds four, so it ends the round holding the last four. Every round
    /// after it reads the first four, which the slab no longer holds. The
    /// second round uploads them and gives the four slots to them, because the
    /// experts they replace are the ones asked for longest ago, and after that
    /// round nothing misses: twelve uploads over the five rounds.
    #[test]
    fn a_run_that_reads_a_few_experts_often_uploads_them_once() {
        let b = backend();
        let mut cache = cache(4);
        let fills = std::cell::Cell::new(0usize);
        let mut fill = |buf: &mut CpuBuf, at: usize| {
            fills.set(fills.get() + 1);
            b.upload_at(buf, at, &[1u8; 16])
                .map_err(EngineError::Kernel)
        };
        for half in 0..2 {
            for expert in half * 4..half * 4 + 4 {
                cache.take(&b, 0, expert, 16, &mut fill).unwrap();
            }
            cache.release();
        }
        assert_eq!(fills.get(), 8, "the first round reads eight experts");
        assert!(cache.holds(0, 7) && !cache.holds(0, 3));

        for _round in 0..4 {
            for expert in 0..4 {
                cache.take(&b, 0, expert, 16, &mut fill).unwrap();
            }
            cache.release();
        }
        assert_eq!(
            fills.get(),
            12,
            "the four experts read over and over are uploaded once each"
        );
        assert_eq!(cache.len(), 4, "the slab holds what it was built for");
    }

    /// The slot an expert leaves is the slot the next one takes, so the slab
    /// never grows past its budget.
    #[test]
    fn eviction_never_leaves_the_cache_over_its_budget() {
        let b = backend();
        let mut cache = cache(2);
        for round in 0..20usize {
            cache.take(&b, 0, round, 16, put!(b, round as u8)).unwrap();
            assert!(
                cache.used() <= 32,
                "round {round} held {} bytes",
                cache.used()
            );
            assert!(cache.len() <= 2);
            cache.release();
        }
    }

    /// The offsets a gather is handed are offsets into one buffer, and the
    /// bytes at an offset are the bytes that were put there.
    #[test]
    fn the_bytes_at_the_offset_of_an_expert_are_the_bytes_that_were_put_there() {
        let b = backend();
        let mut cache = cache(4);
        let first = cache.take(&b, 2, 5, 16, put!(b, 1)).unwrap();
        let second = cache.take(&b, 2, 6, 16, put!(b, 2)).unwrap();
        assert_ne!(first, second, "two experts never share a slot");

        let slab = cache.slab().expect("the slab is there");
        let mut out = vec![0u8; 4 * 16];
        b.download(slab, &mut out).unwrap();
        assert_eq!(&out[first..first + 16], &[1u8; 16]);
        assert_eq!(&out[second..second + 16], &[2u8; 16]);
    }

    #[test]
    fn an_expert_larger_than_the_budget_is_refused_by_name() {
        let b = backend();
        let mut cache: ExpertCache<CpuRefBackend> = ExpertCache::new(Some(8), 16, 64);
        let refused = cache.take(&b, 1, 1, 16, put!(b, 0));
        let reason = match refused {
            Err(err) => err.to_string(),
            Ok(_) => panic!("an expert larger than the budget must be refused"),
        };
        assert!(
            reason.contains("expert") && reason.contains("16"),
            "{reason}"
        );
        assert!(cache.is_empty(), "a refused expert leaves nothing behind");
    }

    #[test]
    fn a_budget_that_holds_no_slot_is_refused() {
        let b = backend();
        let mut cache: ExpertCache<CpuRefBackend> = ExpertCache::new(Some(8), 16, 64);
        assert!(cache.take(&b, 0, 0, 16, put!(b, 0)).is_err());
    }

    #[test]
    fn a_cache_without_a_budget_never_evicts() {
        let b = backend();
        let mut cache: ExpertCache<CpuRefBackend> = ExpertCache::new(None, 1024, 8 * 1024);
        for round in 0..8 {
            cache.take(&b, 0, round, 1024, put!(b, 1)).unwrap();
        }
        assert_eq!(cache.len(), 8);
        assert_eq!(cache.used(), 8 * 1024);
    }
}
