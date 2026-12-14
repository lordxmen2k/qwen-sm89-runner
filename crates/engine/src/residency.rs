//! The weights a device holds while a token is computed.
//!
//! A model can be larger than the memory of the device that runs it. The
//! weights stay in the file, which the operating system pages in from RAM or
//! from disk as they are read, and this cache moves the tensors a layer needs
//! onto the device and gives them back when the budget says it must.
//!
//! The cache is a least-recently-used list. A tensor that is asked for again
//! is not uploaded twice, and the tensor that has gone longest without being
//! used is the first to leave. Nothing here changes what a forward pass
//! computes: the same bytes reach the same kernels in the same order whether
//! a tensor was resident or freshly uploaded.
//!
//! The list is keyed by the moment of the last ask rather than kept as a
//! vector in order, because a vector pays for the ask it is given: finding the
//! name in it is a scan of every name before it, and moving it to the end
//! moves every name after it. A token of the 35B asks for hundreds of tensors,
//! and the device is idle while the host answers, so that scan was 0.674 ms of
//! a token. `cargo test -p engine --test cache_cost -- --nocapture` measures
//! what the list costs.

use std::collections::{BTreeMap, HashMap};

use kernels::Backend;

use crate::error::EngineError;

struct Entry<B: Backend> {
    buf: B::Buf,
    bytes: usize,
    /// The moment this tensor was last asked for, which is its place in the
    /// list.
    tick: u64,
}

/// The device buffers of the weights, under a budget.
pub struct Residency<B: Backend> {
    budget: Option<usize>,
    used: usize,
    entries: HashMap<String, Entry<B>>,
    /// The names in use, least recent first: the moment each was last asked
    /// for. A moment is never given twice, so the order is total.
    order: BTreeMap<u64, String>,
    /// The moment of the last ask, which the next ask is later than.
    tick: u64,
    /// How many tensors have been given back since the cache was made.
    ///
    /// A recording of a sequence of launches holds the addresses of the weights
    /// it was recorded with, so a caller that holds recordings compares them
    /// against this: a recording made under an older generation points at memory
    /// the device no longer holds.
    generation: u64,
}

impl<B: Backend> Residency<B> {
    /// A cache that may hold `budget` bytes of weights, or everything when
    /// there is no budget.
    pub fn new(budget: Option<usize>) -> Residency<B> {
        Residency {
            budget,
            used: 0,
            entries: HashMap::new(),
            order: BTreeMap::new(),
            tick: 0,
            generation: 0,
        }
    }

    /// How many tensors have been given back since the cache was made.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// The bytes of weights the device holds right now.
    pub fn used(&self) -> usize {
        self.used
    }

    /// How many tensors the device holds right now.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the device holds no weight at all.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The budget this cache was given.
    pub fn budget(&self) -> Option<usize> {
        self.budget
    }

    /// Whether the tensor is on the device already.
    pub fn holds(&self, name: &str) -> bool {
        self.entries.contains_key(name)
    }

    /// The device buffer of a tensor, uploading it from `host` when the device
    /// does not hold it.
    ///
    /// When the tensor is larger than the whole budget no eviction can make
    /// room for it, and the caller is told which tensor and how large it is
    /// rather than being handed a device that cannot hold it.
    pub fn take<'r>(
        &'r mut self,
        backend: &B,
        name: &str,
        host: &[u8],
    ) -> Result<&'r B::Buf, EngineError> {
        if self.entries.contains_key(name) {
            self.touch(name);
            let entry = self.entries.get(name).ok_or_else(|| {
                EngineError::MissingTensor(name.to_owned())
            })?;
            return Ok(&entry.buf);
        }

        let need = host.len();
        if let Some(budget) = self.budget {
            if need > budget {
                return Err(EngineError::WeightTooLarge {
                    name: name.to_owned(),
                    bytes: need,
                    budget,
                });
            }
            self.evict_until_fits(budget, need);
        }

        let mut buf = backend.alloc(need)?;
        {
            // The scope names the weights that stream: every tensor a token
            // reads that is not an expert of a mixture.
            let _site = kernels::UploadScope::new("weights");
            backend.upload(&mut buf, host)?;
        }
        self.used += need;
        self.tick += 1;
        let tick = self.tick;
        self.order.insert(tick, name.to_owned());
        self.entries
            .insert(name.to_owned(), Entry { buf, bytes: need, tick });
        let entry = self
            .entries
            .get(name)
            .ok_or_else(|| EngineError::MissingTensor(name.to_owned()))?;
        Ok(&entry.buf)
    }

    /// Marks a tensor as used now.
    fn touch(&mut self, name: &str) {
        let Some(was) = self.entries.get(name).map(|entry| entry.tick) else {
            return;
        };
        self.tick += 1;
        let now = self.tick;
        // The name is taken out of the list and put back, so no copy of it is
        // made: an ask is paid for by the map, not by the allocator.
        if let Some(key) = self.order.remove(&was) {
            self.order.insert(now, key);
        }
        if let Some(entry) = self.entries.get_mut(name) {
            entry.tick = now;
        }
    }

    /// Makes the device hold every tensor of `names` at the same time,
    /// uploading what it does not hold and giving back what it must to fit
    /// them all.
    ///
    /// A caller that reads several tensors in one sequence of launches needs
    /// them resident together: asking for them one at a time can hand back a
    /// tensor that the next one gave away, and the sequence would then read
    /// memory the device no longer holds. The tensors of the set are the most
    /// recent ones of the cache when the eviction runs, so what leaves is what
    /// the set does not need.
    pub fn hold_all(&mut self, backend: &B, names: &[(&str, &[u8])]) -> Result<(), EngineError> {
        let mut total = 0usize;
        let mut need = 0usize;
        for (name, host) in names {
            total = total.checked_add(host.len()).ok_or_else(|| {
                EngineError::UnsupportedShape(format!(
                    "the bytes of {name} and the tensors it is read with are more than this \
                     machine can count"
                ))
            })?;
            if !self.entries.contains_key(*name) {
                need = need.checked_add(host.len()).ok_or_else(|| {
                    EngineError::UnsupportedShape(format!(
                        "the bytes of {name} and the tensors it is read with are more than this \
                         machine can count"
                    ))
                })?;
            }
        }
        if let Some(budget) = self.budget {
            if total > budget {
                let (name, _) = names.first().copied().ok_or_else(|| {
                    EngineError::MissingTensor("an empty set of tensors".to_owned())
                })?;
                return Err(EngineError::WeightTooLarge {
                    name: format!("{name} and the tensors it is read with"),
                    bytes: total,
                    budget,
                });
            }
            for (name, _) in names {
                self.touch(name);
            }
            self.evict_until_fits(budget, need);
        }
        for (name, host) in names {
            if !self.entries.contains_key(*name) {
                let mut buf = backend.alloc(host.len())?;
                {
                    let _site = kernels::UploadScope::new("weights");
                    backend.upload(&mut buf, host)?;
                }
                self.used += host.len();
                self.tick += 1;
                let tick = self.tick;
                self.order.insert(tick, (*name).to_owned());
                self.entries.insert(
                    (*name).to_owned(),
                    Entry {
                        buf,
                        bytes: host.len(),
                        tick,
                    },
                );
            }
            self.touch(name);
        }
        for (name, _) in names {
            if !self.entries.contains_key(*name) {
                return Err(EngineError::MissingTensor(format!(
                    "{name} did not fit beside the tensors it is read with"
                )));
            }
        }
        Ok(())
    }

    /// The device buffer of a tensor the device holds.
    ///
    /// This borrows the cache and not the caller, so several buffers can be
    /// read in one sequence of launches once [`hold_all`](Self::hold_all) has
    /// made them resident together.
    pub fn get(&self, name: &str) -> Result<&B::Buf, EngineError> {
        self.entries
            .get(name)
            .map(|entry| &entry.buf)
            .ok_or_else(|| EngineError::MissingTensor(name.to_owned()))
    }

    /// Gives back the least recently used tensors until `need` more bytes fit
    /// inside `budget`.
    fn evict_until_fits(&mut self, budget: usize, need: usize) {
        while self.used + need > budget {
            let Some((_, oldest)) = self.order.pop_first() else {
                return;
            };
            if let Some(entry) = self.entries.remove(&oldest) {
                self.used -= entry.bytes;
                self.generation += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Residency;
    use kernels::CpuRefBackend;

    fn backend() -> CpuRefBackend {
        CpuRefBackend::new()
    }

    #[test]
    fn a_tensor_that_is_asked_for_twice_is_uploaded_once() {
        let backend = backend();
        let mut cache: Residency<CpuRefBackend> = Residency::new(None);
        let first = cache.take(&backend, "w", &[1u8, 2, 3, 4]).unwrap();
        assert_eq!(first.len(), 4);
        assert_eq!(cache.len(), 1);
        cache.take(&backend, "w", &[1u8, 2, 3, 4]).unwrap();
        assert_eq!(cache.len(), 1, "the second ask must not upload again");
        assert_eq!(cache.used(), 4);
    }

    #[test]
    fn the_least_recently_used_tensor_leaves_first() {
        let backend = backend();
        let mut cache: Residency<CpuRefBackend> = Residency::new(Some(8));
        cache.take(&backend, "a", &[0u8; 4]).unwrap();
        cache.take(&backend, "b", &[0u8; 4]).unwrap();
        // "a" is used again, so "b" is now the oldest.
        cache.take(&backend, "a", &[0u8; 4]).unwrap();
        cache.take(&backend, "c", &[0u8; 4]).unwrap();

        assert!(cache.holds("a"), "the tensor used most recently stays");
        assert!(!cache.holds("b"), "the tensor unused longest leaves");
        assert!(cache.holds("c"));
        assert!(cache.used() <= 8);
    }

    #[test]
    fn a_tensor_larger_than_the_budget_is_refused_by_name() {
        let backend = backend();
        let mut cache: Residency<CpuRefBackend> = Residency::new(Some(4));
        let err = match cache.take(&backend, "huge", &[0u8; 8]) {
            Err(err) => err,
            Ok(_) => panic!("a tensor larger than the budget must be refused"),
        };
        assert!(err.to_string().contains("huge"), "{err}");
        assert!(cache.is_empty(), "a refused tensor leaves nothing behind");
    }

    #[test]
    fn eviction_never_leaves_the_cache_over_its_budget() {
        let backend = backend();
        let mut cache: Residency<CpuRefBackend> = Residency::new(Some(10));
        for round in 0..20 {
            let name = format!("t{round}");
            cache.take(&backend, &name, &[0u8; 6]).unwrap();
            assert!(cache.used() <= 10, "round {round} held {} bytes", cache.used());
        }
    }

    #[test]
    fn a_cache_without_a_budget_never_evicts() {
        let backend = backend();
        let mut cache: Residency<CpuRefBackend> = Residency::new(None);
        for round in 0..8 {
            let name = format!("t{round}");
            cache.take(&backend, &name, &[0u8; 1024]).unwrap();
        }
        assert_eq!(cache.len(), 8);
        assert_eq!(cache.used(), 8 * 1024);
    }

    /// A set of tensors that is read in one sequence of launches has to be
    /// resident together: asking for them one at a time can hand back a tensor
    /// that the next one gave away.
    #[test]
    fn a_set_that_fits_is_held_together() {
        let backend = backend();
        let mut cache: Residency<CpuRefBackend> = Residency::new(Some(12));
        cache.take(&backend, "old", &[0u8; 4]).unwrap();
        cache
            .hold_all(
                &backend,
                &[("a", &[0u8; 4]), ("b", &[0u8; 4]), ("c", &[0u8; 4])],
            )
            .unwrap();

        assert!(cache.holds("a") && cache.holds("b") && cache.holds("c"));
        assert!(!cache.holds("old"), "what the set does not need leaves");
        assert!(cache.used() <= 12);
        assert_eq!(cache.get("a").unwrap().len(), 4);
        assert_eq!(cache.get("b").unwrap().len(), 4);
        assert_eq!(cache.get("c").unwrap().len(), 4);
    }

    #[test]
    fn a_set_that_is_already_held_is_not_uploaded_again() {
        let backend = backend();
        let mut cache: Residency<CpuRefBackend> = Residency::new(None);
        cache
            .hold_all(&backend, &[("a", &[0u8; 4]), ("b", &[0u8; 8])])
            .unwrap();
        let generation = cache.generation();
        cache
            .hold_all(&backend, &[("a", &[0u8; 4]), ("b", &[0u8; 8])])
            .unwrap();

        assert_eq!(cache.len(), 2, "the second ask must not upload again");
        assert_eq!(cache.used(), 12);
        assert_eq!(cache.generation(), generation, "nothing was given back");
    }

    #[test]
    fn a_set_larger_than_the_budget_is_refused_and_leaves_nothing_of_itself() {
        let backend = backend();
        let mut cache: Residency<CpuRefBackend> = Residency::new(Some(8));
        let err = match cache.hold_all(&backend, &[("a", &[0u8; 6]), ("b", &[0u8; 6])]) {
            Err(err) => err,
            Ok(()) => panic!("a set larger than the budget must be refused"),
        };
        assert!(err.to_string().contains('a'), "{err}");
        assert!(!cache.holds("a") && !cache.holds("b"));
        assert!(cache.used() <= 8);
    }

    #[test]
    fn a_tensor_that_was_never_held_is_not_read() {
        let backend = backend();
        let cache: Residency<CpuRefBackend> = Residency::new(None);
        assert!(cache.get("nothing").is_err());
    }

    /// A recording of a sequence of launches holds the addresses of the weights
    /// it was recorded with, so a caller has to be able to tell whether a weight
    /// has been given back since. The generation moves exactly when one has.
    #[test]
    fn the_generation_moves_when_a_weight_is_given_back_and_not_otherwise() {
        let backend = backend();
        let mut cache: Residency<CpuRefBackend> = Residency::new(Some(8));
        assert_eq!(cache.generation(), 0);

        cache.take(&backend, "a", &[0u8; 4]).unwrap();
        cache.take(&backend, "a", &[0u8; 4]).unwrap();
        cache.take(&backend, "b", &[0u8; 4]).unwrap();
        assert_eq!(
            cache.generation(),
            0,
            "nothing was given back: the same tensors were asked for again"
        );

        cache.take(&backend, "c", &[0u8; 4]).unwrap();
        assert!(!cache.holds("a"), "the oldest tensor left");
        assert_eq!(
            cache.generation(),
            1,
            "a weight was given back, so a recording made before it is stale"
        );

        cache.take(&backend, "b", &[0u8; 4]).unwrap();
        assert_eq!(cache.generation(), 1, "asking again gives nothing back");
    }
}
