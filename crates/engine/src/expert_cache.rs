//! The experts a device holds between tokens.
//!
//! A mixture-of-experts model routes each token to a few of many experts, and
//! which experts those are changes from token to token. Moving every expert a
//! token uses onto the device and giving it back at the end of the token means
//! the same bytes cross the bus again and again; a device that has room keeps
//! them instead.
//!
//! The cache is a least-recently-used list under a byte budget, exactly like
//! the cache of the other weights: an expert that is asked for again is not
//! uploaded twice, and the expert that has gone longest without being used is
//! the first to leave. Nothing here changes what a forward pass computes: the
//! same bytes reach the same kernels whether an expert was held or freshly
//! uploaded, which the engine's tests pin by comparing the logits of a run
//! with a cache and a run without one.

use std::collections::HashMap;

use kernels::Backend;

use crate::error::EngineError;

/// One expert of one layer, as a key.
pub type ExpertKey = (usize, usize);

struct Entry<B: Backend> {
    buf: B::Buf,
    bytes: usize,
}

/// The device buffers of the experts, under a budget.
pub struct ExpertCache<B: Backend> {
    budget: Option<usize>,
    used: usize,
    entries: HashMap<ExpertKey, Entry<B>>,
    /// The keys in use, least recent first.
    order: Vec<ExpertKey>,
}

impl<B: Backend> ExpertCache<B> {
    /// A cache that may hold `budget` bytes of experts, or every expert it is
    /// given when there is no budget.
    pub fn new(budget: Option<usize>) -> ExpertCache<B> {
        ExpertCache {
            budget,
            used: 0,
            entries: HashMap::new(),
            order: Vec::new(),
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

    /// Whether the device holds this expert already.
    pub fn holds(&self, layer: usize, expert: usize) -> bool {
        self.entries.contains_key(&(layer, expert))
    }

    /// The device buffer of one expert, filling a new one with `fill` when the
    /// device does not hold it.
    ///
    /// `fill` is given the empty buffer of the expert and puts the bytes of
    /// the expert into it; the cache does not know how an expert is laid out.
    ///
    /// When the expert is larger than the whole budget no eviction can make
    /// room for it, and the caller is told which expert and how large it is
    /// rather than being handed a device that cannot hold it.
    pub fn take<'r>(
        &'r mut self,
        backend: &B,
        layer: usize,
        expert: usize,
        bytes: usize,
        fill: impl FnOnce(&mut B::Buf) -> Result<(), EngineError>,
    ) -> Result<&'r B::Buf, EngineError> {
        let key = (layer, expert);
        if self.entries.contains_key(&key) {
            self.touch(key);
            let entry = self.entries.get(&key).ok_or_else(|| {
                EngineError::MissingTensor(format!("expert {expert} of layer {layer}"))
            })?;
            return Ok(&entry.buf);
        }

        if let Some(budget) = self.budget {
            if bytes > budget {
                return Err(EngineError::WeightTooLarge {
                    name: format!("one expert of layer {layer}"),
                    bytes,
                    budget,
                });
            }
            self.evict_until_fits(budget, bytes);
        }

        let mut buf = backend.alloc(bytes)?;
        fill(&mut buf)?;
        self.used += bytes;
        self.order.push(key);
        self.entries.insert(key, Entry { buf, bytes });
        let entry = self.entries.get(&key).ok_or_else(|| {
            EngineError::MissingTensor(format!("expert {expert} of layer {layer}"))
        })?;
        Ok(&entry.buf)
    }

    /// Marks an expert as used now.
    fn touch(&mut self, key: ExpertKey) {
        if let Some(at) = self.order.iter().position(|held| *held == key) {
            self.order.remove(at);
            self.order.push(key);
        }
    }

    /// Gives back the least recently used experts until `need` more bytes fit
    /// inside `budget`.
    fn evict_until_fits(&mut self, budget: usize, need: usize) {
        while self.used + need > budget {
            let Some(oldest) = self.order.first().copied() else {
                return;
            };
            self.order.remove(0);
            if let Some(entry) = self.entries.remove(&oldest) {
                self.used -= entry.bytes;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ExpertCache;
    use crate::EngineError;
    use kernels::{Backend, CpuRefBackend};

    fn backend() -> CpuRefBackend {
        CpuRefBackend::new()
    }

    #[test]
    fn an_expert_that_is_asked_for_twice_is_uploaded_once() {
        let b = backend();
        let mut cache: ExpertCache<CpuRefBackend> = ExpertCache::new(Some(64));
        let mut fills = 0;
        for _ in 0..2 {
            cache
                .take(&b, 0, 3, 16, |buf| {
                    fills += 1;
                    b.upload(buf, &[7u8; 16]).map_err(EngineError::Kernel)
                })
                .unwrap();
        }
        assert_eq!(fills, 1, "the second ask must not upload again");
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.used(), 16);
    }

    #[test]
    fn the_least_recently_used_expert_leaves_first() {
        let b = backend();
        let mut cache: ExpertCache<CpuRefBackend> = ExpertCache::new(Some(32));
        let fill = |buf: &mut _| b.upload(buf, &[1u8; 16]).map_err(EngineError::Kernel);
        cache.take(&b, 0, 0, 16, fill).unwrap();
        cache.take(&b, 0, 1, 16, fill).unwrap();
        // Expert 0 is used again, so expert 1 is now the oldest.
        cache.take(&b, 0, 0, 16, fill).unwrap();
        cache.take(&b, 0, 2, 16, fill).unwrap();

        assert!(cache.holds(0, 0), "the expert used most recently stays");
        assert!(!cache.holds(0, 1), "the expert unused longest leaves");
        assert!(cache.holds(0, 2));
        assert!(cache.used() <= 32);
    }

    #[test]
    fn an_expert_larger_than_the_budget_is_refused_by_name() {
        let b = backend();
        let mut cache: ExpertCache<CpuRefBackend> = ExpertCache::new(Some(8));
        let refused = cache.take(&b, 1, 1, 16, |buf| {
            b.upload(buf, &[0u8; 16]).map_err(EngineError::Kernel)
        });
        let reason = match refused {
            Err(err) => err.to_string(),
            Ok(_) => panic!("an expert larger than the budget must be refused"),
        };
        assert!(reason.contains("expert") && reason.contains("16"), "{reason}");
        assert!(cache.is_empty(), "a refused expert leaves nothing behind");
    }

    #[test]
    fn eviction_never_leaves_the_cache_over_its_budget() {
        let b = backend();
        let mut cache: ExpertCache<CpuRefBackend> = ExpertCache::new(Some(40));
        for round in 0..20 {
            cache
                .take(&b, 0, round, 24, |buf| {
                    b.upload(buf, &[0u8; 24]).map_err(EngineError::Kernel)
                })
                .unwrap();
            assert!(
                cache.used() <= 40,
                "round {round} held {} bytes",
                cache.used()
            );
        }
    }

    #[test]
    fn a_cache_without_a_budget_never_evicts() {
        let b = backend();
        let mut cache: ExpertCache<CpuRefBackend> = ExpertCache::new(None);
        for round in 0..8 {
            cache
                .take(&b, 0, round, 1024, |buf| {
                    b.upload(buf, &[0u8; 1024]).map_err(EngineError::Kernel)
                })
                .unwrap();
        }
        assert_eq!(cache.len(), 8);
        assert_eq!(cache.used(), 8 * 1024);
    }

    #[test]
    fn the_bytes_of_a_held_expert_are_the_bytes_that_were_put_there() {
        let b = backend();
        let mut cache: ExpertCache<CpuRefBackend> = ExpertCache::new(Some(64));
        let buf = cache
            .take(&b, 2, 5, 8, |buf| {
                b.upload(buf, &[1, 2, 3, 4, 5, 6, 7, 8])
                    .map_err(EngineError::Kernel)
            })
            .unwrap();
        let mut out = vec![0u8; 8];
        b.download(buf, &mut out).unwrap();
        assert_eq!(out, vec![1, 2, 3, 4, 5, 6, 7, 8]);
    }
}
