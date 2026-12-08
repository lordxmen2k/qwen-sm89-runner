//! The experts a device holds between tokens.
//!
//! A mixture-of-experts model routes each token to a few of many experts, and
//! which experts those are changes from token to token. Moving every expert a
//! token uses onto the device and giving it back at the end of the token means
//! the same bytes cross the bus again and again; a device that has room keeps
//! them instead.
//!
//! The cache is one slab of device memory cut into slots of the size of the
//! largest expert, with a least-recently-used list over the slots: an expert
//! that is asked for again is not uploaded twice, and the expert that has gone
//! longest without being used is the first to give its slot away. One slab
//! rather than one buffer per expert matters twice over: the device allocator
//! is not asked for thousands of small buffers, and the experts a token routes
//! to can be read by one kernel each, because a kernel can be handed their
//! offsets in the slab. That is what takes a layer from a launch per expert
//! down to a launch per projection.
//!
//! Nothing here changes what a forward pass computes: the same bytes reach the
//! same kernels whether an expert was held or freshly uploaded, which the
//! engine's tests pin by comparing the logits of a run with a cache and a run
//! without one.

use std::collections::HashMap;

use kernels::Backend;

use crate::error::EngineError;

/// One expert of one layer, as a key.
pub type ExpertKey = (usize, usize);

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
    entries: HashMap<ExpertKey, usize>,
    /// The keys in use, least recent first.
    order: Vec<ExpertKey>,
    /// The bytes of the slab the held experts take.
    used: usize,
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
            order: Vec::new(),
            used: 0,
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
        if let Some(slot) = self.entries.get(&key).copied() {
            self.touch(key);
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
            // Every slot is taken: the least recently used expert gives its
            // slot away.
            let oldest = self.order.remove(0);
            let slot = self.entries.remove(&oldest).ok_or_else(|| {
                EngineError::MissingTensor(format!("expert {expert} of layer {layer}"))
            })?;
            self.used -= self.slot_bytes;
            slot
        } else {
            self.order.len()
        };
        self.order.push(key);
        self.entries.insert(key, slot);
        self.used += self.slot_bytes;

        let slab = self
            .slab
            .as_mut()
            .ok_or_else(|| EngineError::MissingTensor("the expert slab".to_string()))?;
        fill(slab, slot * self.slot_bytes)?;
        Ok(slot * self.slot_bytes)
    }

    /// Marks an expert as used now.
    fn touch(&mut self, key: ExpertKey) {
        if let Some(at) = self.order.iter().position(|held| *held == key) {
            self.order.remove(at);
            self.order.push(key);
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

    #[test]
    fn the_least_recently_used_expert_leaves_first() {
        let b = backend();
        let mut cache = cache(2);
        cache.take(&b, 0, 0, 16, put!(b, 1)).unwrap();
        cache.take(&b, 0, 1, 16, put!(b, 2)).unwrap();
        // Expert 0 is used again, so expert 1 is now the oldest.
        cache.take(&b, 0, 0, 16, put!(b, 1)).unwrap();
        cache.take(&b, 0, 2, 16, put!(b, 3)).unwrap();

        assert!(cache.holds(0, 0), "the expert used most recently stays");
        assert!(!cache.holds(0, 1), "the expert unused longest leaves");
        assert!(cache.holds(0, 2));
        assert_eq!(cache.used(), 32);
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
