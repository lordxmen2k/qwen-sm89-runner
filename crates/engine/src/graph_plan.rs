//! When a recorded sequence of launches may be replayed.
//!
//! A device that can record a sequence of launches runs it again with one call,
//! which is what takes the host time of a token down. A recording is only worth
//! anything while it still describes the work: it holds the addresses of the
//! weights it was recorded with, and it holds the shape it was recorded with.
//! This is the part of that decision that holds no device and no model, so it
//! can be read and tested on its own.

use std::collections::HashMap;

/// The mixer that collapses the streams for the token mixer, and the two copies
/// that hand its result to the block.
pub(crate) const MIX_ATTN: usize = 0;
/// The token mixer of the layer and the scatter of its output back into the
/// streams. A sparse attention reads the host, so for those layers this slot
/// holds the scatter alone.
pub(crate) const BLOCK: usize = 1;
/// The mixer that collapses the streams for the experts.
pub(crate) const MIX_FFN: usize = 2;
/// The experts the token routed to, and the scatter of their output.
pub(crate) const TAIL: usize = 3;
/// The token mixer of a window of tokens, which is the same launches as
/// [`BLOCK`] without the scatter: a window scatters every token of it at once,
/// so its recording holds the token mixer alone.
///
/// It is a part of its own because a recording holds the launches it was made
/// with, and a window must never replay the recording of a single token.
pub(crate) const BLOCK_WINDOW: usize = 4;
/// How many sequences one layer records.
pub(crate) const PARTS: usize = 5;

/// The slot of one sequence of one layer.
pub(crate) fn layer_slot(layer: usize, part: usize) -> u32 {
    (layer * PARTS + part) as u32
}

/// The part of a layer a slot belongs to.
///
/// A slot is made of a layer and a part, so the part is what is left once the
/// layers are taken out.
pub(crate) fn part_of(slot: u32) -> usize {
    slot as usize % PARTS
}

/// Which sequences of a layer an engine asks a device that can record to
/// record.
///
/// A plan changes which sequences are recorded and nothing else: a sequence a
/// plan does not record is launched one call at a time, with the same launches
/// in the same order, so the answers are the same under every plan. What a plan
/// is for is measuring what recording a sequence is worth, and running an engine
/// on a device that cannot record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CapturePlan {
    /// No sequence is recorded: every launch is made on its own.
    Nothing,
    /// The mixture-of-experts tail of every layer, and nothing else.
    Tail,
    /// The token mixer of every layer with its scatter, and the tail.
    TailAndBlock,
    /// The token mixer of a window of tokens, and the tail.
    TailAndBlockWindow,
    /// Every sequence of every layer.
    #[default]
    Everything,
}

impl CapturePlan {
    /// Whether a sequence of this part is recorded under this plan.
    pub(crate) fn records(self, part: usize) -> bool {
        match self {
            CapturePlan::Nothing => false,
            CapturePlan::Tail => part == TAIL,
            CapturePlan::TailAndBlock => part == BLOCK || part == TAIL,
            CapturePlan::TailAndBlockWindow => part == BLOCK_WINDOW || part == TAIL,
            CapturePlan::Everything => true,
        }
    }

    /// The name this plan is written with.
    pub fn name(self) -> &'static str {
        match self {
            CapturePlan::Nothing => "none",
            CapturePlan::Tail => "tail",
            CapturePlan::TailAndBlock => "block+tail",
            CapturePlan::TailAndBlockWindow => "window+tail",
            CapturePlan::Everything => "all",
        }
    }

    /// The plan a name stands for, or `None` when the name is not one.
    ///
    /// A name that is not a plan is refused rather than read as the default: a
    /// measurement that was asked for one configuration and ran another is a
    /// number that says nothing.
    pub fn from_name(name: &str) -> Option<CapturePlan> {
        match name {
            "none" => Some(CapturePlan::Nothing),
            "tail" => Some(CapturePlan::Tail),
            "block+tail" => Some(CapturePlan::TailAndBlock),
            "window+tail" => Some(CapturePlan::TailAndBlockWindow),
            "all" => Some(CapturePlan::Everything),
            _ => None,
        }
    }
}

/// What a recording was made under.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Recording {
    /// The generation of the weights the recording points at.
    generation: u64,
    /// The number of experts the recording runs, which is baked into the
    /// launches it holds.
    used: usize,
}

/// The recordings a model holds, by slot.
#[derive(Debug, Default)]
pub(crate) struct GraphPlan {
    slots: HashMap<u32, Recording>,
}

impl GraphPlan {
    /// A plan that holds nothing.
    pub(crate) fn new() -> GraphPlan {
        GraphPlan {
            slots: HashMap::new(),
        }
    }

    /// Whether what `slot` holds may be replayed for work of this state.
    ///
    /// `generation` is the generation of the weights the device holds right
    /// now, which moves whenever a weight is given back: a recording made under
    /// an older generation points at memory the device no longer holds.
    pub(crate) fn usable(&self, slot: u32, generation: u64, used: usize) -> bool {
        matches!(self.slots.get(&slot), Some(held) if held.generation == generation && held.used == used)
    }

    /// Records that `slot` now holds a recording made under this state.
    pub(crate) fn record(&mut self, slot: u32, generation: u64, used: usize) {
        self.slots.insert(slot, Recording { generation, used });
    }

    /// Takes away what `slot` holds.
    pub(crate) fn forget(&mut self, slot: u32) {
        self.slots.remove(&slot);
    }

    /// Takes away everything, which is what a sequence that starts over needs:
    /// the state a recording advanced is no longer the state it was recorded
    /// for.
    pub(crate) fn clear(&mut self) {
        self.slots.clear();
    }

    /// The slots that hold a recording, so a caller can have the device forget
    /// them too.
    pub(crate) fn slots(&self) -> Vec<u32> {
        self.slots.keys().copied().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{
        layer_slot, part_of, CapturePlan, GraphPlan, BLOCK, BLOCK_WINDOW, MIX_ATTN, MIX_FFN, PARTS,
        TAIL,
    };

    #[test]
    fn a_plan_that_records_nothing_records_no_part() {
        for part in [MIX_ATTN, BLOCK, MIX_FFN, TAIL, BLOCK_WINDOW] {
            assert!(
                !CapturePlan::Nothing.records(part),
                "part {part} is recorded by a plan that records nothing"
            );
        }
    }

    #[test]
    fn a_plan_that_records_the_tail_records_only_the_tail() {
        assert!(CapturePlan::Tail.records(TAIL));
        for part in [MIX_ATTN, BLOCK, MIX_FFN, BLOCK_WINDOW] {
            assert!(
                !CapturePlan::Tail.records(part),
                "part {part} is recorded by a plan that records the tail alone"
            );
        }
    }

    #[test]
    fn a_plan_that_records_the_block_records_the_block_and_the_tail() {
        assert!(CapturePlan::TailAndBlock.records(BLOCK));
        assert!(CapturePlan::TailAndBlock.records(TAIL));
        assert!(!CapturePlan::TailAndBlock.records(MIX_ATTN));
        assert!(!CapturePlan::TailAndBlock.records(MIX_FFN));
        assert!(
            !CapturePlan::TailAndBlock.records(BLOCK_WINDOW),
            "the token mixer of a window is not the token mixer of a token"
        );
    }

    #[test]
    fn a_plan_that_records_the_window_records_the_window_and_the_tail() {
        assert!(CapturePlan::TailAndBlockWindow.records(BLOCK_WINDOW));
        assert!(CapturePlan::TailAndBlockWindow.records(TAIL));
        assert!(!CapturePlan::TailAndBlockWindow.records(MIX_ATTN));
        assert!(!CapturePlan::TailAndBlockWindow.records(MIX_FFN));
        assert!(
            !CapturePlan::TailAndBlockWindow.records(BLOCK),
            "a window must never replay the recording of a single token"
        );
    }

    #[test]
    fn a_plan_that_records_everything_records_every_part() {
        for part in [MIX_ATTN, BLOCK, MIX_FFN, TAIL, BLOCK_WINDOW] {
            assert!(
                CapturePlan::Everything.records(part),
                "part {part} is left out by the plan that records everything"
            );
        }
    }

    #[test]
    fn an_engine_records_everything_until_it_is_told_otherwise() {
        assert_eq!(CapturePlan::default(), CapturePlan::Everything);
    }

    #[test]
    fn the_part_of_a_slot_is_the_part_it_was_made_for() {
        for layer in 0..64usize {
            for part in [MIX_ATTN, BLOCK, MIX_FFN, TAIL] {
                assert_eq!(part_of(layer_slot(layer, part)), part);
            }
        }
    }

    #[test]
    fn a_plan_is_read_from_the_name_it_is_written_with() {
        for plan in [
            CapturePlan::Nothing,
            CapturePlan::Tail,
            CapturePlan::TailAndBlock,
            CapturePlan::TailAndBlockWindow,
            CapturePlan::Everything,
        ] {
            assert_eq!(CapturePlan::from_name(plan.name()), Some(plan));
        }
    }

    #[test]
    fn a_name_that_is_not_a_plan_is_refused() {
        for name in [
            "",
            "everything",
            "ALL",
            "none ",
            "block",
            "block + tail",
            "window",
        ] {
            assert_eq!(
                CapturePlan::from_name(name),
                None,
                "{name:?} was read as the name of a plan"
            );
        }
    }

    #[test]
    fn a_slot_that_was_never_recorded_is_not_usable() {
        let plan = GraphPlan::new();
        assert!(
            !plan.usable(layer_slot(3, BLOCK), 0, 8),
            "nothing was recorded, so nothing may be replayed"
        );
    }

    #[test]
    fn a_slot_recorded_under_the_same_state_is_usable() {
        let mut plan = GraphPlan::new();
        plan.record(layer_slot(3, BLOCK), 7, 8);
        assert!(plan.usable(layer_slot(3, BLOCK), 7, 8));
    }

    #[test]
    fn a_slot_recorded_before_a_weight_was_given_back_is_not_usable() {
        let mut plan = GraphPlan::new();
        plan.record(layer_slot(2, TAIL), 7, 8);
        assert!(
            !plan.usable(layer_slot(2, TAIL), 8, 8),
            "a weight the recording points at has left the device since"
        );
    }

    #[test]
    fn a_slot_recorded_with_another_number_of_experts_is_not_usable() {
        let mut plan = GraphPlan::new();
        plan.record(layer_slot(2, TAIL), 7, 8);
        assert!(
            !plan.usable(layer_slot(2, TAIL), 7, 5),
            "the recording runs the number of experts it was recorded with"
        );
    }

    #[test]
    fn recording_a_slot_again_replaces_what_it_held() {
        let mut plan = GraphPlan::new();
        plan.record(layer_slot(2, TAIL), 7, 8);
        plan.record(layer_slot(2, TAIL), 9, 5);
        assert!(plan.usable(layer_slot(2, TAIL), 9, 5));
        assert!(!plan.usable(layer_slot(2, TAIL), 7, 8));
    }

    #[test]
    fn forgetting_a_slot_takes_the_recording_away() {
        let mut plan = GraphPlan::new();
        plan.record(layer_slot(0, MIX_ATTN), 1, 8);
        plan.forget(layer_slot(0, MIX_ATTN));
        assert!(!plan.usable(layer_slot(0, MIX_ATTN), 1, 8));
    }

    #[test]
    fn forgetting_everything_takes_every_recording_away() {
        let mut plan = GraphPlan::new();
        plan.record(layer_slot(0, MIX_ATTN), 1, 8);
        plan.record(layer_slot(0, TAIL), 1, 8);
        plan.clear();
        assert!(!plan.usable(layer_slot(0, MIX_ATTN), 1, 8));
        assert!(!plan.usable(layer_slot(0, TAIL), 1, 8));
    }

    /// The four sequences of a layer run in this order, and a recording of one
    /// must never be replayed in place of another.
    #[test]
    fn the_parts_of_a_layer_have_slots_of_their_own_in_the_order_they_run() {
        assert_eq!(MIX_ATTN, 0);
        assert_eq!(BLOCK, 1);
        assert_eq!(MIX_FFN, 2);
        assert_eq!(TAIL, 3);
        assert_eq!(BLOCK_WINDOW, 4);
        assert_eq!(PARTS, 5);
        for layer in 0..64usize {
            let slots = [
                layer_slot(layer, MIX_ATTN),
                layer_slot(layer, BLOCK),
                layer_slot(layer, MIX_FFN),
                layer_slot(layer, TAIL),
                layer_slot(layer, BLOCK_WINDOW),
            ];
            for pair in slots.windows(2) {
                assert_eq!(pair[0] + 1, pair[1], "the parts of a layer are neighbours");
            }
        }
    }

    #[test]
    fn no_two_layers_share_a_slot() {
        let mut seen = std::collections::HashSet::new();
        for layer in 0..64usize {
            for part in [MIX_ATTN, BLOCK, MIX_FFN, TAIL, BLOCK_WINDOW] {
                let slot = layer_slot(layer, part);
                assert!(seen.insert(slot), "slot {slot} is used twice");
            }
        }
    }

    #[test]
    fn the_slots_that_hold_a_recording_are_the_ones_that_were_recorded() {
        let mut plan = GraphPlan::new();
        assert!(plan.slots().is_empty());
        plan.record(layer_slot(4, BLOCK), 1, 8);
        plan.record(layer_slot(2, TAIL), 1, 8);
        let mut slots = plan.slots();
        slots.sort_unstable();
        let mut want = vec![layer_slot(4, BLOCK), layer_slot(2, TAIL)];
        want.sort_unstable();
        assert_eq!(slots, want, "the order of a hash map is not part of the answer");
        plan.forget(layer_slot(4, BLOCK));
        assert_eq!(plan.slots(), vec![layer_slot(2, TAIL)]);
    }
}
