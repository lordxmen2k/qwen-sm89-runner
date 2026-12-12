//! The pairs of a token and an expert, for a window of tokens.
//!
//! A mixture-of-experts layer that reads several tokens at once asks the device
//! for the projections of every expert against every token routed to it. The
//! device names a pair by the row of the activation and of the answer it
//! belongs to, so a token that uses two experts needs two rows and not one: the
//! layout below is what says which row belongs to which pair, and it has to be
//! the layout the gathered batched product expects.

use engine::moe::{route, Route};
use engine::moe_forward::window_pairs;

/// A routing written by hand: the experts of a token, and the weight of each.
fn routed(experts: &[usize], weights: &[f32]) -> Route {
    Route {
        experts: experts.to_vec(),
        weights: weights.to_vec(),
    }
}

#[test]
fn every_pair_of_every_token_has_a_slot_of_its_own() {
    // Four tokens, two experts each, overlapping as 0 1, 1 2, 2 3, 0 3.
    let routes = [
        routed(&[0, 1], &[0.7, 0.3]),
        routed(&[1, 2], &[0.6, 0.4]),
        routed(&[2, 3], &[0.5, 0.5]),
        routed(&[0, 3], &[0.9, 0.1]),
    ];
    let pairs = window_pairs(&routes);

    // The slots are given out token by token, so the pairs of a token are one
    // after the other and the weighted sum of a token reads a list from the
    // start of a buffer.
    assert_eq!(pairs.token_of, vec![0, 0, 1, 1, 2, 2, 3, 3]);
    assert_eq!(pairs.first_of, vec![0, 2, 4, 6]);
    assert_eq!(pairs.count_of, vec![2, 2, 2, 2]);
    assert_eq!(
        pairs.weight_of,
        vec![0.7, 0.3, 0.6, 0.4, 0.5, 0.5, 0.9, 0.1],
        "every pair carries the weight the router gave it"
    );
}

#[test]
fn the_pairs_of_an_expert_are_grouped_together() {
    let routes = [
        routed(&[0, 1], &[0.7, 0.3]),
        routed(&[1, 2], &[0.6, 0.4]),
        routed(&[2, 3], &[0.5, 0.5]),
        routed(&[0, 3], &[0.9, 0.1]),
    ];
    let pairs = window_pairs(&routes);

    // Every expert of the window is named once, in the order it was met, and
    // its pairs are one after the other: expert 0 by tokens 0 and 3, expert 1
    // by tokens 0 and 1, expert 2 by tokens 1 and 2, expert 3 by tokens 2 and 3.
    assert_eq!(pairs.experts, vec![0, 1, 2, 3]);
    assert_eq!(pairs.starts, vec![0, 2, 4, 6, 8]);
    assert_eq!(pairs.slots, vec![0, 6, 1, 2, 3, 4, 5, 7]);
    assert_eq!(
        pairs.slots.len(),
        pairs.token_of.len(),
        "every pair is in exactly one group"
    );
    assert_eq!(
        *pairs.starts.last().expect("the last start") as usize,
        pairs.slots.len(),
        "the groups cover every pair"
    );
}

#[test]
fn an_expert_two_tokens_share_is_read_once_for_both() {
    // Three tokens that all route to expert 5, and one that routes elsewhere.
    let routes = [
        routed(&[5, 1], &[0.5, 0.5]),
        routed(&[5, 2], &[0.5, 0.5]),
        routed(&[5, 3], &[0.5, 0.5]),
        routed(&[4, 1], &[0.5, 0.5]),
    ];
    let pairs = window_pairs(&routes);

    assert_eq!(
        pairs.experts.iter().filter(|expert| **expert == 5).count(),
        1,
        "the expert the three tokens share is named once"
    );
    let at = pairs
        .experts
        .iter()
        .position(|expert| *expert == 5)
        .expect("the shared expert is in the list");
    let group = &pairs.slots[pairs.starts[at] as usize..pairs.starts[at + 1] as usize];
    assert_eq!(
        group.len(),
        3,
        "and its group holds the pairs of the three tokens"
    );
    for slot in group {
        let token = pairs.token_of[*slot as usize] as usize;
        assert!(
            routes[token].experts.contains(&5),
            "slot {slot} belongs to token {token}, which did not route to expert 5"
        );
    }
}

#[test]
fn a_token_that_routes_nowhere_takes_no_slot() {
    let routes = [routed(&[0], &[1.0]), routed(&[], &[]), routed(&[0], &[1.0])];
    let pairs = window_pairs(&routes);

    assert_eq!(pairs.token_of, vec![0, 2]);
    assert_eq!(pairs.count_of, vec![1, 0, 1]);
    assert_eq!(
        pairs.first_of,
        vec![0, 1, 1],
        "the token without a pair starts where the next one does"
    );
    assert_eq!(pairs.experts, vec![0]);
    assert_eq!(pairs.slots, vec![0, 1]);
    assert_eq!(pairs.starts, vec![0, 2]);
}

#[test]
fn a_window_of_no_tokens_has_no_pairs() {
    let pairs = window_pairs(&[]);
    assert!(pairs.experts.is_empty());
    assert_eq!(pairs.starts, vec![0]);
    assert!(pairs.slots.is_empty());
    assert!(pairs.token_of.is_empty());
}

#[test]
fn the_pairs_of_a_routing_are_the_pairs_of_that_routing() {
    // The routing the engine really computes, rather than one written by hand:
    // four scores and two experts a token.
    let routes: Vec<Route> = [
        [3.0f32, 1.0, 2.0, 0.0],
        [0.0, 3.0, 1.0, 2.0],
        [2.0, 2.0, 0.0, 1.0],
        [1.0, 0.0, 3.0, 3.0],
    ]
    .iter()
    .map(|scores| route(scores, 2, 1.0))
    .collect();
    let pairs = window_pairs(&routes);

    // The expert of every slot, read out of the groups.
    let mut expert_of_slot = vec![usize::MAX; pairs.slots.len()];
    for (at, expert) in pairs.experts.iter().enumerate() {
        for slot in &pairs.slots[pairs.starts[at] as usize..pairs.starts[at + 1] as usize] {
            expert_of_slot[*slot as usize] = *expert;
        }
    }

    // Every pair of the routing is a slot, and every slot is a pair of the
    // routing: the two lists are the same set, whatever order the groups are in.
    let mut got: Vec<(u32, usize)> = pairs.token_of.iter().copied().zip(expert_of_slot).collect();
    got.sort_unstable();
    let mut want: Vec<(u32, usize)> = Vec::new();
    for (token, routed) in routes.iter().enumerate() {
        for expert in &routed.experts {
            want.push((token as u32, *expert));
        }
    }
    want.sort_unstable();
    assert_eq!(got, want, "the pairs are the pairs of the routing");
}
