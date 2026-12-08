//! The routing of a mixture of experts.
//!
//! A layer of a mixture of experts sends a token to a few of many expert
//! feed-forward blocks. The router is a matrix that turns the hidden state of
//! the token into one score per expert; this module turns those scores into
//! the experts that are used and the weight each of them carries.
//!
//! The arithmetic is the one llama.cpp uses, so a model produces the same
//! tokens here as it does there:
//!
//! 1. the scores are turned into probabilities with a softmax over **every**
//!    expert, not only the ones that will be used;
//! 2. the experts with the largest probabilities are taken, `used` of them;
//! 3. their probabilities are divided by their own sum, so the weights of the
//!    experts that are used add up to one.
//!
//! A score that is not a number, or an infinity, is treated as "this expert
//! cannot be used" rather than propagated: a model that carries a broken
//! router must not take the process down with it. Such an expert is never
//! preferred while a finite one is free; when a request asks for more experts
//! than there are finite scores, one of them fills the remaining place and
//! carries a weight of zero, so it cannot move the answer.

/// The smallest sum the weights are divided by.
///
/// The weights of the experts that are used are divided by their sum, and a
/// sum of zero would divide by nothing. llama.cpp clamps the sum to the
/// smallest number an f16 can hold, which is what this is.
pub const MIN_WEIGHT_SUM: f32 = 6.103_515_6e-5;

/// The experts a token is routed to, and the weight of each.
#[derive(Debug, Clone, PartialEq)]
pub struct Route {
    /// The experts that are used, strongest first.
    pub experts: Vec<usize>,
    /// The weight of each expert, in the same order. The weights add up to
    /// one, before `weights_scale` is applied.
    pub weights: Vec<f32>,
}

impl Route {
    /// Whether the token is routed to no expert at all.
    pub fn is_empty(&self) -> bool {
        self.experts.is_empty()
    }
}

/// The experts a token is routed to, from the scores of the router.
///
/// `used` is how many experts a token may use; a request for more experts
/// than the model has uses all of them, and a request for none routes to
/// none. Experts are ordered by probability, and two experts of equal
/// probability are ordered by index, so the routing of a model never depends
/// on the order a sort happened to produce.
///
/// `weights_scale` multiplies every weight; the scale of a model that states
/// none is 1.0.
pub fn route(scores: &[f32], used: usize, weights_scale: f32) -> Route {
    let count = scores.len();
    if count == 0 || used == 0 {
        return Route {
            experts: Vec::new(),
            weights: Vec::new(),
        };
    }
    let used = used.min(count);

    // A score that is not finite cannot be an expert this token uses, so it
    // contributes nothing to the softmax and never becomes the maximum.
    let max = scores
        .iter()
        .copied()
        .filter(|score| score.is_finite())
        .fold(f32::NEG_INFINITY, f32::max);
    let mut probabilities = Vec::with_capacity(count);
    let mut total = 0.0_f32;
    for score in scores {
        let weight = if max.is_finite() && score.is_finite() {
            (score - max).exp()
        } else {
            0.0
        };
        probabilities.push(weight);
        total += weight;
    }
    if total > 0.0 {
        let inverse = 1.0 / total;
        for probability in probabilities.iter_mut() {
            *probability *= inverse;
        }
    }

    let mut order: Vec<usize> = (0..count).collect();
    order.sort_by(|left, right| {
        probabilities[*right]
            .total_cmp(&probabilities[*left])
            .then(left.cmp(right))
    });
    order.truncate(used);

    let sum: f32 = order.iter().map(|expert| probabilities[*expert]).sum();
    let divisor = sum.max(MIN_WEIGHT_SUM);
    let weights = order
        .iter()
        .map(|expert| probabilities[*expert] / divisor * weights_scale)
        .collect();
    Route {
        experts: order,
        weights,
    }
}

#[cfg(test)]
mod tests {
    use super::{route, Route, MIN_WEIGHT_SUM};

    /// The sum of a list of weights.
    fn sum(weights: &[f32]) -> f32 {
        weights.iter().sum()
    }

    #[test]
    fn the_weights_of_the_experts_that_are_used_add_up_to_one() {
        let route = route(&[0.0, 1.0, 2.0, 3.0], 2, 1.0);
        assert_eq!(route.experts, vec![3, 2]);
        assert!((sum(&route.weights) - 1.0).abs() < 1e-6, "{:?}", route.weights);
        // The strongest expert carries more than the one after it.
        assert!(route.weights[0] > route.weights[1]);
    }

    #[test]
    fn the_softmax_is_over_every_expert_and_not_only_the_ones_used() {
        // Scores 0 and 3: the probabilities are e^0/(e^0+e^3) and
        // e^3/(e^0+e^3). Using one of the two experts renormalises its own
        // probability to one; using both leaves them as they are.
        let both = route(&[0.0, 3.0], 2, 1.0);
        let one = route(&[0.0, 3.0], 1, 1.0);
        assert_eq!(one.experts, vec![1]);
        assert!((one.weights[0] - 1.0).abs() < 1e-6);
        assert!((both.weights[0] - 0.9526).abs() < 1e-3, "{}", both.weights[0]);
        assert!((both.weights[1] - 0.0474).abs() < 1e-3, "{}", both.weights[1]);
    }

    #[test]
    fn equal_scores_route_to_the_first_experts_and_weigh_the_same() {
        let route = route(&[1.0, 1.0, 1.0, 1.0], 2, 1.0);
        assert_eq!(route.experts, vec![0, 1]);
        assert!((route.weights[0] - 0.5).abs() < 1e-6);
        assert!((route.weights[1] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn asking_for_more_experts_than_there_are_uses_all_of_them() {
        let route = route(&[0.0, 1.0, 2.0], 9, 1.0);
        assert_eq!(route.experts.len(), 3);
        assert!((sum(&route.weights) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn a_model_with_no_experts_or_no_budget_routes_nowhere() {
        assert_eq!(
            route(&[], 4, 1.0),
            Route {
                experts: Vec::new(),
                weights: Vec::new()
            }
        );
        assert!(route(&[1.0, 2.0], 0, 1.0).is_empty());
    }

    #[test]
    fn a_scale_multiplies_every_weight_and_is_not_applied_when_it_is_one() {
        let plain = route(&[0.0, 1.0, 2.0], 2, 1.0);
        let scaled = route(&[0.0, 1.0, 2.0], 2, 2.5);
        for (left, right) in plain.weights.iter().zip(scaled.weights.iter()) {
            assert!((right - left * 2.5).abs() < 1e-6, "{left} and {right}");
        }
    }

    #[test]
    fn a_score_that_is_not_a_number_never_becomes_an_expert_while_a_finite_one_is_free() {
        // Two finite scores and two that are not numbers. A token that may use
        // two experts must get the two finite ones: an expert whose score is
        // not a number carries no probability, so it is never preferred.
        let route = route(&[f32::NAN, 0.0, f32::INFINITY, -1.0], 2, 1.0);
        assert_eq!(route.experts, vec![1, 3], "{:?}", route.experts);
        for weight in &route.weights {
            assert!(weight.is_finite(), "{weight}");
        }
    }

    #[test]
    fn an_expert_that_is_only_there_to_fill_the_request_carries_no_weight() {
        // Three experts may be used and only two scores are finite, so one
        // expert whose score is not a number has to be taken. It must not move
        // the answer: its weight is zero.
        let route = route(&[f32::NAN, 0.0, f32::INFINITY, -1.0], 3, 1.0);
        assert_eq!(route.experts.len(), 3);
        let filler = route
            .experts
            .iter()
            .position(|expert| *expert == 0 || *expert == 2)
            .expect("one expert that is not finite fills the request");
        assert_eq!(route.weights[filler], 0.0, "{:?}", route.weights);
        for weight in &route.weights {
            assert!(weight.is_finite(), "{weight}");
        }
    }

    #[test]
    fn scores_that_are_all_not_finite_route_to_the_first_experts_with_no_weight() {
        // Nothing can be used, so the sum of the weights is zero and is clamped
        // rather than divided by: every weight is zero and nothing panics.
        let route = route(&[f32::NAN, f32::NEG_INFINITY], 2, 1.0);
        assert_eq!(route.experts, vec![0, 1]);
        assert_eq!(route.weights, vec![0.0, 0.0]);
        // The clamp the weights are divided by is a positive number, so a sum
        // of zero divides by it rather than by nothing.
        assert_eq!(MIN_WEIGHT_SUM, 6.103_515_6e-5);
    }

    #[test]
    fn a_very_large_score_does_not_overflow_the_softmax() {
        // The maximum is subtracted before the exponential, so a score of a
        // thousand is still a probability and not an infinity.
        let route = route(&[1000.0, 1000.5, 999.0], 2, 1.0);
        assert_eq!(route.experts, vec![1, 0]);
        for weight in &route.weights {
            assert!(weight.is_finite() && *weight > 0.0, "{weight}");
        }
        assert!((sum(&route.weights) - 1.0).abs() < 1e-6);
    }
}
