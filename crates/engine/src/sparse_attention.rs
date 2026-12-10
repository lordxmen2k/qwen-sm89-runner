//! The attention of one token over the cells the indexer kept.
//!
//! A sparse attention layer reads only the cells the indexer kept, so the
//! attention is a loop over those cells on the host. The loop is the largest
//! single cost of a token on a long context, and it is made of two things that
//! do not depend on each other:
//!
//! * sixteen heads, each an independent reduction over the same cells, and
//! * inside a head, a dot product of `head_dim` values per cell and a weighted
//!   sum of the same width per cell.
//!
//! The heads are split across threads, which changes nothing about the result:
//! nothing is summed across heads, so every head computes the same values
//! whatever else is running. Inside a head every sum runs in the order a plain
//! loop would run it — left to right across the width, and in the order of the
//! cells across the cache — so the answer is not merely close to the plainest
//! loop, it is the same one, and the tests hold it to that.

use rayon::prelude::*;

use crate::error::EngineError;

/// The attention of one token over `cells`.
///
/// `q` holds `heads * head_dim` values, one head after the other. `keys` and
/// `values` hold the cache of the layer: one row of `kv_heads * head_dim`
/// values per cell, the rows of the heads one after the other. The answer
/// holds `heads * head_dim` values.
///
/// Every cell has to be inside the cache, and a head has to map onto a key
/// head that exists: a cell outside the cache is [`EngineError::ContextExceeded`]
/// and a shape that does not add up is [`EngineError::UnsupportedShape`],
/// because reading past the end of the cache would be a wrong answer and not a
/// failure.
pub fn sparse_attention(
    q: &[f32],
    keys: &[f32],
    values: &[f32],
    cells: &[usize],
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> Result<Vec<f32>, EngineError> {
    if heads == 0 || kv_heads == 0 || head_dim == 0 {
        return Err(EngineError::UnsupportedShape(format!(
            "an attention needs heads, key heads and a head width, and this one states {heads} \
             heads, {kv_heads} key heads and a width of {head_dim}"
        )));
    }
    if q.len() != heads * head_dim {
        return Err(EngineError::UnsupportedShape(format!(
            "the query holds {} values and {heads} heads of {head_dim} values need {}",
            q.len(),
            heads * head_dim
        )));
    }
    let kv_dim = kv_heads * head_dim;
    if keys.len() != values.len() || keys.len() % kv_dim != 0 {
        return Err(EngineError::UnsupportedShape(format!(
            "the cache holds {} keys and {} values, and a row of {kv_dim} values needs both to \
             be a whole number of rows",
            keys.len(),
            values.len()
        )));
    }
    let rows = keys.len() / kv_dim;
    if let Some(cell) = cells.iter().find(|cell| **cell >= rows) {
        return Err(EngineError::ContextExceeded {
            pos: *cell,
            ctx: rows,
        });
    }
    // A head reads the key head `head / group` and every key head has to exist.
    let group = (heads / kv_heads).max(1);
    if heads > group * kv_heads {
        return Err(EngineError::UnsupportedShape(format!(
            "{heads} heads do not share {kv_heads} key heads evenly, so a head would read a key \
             head that is not there"
        )));
    }

    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; heads * head_dim];
    out.par_chunks_mut(head_dim)
        .enumerate()
        .for_each(|(head, out_head)| {
            let kv_head = head / group;
            let q_head = &q[head * head_dim..(head + 1) * head_dim];

            let mut scores = Vec::with_capacity(cells.len());
            for cell in cells {
                let at = cell * kv_dim + kv_head * head_dim;
                scores.push(dot(q_head, &keys[at..at + head_dim]) * scale);
            }

            // The softmax is over the kept cells alone, and the largest score
            // is taken out first so the exponentials cannot overflow.
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for score in scores.iter_mut() {
                *score = (*score - max).exp();
                sum += *score;
            }

            for (weight, cell) in scores.iter().zip(cells.iter()) {
                let at = cell * kv_dim + kv_head * head_dim;
                let row = &values[at..at + head_dim];
                let weight = weight / sum;
                for (slot, value) in out_head.iter_mut().zip(row.iter()) {
                    *slot += weight * value;
                }
            }
        });
    Ok(out)
}

/// The dot product of two slices of the same length, from left to right.
///
/// The order is the order of the plainest loop, so a caller that compares this
/// with one gets the same bits and not a value that is merely close.
fn dot(left: &[f32], right: &[f32]) -> f32 {
    let mut total = 0.0f32;
    for (left, right) in left.iter().zip(right.iter()) {
        total += left * right;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::{sparse_attention, EngineError};

    /// The attention of one head, written as the plainest loop there is.
    ///
    /// This is what the threaded code is held to: it reads the same rows in the
    /// same order and accumulates in the same order, so the two agree bit for
    /// bit and the tests say so.
    fn reference_head(
        q_head: &[f32],
        keys: &[f32],
        values: &[f32],
        cells: &[usize],
        kv_head: usize,
        kv_heads: usize,
        head_dim: usize,
    ) -> Vec<f32> {
        let kv_dim = kv_heads * head_dim;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut scores = Vec::with_capacity(cells.len());
        for cell in cells {
            let at = cell * kv_dim + kv_head * head_dim;
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += q_head[d] * keys[at + d];
            }
            scores.push(dot * scale);
        }
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = scores.iter().map(|score| (*score - max).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let mut out = vec![0.0f32; head_dim];
        for d in 0..head_dim {
            let mut acc = 0.0f32;
            for (weight, cell) in exps.iter().zip(cells.iter()) {
                acc += weight / sum * values[cell * kv_dim + kv_head * head_dim + d];
            }
            out[d] = acc;
        }
        out
    }

    /// A cache of `rows` cells, with values that differ from cell to cell and
    /// from head to head, so a head that read the wrong row would be caught.
    fn cache(rows: usize, kv_heads: usize, head_dim: usize) -> (Vec<f32>, Vec<f32>) {
        let mut keys = Vec::with_capacity(rows * kv_heads * head_dim);
        let mut values = Vec::with_capacity(rows * kv_heads * head_dim);
        for row in 0..rows {
            for head in 0..kv_heads {
                for d in 0..head_dim {
                    let at = (row * kv_heads * head_dim + head * head_dim + d) as f32;
                    keys.push((at * 0.0137).sin());
                    values.push((at * 0.0071).cos());
                }
            }
        }
        (keys, values)
    }

    fn query(heads: usize, head_dim: usize) -> Vec<f32> {
        (0..heads * head_dim)
            .map(|at| (at as f32 * 0.0113).sin())
            .collect()
    }

    #[test]
    fn one_head_is_the_softmax_of_its_scaled_dots() {
        let head_dim = 8;
        let (keys, values) = cache(4, 1, head_dim);
        let q = vec![1.0f32; head_dim];
        let out = sparse_attention(&q, &keys, &values, &[0, 1, 2, 3], 1, 1, head_dim)
            .expect("the attention");
        let expected = reference_head(&q, &keys, &values, &[0, 1, 2, 3], 0, 1, head_dim);
        assert_eq!(out, expected);
    }

    #[test]
    fn every_head_reads_its_own_key_head() {
        let heads = 4;
        let kv_heads = 2;
        let head_dim = 8;
        let (keys, values) = cache(3, kv_heads, head_dim);
        let q = query(heads, head_dim);
        let cells = [0usize, 1, 2];
        let out = sparse_attention(&q, &keys, &values, &cells, heads, kv_heads, head_dim)
            .expect("the attention");
        for head in 0..heads {
            let expected = reference_head(
                &q[head * head_dim..(head + 1) * head_dim],
                &keys,
                &values,
                &cells,
                head / (heads / kv_heads),
                kv_heads,
                head_dim,
            );
            assert_eq!(
                &out[head * head_dim..(head + 1) * head_dim],
                expected.as_slice(),
                "head {head} does not match the plain loop"
            );
        }
    }

    #[test]
    fn the_answer_does_not_depend_on_how_many_threads_ran() {
        let heads = 16;
        let kv_heads = 2;
        let head_dim = 64;
        let (keys, values) = cache(40, kv_heads, head_dim);
        let q = query(heads, head_dim);
        let cells: Vec<usize> = (0..40).collect();
        let answer = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("the pool");
            pool.install(|| {
                sparse_attention(&q, &keys, &values, &cells, heads, kv_heads, head_dim)
                    .expect("the attention")
            })
        };
        let one = answer(1);
        for threads in [2usize, 3, 8, 16] {
            let many = answer(threads);
            assert_eq!(
                one, many,
                "{threads} threads gave a different answer from one thread"
            );
        }
    }

    #[test]
    fn a_width_that_is_not_a_round_number_still_matches_the_plain_loop() {
        // A width that divides into nothing in particular, so no part of the
        // loop can be skipped by an even split.
        let head_dim = 37;
        let (keys, values) = cache(9, 1, head_dim);
        let q = query(1, head_dim);
        let cells: Vec<usize> = (0..9).collect();
        let out =
            sparse_attention(&q, &keys, &values, &cells, 1, 1, head_dim).expect("the attention");
        let expected = reference_head(&q, &keys, &values, &cells, 0, 1, head_dim);
        assert_eq!(out, expected);
    }

    #[test]
    fn a_cell_that_was_not_kept_is_never_read() {
        let head_dim = 16;
        let (mut keys, mut values) = cache(6, 1, head_dim);
        // A row that no arithmetic can survive: reading it would make the whole
        // head a NaN.
        for slot in keys[4 * head_dim..5 * head_dim].iter_mut() {
            *slot = f32::NAN;
        }
        for slot in values[4 * head_dim..5 * head_dim].iter_mut() {
            *slot = f32::NAN;
        }
        let q = query(1, head_dim);
        let out = sparse_attention(&q, &keys, &values, &[0, 1, 2], 1, 1, head_dim)
            .expect("the attention");
        assert!(
            out.iter().all(|value| value.is_finite()),
            "a cell that was not kept was read: {out:?}"
        );
    }

    #[test]
    fn the_weights_of_the_kept_cells_add_up_to_one() {
        // Every value of the cache is one, so the answer of a head is the sum
        // of its weights.
        let head_dim = 8;
        let keys = vec![0.0f32; 5 * head_dim];
        let values = vec![1.0f32; 5 * head_dim];
        let q = vec![0.5f32; head_dim];
        let out = sparse_attention(&q, &keys, &values, &[0, 1, 2, 3, 4], 1, 1, head_dim)
            .expect("the attention");
        for value in out {
            assert!((value - 1.0).abs() < 1e-6, "{value}");
        }
    }

    #[test]
    fn no_kept_cell_leaves_the_answer_at_zero() {
        let head_dim = 8;
        let (keys, values) = cache(3, 1, head_dim);
        let q = query(1, head_dim);
        let out = sparse_attention(&q, &keys, &values, &[], 1, 1, head_dim).expect("the attention");
        assert_eq!(out, vec![0.0f32; head_dim]);
    }

    #[test]
    fn a_cell_outside_the_cache_is_refused() {
        let head_dim = 8;
        let (keys, values) = cache(3, 1, head_dim);
        let q = query(1, head_dim);
        let outcome = sparse_attention(&q, &keys, &values, &[0, 3], 1, 1, head_dim);
        assert!(
            matches!(
                outcome,
                Err(EngineError::ContextExceeded { pos: 3, ctx: 3 })
            ),
            "a cell past the cache was accepted: {outcome:?}"
        );
    }

    #[test]
    fn a_shape_that_does_not_add_up_is_refused() {
        let head_dim = 8;
        let (keys, values) = cache(4, 2, head_dim);
        let q = query(2, head_dim);
        assert!(sparse_attention(&q, &keys, &values, &[0], 2, 2, head_dim).is_ok());

        // A query of the wrong width.
        assert!(matches!(
            sparse_attention(&q[..head_dim], &keys, &values, &[0], 2, 2, head_dim),
            Err(EngineError::UnsupportedShape(_))
        ));
        // A cache that is not a whole number of rows.
        assert!(matches!(
            sparse_attention(&q, &keys[..keys.len() - 1], &values, &[0], 2, 2, head_dim),
            Err(EngineError::UnsupportedShape(_))
        ));
        // Keys and values of different lengths.
        assert!(matches!(
            sparse_attention(&q, &keys, &values[..values.len() - 1], &[0], 2, 2, head_dim),
            Err(EngineError::UnsupportedShape(_))
        ));
        // A width of nothing.
        assert!(matches!(
            sparse_attention(&q, &keys, &values, &[0], 2, 2, 0),
            Err(EngineError::UnsupportedShape(_))
        ));
        // More heads than the key heads can serve.
        assert!(matches!(
            sparse_attention(&query(5, head_dim), &keys, &values, &[0], 5, 2, head_dim),
            Err(EngineError::UnsupportedShape(_))
        ));
    }
}
