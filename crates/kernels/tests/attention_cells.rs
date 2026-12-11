//! The attention of one token over the cells a list names.
//!
//! The engine reads only the cells an indexer kept, so the attention is a loop
//! over a list of cells and not over the whole cache. Every assertion here is
//! either against a value computed by hand from the definition or against the
//! plainest loop there is, so a test that passes says the operation does what
//! its documentation says and not that it agrees with itself.

use kernels::{Backend, CpuBuf, CpuRefBackend};

fn f32_buf(b: &CpuRefBackend, v: &[f32]) -> CpuBuf {
    let mut buf = b.alloc(v.len() * 4).unwrap();
    b.upload(
        &mut buf,
        &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>(),
    )
    .unwrap();
    buf
}

fn read_f32(b: &CpuRefBackend, buf: &CpuBuf) -> Vec<f32> {
    let mut out = vec![0u8; buf.len()];
    b.download(buf, &mut out).unwrap();
    out.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// The attention of one head, written as the plainest loop there is.
///
/// This is what the operation is held to: it reads the same rows in the same
/// order and accumulates in the same order, so the two agree bit for bit.
fn reference_head(
    q_head: &[f32],
    keys: &[f32],
    values: &[f32],
    cells: &[u32],
    kv_head: usize,
    kv_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let kv_dim = kv_heads * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut scores = Vec::with_capacity(cells.len());
    for cell in cells {
        let at = *cell as usize * kv_dim + kv_head * head_dim;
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
            acc += weight / sum * values[*cell as usize * kv_dim + kv_head * head_dim + d];
        }
        out[d] = acc;
    }
    out
}

/// A cache of `rows` cells whose values differ from cell to cell and from head
/// to head, so a head that read the wrong row would be caught.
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

/// Run the operation and hand back the answer.
fn attention(
    b: &CpuRefBackend,
    q: &[f32],
    keys: &[f32],
    values: &[f32],
    cells: &[u32],
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> Result<Vec<f32>, kernels::KernelError> {
    let q_buf = f32_buf(b, q);
    let k_buf = f32_buf(b, keys);
    let v_buf = f32_buf(b, values);
    let mut out = b.alloc(heads * head_dim * 4).unwrap();
    b.attention_cells(
        &q_buf, &k_buf, &v_buf, cells, heads, kv_heads, head_dim, &mut out,
    )?;
    Ok(read_f32(b, &out))
}

/// Two cells, one head of two values, and numbers chosen so the answer can be
/// worked out on paper: the query is the unit vector of the first axis, so the
/// first cell scores `1/sqrt(2)` and the second scores nothing.
#[test]
fn the_answer_is_the_softmax_weighted_mean_of_the_kept_rows() {
    let b = CpuRefBackend::new();
    let out = attention(
        &b,
        &[1.0, 0.0],
        &[1.0, 0.0, 0.0, 1.0],
        &[1.0, 2.0, 3.0, 4.0],
        &[0, 1],
        1,
        1,
        2,
    )
    .unwrap();

    let scale = 1.0f32 / 2.0f32.sqrt();
    let e0 = 1.0f32;
    let e1 = (-scale).exp();
    let sum = e0 + e1;
    let w0 = e0 / sum;
    let w1 = e1 / sum;
    let want = [w0 * 1.0 + w1 * 3.0, w0 * 2.0 + w1 * 4.0];
    for (got, want) in out.iter().zip(want.iter()) {
        assert!(
            (got - want).abs() < 1e-5,
            "got {got}, want {want} (all: {out:?})"
        );
    }
}

#[test]
fn one_head_matches_the_plainest_loop() {
    let b = CpuRefBackend::new();
    let head_dim = 8;
    let (keys, values) = cache(4, 1, head_dim);
    let q = query(1, head_dim);
    let cells = [0u32, 1, 2, 3];
    let out = attention(&b, &q, &keys, &values, &cells, 1, 1, head_dim).unwrap();
    assert_eq!(
        out,
        reference_head(&q, &keys, &values, &cells, 0, 1, head_dim)
    );
}

#[test]
fn every_head_reads_its_own_key_head() {
    let b = CpuRefBackend::new();
    let heads = 4;
    let kv_heads = 2;
    let head_dim = 8;
    let (keys, values) = cache(3, kv_heads, head_dim);
    let q = query(heads, head_dim);
    let cells = [0u32, 1, 2];
    let out = attention(&b, &q, &keys, &values, &cells, heads, kv_heads, head_dim).unwrap();
    for head in 0..heads {
        let want = reference_head(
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
            want.as_slice(),
            "head {head} does not match the plain loop"
        );
    }
}

/// The shape the real model has: sixteen heads over two key heads of 256
/// values, reading the 2048 cells the indexer keeps. Nothing about that shape
/// may be refused, and the answer still has to be the plain loop's.
#[test]
fn the_shape_of_the_real_model_is_answered() {
    let b = CpuRefBackend::new();
    let heads = 16;
    let kv_heads = 2;
    let head_dim = 256;
    let rows = 2100;
    let (keys, values) = cache(rows, kv_heads, head_dim);
    let q = query(heads, head_dim);
    let cells: Vec<u32> = (0..2048).map(|cell| (cell * 7 % rows) as u32).collect();
    let out = attention(&b, &q, &keys, &values, &cells, heads, kv_heads, head_dim).unwrap();
    for head in 0..heads {
        let want = reference_head(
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
            want.as_slice(),
            "head {head} does not match the plain loop"
        );
    }
}

/// A list that names a cell twice reads that cell twice: the list is the
/// sequence the attention runs over, not a set.
#[test]
fn a_cell_named_twice_is_read_twice() {
    let b = CpuRefBackend::new();
    let head_dim = 4;
    let (keys, values) = cache(3, 1, head_dim);
    let q = query(1, head_dim);
    let cells = [1u32, 0, 1];
    let out = attention(&b, &q, &keys, &values, &cells, 1, 1, head_dim).unwrap();
    assert_eq!(
        out,
        reference_head(&q, &keys, &values, &cells, 0, 1, head_dim)
    );
}

#[test]
fn a_cell_that_was_not_kept_is_never_read() {
    let b = CpuRefBackend::new();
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
    let out = attention(&b, &q, &keys, &values, &[0, 1, 2], 1, 1, head_dim).unwrap();
    assert!(
        out.iter().all(|value| value.is_finite()),
        "a cell that was not kept was read: {out:?}"
    );
}

#[test]
fn the_weights_of_the_kept_cells_add_up_to_one() {
    let b = CpuRefBackend::new();
    // Every value of the cache is one, so the answer of a head is the sum of
    // its weights.
    let head_dim = 8;
    let keys = vec![0.0f32; 5 * head_dim];
    let values = vec![1.0f32; 5 * head_dim];
    let q = vec![0.5f32; head_dim];
    let out = attention(&b, &q, &keys, &values, &[0, 1, 2, 3, 4], 1, 1, head_dim).unwrap();
    for value in out {
        assert!((value - 1.0).abs() < 1e-6, "{value}");
    }
}

#[test]
fn no_kept_cell_leaves_the_answer_at_zero() {
    let b = CpuRefBackend::new();
    let head_dim = 8;
    let (keys, values) = cache(3, 1, head_dim);
    let q = query(1, head_dim);
    let out = attention(&b, &q, &keys, &values, &[], 1, 1, head_dim).unwrap();
    assert_eq!(out, vec![0.0f32; head_dim]);
}

/// A cell past the end of the cache would be a read outside the buffer, which
/// on a device is a wrong answer and not a failure. It is refused instead.
#[test]
fn a_cell_outside_the_cache_is_refused() {
    let b = CpuRefBackend::new();
    let head_dim = 8;
    let (keys, values) = cache(3, 1, head_dim);
    let q = query(1, head_dim);
    let outcome = attention(&b, &q, &keys, &values, &[0, 3], 1, 1, head_dim);
    assert!(outcome.is_err(), "a cell past the cache was accepted");
}

#[test]
fn a_shape_that_does_not_add_up_is_refused() {
    let b = CpuRefBackend::new();
    let head_dim = 8;
    let heads = 2;
    let kv_heads = 2;
    let (keys, values) = cache(4, kv_heads, head_dim);
    let q = query(heads, head_dim);

    let q_buf = f32_buf(&b, &q);
    let k_buf = f32_buf(&b, &keys);
    let v_buf = f32_buf(&b, &values);
    let mut out = b.alloc(heads * head_dim * 4).unwrap();
    let run = |q: &CpuBuf, k: &CpuBuf, v: &CpuBuf, out: &mut CpuBuf, heads: usize| {
        b.attention_cells(q, k, v, &[0], heads, kv_heads, head_dim, out)
    };

    assert!(run(&q_buf, &k_buf, &v_buf, &mut out, heads).is_ok());

    // A query of the wrong width.
    let short_q = f32_buf(&b, &q[..head_dim]);
    assert!(run(&short_q, &k_buf, &v_buf, &mut out, heads).is_err());
    // A key cache that is not a whole number of rows.
    let short_k = f32_buf(&b, &keys[..keys.len() - 1]);
    assert!(run(&q_buf, &short_k, &v_buf, &mut out, heads).is_err());
    // A value cache shorter than the key cache.
    let short_v = f32_buf(&b, &values[..values.len() - 1]);
    assert!(run(&q_buf, &k_buf, &short_v, &mut out, heads).is_err());
    // An answer buffer that cannot hold the answer.
    let mut small_out = b.alloc(head_dim * 4).unwrap();
    assert!(run(&q_buf, &k_buf, &v_buf, &mut small_out, heads).is_err());
    // More heads than the key heads can serve.
    let five = f32_buf(&b, &query(5, head_dim));
    let mut five_out = b.alloc(5 * head_dim * 4).unwrap();
    assert!(run(&five, &k_buf, &v_buf, &mut five_out, 5).is_err());
    // A width of nothing.
    assert!(b
        .attention_cells(&q_buf, &k_buf, &v_buf, &[0], heads, kv_heads, 0, &mut out)
        .is_err());
    // A head count of nothing.
    assert!(b
        .attention_cells(
            &q_buf,
            &k_buf,
            &v_buf,
            &[0],
            0,
            kv_heads,
            head_dim,
            &mut out
        )
        .is_err());
}

/// A backend that keeps scratch for its scores has to be able to make it
/// before it records anything, and the CPU reference has nothing to make.
#[test]
fn the_scratch_of_an_attention_can_be_asked_for_before_it_is_used() {
    let b = CpuRefBackend::new();
    b.reserve_attention_cells(2051, 16).unwrap();
}
