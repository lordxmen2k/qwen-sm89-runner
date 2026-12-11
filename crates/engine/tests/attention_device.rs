//! The attention of a token on the device, against the loop it replaced.
//!
//! The engine used to read the query, the keys and the values of a token back
//! to the host and run the attention there. It now writes the row of the token
//! into a cache the device holds and runs the attention over the cells the
//! indexer kept, on the device. These tests hold the new operation to the old
//! loop: the CPU reference of the backend has to answer exactly what
//! `sparse_attention` answers, bit for bit, because the reference is what the
//! device is measured against.

use engine::sparse_attention::sparse_attention;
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

/// The operation of the backend against the loop of the engine, at one shape.
fn assert_the_device_operation_is_the_host_loop(
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    rows: usize,
    cells: &[usize],
) {
    let b = CpuRefBackend::new();
    let (keys, values) = cache(rows, kv_heads, head_dim);
    let q = query(heads, head_dim);

    let want = sparse_attention(&q, &keys, &values, cells, heads, kv_heads, head_dim)
        .expect("the loop of the host");

    let q_buf = f32_buf(&b, &q);
    let k_buf = f32_buf(&b, &keys);
    let v_buf = f32_buf(&b, &values);
    let list: Vec<u32> = cells.iter().map(|cell| *cell as u32).collect();
    let mut out = b.alloc(heads * head_dim * 4).unwrap();
    b.attention_cells(
        &q_buf, &k_buf, &v_buf, &list, heads, kv_heads, head_dim, &mut out,
    )
    .expect("the operation of the backend");

    assert_eq!(
        read_f32(&b, &out),
        want,
        "{heads} heads over {kv_heads} key heads of {head_dim} values, {rows} cells"
    );
}

#[test]
fn the_operation_of_the_backend_answers_what_the_loop_of_the_host_answers() {
    assert_the_device_operation_is_the_host_loop(1, 1, 8, 4, &[0, 1, 2, 3]);
    assert_the_device_operation_is_the_host_loop(4, 2, 8, 3, &[0, 1, 2]);
    assert_the_device_operation_is_the_host_loop(16, 2, 64, 40, &(0..40).collect::<Vec<_>>());
}

/// The shape the real model has: sixteen heads over two key heads of 256
/// values, reading the cells the indexer keeps out of a longer cache.
#[test]
fn the_shape_of_the_real_model_answers_what_the_loop_answers() {
    let rows = 2100;
    let cells: Vec<usize> = (0..2048).map(|cell| (cell * 7) % rows).collect();
    assert_the_device_operation_is_the_host_loop(16, 2, 256, rows, &cells);
}

/// The list is the sequence the attention runs over and not a set, so a cell
/// named twice is read twice by the device as much as by the host.
#[test]
fn a_cell_named_twice_is_read_twice_by_both() {
    assert_the_device_operation_is_the_host_loop(1, 1, 4, 3, &[1, 0, 1]);
}

/// The loop of the host refuses a cell that is not inside the cache, and so
/// does the operation: reading past the end of a buffer is a wrong answer and
/// not a failure.
#[test]
fn both_refuse_a_cell_that_is_not_inside_the_cache() {
    let b = CpuRefBackend::new();
    let head_dim = 8;
    let (keys, values) = cache(3, 1, head_dim);
    let q = query(1, head_dim);

    assert!(sparse_attention(&q, &keys, &values, &[0, 3], 1, 1, head_dim).is_err());

    let q_buf = f32_buf(&b, &q);
    let k_buf = f32_buf(&b, &keys);
    let v_buf = f32_buf(&b, &values);
    let mut out = b.alloc(head_dim * 4).unwrap();
    assert!(b
        .attention_cells(&q_buf, &k_buf, &v_buf, &[0, 3], 1, 1, head_dim, &mut out)
        .is_err());
}
