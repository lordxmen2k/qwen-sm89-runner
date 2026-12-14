//! The attention over a list of cells on the CUDA backend.
//!
//! Every test runs the same inputs through the device and through the CPU
//! reference and compares the two, so a test that passes says the device does
//! what the host does. The CPU reference is the oracle: it is the
//! implementation the trait documents.
//!
//! The tests need an NVIDIA GPU and the NVIDIA driver, so they are ignored by
//! default and run with `cargo test -p kernels -- --ignored`.

use kernels::{Backend, CpuBuf, CpuRefBackend, CudaBackend, KernelError};

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn read_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn xorshift(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn random_f32(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed | 1;
    (0..n)
        .map(|_| {
            let u = (xorshift(&mut state) >> 40) as f32 / ((1u64 << 24) as f32);
            u - 0.5
        })
        .collect()
}

fn cpu_f32(b: &CpuRefBackend, v: &[f32]) -> CpuBuf {
    let mut buf = b.alloc(v.len() * 4).unwrap();
    b.upload(&mut buf, &f32_bytes(v)).unwrap();
    buf
}

fn cpu_read(b: &CpuRefBackend, buf: &CpuBuf) -> Vec<f32> {
    let mut out = vec![0u8; buf.len()];
    b.download(buf, &mut out).unwrap();
    read_f32(&out)
}

fn cuda_read(g: &CudaBackend, buf: &kernels::CudaBuf) -> Vec<f32> {
    g.sync_stream().unwrap();
    let mut out = vec![0u8; buf.len()];
    g.download_bytes(buf, &mut out).unwrap();
    read_f32(&out)
}

fn assert_close(label: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        let tol = 1e-3 * w.abs().max(1.0);
        assert!(
            (g - w).abs() <= tol,
            "{label}[{i}]: got {g}, want {w}, tol {tol}"
        );
    }
}

/// A refusal is a refusal: the device must not read past the end of an
/// allocation, and it must refuse the shapes the host reference refuses.
fn refuses(label: &str, result: Result<(), KernelError>) {
    match result {
        Err(KernelError::BadSize { .. }) | Err(KernelError::Backend(_)) => {}
        other => panic!("{label}: expected a refusal, got {other:?}"),
    }
}

/// One case on both backends: the answer of the device against the answer of
/// the reference.
fn both(
    label: &str,
    q: &[f32],
    keys: &[f32],
    values: &[f32],
    cells: &[u32],
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> (Vec<f32>, Vec<f32>) {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();

    let cq = cpu_f32(&c, q);
    let ck = cpu_f32(&c, keys);
    let cv = cpu_f32(&c, values);
    let mut want = c.alloc(q_heads * head_dim * 4).unwrap();
    c.attention_cells(&cq, &ck, &cv, cells, q_heads, kv_heads, head_dim, &mut want)
        .unwrap();

    let mut gq = g.alloc(q.len() * 4).unwrap();
    g.upload(&mut gq, &f32_bytes(q)).unwrap();
    let mut gk = g.alloc(keys.len() * 4).unwrap();
    g.upload(&mut gk, &f32_bytes(keys)).unwrap();
    let mut gv = g.alloc(values.len() * 4).unwrap();
    g.upload(&mut gv, &f32_bytes(values)).unwrap();
    let mut got = g.alloc(q_heads * head_dim * 4).unwrap();
    g.attention_cells(&gq, &gk, &gv, cells, q_heads, kv_heads, head_dim, &mut got)
        .unwrap();

    let got = cuda_read(&g, &got);
    let want = cpu_read(&c, &want);
    assert_close(label, &got, &want);
    (got, want)
}

/// The shape the real model has, with the number of cells the indexer keeps.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn the_shape_of_the_real_model_matches_the_cpu_reference() {
    let q_heads = 16;
    let kv_heads = 2;
    let head_dim = 256;
    let rows = 2100;
    let q = random_f32(q_heads * head_dim, 7);
    let keys = random_f32(rows * kv_heads * head_dim, 11);
    let values = random_f32(rows * kv_heads * head_dim, 13);
    let cells: Vec<u32> = (0..2048).map(|cell| (cell * 7 % rows) as u32).collect();
    both(
        "the shape of the real model",
        &q,
        &keys,
        &values,
        &cells,
        q_heads,
        kv_heads,
        head_dim,
    );
}

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn one_head_matches_the_cpu_reference() {
    let head_dim = 8;
    let rows = 4;
    let q = random_f32(head_dim, 3);
    let keys = random_f32(rows * head_dim, 5);
    let values = random_f32(rows * head_dim, 17);
    both(
        "one head",
        &q,
        &keys,
        &values,
        &[0, 1, 2, 3],
        1,
        1,
        head_dim,
    );
}

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn every_head_reads_its_own_key_head() {
    let q_heads = 4;
    let kv_heads = 2;
    let head_dim = 32;
    let rows = 6;
    let q = random_f32(q_heads * head_dim, 23);
    let keys = random_f32(rows * kv_heads * head_dim, 29);
    let values = random_f32(rows * kv_heads * head_dim, 31);
    both(
        "four heads over two key heads",
        &q,
        &keys,
        &values,
        &[5, 0, 3],
        q_heads,
        kv_heads,
        head_dim,
    );
}

/// The list is the sequence and not a set: a cell named twice is read twice,
/// on the device as much as on the host.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn a_cell_named_twice_is_read_twice() {
    let head_dim = 16;
    let rows = 3;
    let q = random_f32(head_dim, 37);
    let keys = random_f32(rows * head_dim, 41);
    let values = random_f32(rows * head_dim, 43);
    both(
        "a repeated cell",
        &q,
        &keys,
        &values,
        &[1, 0, 1],
        1,
        1,
        head_dim,
    );
}

/// A list that keeps no cell has no weights to divide by, and the answer of a
/// head that reads nothing is nothing.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn no_kept_cell_leaves_the_answer_at_zero() {
    let head_dim = 8;
    let q = random_f32(head_dim, 47);
    let keys = random_f32(3 * head_dim, 53);
    let values = random_f32(3 * head_dim, 59);
    let (got, _) = both("no cell", &q, &keys, &values, &[], 1, 1, head_dim);
    assert_eq!(got, vec![0.0f32; head_dim]);
}

/// A list longer than a block can hold in shared memory is still answered:
/// the scores live in scratch, so nothing caps the length of the list.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn a_list_longer_than_shared_memory_can_hold_is_answered() {
    let q_heads = 2;
    let kv_heads = 1;
    let head_dim = 16;
    let rows = 20_000;
    let q = random_f32(q_heads * head_dim, 61);
    let keys = random_f32(rows * kv_heads * head_dim, 67);
    let values = random_f32(rows * kv_heads * head_dim, 71);
    let cells: Vec<u32> = (0..16_384).map(|cell| (cell * 3 % rows) as u32).collect();
    both(
        "a list of 16384 cells",
        &q,
        &keys,
        &values,
        &cells,
        q_heads,
        kv_heads,
        head_dim,
    );
}

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn a_cell_outside_the_cache_is_refused() {
    let g = CudaBackend::new().unwrap();
    let head_dim = 8;
    let mut q = g.alloc(head_dim * 4).unwrap();
    g.upload(&mut q, &f32_bytes(&random_f32(head_dim, 73)))
        .unwrap();
    let mut k = g.alloc(3 * head_dim * 4).unwrap();
    g.upload(&mut k, &f32_bytes(&random_f32(3 * head_dim, 79)))
        .unwrap();
    let mut v = g.alloc(3 * head_dim * 4).unwrap();
    g.upload(&mut v, &f32_bytes(&random_f32(3 * head_dim, 83)))
        .unwrap();
    let mut out = g.alloc(head_dim * 4).unwrap();
    refuses(
        "a cell past the cache",
        g.attention_cells(&q, &k, &v, &[0, 3], 1, 1, head_dim, &mut out),
    );
}

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn a_shape_that_does_not_add_up_is_refused() {
    let g = CudaBackend::new().unwrap();
    let head_dim = 8;
    let q_heads = 2;
    let kv_heads = 2;
    let mut q = g.alloc(q_heads * head_dim * 4).unwrap();
    g.upload(&mut q, &f32_bytes(&random_f32(q_heads * head_dim, 89)))
        .unwrap();
    let mut k = g.alloc(4 * kv_heads * head_dim * 4).unwrap();
    g.upload(&mut k, &f32_bytes(&random_f32(4 * kv_heads * head_dim, 97)))
        .unwrap();
    let mut v = g.alloc(4 * kv_heads * head_dim * 4).unwrap();
    g.upload(
        &mut v,
        &f32_bytes(&random_f32(4 * kv_heads * head_dim, 101)),
    )
    .unwrap();
    let mut out = g.alloc(q_heads * head_dim * 4).unwrap();

    assert!(g
        .attention_cells(&q, &k, &v, &[0], q_heads, kv_heads, head_dim, &mut out)
        .is_ok());

    // More heads than the key heads can serve.
    let mut five = g.alloc(5 * head_dim * 4).unwrap();
    g.upload(&mut five, &f32_bytes(&random_f32(5 * head_dim, 103)))
        .unwrap();
    let mut five_out = g.alloc(5 * head_dim * 4).unwrap();
    refuses(
        "five heads over two key heads",
        g.attention_cells(&q, &k, &v, &[0], 5, kv_heads, head_dim, &mut five_out),
    );
    // A width of nothing.
    refuses(
        "a width of nothing",
        g.attention_cells(&q, &k, &v, &[0], q_heads, kv_heads, 0, &mut out),
    );
    // An answer buffer that cannot hold the answer.
    let mut small_out = g.alloc(head_dim * 4).unwrap();
    refuses(
        "an answer buffer of one head",
        g.attention_cells(
            &q,
            &k,
            &v,
            &[0],
            q_heads,
            kv_heads,
            head_dim,
            &mut small_out,
        ),
    );
    // A key cache that is not a whole number of rows.
    let mut short_k = g.alloc((4 * kv_heads * head_dim - 1) * 4).unwrap();
    g.upload(
        &mut short_k,
        &f32_bytes(&random_f32(4 * kv_heads * head_dim - 1, 107)),
    )
    .unwrap();
    refuses(
        "a key cache of a partial row",
        g.attention_cells(
            &q,
            &short_k,
            &v,
            &[0],
            q_heads,
            kv_heads,
            head_dim,
            &mut out,
        ),
    );
}

/// A caller that records an attention asks for the scratch first, and the
/// scratch it asked for is the scratch the attention uses.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn the_scratch_can_be_asked_for_before_the_attention_runs() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let q_heads = 2;
    let kv_heads = 1;
    let head_dim = 16;
    let rows = 64;
    let q = random_f32(q_heads * head_dim, 109);
    let keys = random_f32(rows * kv_heads * head_dim, 113);
    let values = random_f32(rows * kv_heads * head_dim, 127);
    let cells: Vec<u32> = (0..48).collect();

    g.reserve_attention_cells(4096, q_heads).unwrap();

    let mut gq = g.alloc(q.len() * 4).unwrap();
    g.upload(&mut gq, &f32_bytes(&q)).unwrap();
    let mut gk = g.alloc(keys.len() * 4).unwrap();
    g.upload(&mut gk, &f32_bytes(&keys)).unwrap();
    let mut gv = g.alloc(values.len() * 4).unwrap();
    g.upload(&mut gv, &f32_bytes(&values)).unwrap();
    let mut got = g.alloc(q_heads * head_dim * 4).unwrap();
    // Everything the attention reads and writes exists, so the bytes the
    // device holds before the call are the bytes it has to hold after it.
    let before = g.device_bytes();
    g.attention_cells(&gq, &gk, &gv, &cells, q_heads, kv_heads, head_dim, &mut got)
        .unwrap();

    // A list shorter than the scratch that was asked for does not allocate
    // again, so the device holds exactly the bytes it held before the call.
    assert_eq!(
        g.device_bytes(),
        before,
        "an attention that fits its scratch allocated anyway"
    );

    let cq = cpu_f32(&c, &q);
    let ck = cpu_f32(&c, &keys);
    let cv = cpu_f32(&c, &values);
    let mut want = c.alloc(q_heads * head_dim * 4).unwrap();
    c.attention_cells(
        &cq, &ck, &cv, &cells, q_heads, kv_heads, head_dim, &mut want,
    )
    .unwrap();
    assert_close(
        "an attention on reserved scratch",
        &cuda_read(&g, &got),
        &cpu_read(&c, &want),
    );
}

/// A window of tokens is one launch, and every token of it is the answer that
/// token gets on its own, to the last bit.
///
/// The lists differ in length, one of them is empty and one of them names a
/// cell twice, so no token can borrow the answer of another and a list that
/// keeps nothing is answered with nothing.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn a_window_of_tokens_answers_what_each_token_answers_on_its_own() {
    let g = CudaBackend::new().unwrap();
    let c = CpuRefBackend::new();
    let (q_heads, kv_heads, head_dim) = (4usize, 2usize, 32usize);
    let rows = 40usize;
    let tokens = 7usize;
    let row = q_heads * head_dim;
    let q = random_f32(tokens * row, 211);
    let keys = random_f32(rows * kv_heads * head_dim, 223);
    let values = random_f32(rows * kv_heads * head_dim, 227);

    let lists: Vec<Vec<u32>> = vec![
        vec![],
        vec![3],
        vec![1, 1, 7],
        vec![
            0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 38,
        ],
        vec![39],
        vec![5, 6],
        vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    ];
    assert_eq!(
        lists.len(),
        tokens,
        "the lists are the tokens of the window"
    );
    let mut cells: Vec<u32> = Vec::new();
    let mut offsets: Vec<u32> = vec![0];
    for list in &lists {
        cells.extend_from_slice(list);
        offsets.push(cells.len() as u32);
    }

    let cq = cpu_f32(&c, &q);
    let ck = cpu_f32(&c, &keys);
    let cv = cpu_f32(&c, &values);
    let mut want = c.alloc(tokens * row * 4).unwrap();
    c.attention_cells_rows(
        &cq, &ck, &cv, &cells, &offsets, q_heads, kv_heads, head_dim, &mut want,
    )
    .unwrap();

    let mut gq = g.alloc(q.len() * 4).unwrap();
    g.upload(&mut gq, &f32_bytes(&q)).unwrap();
    let mut gk = g.alloc(keys.len() * 4).unwrap();
    g.upload(&mut gk, &f32_bytes(&keys)).unwrap();
    let mut gv = g.alloc(values.len() * 4).unwrap();
    g.upload(&mut gv, &f32_bytes(&values)).unwrap();
    let mut got = g.alloc(tokens * row * 4).unwrap();
    g.attention_cells_rows(
        &gq, &gk, &gv, &cells, &offsets, q_heads, kv_heads, head_dim, &mut got,
    )
    .unwrap();
    let whole = cuda_read(&g, &got);
    assert_close("a window of tokens", &whole, &cpu_read(&c, &want));

    for token in 0..tokens {
        let mut one_q = g.alloc(row * 4).unwrap();
        g.upload(&mut one_q, &f32_bytes(&q[token * row..(token + 1) * row]))
            .unwrap();
        let mut one = g.alloc(row * 4).unwrap();
        g.attention_cells(
            &one_q,
            &gk,
            &gv,
            &lists[token],
            q_heads,
            kv_heads,
            head_dim,
            &mut one,
        )
        .unwrap();
        assert_eq!(
            &whole[token * row..(token + 1) * row],
            &cuda_read(&g, &one)[..],
            "token {token} of the window is not that token on its own"
        );
    }
}

/// The scores of the cells of one token live in the shared memory of the block
/// of that token, so a list that does not fit is refused rather than read out
/// of bounds, and the caller answers the window a token at a time instead.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn a_list_too_long_for_the_shared_memory_of_a_block_is_refused() {
    let g = CudaBackend::new().unwrap();
    let (q_heads, kv_heads, head_dim) = (1usize, 1usize, 8usize);
    let rows = 16_384usize;
    let q = random_f32(q_heads * head_dim, 307);
    let keys = random_f32(rows * kv_heads * head_dim, 311);
    let values = random_f32(rows * kv_heads * head_dim, 313);

    let mut gq = g.alloc(q.len() * 4).unwrap();
    g.upload(&mut gq, &f32_bytes(&q)).unwrap();
    let mut gk = g.alloc(keys.len() * 4).unwrap();
    g.upload(&mut gk, &f32_bytes(&keys)).unwrap();
    let mut gv = g.alloc(values.len() * 4).unwrap();
    g.upload(&mut gv, &f32_bytes(&values)).unwrap();
    let mut got = g.alloc(q_heads * head_dim * 4).unwrap();

    // The scores of 12288 cells are 49152 bytes, which is the most a block may
    // ask for without an opt-in, so a list of that length is answered.
    let fits: Vec<u32> = (0..12_288u32).collect();
    assert!(g
        .attention_cells_rows(
            &gq,
            &gk,
            &gv,
            &fits,
            &[0, 12_288],
            q_heads,
            kv_heads,
            head_dim,
            &mut got,
        )
        .is_ok());

    // One cell more needs more than a block may ask for.
    let too_long: Vec<u32> = (0..12_289u32).collect();
    refuses(
        "a list of 12289 cells",
        g.attention_cells_rows(
            &gq,
            &gk,
            &gv,
            &too_long,
            &[0, 12_289],
            q_heads,
            kv_heads,
            head_dim,
            &mut got,
        ),
    );
}

/// The offsets are the shape of the window, so a window whose offsets do not
/// describe the cells it was given is refused before anything is launched.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn offsets_that_do_not_describe_the_window_are_refused() {
    let g = CudaBackend::new().unwrap();
    let (q_heads, kv_heads, head_dim) = (2usize, 1usize, 16usize);
    let rows = 8usize;
    let row = q_heads * head_dim;
    let q = random_f32(2 * row, 401);
    let keys = random_f32(rows * kv_heads * head_dim, 409);
    let values = random_f32(rows * kv_heads * head_dim, 419);

    let mut gq = g.alloc(q.len() * 4).unwrap();
    g.upload(&mut gq, &f32_bytes(&q)).unwrap();
    let mut gk = g.alloc(keys.len() * 4).unwrap();
    g.upload(&mut gk, &f32_bytes(&keys)).unwrap();
    let mut gv = g.alloc(values.len() * 4).unwrap();
    g.upload(&mut gv, &f32_bytes(&values)).unwrap();
    let mut got = g.alloc(2 * row * 4).unwrap();
    let cells = [0u32, 1, 2, 3];

    // The window this describes is the window that is answered.
    assert!(g
        .attention_cells_rows(
            &gq,
            &gk,
            &gv,
            &cells,
            &[0, 2, 4],
            q_heads,
            kv_heads,
            head_dim,
            &mut got,
        )
        .is_ok());

    // A window whose first token does not start at the start of the list.
    refuses(
        "offsets that do not start at nothing",
        g.attention_cells_rows(
            &gq,
            &gk,
            &gv,
            &cells,
            &[1, 2, 4],
            q_heads,
            kv_heads,
            head_dim,
            &mut got,
        ),
    );
    // A window that ends before the list does.
    refuses(
        "offsets that end before the list",
        g.attention_cells_rows(
            &gq,
            &gk,
            &gv,
            &cells,
            &[0, 2, 3],
            q_heads,
            kv_heads,
            head_dim,
            &mut got,
        ),
    );
    // A window whose second token starts before its first.
    refuses(
        "offsets that go down",
        g.attention_cells_rows(
            &gq,
            &gk,
            &gv,
            &cells,
            &[0, 3, 2, 4],
            q_heads,
            kv_heads,
            head_dim,
            &mut got,
        ),
    );
    // A cell that is not inside the cache.
    refuses(
        "a cell past the cache",
        g.attention_cells_rows(
            &gq,
            &gk,
            &gv,
            &[0, 1, 2, 9],
            &[0, 2, 4],
            q_heads,
            kv_heads,
            head_dim,
            &mut got,
        ),
    );
    // A width of nothing.
    refuses(
        "a width of nothing",
        g.attention_cells_rows(
            &gq,
            &gk,
            &gv,
            &cells,
            &[0, 2, 4],
            q_heads,
            kv_heads,
            0,
            &mut got,
        ),
    );
    // More heads than the key heads can serve.
    let mut five = g.alloc(5 * head_dim * 4).unwrap();
    g.upload(&mut five, &f32_bytes(&random_f32(5 * head_dim, 431)))
        .unwrap();
    let mut five_out = g.alloc(2 * 5 * head_dim * 4).unwrap();
    refuses(
        "five heads over one key head",
        g.attention_cells_rows(
            &five,
            &gk,
            &gv,
            &cells,
            &[0, 2, 4],
            5,
            kv_heads,
            head_dim,
            &mut five_out,
        ),
    );
    // An answer buffer that cannot hold the answer of the window.
    let mut small_out = g.alloc(row * 4).unwrap();
    refuses(
        "an answer buffer of one token",
        g.attention_cells_rows(
            &gq,
            &gk,
            &gv,
            &cells,
            &[0, 2, 4],
            q_heads,
            kv_heads,
            head_dim,
            &mut small_out,
        ),
    );
}

/// The same cells answer the same thing every time.
///
/// The kernel takes the largest score over every cell and then writes the
/// exponential of a score in place, so a thread that has finished reading can
/// write a score another thread has not read yet, and that thread takes the
/// largest of a list that already holds exponentials. A barrier between the two
/// is what makes the answer of a head independent of the order the threads ran
/// in. Without it a list of 128 cells answered the same thing on 39 runs out of
/// 39 and a list of 129 answered differently on 39 out of 39, which made every
/// prompt longer than 128 cells unrepeatable.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn the_same_cells_answer_the_same_thing_every_time() {
    let g = CudaBackend::new().unwrap();
    let q_heads = 16;
    let kv_heads = 4;
    let head_dim = 64;
    let rows = 1024;
    let q = random_f32(q_heads * head_dim, 7);
    let keys = random_f32(rows * kv_heads * head_dim, 11);
    let values = random_f32(rows * kv_heads * head_dim, 13);

    let mut gq = g.alloc(q.len() * 4).unwrap();
    g.upload(&mut gq, &f32_bytes(&q)).unwrap();
    let mut gk = g.alloc(keys.len() * 4).unwrap();
    g.upload(&mut gk, &f32_bytes(&keys)).unwrap();
    let mut gv = g.alloc(values.len() * 4).unwrap();
    g.upload(&mut gv, &f32_bytes(&values)).unwrap();
    let mut got = g.alloc(q_heads * head_dim * 4).unwrap();
    // The scratch is asked for at its largest, so that no allocation of a
    // scratch is part of what this measures.
    g.reserve_attention_cells(rows, q_heads).unwrap();

    for n_cells in [1usize, 64, 128, 129, 130, 200, 256, 257, 512, 700] {
        let cells: Vec<u32> = (0..n_cells as u32).collect();
        g.attention_cells(&gq, &gk, &gv, &cells, q_heads, kv_heads, head_dim, &mut got)
            .unwrap();
        let first = cuda_read(&g, &got);
        for run in 1..40 {
            g.attention_cells(&gq, &gk, &gv, &cells, q_heads, kv_heads, head_dim, &mut got)
                .unwrap();
            let again = cuda_read(&g, &got);
            assert_eq!(
                again, first,
                "{n_cells} cells: run {run} answered differently from the first"
            );
        }
    }
}
