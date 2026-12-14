//! The gathered batched product: `y[t * rows + r] = W_e[r]·x[t * cols ..]` for
//! every token `t` routed to matrix `e`.
//!
//! This is the shape a prompt has inside a mixture-of-experts layer. A gathered
//! GEMV multiplies one matrix by one vector, so a prompt of N tokens reads the
//! routed experts N times; here one warp owns one row of one matrix and
//! multiplies it by every token of that matrix's group, so the row is read once
//! per group. The summation order inside a row is the order of the lanes,
//! exactly as in the gathered GEMV, so a row of this answer and the same row of
//! a gathered GEMV have to agree to the last bit: grouping the tokens of a
//! prompt by expert must not change the logits.
//!
//! Every test here is ignored because it needs an NVIDIA GPU and the NVIDIA
//! driver:
//!
//! ```powershell
//! cargo test --release -p kernels --test cuda_gemm_gather -- --ignored --nocapture
//! ```

use kernels::{Backend, CudaBackend, KernelError};
use quant::GgmlType;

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

/// Random block bytes with the fp16 scale fields overwritten by sane values,
/// so the dot products are finite and comparable.
fn random_blocks(bytes_per_block: usize, nblocks: usize, fp16_at: &[usize], seed: u64) -> Vec<u8> {
    let mut state = seed | 1;
    let mut out = vec![0u8; bytes_per_block * nblocks];
    for b in 0..nblocks {
        let at = b * bytes_per_block;
        for byte in out[at..at + bytes_per_block].iter_mut() {
            *byte = xorshift(&mut state) as u8;
        }
        for off in fp16_at {
            out[at + off..at + off + 2].copy_from_slice(&half::f16::from_f32(0.5).to_le_bytes());
        }
    }
    out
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

/// `count` matrices of `rows × cols` weights in one buffer, one after the
/// other, and the byte offset of each.
fn matrices(
    ty: GgmlType,
    rows: usize,
    cols: usize,
    count: usize,
    fp16_at: &[usize],
    seed: u64,
) -> (Vec<u8>, Vec<u64>) {
    let row_bytes = quant::byte_len(ty.id(), cols as u64).unwrap();
    let matrix_bytes = rows * row_bytes;
    let type_size = ty.type_size();
    let w = random_blocks(type_size, count * matrix_bytes / type_size, fp16_at, seed);
    let offsets = (0..count).map(|e| (e * matrix_bytes) as u64).collect();
    (w, offsets)
}

/// One gathered GEMV per token, which is what the batched answer has to
/// reproduce bit for bit.
fn want_by_gemv_gather(
    g: &CudaBackend,
    ty: GgmlType,
    w: &[u8],
    offsets: &[u64],
    rows: usize,
    cols: usize,
    groups: &[Vec<u32>],
    batch: usize,
    x: &[f32],
) -> Vec<f32> {
    let wb = g.upload_bytes(w).unwrap();
    let mut yb = g.alloc_bytes(rows * 4).unwrap();
    let mut want = vec![0f32; batch * rows];
    for (e, group) in groups.iter().enumerate() {
        for t in group {
            let xb = g
                .upload_bytes(&f32_bytes(&x[*t as usize * cols..(*t as usize + 1) * cols]))
                .unwrap();
            g.gemv_gather(ty, &wb, &[offsets[e]], rows, cols, 1, 0, &xb, &mut yb)
                .unwrap();
            g.sync_stream().unwrap();
            let mut raw = vec![0u8; rows * 4];
            g.download_bytes(&yb, &mut raw).unwrap();
            let at = *t as usize * rows;
            want[at..at + rows].copy_from_slice(&read_f32(&raw));
        }
    }
    want
}

/// One batched launch over every group.
fn cuda_gemm_gather(
    g: &CudaBackend,
    ty: GgmlType,
    w: &[u8],
    offsets: &[u64],
    rows: usize,
    cols: usize,
    groups: &[Vec<u32>],
    batch: usize,
    x: &[f32],
) -> Vec<f32> {
    let mut starts = Vec::with_capacity(groups.len() + 1);
    let mut tokens = Vec::new();
    starts.push(0u32);
    for group in groups {
        tokens.extend_from_slice(group);
        starts.push(tokens.len() as u32);
    }
    let wb = g.upload_bytes(w).unwrap();
    let xb = g.upload_bytes(&f32_bytes(x)).unwrap();
    let mut yb = g.alloc_bytes(batch * rows * 4).unwrap();
    g.gemm_gather(
        ty,
        &wb,
        offsets,
        rows,
        cols,
        groups.len(),
        &starts,
        &tokens,
        &xb,
        &mut yb,
    )
    .unwrap();
    g.sync_stream().unwrap();
    let mut raw = vec![0u8; batch * rows * 4];
    g.download_bytes(&yb, &mut raw).unwrap();
    read_f32(&raw)
}

/// The point of the kernel: a row of the grouped answer is the gathered GEMV
/// of the same matrix and the same vector, to the last bit.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn a_grouped_row_is_bit_identical_to_the_gemv_gather_of_the_same_vector() {
    let g = CudaBackend::new().unwrap();
    let (rows, cols, batch) = (33usize, 512usize, 8usize);
    let ty = GgmlType::Q4K;
    let (w, offsets) = matrices(ty, rows, cols, 3, &[0, 2], 11);
    let x = random_f32(batch * cols, 12);
    let groups = vec![vec![0u32, 3, 7], vec![1, 4], vec![2, 5, 6]];

    let want = want_by_gemv_gather(&g, ty, &w, &offsets, rows, cols, &groups, batch, &x);
    let got = cuda_gemm_gather(&g, ty, &w, &offsets, rows, cols, &groups, batch, &x);

    assert_eq!(got.len(), batch * rows, "y holds batch * rows floats");
    for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "element {i}: the grouped kernel gave {a}, the gathered gemv gave {b}"
        );
    }
}

/// Every block type the product decodes, on matrices whose row count is not a
/// multiple of the launch width.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn every_block_type_groups_its_tokens_without_changing_a_bit() {
    let g = CudaBackend::new().unwrap();
    let (rows, cols, batch) = (33usize, 512usize, 8usize);
    let x = random_f32(batch * cols, 12);
    let groups = vec![vec![0u32, 3, 7], vec![1, 4], vec![2, 5, 6]];

    for (label, ty, fp16_at, seed) in [
        ("q4_0", GgmlType::Q4_0, &[0usize][..], 71u64),
        ("q4_1", GgmlType::Q4_1, &[0, 2][..], 72),
        ("q5_0", GgmlType::Q5_0, &[0][..], 73),
        ("q5_1", GgmlType::Q5_1, &[0, 2][..], 74),
        ("q8_0", GgmlType::Q8_0, &[0][..], 75),
        ("iq4_nl", GgmlType::Iq4Nl, &[0][..], 76),
        ("q2_k", GgmlType::Q2K, &[80, 82][..], 77),
        ("q3_k", GgmlType::Q3K, &[108][..], 78),
        ("q4_k", GgmlType::Q4K, &[0, 2][..], 79),
        ("q5_k", GgmlType::Q5K, &[0, 2][..], 80),
        ("q6_k", GgmlType::Q6K, &[208][..], 81),
        ("iq4_xs", GgmlType::Iq4Xs, &[0][..], 82),
        ("iq3_xxs", GgmlType::Iq3Xxs, &[0][..], 83),
        ("iq3_s", GgmlType::Iq3S, &[0][..], 84),
        ("f32", GgmlType::F32, &[][..], 85),
        ("f16", GgmlType::F16, &[][..], 86),
        ("bf16", GgmlType::Bf16, &[][..], 87),
    ] {
        let (w, offsets) = matrices(ty, rows, cols, 3, fp16_at, seed);
        let want = want_by_gemv_gather(&g, ty, &w, &offsets, rows, cols, &groups, batch, &x);
        let got = cuda_gemm_gather(&g, ty, &w, &offsets, rows, cols, &groups, batch, &x);
        assert_eq!(
            got.len(),
            batch * rows,
            "{label}: y holds batch * rows floats"
        );
        for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{label} element {i}: the grouped kernel gave {a}, the gathered gemv gave {b}"
            );
        }
    }
}

/// A group longer than one slice is read once per slice, and the answer is
/// still the gathered GEMV of every token. A kernel that dropped the tail, or
/// that read the wrong token of a slice, fails here.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn a_group_longer_than_one_slice_is_split_and_still_bit_identical() {
    let g = CudaBackend::new().unwrap();
    let (rows, cols) = (33usize, 512usize);
    let ty = GgmlType::Q4K;
    let (w, offsets) = matrices(ty, rows, cols, 2, &[0, 2], 91);

    for batch in [17usize, 20, 40, 45] {
        // The first matrix takes all the tokens but the last three, the second
        // takes those, so both a long group and a short one are covered.
        let first: Vec<u32> = (0..batch as u32 - 3).collect();
        let second: Vec<u32> = (batch as u32 - 3..batch as u32).collect();
        let groups = vec![first, second];
        let x = random_f32(batch * cols, 92 + batch as u64);

        let want = want_by_gemv_gather(&g, ty, &w, &offsets, rows, cols, &groups, batch, &x);
        let got = cuda_gemm_gather(&g, ty, &w, &offsets, rows, cols, &groups, batch, &x);
        for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "batch {batch} element {i}: the grouped kernel gave {a}, the gathered gemv gave {b}"
            );
        }
    }
}

/// A matrix no token is routed to is skipped: it costs one block that returns
/// at once, and it writes nothing.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn a_matrix_with_no_tokens_is_skipped() {
    let g = CudaBackend::new().unwrap();
    let (rows, cols, batch) = (33usize, 512usize, 6usize);
    let ty = GgmlType::Q4K;
    let (w, offsets) = matrices(ty, rows, cols, 4, &[0, 2], 101);
    let x = random_f32(batch * cols, 102);
    // The second and the fourth matrix have no tokens, and token 5 is routed
    // to nobody at all.
    let groups = vec![vec![0u32, 1], vec![], vec![2, 3, 4], vec![]];

    let want = want_by_gemv_gather(&g, ty, &w, &offsets, rows, cols, &groups, batch, &x);
    let got = cuda_gemm_gather(&g, ty, &w, &offsets, rows, cols, &groups, batch, &x);
    for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "element {i}: the grouped kernel gave {a}, the gathered gemv gave {b}"
        );
    }
    let at = 5 * rows;
    assert!(
        got[at..at + rows].iter().all(|v| *v == 0.0),
        "a token that no matrix claims must be left alone"
    );
}

/// A request the host cannot honour is refused before anything is launched.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn a_gemm_gather_refuses_what_it_cannot_read() {
    let g = CudaBackend::new().unwrap();
    let (rows, cols, batch) = (4usize, 256usize, 4usize);
    let ty = GgmlType::Q4K;
    let (w, offsets) = matrices(ty, rows, cols, 2, &[0, 2], 111);
    let wb = g.upload_bytes(&w).unwrap();
    let xb = g
        .upload_bytes(&f32_bytes(&random_f32(batch * cols, 112)))
        .unwrap();
    let mut yb = g.alloc_bytes(batch * rows * 4).unwrap();
    let starts = [0u32, 2, 4];
    let tokens = [0u32, 1, 2, 3];

    // A matrix that does not lie inside the buffer.
    match g.gemm_gather(
        ty,
        &wb,
        &[offsets[0], offsets[1] + 144],
        rows,
        cols,
        2,
        &starts,
        &tokens,
        &xb,
        &mut yb,
    ) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a matrix outside the buffer, got {other:?}"),
    }

    // An offset that is not a whole number of blocks. The first matrix is
    // moved by one byte, which keeps it inside the buffer, so the refusal that
    // fires is the alignment one and not the bounds one.
    match g.gemm_gather(
        ty,
        &wb,
        &[offsets[0] + 1, offsets[1]],
        rows,
        cols,
        2,
        &starts,
        &tokens,
        &xb,
        &mut yb,
    ) {
        Err(KernelError::Backend(_)) => {}
        other => panic!("expected a backend error for an unaligned offset, got {other:?}"),
    }

    // Groups that are not in order.
    match g.gemm_gather(
        ty,
        &wb,
        &offsets,
        rows,
        cols,
        2,
        &[0, 3, 2],
        &tokens,
        &xb,
        &mut yb,
    ) {
        Err(KernelError::Backend(_)) => {}
        other => panic!("expected a backend error for groups out of order, got {other:?}"),
    }

    // A group that names a token the buffers do not reach.
    match g.gemm_gather(
        ty,
        &wb,
        &offsets,
        rows,
        cols,
        2,
        &starts,
        &[0, 1, 2, 9],
        &xb,
        &mut yb,
    ) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a token outside the buffers, got {other:?}"),
    }

    // A start list that is too short.
    match g.gemm_gather(
        ty,
        &wb,
        &offsets,
        rows,
        cols,
        2,
        &[0, 2],
        &tokens,
        &xb,
        &mut yb,
    ) {
        Err(KernelError::BadSize { .. }) => {}
        other => panic!("expected BadSize for a short start list, got {other:?}"),
    }

    // A column count that is not a whole number of blocks.
    match g.gemm_gather(
        ty, &wb, &offsets, rows, 100, 2, &starts, &tokens, &xb, &mut yb,
    ) {
        Err(KernelError::Quant(_)) => {}
        other => panic!("expected a quant error for 100 columns of Q4_K, got {other:?}"),
    }
}

/// Nothing to compute is not an error, and it costs no launch.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn an_empty_gemm_gather_launches_nothing() {
    let g = CudaBackend::new().unwrap();
    let (rows, cols, batch) = (4usize, 256usize, 4usize);
    let ty = GgmlType::Q4K;
    let (w, offsets) = matrices(ty, rows, cols, 2, &[0, 2], 121);
    let wb = g.upload_bytes(&w).unwrap();
    let xb = g
        .upload_bytes(&f32_bytes(&random_f32(batch * cols, 122)))
        .unwrap();
    let mut yb = g.alloc_bytes(batch * rows * 4).unwrap();

    let before = g.stats().map(|s| s.launches).unwrap_or(0);
    g.gemm_gather(ty, &wb, &offsets, rows, cols, 0, &[0], &[], &xb, &mut yb)
        .unwrap();
    g.gemm_gather(
        ty,
        &wb,
        &offsets,
        0,
        cols,
        2,
        &[0, 2, 4],
        &[0, 1, 2, 3],
        &xb,
        &mut yb,
    )
    .unwrap();
    g.gemm_gather(
        ty,
        &wb,
        &offsets,
        rows,
        0,
        2,
        &[0, 2, 4],
        &[0, 1, 2, 3],
        &xb,
        &mut yb,
    )
    .unwrap();
    g.gemm_gather(
        ty,
        &wb,
        &offsets,
        rows,
        cols,
        2,
        &[0, 0, 0],
        &[],
        &xb,
        &mut yb,
    )
    .unwrap();
    g.sync_stream().unwrap();
    let after = g.stats().map(|s| s.launches).unwrap_or(0);

    assert_eq!(after, before, "an empty request launched a kernel");
}

/// The pairs form on the card: a pair reads the row of the activation it is
/// given and writes the row of the answer it is given, so a row of the answer
/// is the gathered GEMV of the matrix of its pair and the vector of its pair,
/// to the last bit, and no copy of the activation stands between them.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn a_pair_reads_one_row_and_writes_another_to_the_last_bit() {
    let g = CudaBackend::new().unwrap();
    let (rows, cols, batch) = (33usize, 512usize, 4usize);
    let ty = GgmlType::Q4K;
    let (w, offsets) = matrices(ty, rows, cols, 3, &[0, 2], 41);

    let mut state = 42u64;
    let x: Vec<f32> = (0..batch * cols)
        .map(|_| (xorshift(&mut state) >> 40) as f32 / ((1u64 << 24) as f32) - 0.5)
        .collect();

    // Four pairs over three matrices. Pair 0 reads token 0 and writes row 0,
    // pair 1 reads token 0 and writes row 1, pair 2 reads token 2 and writes
    // row 2, pair 3 reads token 1 and writes row 3. Matrix 0 owns pairs 0 and
    // 2, matrix 1 owns pair 1 and matrix 2 owns pair 3.
    let matrix_of = [0usize, 1, 0, 2];
    let x_row = [0u32, 0, 2, 1];
    let y_row = [0u32, 1, 2, 3];
    let order = [0usize, 2, 1, 3];
    let starts = [0u32, 2, 3, 4];
    let x_rows: Vec<u32> = order.iter().map(|p| x_row[*p]).collect();
    let y_rows: Vec<u32> = order.iter().map(|p| y_row[*p]).collect();

    let wb = g.upload_bytes(&w).unwrap();
    let xb = g.upload_bytes(&f32_bytes(&x)).unwrap();
    let mut yb = g.alloc_bytes(4 * rows * 4).unwrap();
    g.gemm_gather_pairs(
        ty, &wb, &offsets, rows, cols, 3, &starts, &x_rows, &y_rows, &xb, &mut yb,
    )
    .unwrap();
    g.sync_stream().unwrap();
    let mut raw = vec![0u8; 4 * rows * 4];
    g.download_bytes(&yb, &mut raw).unwrap();
    let got = read_f32(&raw);

    for p in 0..4 {
        let xr = x_row[p] as usize;
        let yr = y_row[p] as usize;
        let row = g
            .upload_bytes(&f32_bytes(&x[xr * cols..(xr + 1) * cols]))
            .unwrap();
        let mut alone = g.alloc_bytes(rows * 4).unwrap();
        g.gemv_gather(
            ty,
            &wb,
            &[offsets[matrix_of[p]]],
            rows,
            cols,
            1,
            0,
            &row,
            &mut alone,
        )
        .unwrap();
        g.sync_stream().unwrap();
        let mut raw = vec![0u8; rows * 4];
        g.download_bytes(&alone, &mut raw).unwrap();
        let want = read_f32(&raw);
        for r in 0..rows {
            assert_eq!(
                got[yr * rows + r].to_bits(),
                want[r].to_bits(),
                "pair {p} row {r}: the window gave {}, the gathered gemv gave {}",
                got[yr * rows + r],
                want[r]
            );
        }
    }
}
