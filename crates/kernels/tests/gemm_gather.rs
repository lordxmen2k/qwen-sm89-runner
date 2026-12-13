//! The gathered batched product on the CPU reference: `y[t * rows + r] =
//! W_e[r]·x[t * cols ..]` for every token `t` routed to matrix `e`.
//!
//! The reference dequantizes a row once and dots it with every token of its
//! group, in the order the plain reference dots it, so a row of this answer is
//! the same sum as the gathered GEMV of the same matrix and the same vector --
//! bit for bit, not to a tolerance.

use kernels::{Backend, CpuBuf, CpuRefBackend, KernelError};
use quant::GgmlType;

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

fn matrices(
    ty: GgmlType,
    rows: usize,
    cols: usize,
    count: usize,
    seed: u64,
) -> (Vec<u8>, Vec<u64>) {
    let row_bytes = quant::byte_len(ty.id(), cols as u64).unwrap();
    let matrix_bytes = rows * row_bytes;
    let type_size = ty.type_size();
    let w = random_blocks(type_size, count * matrix_bytes / type_size, &[0, 2], seed);
    let offsets = (0..count).map(|e| (e * matrix_bytes) as u64).collect();
    (w, offsets)
}

#[test]
fn the_pairs_form_reads_one_row_of_the_activation_and_writes_another() {
    let b = CpuRefBackend::new();
    let (rows, cols, batch) = (5usize, 256usize, 4usize);
    let ty = GgmlType::Q4K;
    let (w, offsets) = matrices(ty, rows, cols, 3, 21);
    let x = random_f32(batch * cols, 22);

    // Four pairs. Pair 0 reads token 0 and writes row 0, pair 1 reads token 0
    // and writes row 1, pair 2 reads token 2 and writes row 2 and pair 3 reads
    // token 1 and writes row 3. Matrix 0 owns pairs 0 and 2, matrix 1 owns
    // pair 1 and matrix 2 owns pair 3.
    let matrix_of = [0usize, 1, 0, 2];
    let x_row = [0u32, 0, 2, 1];
    let y_row = [0u32, 1, 2, 3];
    let order = [0usize, 2, 1, 3];
    let starts = vec![0u32, 2, 3, 4];
    let x_rows: Vec<u32> = order.iter().map(|p| x_row[*p]).collect();
    let y_rows: Vec<u32> = order.iter().map(|p| y_row[*p]).collect();

    let mut wb = b.alloc(w.len()).unwrap();
    b.upload(&mut wb, &w).unwrap();
    let xb = f32_buf(&b, &x);
    let mut yb = b.alloc(4 * rows * 4).unwrap();
    b.gemm_gather_pairs(
        ty, &wb, &offsets, rows, cols, 3, &starts, &x_rows, &y_rows, &xb, &mut yb,
    )
    .unwrap();
    let got = read_f32(&b, &yb);

    // One gathered GEMV per pair, which is what the grouped answer has to be.
    let mut want = vec![0f32; 4 * rows];
    let mut one = b.alloc(rows * 4).unwrap();
    for p in 0..4 {
        let xr = x_row[p] as usize;
        let yr = y_row[p] as usize;
        let xb = f32_buf(&b, &x[xr * cols..(xr + 1) * cols]);
        b.gemv_gather(
            ty,
            &wb,
            &[offsets[matrix_of[p]]],
            rows,
            cols,
            1,
            0,
            &xb,
            &mut one,
        )
        .unwrap();
        want[yr * rows..(yr + 1) * rows].copy_from_slice(&read_f32(&b, &one));
    }

    assert_eq!(got.len(), want.len(), "y holds four rows of rows floats");
    for (i, (a, c)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            c.to_bits(),
            "element {i}: the pairs answer gave {a}, the gathered gemv gave {c}"
        );
    }
}

#[test]
fn the_pairs_form_refuses_a_row_that_is_not_there() {
    let b = CpuRefBackend::new();
    let (rows, cols) = (5usize, 256usize);
    let ty = GgmlType::Q4K;
    let (w, offsets) = matrices(ty, rows, cols, 1, 31);
    let mut wb = b.alloc(w.len()).unwrap();
    b.upload(&mut wb, &w).unwrap();
    let xb = f32_buf(&b, &random_f32(2 * cols, 32));
    let mut yb = b.alloc(2 * rows * 4).unwrap();

    // The activation holds two rows and the pair asks for the third.
    match b.gemm_gather_pairs(
        ty,
        &wb,
        &offsets,
        rows,
        cols,
        1,
        &[0, 1],
        &[2],
        &[0],
        &xb,
        &mut yb,
    ) {
        Err(KernelError::BadSize {
            name: "gemm_gather x",
            ..
        }) => {}
        other => panic!("expected BadSize for an activation row that is not there, got {other:?}"),
    }
    // The answer holds two rows and the pair writes the third.
    match b.gemm_gather_pairs(
        ty,
        &wb,
        &offsets,
        rows,
        cols,
        1,
        &[0, 1],
        &[0],
        &[2],
        &xb,
        &mut yb,
    ) {
        Err(KernelError::BadSize {
            name: "gemm_gather y",
            ..
        }) => {}
        other => panic!("expected BadSize for an answer row that is not there, got {other:?}"),
    }
}

#[test]
fn the_reference_gemm_gather_is_the_gemv_gather_of_every_token_bit_for_bit() {
    let b = CpuRefBackend::new();
    let (rows, cols, batch) = (5usize, 256usize, 6usize);
    let ty = GgmlType::Q4K;
    let (w, offsets) = matrices(ty, rows, cols, 3, 11);
    let x = random_f32(batch * cols, 12);
    let groups = vec![vec![0u32, 3], vec![], vec![1, 2, 4, 5]];

    let mut wb = b.alloc(w.len()).unwrap();
    b.upload(&mut wb, &w).unwrap();
    let xb = f32_buf(&b, &x);
    let mut yb = b.alloc(batch * rows * 4).unwrap();

    let mut starts = Vec::new();
    let mut tokens = Vec::new();
    starts.push(0u32);
    for group in &groups {
        tokens.extend_from_slice(group);
        starts.push(tokens.len() as u32);
    }
    b.gemm_gather(
        ty,
        &wb,
        &offsets,
        rows,
        cols,
        groups.len(),
        &starts,
        &tokens,
        &xb,
        &mut yb,
    )
    .unwrap();
    let got = read_f32(&b, &yb);

    // One gathered GEMV per token, which is what the grouped answer has to be.
    let mut want = vec![0f32; batch * rows];
    let mut one = b.alloc(rows * 4).unwrap();
    for (e, group) in groups.iter().enumerate() {
        for t in group {
            let t = *t as usize;
            let xb = f32_buf(&b, &x[t * cols..(t + 1) * cols]);
            b.gemv_gather(ty, &wb, &[offsets[e]], rows, cols, 1, 0, &xb, &mut one)
                .unwrap();
            want[t * rows..(t + 1) * rows].copy_from_slice(&read_f32(&b, &one));
        }
    }

    assert_eq!(got.len(), want.len(), "y holds batch * rows floats");
    for (i, (a, c)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            c.to_bits(),
            "element {i}: the grouped answer gave {a}, the gathered gemv gave {c}"
        );
    }
}

#[test]
fn the_reference_gemm_gather_refuses_what_it_cannot_read() {
    let b = CpuRefBackend::new();
    let (rows, cols, batch) = (4usize, 256usize, 4usize);
    let ty = GgmlType::Q4K;
    let (w, offsets) = matrices(ty, rows, cols, 2, 21);
    let mut wb = b.alloc(w.len()).unwrap();
    b.upload(&mut wb, &w).unwrap();
    let xb = f32_buf(&b, &random_f32(batch * cols, 22));
    let mut yb = b.alloc(batch * rows * 4).unwrap();
    let starts = [0u32, 2, 4];
    let tokens = [0u32, 1, 2, 3];

    // A matrix that does not lie inside the buffer.
    match b.gemm_gather(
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

    // An offset that is not a whole number of blocks.
    match b.gemm_gather(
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
    match b.gemm_gather(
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
    match b.gemm_gather(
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
    match b.gemm_gather(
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
    match b.gemm_gather(
        ty, &wb, &offsets, rows, 100, 2, &starts, &tokens, &xb, &mut yb,
    ) {
        Err(KernelError::Quant(_)) => {}
        other => panic!("expected a quant error for 100 columns of Q4_K, got {other:?}"),
    }
}

/// Nothing to compute is not an error, and nothing is written.
#[test]
fn an_empty_reference_gemm_gather_writes_nothing() {
    let b = CpuRefBackend::new();
    let (rows, cols, batch) = (4usize, 256usize, 4usize);
    let ty = GgmlType::Q4K;
    let (w, offsets) = matrices(ty, rows, cols, 2, 31);
    let mut wb = b.alloc(w.len()).unwrap();
    b.upload(&mut wb, &w).unwrap();
    let xb = f32_buf(&b, &random_f32(batch * cols, 32));
    let mut yb = b.alloc(batch * rows * 4).unwrap();

    b.gemm_gather(ty, &wb, &offsets, rows, cols, 0, &[0], &[], &xb, &mut yb)
        .unwrap();
    b.gemm_gather(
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
    b.gemm_gather(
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
    b.gemm_gather(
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

    assert!(
        read_f32(&b, &yb).iter().all(|v| *v == 0.0),
        "an empty request wrote into the answer"
    );
}
