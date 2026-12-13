//! The operations a qwen4exp block needs that no other architecture asked
//! for.
//!
//! Every assertion is against a value computed by hand from the definition of
//! the operation, so a test that passes says the operation does what its
//! documentation says and not that it agrees with itself.

use kernels::{Backend, CpuBuf, CpuRefBackend, RopeParams};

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

fn close(got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "length: {got:?} vs {want:?}");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(
            (g - w).abs() < 1e-5,
            "element {i}: got {g}, want {w} (all: {got:?})"
        );
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// A hyper-connection normalises every stream on its own and scales it with
/// its own weights, so a stream that is large and a stream that is small come
/// out of it with the same root mean square.
#[test]
fn a_grouped_rmsnorm_normalises_every_group_on_its_own() {
    let b = CpuRefBackend::new();
    // Two groups of three: the first is ten times the second.
    let x = f32_buf(&b, &[10.0, 20.0, 30.0, 1.0, 2.0, 3.0]);
    let w = f32_buf(&b, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let mut out = b.alloc(6 * 4).unwrap();
    b.rmsnorm_grouped(&x, &w, 2, 3, 0.0, &mut out).unwrap();

    let rms0 = (100.0f32 + 400.0 + 900.0) / 3.0;
    let rms1 = (1.0f32 + 4.0 + 9.0) / 3.0;
    close(
        &read_f32(&b, &out),
        &[
            10.0 / rms0.sqrt() * 1.0,
            20.0 / rms0.sqrt() * 2.0,
            30.0 / rms0.sqrt() * 3.0,
            1.0 / rms1.sqrt() * 4.0,
            2.0 / rms1.sqrt() * 5.0,
            3.0 / rms1.sqrt() * 6.0,
        ],
    );
}

/// A group shorter than the buffer is refused rather than read out of bounds.
#[test]
fn a_grouped_rmsnorm_refuses_a_buffer_it_does_not_fill() {
    let b = CpuRefBackend::new();
    let x = f32_buf(&b, &[1.0, 2.0, 3.0]);
    let w = f32_buf(&b, &[1.0, 1.0, 1.0]);
    let mut out = b.alloc(3 * 4).unwrap();
    assert!(
        b.rmsnorm_grouped(&x, &w, 2, 3, 0.0, &mut out).is_err(),
        "six elements are asked of a buffer of three"
    );
}

/// The gate of a hyper-connection mixer and of a gated delta net is the
/// sigmoid of a projection, not the silu of one.
#[test]
fn a_sigmoid_gate_multiplies_by_the_sigmoid_of_its_input() {
    let b = CpuRefBackend::new();
    let x = f32_buf(&b, &[1.0, -2.0, 0.5]);
    let gate = f32_buf(&b, &[0.0, 1.0, -1.0]);
    let mut out = b.alloc(3 * 4).unwrap();
    b.sigmoid_mul(&x, &gate, 3, &mut out).unwrap();
    close(
        &read_f32(&b, &out),
        &[1.0 * sigmoid(0.0), -2.0 * sigmoid(1.0), 0.5 * sigmoid(-1.0)],
    );
}

/// The low-rank projection of a hyper-connection mixer and the output of the
/// depthwise convolution of a gated delta net both go through a plain silu.
#[test]
fn silu_is_x_times_its_own_sigmoid() {
    let b = CpuRefBackend::new();
    let x = f32_buf(&b, &[0.0, 1.0, -1.0, 2.0]);
    let mut out = b.alloc(4 * 4).unwrap();
    b.silu(&x, 4, &mut out).unwrap();
    close(
        &read_f32(&b, &out),
        &[
            0.0 * sigmoid(0.0),
            1.0 * sigmoid(1.0),
            -sigmoid(-1.0),
            2.0 * sigmoid(2.0),
        ],
    );
}

/// The mixed stream of a hyper-connection is the mean of the gated streams,
/// so a model whose streams all hold the same value keeps that value.
#[test]
fn the_mixed_stream_is_the_mean_of_the_streams() {
    let b = CpuRefBackend::new();
    // Three streams of two.
    let x = f32_buf(&b, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let mut out = b.alloc(2 * 4).unwrap();
    b.stream_mean(&x, 3, 2, &mut out).unwrap();
    close(&read_f32(&b, &out), &[3.0, 4.0]);

    let same = f32_buf(&b, &[7.0, -1.0, 7.0, -1.0]);
    b.stream_mean(&same, 2, 2, &mut out).unwrap();
    close(&read_f32(&b, &out), &[7.0, -1.0]);
}

/// The combine of a hyper-connection adds the block output to every stream,
/// each scaled by its own weight, and leaves the residual alone when the
/// weight is zero.
#[test]
fn the_combine_adds_the_block_output_to_every_stream() {
    let b = CpuRefBackend::new();
    let mut residual = f32_buf(&b, &[1.0, 2.0, 3.0, 4.0]);
    let block = f32_buf(&b, &[10.0, 20.0]);
    let w = f32_buf(&b, &[0.5, 0.0]);
    b.stream_axpy(&mut residual, &block, &w, 2, 2).unwrap();
    close(&read_f32(&b, &residual), &[1.0 + 5.0, 2.0 + 10.0, 3.0, 4.0]);
}

/// The combine of a window of rows is the combine of every row on its own, to
/// the last bit: the streams of a row are scaled by the weights of that row and
/// nothing else.
#[test]
fn the_combine_of_a_window_is_the_combine_of_every_row() {
    let b = CpuRefBackend::new();
    let (rows, streams, len) = (3usize, 2usize, 2usize);
    let residual: Vec<f32> = (0..rows * streams * len).map(|i| i as f32).collect();
    let block: Vec<f32> = (0..rows * len).map(|i| 10.0 * (i as f32 + 1.0)).collect();
    let w: Vec<f32> = vec![0.5, 0.0, 2.0, -1.0, 1.0, 0.25];

    let mut got = f32_buf(&b, &residual);
    b.stream_axpy_rows(
        &mut got,
        &f32_buf(&b, &block),
        &f32_buf(&b, &w),
        rows,
        streams,
        len,
    )
    .unwrap();
    let got = read_f32(&b, &got);

    let mut want = Vec::new();
    for t in 0..rows {
        let mut row = f32_buf(&b, &residual[t * streams * len..(t + 1) * streams * len]);
        let row_block = f32_buf(&b, &block[t * len..(t + 1) * len]);
        let row_w = f32_buf(&b, &w[t * streams..(t + 1) * streams]);
        b.stream_axpy(&mut row, &row_block, &row_w, streams, len)
            .unwrap();
        want.extend(read_f32(&b, &row));
    }

    assert_eq!(got.len(), want.len());
    for (i, (a, c)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            c.to_bits(),
            "element {i}: the window gave {a}, the row on its own gave {c}"
        );
    }
}

/// A window that does not hold the streams of every row is refused rather than
/// read past its end.
#[test]
fn the_combine_of_a_window_refuses_a_row_it_does_not_hold() {
    let b = CpuRefBackend::new();
    let mut residual = f32_buf(&b, &[0.0; 4]);
    let block = f32_buf(&b, &[1.0, 2.0, 3.0, 4.0]);
    let w = f32_buf(&b, &[1.0, 1.0, 1.0, 1.0]);
    assert!(
        b.stream_axpy_rows(&mut residual, &block, &w, 2, 2, 2)
            .is_err(),
        "two rows of two streams of two are asked of a residual of four"
    );
}

/// The norm of a window of rows is the norm of every row on its own, to the
/// last bit: a row reads the weights of one row and never the weights of
/// another.
#[test]
fn the_norm_of_a_window_is_the_norm_of_every_row() {
    let b = CpuRefBackend::new();
    let (rows, groups, len) = (3usize, 2usize, 4usize);
    let one = groups * len;
    let x: Vec<f32> = (0..rows * one).map(|i| (i as f32) * 0.25 - 1.0).collect();
    let w: Vec<f32> = (0..one).map(|i| 1.0 + (i as f32) * 0.1).collect();

    let mut got = b.alloc(rows * one * 4).unwrap();
    b.rmsnorm_grouped_rows(
        &f32_buf(&b, &x),
        &f32_buf(&b, &w),
        groups,
        len,
        rows,
        1e-6,
        &mut got,
    )
    .unwrap();
    let got = read_f32(&b, &got);

    let mut want = Vec::new();
    for t in 0..rows {
        let mut row = b.alloc(one * 4).unwrap();
        b.rmsnorm_grouped(
            &f32_buf(&b, &x[t * one..(t + 1) * one]),
            &f32_buf(&b, &w),
            groups,
            len,
            1e-6,
            &mut row,
        )
        .unwrap();
        want.extend(read_f32(&b, &row));
    }

    assert_eq!(got.len(), want.len());
    for (i, (a, c)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            c.to_bits(),
            "element {i}: the window gave {a}, the row on its own gave {c}"
        );
    }
}

/// A window that does not hold the groups of every row is refused rather than
/// read past its end.
#[test]
fn the_norm_of_a_window_refuses_a_row_it_does_not_hold() {
    let b = CpuRefBackend::new();
    let x = f32_buf(&b, &[1.0; 4]);
    let w = f32_buf(&b, &[1.0; 4]);
    let mut out = b.alloc(4 * 4).unwrap();
    assert!(
        b.rmsnorm_grouped_rows(&x, &w, 2, 2, 2, 1e-6, &mut out)
            .is_err(),
        "two rows of two groups of two are asked of a buffer of four"
    );
}

/// The split of the merged projection of a window is the split of every row on
/// its own, to the last bit.
#[test]
fn the_split_of_a_window_is_the_split_of_every_row() {
    let b = CpuRefBackend::new();
    let (rows, low_rank, streams) = (3usize, 2usize, 2usize);
    let width = low_rank + streams;
    let merged: Vec<f32> = (0..rows * width).map(|i| (i as f32) * 0.5 - 2.0).collect();

    let mut low = b.alloc(rows * low_rank * 4).unwrap();
    let mut inject = b.alloc(rows * streams * 4).unwrap();
    b.mix_split_silu_rows(
        &f32_buf(&b, &merged),
        0.25,
        low_rank,
        streams,
        rows,
        &mut low,
        &mut inject,
    )
    .unwrap();
    let got_low = read_f32(&b, &low);
    let got_inject = read_f32(&b, &inject);

    let mut want_low = Vec::new();
    let mut want_inject = Vec::new();
    for t in 0..rows {
        let mut row_low = b.alloc(low_rank * 4).unwrap();
        let mut row_inject = b.alloc(streams * 4).unwrap();
        b.mix_split_silu(
            &f32_buf(&b, &merged[t * width..(t + 1) * width]),
            0.25,
            low_rank,
            streams,
            &mut row_low,
            &mut row_inject,
        )
        .unwrap();
        want_low.extend(read_f32(&b, &row_low));
        want_inject.extend(read_f32(&b, &row_inject));
    }

    for (i, (a, c)) in got_low.iter().zip(want_low.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            c.to_bits(),
            "low element {i}: the window gave {a}, the row on its own gave {c}"
        );
    }
    for (i, (a, c)) in got_inject.iter().zip(want_inject.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            c.to_bits(),
            "inject element {i}: the window gave {a}, the row on its own gave {c}"
        );
    }
}

/// A window that does not hold the merged projection of every row is refused.
#[test]
fn the_split_of_a_window_refuses_a_row_it_does_not_hold() {
    let b = CpuRefBackend::new();
    let merged = f32_buf(&b, &[1.0; 4]);
    let mut low = b.alloc(2 * 4).unwrap();
    let mut inject = b.alloc(2 * 4).unwrap();
    assert!(
        b.mix_split_silu_rows(&merged, 1.0, 2, 2, 2, &mut low, &mut inject)
            .is_err(),
        "two rows of two low-rank and two streams are asked of a merged of four"
    );
}

/// The gate and the mean of a window is the gate and the mean of every row on
/// its own, to the last bit.
#[test]
fn the_gate_mean_of_a_window_is_the_gate_mean_of_every_row() {
    let b = CpuRefBackend::new();
    let (rows, streams, len) = (3usize, 2usize, 3usize);
    let one = streams * len;
    let normed: Vec<f32> = (0..rows * one).map(|i| (i as f32) * 0.125).collect();
    let gate: Vec<f32> = (0..rows * one).map(|i| 1.0 - (i as f32) * 0.2).collect();

    let mut got = b.alloc(rows * len * 4).unwrap();
    b.mix_gate_mean_rows(
        &f32_buf(&b, &normed),
        &f32_buf(&b, &gate),
        streams,
        len,
        rows,
        &mut got,
    )
    .unwrap();
    let got = read_f32(&b, &got);

    let mut want = Vec::new();
    for t in 0..rows {
        let mut row = b.alloc(len * 4).unwrap();
        b.mix_gate_mean(
            &f32_buf(&b, &normed[t * one..(t + 1) * one]),
            &f32_buf(&b, &gate[t * one..(t + 1) * one]),
            streams,
            len,
            &mut row,
        )
        .unwrap();
        want.extend(read_f32(&b, &row));
    }

    assert_eq!(got.len(), want.len());
    for (i, (a, c)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            c.to_bits(),
            "element {i}: the window gave {a}, the row on its own gave {c}"
        );
    }
}

/// A window that does not hold the streams of every row is refused.
#[test]
fn the_gate_mean_of_a_window_refuses_a_row_it_does_not_hold() {
    let b = CpuRefBackend::new();
    let normed = f32_buf(&b, &[1.0; 4]);
    let gate = f32_buf(&b, &[1.0; 4]);
    let mut out = b.alloc(2 * 4).unwrap();
    assert!(
        b.mix_gate_mean_rows(&normed, &gate, 2, 2, 2, &mut out)
            .is_err(),
        "two rows of two streams of two are asked of a normed of four"
    );
}

/// Splitting the merged projection of a gated delta net is a copy of a range
/// of the buffer, and a range that runs past the end is refused.#[test]
fn a_range_copy_moves_exactly_the_elements_it_names() {
    let b = CpuRefBackend::new();
    let src = f32_buf(&b, &[1.0, 2.0, 3.0, 4.0, 5.0]);
    let mut dst = f32_buf(&b, &[0.0; 5]);
    b.copy_range(&src, 1, &mut dst, 3, 2).unwrap();
    close(&read_f32(&b, &dst), &[0.0, 0.0, 0.0, 2.0, 3.0]);

    assert!(
        b.copy_range(&src, 4, &mut dst, 0, 2).is_err(),
        "a range past the end of the source is refused"
    );
    assert!(
        b.copy_range(&src, 0, &mut dst, 4, 2).is_err(),
        "a range past the end of the destination is refused"
    );
}

/// The depthwise convolution of a gated delta net reads the kernel taps in
/// the order the reference reads them: `w[0]` belongs to the oldest sample
/// and `w[taps - 1]` to the current one, so a kernel that is all ones sums
/// the window and a kernel that is zero except for the last tap passes the
/// current sample through.
#[test]
fn the_depthwise_convolution_pairs_the_oldest_sample_with_the_first_tap() {
    let b = CpuRefBackend::new();
    // Two channels, three taps: the state holds the two previous samples of
    // each channel, oldest first.
    let mut state = f32_buf(&b, &[1.0, 10.0, 2.0, 20.0]);
    let x = f32_buf(&b, &[3.0, 30.0]);
    // kernel[tap][channel]
    let kernel = f32_buf(&b, &[1.0, 1.0, 10.0, 10.0, 100.0, 100.0]);
    let mut out = b.alloc(2 * 4).unwrap();
    b.conv1d_depthwise(&mut state, &x, &kernel, 2, 3, &mut out)
        .unwrap();
    // channel 0: 1*1 + 2*10 + 3*100 = 321; channel 1: 10+200+3000 = 3210
    close(&read_f32(&b, &out), &[321.0, 3210.0]);

    // The state now holds the two most recent samples, oldest first.
    close(&read_f32(&b, &state), &[2.0, 20.0, 3.0, 30.0]);

    // A kernel that keeps only the last tap passes the current sample through.
    let mut state = f32_buf(&b, &[1.0, 10.0, 2.0, 20.0]);
    let kernel = f32_buf(&b, &[0.0, 0.0, 0.0, 0.0, 1.0, 1.0]);
    b.conv1d_depthwise(&mut state, &x, &kernel, 2, 3, &mut out)
        .unwrap();
    close(&read_f32(&b, &out), &[3.0, 30.0]);
}

/// One step of the gated delta rule, written out.
///
/// The state of a head is a `head_dim × head_dim` matrix held transposed, so
/// the value it reads for output element `d` is the dot of its row `d` with
/// the query.  The decay is applied before the delta, the delta is the
/// prediction error scaled by `beta`, and the state is corrected along the
/// key.
#[test]
fn one_step_of_the_delta_rule_matches_the_definition() {
    let b = CpuRefBackend::new();
    // One key head and one value head of width two, so the state is 2x2.
    let head_dim = 2usize;
    let q = f32_buf(&b, &[1.0, 0.0]);
    let k = f32_buf(&b, &[0.0, 1.0]);
    let v = f32_buf(&b, &[2.0, 4.0]);
    let gate = f32_buf(&b, &[0.5]);
    let beta = f32_buf(&b, &[1.0]);
    // state[h][d][e], transposed: the row for output element d.
    let mut state = f32_buf(&b, &[1.0, 2.0, 3.0, 4.0]);
    let mut out = b.alloc(2 * 4).unwrap();

    b.gdn_delta_rule(
        &q, &k, &v, &gate, &beta, &mut state, 1, 1, head_dim, &mut out,
    )
    .unwrap();

    // S <- gate * S
    //   = [[0.5, 1.0], [1.5, 2.0]]
    // prediction for output d: p[d] = sum_e S[d][e] * k[e]
    //   p[0] = 0.5*0 + 1.0*1 = 1.0 ; p[1] = 1.5*0 + 2.0*1 = 2.0
    // delta[d] = beta * (v[d] - p[d]) = [1.0, 2.0]
    // S[d][e] += delta[d] * k[e]
    //   S[0] = [0.5 + 0, 1.0 + 1.0] = [0.5, 2.0]
    //   S[1] = [1.5 + 0, 2.0 + 2.0] = [1.5, 4.0]
    // output[d] = sum_e S[d][e] * q[e] * 1/sqrt(head_dim)
    //   o[0] = (0.5*1 + 2.0*0) / sqrt(2) = 0.5 / sqrt(2)
    //   o[1] = (1.5*1 + 4.0*0) / sqrt(2) = 1.5 / sqrt(2)
    // The scale is the one the reference op applies to its output; the state
    // is not scaled.
    let scale = 1.0 / (head_dim as f32).sqrt();
    close(&read_f32(&b, &out), &[0.5 * scale, 1.5 * scale]);
    close(&read_f32(&b, &state), &[0.5, 2.0, 1.5, 4.0]);
}

/// A value head reads the key head at its own index modulo the key heads, as
/// the reference op does: with two key heads and four value heads, value heads
/// 0 and 2 read key head 0 and value heads 1 and 3 read key head 1.  Reading
/// the key head of a *group* instead -- heads 0 and 1 from key head 0 -- is the
/// mistake this pins.
#[test]
fn a_value_head_reads_the_key_head_at_its_index_modulo_the_key_heads() {
    let b = CpuRefBackend::new();
    let head_dim = 2usize;
    // Two key heads: key head 0 is (1, 0) and key head 1 is (0, 1).  The query
    // of head 0 is (1, 0) and of head 1 is (0, 2), so the dot of a key with its
    // own query is 1 for head 0 and 2 for head 1.
    let q = f32_buf(&b, &[1.0, 0.0, 0.0, 2.0]);
    let k = f32_buf(&b, &[1.0, 0.0, 0.0, 1.0]);
    // Four value heads, each of width two.
    let v = f32_buf(&b, &[1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0]);
    let gate = f32_buf(&b, &[1.0, 1.0, 1.0, 1.0]);
    let beta = f32_buf(&b, &[1.0, 1.0, 1.0, 1.0]);
    let mut state = f32_buf(&b, &[0.0; 16]);
    let mut out = b.alloc(8 * 4).unwrap();

    b.gdn_delta_rule(
        &q, &k, &v, &gate, &beta, &mut state, 2, 4, head_dim, &mut out,
    )
    .unwrap();

    // Every head starts at zero, so the prediction is zero and the delta is
    // the value itself; the output is v[d] * (k . q) of its own key head,
    // scaled by 1/sqrt(head_dim).
    let scale = 1.0 / (head_dim as f32).sqrt();
    close(
        &read_f32(&b, &out),
        &[
            1.0 * scale,
            1.0 * scale, // head 0 reads key head 0: dot 1
            4.0 * scale,
            4.0 * scale, // head 1 reads key head 1: dot 2
            3.0 * scale,
            3.0 * scale, // head 2 reads key head 0: dot 1
            8.0 * scale,
            8.0 * scale, // head 3 reads key head 1: dot 2
        ],
    );
}

/// IMROPE for a text token takes the position of the sequence on the first
/// three axes and zero on the fourth, so the pairs of the fourth section are
/// left alone and the others are rotated exactly as NeoX rotates them.
#[test]
fn imrope_for_a_text_token_leaves_the_fourth_section_alone() {
    let b = CpuRefBackend::new();
    // One head of eight, four of them rotated: two pairs.
    // Sections [1, 1, 0, 0]: sect_dims is 2, so pair 0 is sector 0 (axis 0)
    // and pair 1 is sector 1 (axis 1).  Both axes carry the position of a
    // text token, so this is NeoX over the first four elements.
    let mut x = f32_buf(&b, &[1.0, 0.0, 0.0, 1.0, 5.0, 6.0, 7.0, 8.0]);
    let p = RopeParams {
        heads: 1,
        head_dim: 8,
        rope_dim: 4,
        pos: 1,
        base: 10_000.0,
        freq_scale: 1.0,
        mscale: 1.0,
    };
    b.rope_imrope(&mut x, p, [1, 1, 0, 0]).unwrap();
    let got = read_f32(&b, &x);

    let theta0 = 1.0f32; // pos * base^(-0/4)
    let theta1 = 10_000f32.powf(-0.5); // pos * base^(-2/4)
    let (s0, c0) = (theta0.sin(), theta0.cos());
    let (s1, c1) = (theta1.sin(), theta1.cos());
    // The pairs are half-split, as in the NeoX convention: pair 0 is
    // (x[0], x[2]) and pair 1 is (x[1], x[3]).
    close(
        &got,
        &[
            1.0 * c0 - 0.0 * s0,
            0.0 * c1 - 1.0 * s1,
            1.0 * s0 + 0.0 * c0,
            0.0 * s1 + 1.0 * c1,
            5.0,
            6.0,
            7.0,
            8.0,
        ],
    );
}

/// A pair that falls in the fourth section is rotated by zero, which is the
/// identity: a text token has no position on that axis.
#[test]
fn imrope_does_not_rotate_a_pair_of_the_fourth_section() {
    let b = CpuRefBackend::new();
    let p = RopeParams {
        heads: 1,
        head_dim: 4,
        rope_dim: 4,
        pos: 7,
        base: 10_000.0,
        freq_scale: 1.0,
        mscale: 1.0,
    };
    // Two pairs, and a section layout that puts the first on the first axis
    // and the second on the fourth: sect_dims is 2, so pair 0 is sector 0 and
    // pair 1 is sector 1.
    let mut x = f32_buf(&b, &[1.0, 0.0, 0.0, 1.0]);
    b.rope_imrope(&mut x, p, [1, 0, 0, 1]).unwrap();
    let got = read_f32(&b, &x);
    // Pair 0 is (x[0], x[2]) and rotates; pair 1 is (x[1], x[3]) and does not.
    assert!(
        (got[0] - 1.0).abs() > 1e-3 && (got[2] - 0.0).abs() > 1e-3,
        "the pair of the first section rotates: {got:?}"
    );
    close(&[got[1], got[3]], &[0.0, 1.0]);

    // With every pair in the fourth section nothing rotates at all.
    let mut x = f32_buf(&b, &[1.0, 0.0, 0.0, 1.0]);
    b.rope_imrope(&mut x, p, [0, 0, 0, 1]).unwrap();
    close(&read_f32(&b, &x), &[1.0, 0.0, 0.0, 1.0]);
}

/// The lightning indexer of a sparse attention sums the rectified dot product
/// of every head, unweighted, and scales the sum by the reciprocal of the
/// square root of the head width.
#[test]
fn the_indexer_score_is_the_rectified_sum_over_the_heads() {
    let b = CpuRefBackend::new();
    // Two heads of width two, one pooled key.
    let q = f32_buf(&b, &[1.0, 0.0, -1.0, 0.0]);
    let pooled = f32_buf(&b, &[2.0, 0.0]);
    let mut out = b.alloc(4).unwrap();
    b.indexer_score(&q, &pooled, 2, 2, 1, &mut out).unwrap();
    // head 0: relu(2) = 2 ; head 1: relu(-2) = 0 ; sum 2 ; scale 1/sqrt(2)
    close(&read_f32(&b, &out), &[2.0 / 2.0f32.sqrt()]);
}

/// A pooled key that is not there yet is invisible, and an invisible score is
/// minus infinity so that no selection can pick it.
#[test]
fn an_invisible_pool_scores_minus_infinity() {
    let b = CpuRefBackend::new();
    let q = f32_buf(&b, &[1.0, 0.0]);
    let pooled = f32_buf(&b, &[2.0, 0.0, 0.0, 0.0]);
    let mut out = b.alloc(2 * 4).unwrap();
    // One visible pool, one that is not.
    b.indexer_score_masked(&q, &pooled, &[true, false], 1, 2, 2, &mut out)
        .unwrap();
    let got = read_f32(&b, &out);
    assert!(got[0].is_finite(), "a visible pool scores: {got:?}");
    assert!(
        got[1] == f32::NEG_INFINITY,
        "an invisible pool is minus infinity: {got:?}"
    );
}

/// The query projection of an attention layer holds the query and the gate of a
/// head one after the other, and the attention wants them apart. One call does
/// the whole split, so the split costs one launch and not two a head.
#[test]
fn the_query_and_the_gate_of_every_head_are_split_apart() {
    let b = CpuRefBackend::new();
    // Two heads of width two: q0 g0 q1 g1.
    let src = f32_buf(&b, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let mut q = b.alloc(4 * 4).unwrap();
    let mut gate = b.alloc(4 * 4).unwrap();
    b.split_q_gate(&src, 2, 2, &mut q, &mut gate).unwrap();

    close(&read_f32(&b, &q), &[1.0, 2.0, 5.0, 6.0]);
    close(&read_f32(&b, &gate), &[3.0, 4.0, 7.0, 8.0]);
}

/// A split that asks for more elements than the source holds is refused rather
/// than read out of bounds.
#[test]
fn a_split_refuses_a_source_it_does_not_fill() {
    let b = CpuRefBackend::new();
    // Two heads of width two need eight elements; the source holds three.
    let src = f32_buf(&b, &[1.0, 2.0, 3.0]);
    let mut q = b.alloc(4 * 4).unwrap();
    let mut gate = b.alloc(4 * 4).unwrap();
    assert!(
        b.split_q_gate(&src, 2, 2, &mut q, &mut gate).is_err(),
        "eight elements are asked of a source of three"
    );
}

/// A split whose destination is too small for a head is refused as well.
#[test]
fn a_split_refuses_a_destination_it_does_not_fill() {
    let b = CpuRefBackend::new();
    let src = f32_buf(&b, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let mut q = b.alloc(2 * 4).unwrap();
    let mut gate = b.alloc(4 * 4).unwrap();
    assert!(
        b.split_q_gate(&src, 2, 2, &mut q, &mut gate).is_err(),
        "four elements are asked of a destination of two"
    );
}

/// The gate of a gated delta net is the exponential of the softplus of its
/// alpha times `a`, and the beta of the correction is the sigmoid of the other
/// half of the projection. Both come out of one call, so a layer does not read
/// its projection back to the host to compute them.
#[test]
fn the_gate_and_the_beta_of_a_head_are_the_softplus_and_the_sigmoid() {
    let b = CpuRefBackend::new();
    // Two value heads: the betas first, then the alphas.
    let ba = f32_buf(&b, &[0.0, 1.0, 0.5, -1.0]);
    let dt = f32_buf(&b, &[0.0, 0.0]);
    let a = f32_buf(&b, &[1.0, 0.5]);
    let mut gate = b.alloc(2 * 4).unwrap();
    let mut beta = b.alloc(2 * 4).unwrap();
    b.gdn_gate_beta(&ba, &dt, &a, 2, &mut gate, &mut beta)
        .unwrap();

    // Head 0: softplus(0.5) = ln(1 + e^0.5) = 0.97407698, times 1.0, and
    // e^that is 1 + e^0.5 = 2.6487213. The beta is the sigmoid of zero.
    // Head 1: softplus(-1) = ln(1 + e^-1) = 0.31326169, times 0.5 is
    // 0.15663084, and e^that is 1.1695638. The beta is the sigmoid of one.
    close(&read_f32(&b, &gate), &[2.648_721_3, 1.169_563_8]);
    close(&read_f32(&b, &beta), &[0.5, 0.731_058_6]);
}

/// An alpha large enough to overflow an exponential is its own softplus, so a
/// gate that multiplies it by zero stays a number instead of becoming the
/// infinity that `ln(1 + exp(alpha))` would give.
#[test]
fn an_alpha_past_twenty_is_its_own_softplus() {
    let b = CpuRefBackend::new();
    let ba = f32_buf(&b, &[0.0, 100.0]);
    let dt = f32_buf(&b, &[0.0]);
    let a = f32_buf(&b, &[0.0]);
    let mut gate = b.alloc(4).unwrap();
    let mut beta = b.alloc(4).unwrap();
    b.gdn_gate_beta(&ba, &dt, &a, 1, &mut gate, &mut beta)
        .unwrap();

    let got = read_f32(&b, &gate);
    assert!(
        got[0].is_finite() && (got[0] - 1.0).abs() < 1e-6,
        "the gate of an alpha of a hundred times zero is one, not a number: {got:?}"
    );
    close(&read_f32(&b, &beta), &[0.5]);
}

/// A gate and a beta that ask for more value heads than the projection holds
/// are refused rather than read out of bounds.
#[test]
fn a_gate_beta_refuses_a_projection_it_does_not_fill() {
    let b = CpuRefBackend::new();
    // Two value heads need four elements; the projection holds three.
    let ba = f32_buf(&b, &[0.0, 1.0, 2.0]);
    let dt = f32_buf(&b, &[0.0, 0.0]);
    let a = f32_buf(&b, &[1.0, 1.0]);
    let mut gate = b.alloc(2 * 4).unwrap();
    let mut beta = b.alloc(2 * 4).unwrap();
    assert!(
        b.gdn_gate_beta(&ba, &dt, &a, 2, &mut gate, &mut beta)
            .is_err(),
        "four elements are asked of a projection of three"
    );
}

/// The gate of a shared expert is one value the device already holds, and the
/// vector it scales is scaled by the sigmoid of that value without the value
/// coming back to the host.
#[test]
fn a_vector_is_scaled_by_the_sigmoid_of_a_value_it_is_given() {
    let b = CpuRefBackend::new();
    let scalar = f32_buf(&b, &[0.0]);
    let x = f32_buf(&b, &[1.0, 2.0, 3.0]);
    let mut out = b.alloc(3 * 4).unwrap();
    b.sigmoid_scale(&scalar, &x, 3, &mut out).unwrap();

    // The sigmoid of zero is a half.
    close(&read_f32(&b, &out), &[0.5, 1.0, 1.5]);
}

/// A scale that is given no value to take the sigmoid of is refused.
#[test]
fn a_scale_refuses_a_scalar_it_does_not_hold() {
    let b = CpuRefBackend::new();
    let scalar = b.alloc(0).unwrap();
    let x = f32_buf(&b, &[1.0]);
    let mut out = b.alloc(4).unwrap();
    assert!(
        b.sigmoid_scale(&scalar, &x, 1, &mut out).is_err(),
        "a scalar of no bytes holds no value"
    );
}

/// A window of vectors is scaled row by row, each row by the sigmoid of its
/// own gate, which is exactly what scaling every row on its own gives.
#[test]
fn every_row_of_a_window_is_scaled_by_its_own_gate() {
    let b = CpuRefBackend::new();
    let gates = [0.0f32, 2.0, -2.0];
    let values = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let scalars = f32_buf(&b, &gates);
    let x = f32_buf(&b, &values);
    let mut out = b.alloc(6 * 4).unwrap();
    b.sigmoid_scale_rows(&scalars, &x, 3, 2, &mut out).unwrap();

    let got = read_f32(&b, &out);
    let mut want = Vec::new();
    for (row, gate) in gates.iter().enumerate() {
        let one = f32_buf(&b, &[*gate]);
        let row_x = f32_buf(&b, &values[row * 2..row * 2 + 2]);
        let mut row_out = b.alloc(2 * 4).unwrap();
        b.sigmoid_scale(&one, &row_x, 2, &mut row_out).unwrap();
        want.extend(read_f32(&b, &row_out));
    }
    assert_eq!(got, want, "a row of the window is that row on its own");
}

/// A window that does not hold every row it is asked to scale is refused
/// rather than read past its end.
#[test]
fn a_window_refuses_a_row_it_does_not_hold() {
    let b = CpuRefBackend::new();
    let scalars = f32_buf(&b, &[0.0, 0.0]);
    let x = f32_buf(&b, &[1.0, 2.0]);
    let mut out = b.alloc(4 * 4).unwrap();
    assert!(
        b.sigmoid_scale_rows(&scalars, &x, 2, 2, &mut out).is_err(),
        "two rows of two are asked of a window of two"
    );
}
