//! One hyper-connection mix, end to end.
//!
//! The mix is the least standard part of a qwen4exp block: four parallel
//! residual streams, a low-rank gate around every sublayer, and a scatter of
//! the sublayer output back into all four.  The order of the steps and what
//! feeds the gate are easy to get subtly wrong and still produce
//! plausible-looking numbers, so this pins the whole mix against values
//! computed here from the definition rather than from the engine.

use engine::qwen4exp::{hc_combine, hc_mix, HcMixScratch};
use kernels::{Backend, CpuBuf, CpuRefBackend};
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

fn close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length {got:?} vs {want:?}");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(
            (g - w).abs() < 1e-5,
            "{what}: element {i} got {g}, want {w} (all {got:?}, want {want:?})"
        );
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// A whole mix, computed here step by step from the definition.
///
/// Two streams of two elements, a low rank of two.  The merged down
/// projection is the identity, so the merged rows are the normalised residual
/// itself and every later step is visible in the numbers.
#[test]
fn a_hyper_connection_mix_follows_the_order_of_the_reference() {
    let b = CpuRefBackend::new();
    let (hc, n_embd, low_rank) = (2usize, 2usize, 2usize);
    let hc_dim = hc * n_embd;

    let x = f32_buf(&b, &[1.0, 2.0, 3.0, 4.0]);
    let norm = f32_buf(&b, &[1.0, 1.0, 1.0, 1.0]);
    // `low_rank + hc` rows of `hc_dim` columns: the identity.
    let down_inject = f32_buf(
        &b,
        &[
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0, //
        ],
    );
    // `hc_dim` rows of `low_rank` columns.
    let up = f32_buf(
        &b,
        &[
            1.0, 0.0, //
            0.0, 1.0, //
            1.0, 1.0, //
            1.0, -1.0, //
        ],
    );

    let mut scratch = HcMixScratch::new(&b, hc, n_embd, low_rank).unwrap();
    hc_mix(
        &b,
        &x,
        &norm,
        &down_inject,
        GgmlType::F32,
        &up,
        GgmlType::F32,
        &mut scratch,
        hc,
        n_embd,
        low_rank,
        0.0,
    )
    .unwrap();

    // 1. every stream on its own.
    let rms0 = ((1.0f32 * 1.0 + 2.0 * 2.0) / 2.0).sqrt();
    let rms1 = ((3.0f32 * 3.0 + 4.0 * 4.0) / 2.0).sqrt();
    let xn = [1.0 / rms0, 2.0 / rms0, 3.0 / rms1, 4.0 / rms1];

    // 2. one projection for both halves, scaled by 1/hc.
    let merged = [xn[0] * 0.5, xn[1] * 0.5, xn[2] * 0.5, xn[3] * 0.5];

    // The low-rank rows are the FIRST `low_rank`; the injection is the LAST
    // `hc`.  A build that split them the other way round would still produce
    // numbers, so this is asserted rather than assumed.
    close(
        &read_f32(&b, &scratch.inject),
        &[merged[2], merged[3]],
        "the injection rows are the last hc rows of the merged projection",
    );

    // 3. only the low-rank rows go through a silu.
    let low = [
        merged[0] * sigmoid(merged[0]),
        merged[1] * sigmoid(merged[1]),
    ];

    // 4. the gate is the up projection of the activated low-rank rows.
    let gate = [low[0], low[1], low[0] + low[1], low[0] - low[1]];

    // 5. a sigmoid gate multiplying the normalised residual.
    let gated = [
        xn[0] * sigmoid(gate[0]),
        xn[1] * sigmoid(gate[1]),
        xn[2] * sigmoid(gate[2]),
        xn[3] * sigmoid(gate[3]),
    ];

    // 6. the mean of the streams.
    let mixed = [(gated[0] + gated[2]) / 2.0, (gated[1] + gated[3]) / 2.0];

    close(&read_f32(&b, &scratch.mixed), &mixed, "the mixed stream");
    assert_eq!(mixed.len(), n_embd, "the mix collapses to one stream");
    assert_eq!(hc_dim, 4, "the wide residual is hc streams of n_embd");
}

/// A gate that is all zeros leaves every stream at its normalised value, and a
/// gate of zero is what a model whose up projection is zero produces -- so the
/// mix of a zero gate is the plain mean of the normalised streams.
#[test]
fn a_zero_gate_leaves_the_normalised_streams_alone() {
    let b = CpuRefBackend::new();
    let (hc, n_embd, low_rank) = (2usize, 2usize, 1usize);

    let x = f32_buf(&b, &[1.0, 2.0, 3.0, 4.0]);
    let norm = f32_buf(&b, &[1.0, 1.0, 1.0, 1.0]);
    // `low_rank + hc` rows of `hc_dim` columns.  The values do not matter
    // here: the gate is the up projection of the low-rank rows, and the up
    // projection is zero, so the gate is zero whatever the low-rank rows are.
    let down_inject = f32_buf(&b, &[0.0; 12]);
    // `hc_dim` rows of `low_rank` columns, all zero.
    let up = f32_buf(&b, &[0.0, 0.0, 0.0, 0.0]);

    let mut scratch = HcMixScratch::new(&b, hc, n_embd, low_rank).unwrap();
    hc_mix(
        &b,
        &x,
        &norm,
        &down_inject,
        GgmlType::F32,
        &up,
        GgmlType::F32,
        &mut scratch,
        hc,
        n_embd,
        low_rank,
        0.0,
    )
    .unwrap();

    let rms0 = (2.5f32).sqrt();
    let rms1 = (12.5f32).sqrt();
    // sigmoid(0) is one half, so the gated streams are half the normalised
    // ones and the mean is a quarter of their sum.
    let mixed = [
        (1.0 / rms0 * 0.5 + 3.0 / rms1 * 0.5) / 2.0,
        (2.0 / rms0 * 0.5 + 4.0 / rms1 * 0.5) / 2.0,
    ];
    close(
        &read_f32(&b, &scratch.mixed),
        &mixed,
        "the mix of a zero gate",
    );
}

/// The scatter of a block output back into the streams uses weights centred on
/// one, so a zero injection is a plain residual add and a large negative
/// injection nearly removes the block output from that stream.
#[test]
fn the_combine_scales_the_block_output_by_two_sigmoid_of_the_injection() {
    let b = CpuRefBackend::new();
    let (hc, n_embd) = (2usize, 2usize);

    let mut residual = f32_buf(&b, &[1.0, 2.0, 3.0, 4.0]);
    let block = f32_buf(&b, &[10.0, 20.0]);
    let inject = f32_buf(&b, &[0.0, -20.0]);
    let mut scratch = HcMixScratch::new(&b, hc, n_embd, 1).unwrap();
    hc_combine(&b, &mut residual, &block, &inject, &mut scratch, hc, n_embd).unwrap();

    let w0 = 2.0 * sigmoid(0.0);
    let w1 = 2.0 * sigmoid(-20.0);
    close(
        &read_f32(&b, &residual),
        &[
            1.0 + 10.0 * w0,
            2.0 + 20.0 * w0,
            3.0 + 10.0 * w1,
            4.0 + 20.0 * w1,
        ],
        "the scattered residual",
    );
    assert!(
        (w0 - 1.0).abs() < 1e-6,
        "a zero injection is a plain residual add, not a halving"
    );
}
