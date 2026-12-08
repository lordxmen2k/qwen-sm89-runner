use kernels::{Backend, CpuBuf, CpuRefBackend, KvDType, RopeParams};
use quant::GgmlType;

fn f32_buf(b: &CpuRefBackend, v: &[f32]) -> CpuBuf {
    let mut buf = b.alloc(v.len() * 4).unwrap();
    b.upload(&mut buf, &v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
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

#[test]
fn gemv_f32_matches_a_hand_computed_dot() {
    let b = CpuRefBackend::new();
    // w = [[1, 2], [3, 4]] row-major, x = [1, 1] -> y = [3, 7]
    let w = f32_buf(&b, &[1.0, 2.0, 3.0, 4.0]);
    let x = f32_buf(&b, &[1.0, 1.0]);
    let mut y = b.alloc(2 * 4).unwrap();
    b.gemv(GgmlType::F32, &w, 2, 2, &x, &mut y).unwrap();
    assert_eq!(read_f32(&b, &y), vec![3.0, 7.0]);
}

#[test]
fn rmsnorm_normalizes_by_root_mean_square() {
    let b = CpuRefBackend::new();
    let x = f32_buf(&b, &[1.0, 2.0, 3.0, 4.0]);
    let w = f32_buf(&b, &[1.0, 1.0, 1.0, 1.0]);
    let mut out = b.alloc(4 * 4).unwrap();
    b.rmsnorm(&x, &w, 4, 0.0, &mut out).unwrap();
    let rms = (30.0f32 / 4.0).sqrt();
    let got = read_f32(&b, &out);
    for (g, x) in got.iter().zip([1.0f32, 2.0, 3.0, 4.0].iter()) {
        assert!((g - x / rms).abs() < 1e-5);
    }
}

#[test]
fn rope_at_position_zero_is_identity() {
    let b = CpuRefBackend::new();
    let mut q = f32_buf(&b, &[1.0, 2.0, 3.0, 4.0]);
    let p = RopeParams {
        heads: 1,
        head_dim: 4,
        rope_dim: 4,
        pos: 0,
        base: 10000.0,
        freq_scale: 1.0,
        mscale: 1.0,
    };
    b.rope_neox(&mut q, p).unwrap();
    assert_eq!(read_f32(&b, &q), vec![1.0, 2.0, 3.0, 4.0]);
    let mut q = f32_buf(&b, &[1.0, 2.0, 3.0, 4.0]);
    b.rope_norm(&mut q, p).unwrap();
    assert_eq!(read_f32(&b, &q), vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn attention_with_one_position_returns_the_value() {
    let b = CpuRefBackend::new();
    let q = f32_buf(&b, &[1.0, 0.0]);
    // f16 K and V for one position, one kv head, head_dim 2
    let k = f32_buf(&b, &[0.0, 0.0]);
    let v = f32_buf(&b, &[5.0, 7.0]);
    let mut out = b.alloc(2 * 4).unwrap();
    b.attention_decode(&q, &k, &v, KvDType::F32, 1, 1, 2, 0, &mut out).unwrap();
    assert_eq!(read_f32(&b, &out), vec![5.0, 7.0]);
}

#[test]
fn softmax_sums_to_one() {
    let b = CpuRefBackend::new();
    let mut x = f32_buf(&b, &[1.0, 2.0, 3.0]);
    b.softmax_inplace(&mut x, 3).unwrap();
    let got = read_f32(&b, &x);
    assert!((got.iter().sum::<f32>() - 1.0).abs() < 1e-5);
    assert!(got[2] > got[1] && got[1] > got[0]);
}

#[test]
fn silu_mul_applies_the_gate() {
    let b = CpuRefBackend::new();
    let gate = f32_buf(&b, &[0.0, 1.0]);
    let up = f32_buf(&b, &[3.0, 2.0]);
    let mut out = b.alloc(2 * 4).unwrap();
    b.silu_mul(&gate, &up, 2, &mut out).unwrap();
    let got = read_f32(&b, &out);
    assert_eq!(got[0], 0.0);
    assert!((got[1] - 0.7310586 * 2.0).abs() < 1e-5);
}

#[test]
fn add_and_argmax() {
    let b = CpuRefBackend::new();
    let a = f32_buf(&b, &[1.0, 5.0, 3.0]);
    let c = f32_buf(&b, &[1.0, 1.0, 1.0]);
    let mut out = b.alloc(3 * 4).unwrap();
    b.add(&a, &c, 3, &mut out).unwrap();
    assert_eq!(read_f32(&b, &out), vec![2.0, 6.0, 4.0]);
    assert_eq!(b.argmax(&a, 3).unwrap(), 1);
}

#[test]
fn gemv_q4k_matches_dequantize_then_dot() {
    let b = CpuRefBackend::new();
    let mut blk = vec![0u8; 144];
    blk[0..2].copy_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
    blk[4] = 3;
    for byte in blk[16..144].iter_mut() {
        *byte = 0x5A;
    }
    let mut w = b.alloc(144).unwrap();
    b.upload(&mut w, &blk).unwrap();

    let x = f32_buf(&b, &[1.0; 256]);
    let mut y = b.alloc(4).unwrap();
    b.gemv(GgmlType::Q4K, &w, 1, 256, &x, &mut y).unwrap();

    let mut row = vec![0.0f32; 256];
    quant::dequantize(GgmlType::Q4K, &blk, &mut row).unwrap();
    let expected: f32 = row.iter().sum();
    let got = read_f32(&b, &y)[0];
    assert!((got - expected).abs() < 1e-3, "got {got}, expected {expected}");
}
