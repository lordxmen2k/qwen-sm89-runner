use quant::{dequantize, GgmlType};

fn f16_bytes(v: f32) -> [u8; 2] {
    half::f16::from_f32(v).to_le_bytes()
}

#[test]
fn f32_and_f16_round_trip() {
    let src: Vec<u8> = [1.5f32, -2.25, 0.0, 7.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut dst = vec![0.0f32; 4];
    dequantize(GgmlType::F32, &src, &mut dst).unwrap();
    assert_eq!(dst, vec![1.5, -2.25, 0.0, 7.0]);

    let src16: Vec<u8> = [1.5f32, -2.25]
        .iter()
        .flat_map(|v| f16_bytes(*v))
        .collect();
    let mut dst16 = vec![0.0f32; 2];
    dequantize(GgmlType::F16, &src16, &mut dst16).unwrap();
    assert_eq!(dst16, vec![1.5, -2.25]);
}

#[test]
fn q4k_low_nibble_path_and_scale_index() {
    // d = 1.0, dmin = 0.0, scales[0] = 1 so sub-block 0 has scale 1, all quants 0xFF.
    let mut blk = vec![0u8; 144];
    blk[0..2].copy_from_slice(&f16_bytes(1.0));
    blk[2..4].copy_from_slice(&f16_bytes(0.0));
    blk[4] = 1;
    for b in blk[16..144].iter_mut() {
        *b = 0xFF;
    }
    let mut dst = vec![0.0f32; 256];
    dequantize(GgmlType::Q4K, &blk, &mut dst).unwrap();
    for v in dst[0..32].iter() {
        assert_eq!(*v, 15.0);
    }
    for v in dst[32..256].iter() {
        assert_eq!(*v, 0.0);
    }
}

#[test]
fn q4k_high_scale_branch() {
    // scales[8] = 0x0F exercises the j >= 4 branch of get_scale_min_k4.
    // The 12 scale bytes live at blk[4..16], so scales[8] is blk[12].
    let mut blk = vec![0u8; 144];
    blk[0..2].copy_from_slice(&f16_bytes(1.0));
    blk[2..4].copy_from_slice(&f16_bytes(0.0));
    blk[12] = 0x0F;
    for b in blk[80..112].iter_mut() {
        *b = 0xFF;
    }
    let mut dst = vec![0.0f32; 256];
    dequantize(GgmlType::Q4K, &blk, &mut dst).unwrap();
    for v in dst[128..160].iter() {
        assert_eq!(*v, 225.0);
    }
    for v in dst[160..256].iter() {
        assert_eq!(*v, 0.0);
    }
}

#[test]
fn q6k_first_sub_block() {
    let mut blk = vec![0u8; 210];
    blk[0] = 0x0F;
    blk[192] = 1;
    blk[208..210].copy_from_slice(&f16_bytes(1.0));
    let mut dst = vec![0.0f32; 256];
    dequantize(GgmlType::Q6K, &blk, &mut dst).unwrap();
    // ggml stores the 6-bit quants with a -32 offset, so a zero byte decodes to
    // -32, scaled by sc[is]. Only sc[0] is non-zero here, and it applies to
    // the first 16 elements of the sub-block.
    assert_eq!(dst[0], -17.0);
    for v in dst[1..16].iter() {
        assert_eq!(*v, -32.0);
    }
    for v in dst[16..256].iter() {
        assert_eq!(*v, 0.0);
    }

    // Storing +32 in the two high bits (qh bits 0..1 = 2) decodes to 0, which
    // leaves the first element as the only non-zero one.
    let mut blk = vec![0u8; 210];
    blk[0] = 0x0F;
    blk[192] = 1;
    blk[208..210].copy_from_slice(&f16_bytes(1.0));
    for l in 1..16 {
        blk[128 + l] = 0x02;
    }
    let mut dst = vec![0.0f32; 256];
    dequantize(GgmlType::Q6K, &blk, &mut dst).unwrap();
    assert_eq!(dst[0], -17.0);
    for v in dst[1..256].iter() {
        assert_eq!(*v, 0.0);
    }
}

#[test]
fn zero_blocks_dequantize_to_zero() {
    let mut dst = vec![1.0f32; 256];
    dequantize(GgmlType::Q4K, &vec![0u8; 144], &mut dst).unwrap();
    assert!(dst.iter().all(|v| *v == 0.0));
    let mut dst6 = vec![1.0f32; 256];
    dequantize(GgmlType::Q6K, &vec![0u8; 210], &mut dst6).unwrap();
    assert!(dst6.iter().all(|v| *v == 0.0));
}

#[test]
fn length_mismatch_is_an_error() {
    let mut dst = vec![0.0f32; 256];
    assert!(dequantize(GgmlType::Q4K, &[0u8; 100], &mut dst).is_err());
    let mut bad = vec![0.0f32; 100];
    assert!(dequantize(GgmlType::Q4K, &[0u8; 144], &mut bad).is_err());
}
