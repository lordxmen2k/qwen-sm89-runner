//! The batched kernels on the card, against the CPU reference.
//!
//! They are ignored because they need an NVIDIA GPU and the NVIDIA driver:
//!
//! ```powershell
//! cargo test --release -p kernels --test cuda_gather -- --ignored --nocapture
//! ```

use kernels::{Backend, CpuRefBackend, CudaBackend};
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

/// Blocks of a type whose halves are finite, so a dot over them is a number.
fn random_blocks(ty: GgmlType, blocks: usize, seed: u64) -> Vec<u8> {
    let mut state = seed | 1;
    let size = ty.type_size();
    let mut out = vec![0u8; blocks * size];
    for byte in out.iter_mut() {
        *byte = xorshift(&mut state) as u8;
    }
    for b in 0..blocks {
        let at = b * size;
        let d = half::f16::from_f32(0.03125).to_le_bytes();
        match ty {
            GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q4_1 | GgmlType::Q5_1 => {
                out[at..at + 2].copy_from_slice(&d);
                out[at + 2..at + 4].copy_from_slice(&d);
            }
            GgmlType::Q2K => {
                out[at + 80..at + 82].copy_from_slice(&d);
                out[at + 82..at + 84].copy_from_slice(&d);
            }
            GgmlType::Q6K => out[at + 208..at + 210].copy_from_slice(&d),
            GgmlType::Q3K => out[at + 108..at + 110].copy_from_slice(&d),
            GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Q8_0 => out[at..at + 2].copy_from_slice(&d),
            GgmlType::F32 => {
                // Four bytes read as a float have to be a number a dot product
                // can be compared on, so they are written as one.
                for c in 0..(size / 4) {
                    let v = (xorshift(&mut state) >> 40) as f32 / ((1u64 << 24) as f32) - 0.5;
                    out[at + c * 4..at + c * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
            _ => {}
        }
    }
    out
}

fn assert_close(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}: the length");
    for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        let scale = w.abs().max(1.0);
        assert!(
            (g - w).abs() <= 1e-3 * scale,
            "{what}: element {i} is {g} and the reference is {w}"
        );
    }
}

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn a_gather_on_the_card_matches_the_cpu_reference() {
    let cpu = CpuRefBackend::new();
    let gpu = CudaBackend::new().expect("the card");

    for (ty, label, rows, cols) in [
        (GgmlType::Q4K, "Q4_K", 4usize, 256usize),
        (GgmlType::Q6K, "Q6_K", 3, 256),
        (GgmlType::Q8_0, "Q8_0", 5, 64),
        (GgmlType::F32, "F32", 4, 64),
    ] {
        let count = 3usize;
        let row_bytes = quant::byte_len(ty.id(), cols as u64).expect("a row");
        let blocks = rows * cols / ty.block_size();
        let bytes = random_blocks(ty, blocks * count, 91);
        let mut state = 92u64;
        // One vector per expert, all different, so a kernel that read the
        // first vector for every expert would not agree with the reference.
        let xs: Vec<f32> = (0..cols * count)
            .map(|_| (xorshift(&mut state) >> 40) as f32 / ((1u64 << 24) as f32) - 0.5)
            .collect();
        // The experts in the order a routing would not choose.
        let offsets: Vec<u64> = vec![(2 * rows * row_bytes) as u64, 0, (rows * row_bytes) as u64];

        let mut cw = cpu.alloc(bytes.len()).unwrap();
        cpu.upload(&mut cw, &bytes).unwrap();
        let mut cx = cpu.alloc(cols * count * 4).unwrap();
        cpu.upload(&mut cx, &f32_bytes(&xs)).unwrap();
        let mut cy = cpu.alloc(count * rows * 4).unwrap();

        let mut gw = gpu.alloc(bytes.len()).unwrap();
        gpu.upload(&mut gw, &bytes).unwrap();
        let mut gx = gpu.alloc(cols * count * 4).unwrap();
        gpu.upload(&mut gx, &f32_bytes(&xs)).unwrap();
        let mut gy = gpu.alloc(count * rows * 4).unwrap();

        // A stride of zero gives every expert the same vector, and a stride of
        // `cols` gives each of them its own: the two cases a mixture-of-experts
        // layer needs, and the second is the one that has to be right.
        for stride in [0usize, cols] {
            cpu.gemv_gather(ty, &cw, &offsets, rows, cols, count, stride, &cx, &mut cy)
                .unwrap();
            let mut raw = vec![0u8; count * rows * 4];
            cpu.download(&cy, &mut raw).unwrap();
            let want = read_f32(&raw);

            gpu.gemv_gather(ty, &gw, &offsets, rows, cols, count, stride, &gx, &mut gy)
                .unwrap();
            gpu.sync().unwrap();
            let mut raw = vec![0u8; count * rows * 4];
            gpu.download(&gy, &mut raw).unwrap();
            let got = read_f32(&raw);

            assert_close(&format!("gemv_gather {label} stride {stride}"), &got, &want);
        }
    }
}

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn a_weighted_sum_on_the_card_matches_the_cpu_reference() {
    let cpu = CpuRefBackend::new();
    let gpu = CudaBackend::new().expect("the card");

    let len = 2048usize;
    let count = 8usize;
    let mut state = 93u64;
    let inputs: Vec<f32> = (0..len * count)
        .map(|_| (xorshift(&mut state) >> 40) as f32 / ((1u64 << 24) as f32) - 0.5)
        .collect();
    let weights: Vec<f32> = (0..count)
        .map(|_| (xorshift(&mut state) >> 40) as f32 / ((1u64 << 24) as f32))
        .collect();

    let mut cx = cpu.alloc(len * count * 4).unwrap();
    cpu.upload(&mut cx, &f32_bytes(&inputs)).unwrap();
    let mut cw = cpu.alloc(count * 4).unwrap();
    cpu.upload(&mut cw, &f32_bytes(&weights)).unwrap();
    let mut cy = cpu.alloc(len * 4).unwrap();
    cpu.weighted_sum(&cx, &cw, len, count, &mut cy).unwrap();
    let mut raw = vec![0u8; len * 4];
    cpu.download(&cy, &mut raw).unwrap();
    let want = read_f32(&raw);

    let mut gx = gpu.alloc(len * count * 4).unwrap();
    gpu.upload(&mut gx, &f32_bytes(&inputs)).unwrap();
    let mut gw = gpu.alloc(count * 4).unwrap();
    gpu.upload(&mut gw, &f32_bytes(&weights)).unwrap();
    let mut gy = gpu.alloc(len * 4).unwrap();
    gpu.weighted_sum(&gx, &gw, len, count, &mut gy).unwrap();
    gpu.sync().unwrap();
    let mut raw = vec![0u8; len * 4];
    gpu.download(&gy, &mut raw).unwrap();
    let got = read_f32(&raw);

    assert_close("weighted_sum", &got, &want);
}

/// The window form on the card: one launch for every row, each row the plain
/// weighted sum of the lists it owns to the last bit, and a row whose lists
/// reach past the end is refused rather than read.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn a_weighted_sum_of_every_row_on_the_card_matches_the_rows_on_their_own() {
    let gpu = CudaBackend::new().expect("the card");

    let (rows, len) = (5usize, 2048usize);
    let mut state = 131u64;
    let mut next = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|_| (xorshift(&mut state) >> 40) as f32 / ((1u64 << 24) as f32) - 0.5)
            .collect()
    };
    // Six lists: row 0 owns three, row 1 owns none, row 2 owns one, row 3 owns
    // two and row 4 owns none.
    let first = [0u32, 3, 3, 4, 6];
    let counts = [3u32, 0, 1, 2, 0];
    let inputs = next(6 * len);
    let weights = next(6);

    let gx = gpu.upload_bytes(&f32_bytes(&inputs)).unwrap();
    let gw = gpu.upload_bytes(&f32_bytes(&weights)).unwrap();
    let mut first_of = gpu.alloc_bytes(rows * 4).unwrap();
    let mut count_of = gpu.alloc_bytes(rows * 4).unwrap();
    let mut gy = gpu.alloc_bytes(rows * len * 4).unwrap();
    gpu.weighted_sum_rows(
        &gx,
        &gw,
        &first,
        &counts,
        &mut first_of,
        &mut count_of,
        rows,
        len,
        &mut gy,
    )
    .unwrap();
    gpu.sync().unwrap();
    let mut raw = vec![0u8; rows * len * 4];
    gpu.download_bytes(&gy, &mut raw).unwrap();
    let got = read_f32(&raw);

    for t in 0..rows {
        let f = first[t] as usize;
        let n = counts[t] as usize;
        let at = t * len;
        if n == 0 {
            assert!(
                got[at..at + len].iter().all(|v| *v == 0.0),
                "row {t} owns no list and must be zero"
            );
            continue;
        }
        let row_x = gpu
            .upload_bytes(&f32_bytes(&inputs[f * len..(f + n) * len]))
            .unwrap();
        let row_w = gpu.upload_bytes(&f32_bytes(&weights[f..f + n])).unwrap();
        let mut alone = gpu.alloc_bytes(len * 4).unwrap();
        gpu.weighted_sum(&row_x, &row_w, len, n, &mut alone)
            .unwrap();
        gpu.sync().unwrap();
        let mut raw = vec![0u8; len * 4];
        gpu.download_bytes(&alone, &mut raw).unwrap();
        let want = read_f32(&raw);
        for i in 0..len {
            assert_eq!(
                got[at + i].to_bits(),
                want[i].to_bits(),
                "row {t} element {i}: the window gave {}, the row on its own gave {}",
                got[at + i],
                want[i]
            );
        }
    }

    // A row that owns a list past the end of the inputs is refused.
    let mut out = gpu.alloc_bytes(len * 4).unwrap();
    let refused = gpu.weighted_sum_rows(
        &gx,
        &gw,
        &[0u32],
        &[7u32],
        &mut first_of,
        &mut count_of,
        1,
        len,
        &mut out,
    );
    assert!(
        refused.is_err(),
        "a list past the end of the inputs must be refused, got {refused:?}"
    );
}

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn an_axpy_on_the_card_adds_in_place() {
    let gpu = CudaBackend::new().expect("the card");
    let x = vec![1.0f32, 2.0, 3.0, 4.0];
    let mut gx = gpu.alloc(16).unwrap();
    gpu.upload(&mut gx, &f32_bytes(&x)).unwrap();
    let mut gy = gpu.alloc(16).unwrap();
    gpu.upload(&mut gy, &f32_bytes(&[10.0, 20.0, 30.0, 40.0]))
        .unwrap();
    gpu.axpy(2.0, &gx, &mut gy, 4).unwrap();
    gpu.sync().unwrap();
    let mut raw = vec![0u8; 16];
    gpu.download(&gy, &mut raw).unwrap();
    assert_eq!(read_f32(&raw), vec![12.0, 24.0, 36.0, 48.0]);
}
