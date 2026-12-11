//! How fast the GEMV moves the weights of the three regions that dominate a
//! token of the real model.
//!
//! The region table of the profile says the head, the mixers and the delta net
//! are the device regions that cost the most, and each of them is mostly one
//! GEMV over a weight of the file. This measures those exact shapes, so a
//! change to the kernel can be read against the same numbers the profile is
//! built from instead of against a shape the model never reads.
//!
//! It is ignored because it needs an NVIDIA GPU and the NVIDIA driver:
//!
//! ```powershell
//! cargo test --release -p kernels --test hot_shapes -- --ignored --nocapture
//! ```
//!
//! Nothing here asserts a speed: a threshold that blocks a good change is a
//! threshold that has not been measured. The test asserts only that the kernel
//! wrote an answer.

use kernels::{Backend, CudaBackend};
use quant::GgmlType;

/// The bytes one row of a weight type occupies.
fn row_bytes(ty: GgmlType, cols: usize) -> usize {
    quant::byte_len(ty.id(), cols as u64).expect("a row of this type has a length")
}

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn the_weights_of_the_hot_regions_are_measured_in_bytes_per_second() {
    let backend = match CudaBackend::new() {
        Ok(backend) => backend,
        Err(err) => panic!("the card is needed for this test: {err}"),
    };

    let mut state = 0x1234_5678_9abc_def1u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 32) as u32
    };

    // Every shape here is read from the GGUF of Qwen4-35B-A3B-UD-IQ4_XS: the
    // output projection, the two projections of a hyper-connection mixer, and
    // the three projections of a gated delta net.
    let shapes: [(&str, GgmlType, usize, usize); 6] = [
        ("head  output.weight", GgmlType::Q6K, 248_320, 2048),
        ("mixer hc_down_inject", GgmlType::Q8_0, 260, 8192),
        ("mixer hc_up", GgmlType::Q6K, 8192, 256),
        ("delta attn_qkv_gate", GgmlType::Q5K, 12_288, 2048),
        ("delta ssm_out", GgmlType::Q8_0, 2048, 4096),
        ("delta ssm_beta_alpha", GgmlType::Q8_0, 64, 2048),
    ];

    println!("region                  rows x cols    type      bytes    per call     rate");
    for (label, ty, rows, cols) in shapes {
        let bytes = row_bytes(ty, cols) * rows;
        let weights: Vec<u8> = (0..bytes).map(|_| next() as u8).collect();
        let vector: Vec<u8> = (0..cols)
            .flat_map(|_| (next() as f32 / u32::MAX as f32 - 0.5).to_le_bytes())
            .collect();

        let mut w = backend.alloc(bytes).expect("the weights");
        backend.upload(&mut w, &weights).expect("the upload");
        let mut xv = backend.alloc(cols * 4).expect("the vector");
        backend.upload(&mut xv, &vector).expect("the upload");
        let mut y = backend.alloc(rows * 4).expect("the answer");

        // A warm-up, so the first launch does not carry the cost of loading
        // the module.
        backend
            .gemv(ty, &w, rows, cols, &xv, &mut y)
            .expect("the kernel");
        backend.sync().expect("the wait");

        let rounds = 50u32;
        let started = std::time::Instant::now();
        for _ in 0..rounds {
            backend
                .gemv(ty, &w, rows, cols, &xv, &mut y)
                .expect("the kernel");
        }
        backend.sync().expect("the wait");
        let seconds = started.elapsed().as_secs_f64();

        let per_call = seconds / rounds as f64;
        let gib = bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        println!(
            "{label:<22} {rows:>6} x {cols:<5} {ty:?}  {:>7.1} MiB  {:>8.3} ms  {:>8.2} GiB/s",
            bytes as f64 / (1024.0 * 1024.0),
            per_call * 1e3,
            gib / per_call
        );

        let mut raw = vec![0u8; rows * 4];
        backend.download(&y, &mut raw).expect("the download");
        assert!(
            raw.iter().any(|byte| *byte != 0),
            "the kernel wrote nothing for {label}"
        );
    }
}
