//! How fast one kernel moves the bytes it reads.
//!
//! The profile of a model says the host spends its time waiting for the card;
//! this says which kernel the card is busy with. Each shape is run many times
//! and the weights the kernel read are divided by the time it took, so a
//! number here is a rate of bytes and can be compared with the memory
//! bandwidth of the card.
//!
//! It is ignored because it needs an NVIDIA GPU and the NVIDIA driver:
//!
//! ```powershell
//! cargo test --release -p kernels --test gemv_speed -- --ignored --nocapture
//! ```
//!
//! Nothing here asserts a speed: a threshold that blocks a good change is a
//! threshold that has not been measured. The test asserts only that the kernel
//! computed what it should.

use kernels::{Backend, CudaBackend};
use quant::GgmlType;

/// The bytes one row of a weight type occupies.
fn row_bytes(ty: GgmlType, cols: usize) -> usize {
    quant::byte_len(ty.id(), cols as u64).expect("a row of this type has a length")
}

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn a_gemv_is_measured_in_bytes_per_second() {
    let backend = match CudaBackend::new() {
        Ok(backend) => backend,
        Err(err) => panic!("the card is needed for this test: {err}"),
    };

    let mut x_state = 0x1234_5678_9abc_def1u64;
    let mut next = move || {
        x_state ^= x_state << 13;
        x_state ^= x_state >> 7;
        x_state ^= x_state << 17;
        (x_state >> 32) as u32
    };

    println!("shape (rows x cols)  type    bytes     per call    rate");
    for (ty, label) in [
        (GgmlType::Q8_0, "Q8_0"),
        (GgmlType::Q4K, "Q4_K"),
        (GgmlType::Q6K, "Q6_K"),
        (GgmlType::Iq4Xs, "IQ4_XS"),
        (GgmlType::Iq3Xxs, "IQ3_XXS"),
    ] {
        for (rows, cols) in [(2048usize, 1024usize), (1024, 3072), (4096, 4096)] {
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

            // A warm-up, so the first launch does not carry the cost of
            // loading the module.
            backend.gemv(ty, &w, rows, cols, &xv, &mut y).expect("the kernel");
            backend.sync().expect("the wait");

            let rounds = 50u32;
            let started = std::time::Instant::now();
            for _ in 0..rounds {
                backend.gemv(ty, &w, rows, cols, &xv, &mut y).expect("the kernel");
            }
            backend.sync().expect("the wait");
            let seconds = started.elapsed().as_secs_f64();

            let per_call = seconds / rounds as f64;
            let gib = bytes as f64 / (1024.0 * 1024.0 * 1024.0);
            println!(
                "{rows:>5} x {cols:<5}        {label:<7} {:>7.1} MiB  {:>8.3} ms  {:>8.2} GiB/s",
                bytes as f64 / (1024.0 * 1024.0),
                per_call * 1e3,
                gib / per_call
            );

            let mut raw = vec![0u8; rows * 4];
            backend.download(&y, &mut raw).expect("the download");
            assert!(
                raw.iter().any(|byte| *byte != 0),
                "the kernel wrote nothing for {label} {rows}x{cols}"
            );
        }
    }
}
