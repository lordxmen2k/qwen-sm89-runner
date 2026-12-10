//! What a batched product saves over one GEMV per vector.
//!
//! The prompt path of the model is many vectors against the same weights, and
//! the profile says the card is busy reading those weights. This measures the
//! two ways to do the same work -- one GEMV per vector, and one batched product
//! over all of them -- so the saving is a number of milliseconds per vector and
//! not an argument.
//!
//! It is ignored because it needs an NVIDIA GPU and the NVIDIA driver:
//!
//! ```powershell
//! cargo test --release -p kernels --test gemm_speed -- --ignored --nocapture
//! ```
//!
//! Nothing here asserts a speed: a threshold that blocks a good change is a
//! threshold that has not been measured. The test asserts only that both paths
//! computed the same answer.

use kernels::{Backend, CudaBackend};
use quant::GgmlType;

/// The bytes one row of a weight type occupies.
fn row_bytes(ty: GgmlType, cols: usize) -> usize {
    quant::byte_len(ty.id(), cols as u64).expect("a row of this type has a length")
}

fn xorshift(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn a_batched_product_is_measured_against_one_gemv_per_vector() {
    let backend = match CudaBackend::new() {
        Ok(backend) => backend,
        Err(err) => panic!("the card is needed for this test: {err}"),
    };

    let mut state = 0x1234_5678_9abc_def1u64;
    let mut next = move || {
        state = xorshift(&mut state);
        state
    };

    println!(
        "{:<16} {:<8} {:>5} {:>12} {:>12} {:>8} {:>14}",
        "shape", "type", "batch", "looped ms", "batched ms", "speedup", "weights/s"
    );
    for (ty, label) in [
        (GgmlType::Iq4Xs, "IQ4_XS"),
        (GgmlType::Q4K, "Q4_K"),
        (GgmlType::F32, "F32"),
    ] {
        for (rows, cols) in [(4096usize, 4096usize), (2048, 1024)] {
            let bytes = row_bytes(ty, cols) * rows;
            let weights: Vec<u8> = (0..bytes).map(|_| next() as u8).collect();
            let mut w = backend.alloc(bytes).expect("the weights");
            backend.upload(&mut w, &weights).expect("the upload");

            for batch in [1usize, 4, 8, 16] {
                // One activation buffer and one answer buffer per vector, so the
                // looped path pays a launch per vector and nothing else: no
                // upload inside the measurement.
                let mut xs = Vec::with_capacity(batch);
                let mut ys = Vec::with_capacity(batch);
                for _ in 0..batch {
                    let vector: Vec<u8> = (0..cols)
                        .flat_map(|_| ((next() >> 32) as f32 / u32::MAX as f32 - 0.5).to_le_bytes())
                        .collect();
                    let mut x = backend.alloc(cols * 4).expect("the vector");
                    backend.upload(&mut x, &vector).expect("the upload");
                    xs.push(x);
                    ys.push(backend.alloc(rows * 4).expect("the answer"));
                }
                // The same activations, one after the other, for the batched
                // path.
                let mut x_all = backend.alloc(batch * cols * 4).expect("the activations");
                for (i, x) in xs.iter().enumerate() {
                    let mut raw = vec![0u8; cols * 4];
                    backend.download(x, &mut raw).expect("the download");
                    backend
                        .upload_at(&mut x_all, i * cols * 4, &raw)
                        .expect("the upload");
                }
                let mut y_all = backend.alloc(batch * rows * 4).expect("the answer");

                // A warm-up, so the first launch does not carry the cost of
                // loading the module.
                backend
                    .gemm(ty, &w, rows, cols, batch, &x_all, &mut y_all)
                    .expect("the batched kernel");
                for i in 0..batch {
                    backend
                        .gemv(ty, &w, rows, cols, &xs[i], &mut ys[i])
                        .expect("the kernel");
                }
                backend.sync().expect("the wait");

                let rounds = 20u32;
                let started = std::time::Instant::now();
                for _ in 0..rounds {
                    for i in 0..batch {
                        backend
                            .gemv(ty, &w, rows, cols, &xs[i], &mut ys[i])
                            .expect("the kernel");
                    }
                    backend.sync().expect("the wait");
                }
                let looped = started.elapsed().as_secs_f64() / rounds as f64;

                let started = std::time::Instant::now();
                for _ in 0..rounds {
                    backend
                        .gemm(ty, &w, rows, cols, batch, &x_all, &mut y_all)
                        .expect("the batched kernel");
                    backend.sync().expect("the wait");
                }
                let batched = started.elapsed().as_secs_f64() / rounds as f64;

                println!(
                    "{:<16} {:<8} {:>5} {:>12.4} {:>12.4} {:>7.2}x {:>13.1}G",
                    format!("{rows}x{cols}"),
                    label,
                    batch,
                    looped * 1e3,
                    batched * 1e3,
                    looped / batched,
                    (bytes as f64 / (1024.0 * 1024.0 * 1024.0)) / batched,
                );

                // Both paths computed the same thing: the answer of vector `i`
                // is the same in the looped buffers and in the batched one.
                for i in 0..batch {
                    let mut one = vec![0u8; rows * 4];
                    backend.download(&ys[i], &mut one).expect("the download");
                    let mut raw = vec![0u8; batch * rows * 4];
                    backend.download(&y_all, &mut raw).expect("the download");
                    let at = i * rows * 4;
                    assert_eq!(
                        one[..],
                        raw[at..at + rows * 4],
                        "{label} {rows}x{cols} batch {batch}: vector {i} differs between the paths"
                    );
                }
            }
        }
    }
}
