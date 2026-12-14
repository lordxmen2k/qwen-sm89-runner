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

/// The dense products of the model at the shapes it asks for, and what each
/// one costs.
///
/// A prompt of this model is forty layers of a handful of dense products
/// beside the experts, and the regions report says those products are a little
/// over half of the time a prompt takes. Nothing here asserts a speed: a
/// threshold that blocks a good change is a threshold that has not been
/// measured. What it asserts is that the first vector of a batched product is
/// the answer a gemv computes, so a number printed here is the time of a
/// kernel that is right.
///
/// The last column is not a measurement. It is the count of the two things a
/// warp does for a row -- the multiply-adds, and the five shuffles a butterfly
/// costs for every vector of the batch -- so a shape whose shuffles are a large
/// share of its arithmetic can be told from one whose are not.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn the_dense_products_of_the_model_are_measured_at_their_shapes() {
    let backend = match CudaBackend::new() {
        Ok(backend) => backend,
        Err(err) => panic!("the card is needed for this test: {err}"),
    };

    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        state = xorshift(&mut state);
        state
    };

    // Every dense product a layer asks for, at the shape it asks for: the rows
    // are the width of the answer and the cols the width of the input. The
    // names are the tensors of the model file.
    let shapes: &[(&str, GgmlType, usize, usize)] = &[
        ("attn_qkv_gate", GgmlType::Q5K, 12288, 2048),
        ("ssm_out", GgmlType::Q8_0, 2048, 4096),
        ("attn_q", GgmlType::Q8_0, 8192, 2048),
        ("attn_k", GgmlType::Q8_0, 512, 2048),
        ("attn_output", GgmlType::Q8_0, 2048, 4096),
        ("hc_attn_up", GgmlType::Q6K, 8192, 256),
        ("hc_attn_down_inject", GgmlType::Q8_0, 260, 8192),
        ("shexp_gate", GgmlType::Q8_0, 512, 2048),
        ("shexp_down", GgmlType::Q8_0, 2048, 512),
        ("indexer_q_proj", GgmlType::Bf16, 512, 2048),
    ];

    println!(
        "{:<22} {:<7} {:>12} {:>10} {:>10} {:>10} {:>11} {:>9} {:>9}",
        "tensor", "type", "shape", "ms", "TFLOP/s", "GB/s", "shuf/FMA", "gemv ms", "gemv GB/s"
    );
    for (label, ty, rows, cols) in shapes.iter().copied() {
        let batch = 16usize;
        let bytes = row_bytes(ty, cols) * rows;
        let weights: Vec<u8> = (0..bytes).map(|_| next() as u8).collect();
        let mut w = backend.alloc(bytes).expect("the weights");
        backend.upload(&mut w, &weights).expect("the upload");

        let vector: Vec<u8> = (0..cols)
            .flat_map(|_| ((next() >> 32) as f32 / u32::MAX as f32 - 0.5).to_le_bytes())
            .collect();
        let mut x_one = backend.alloc(cols * 4).expect("the vector");
        backend.upload(&mut x_one, &vector).expect("the upload");
        let mut y_one = backend.alloc(rows * 4).expect("the answer");

        // The same vector in every row of the batch, so the answer of the first
        // vector of the batch is the answer of a gemv over `x_one`.
        let mut x_all = backend.alloc(batch * cols * 4).expect("the activations");
        for i in 0..batch {
            backend
                .upload_at(&mut x_all, i * cols * 4, &vector)
                .expect("the upload");
        }
        let mut y_all = backend.alloc(batch * rows * 4).expect("the answer");

        // A warm-up, so the first launch does not carry the cost of loading the
        // module.
        backend
            .gemm(ty, &w, rows, cols, batch, &x_all, &mut y_all)
            .expect("the batched kernel");
        backend.sync().expect("the wait");

        let rounds = 20u32;
        let started = std::time::Instant::now();
        for _ in 0..rounds {
            backend
                .gemm(ty, &w, rows, cols, batch, &x_all, &mut y_all)
                .expect("the batched kernel");
            backend.sync().expect("the wait");
        }
        let each = started.elapsed().as_secs_f64() / rounds as f64;

        // The same weights against one vector, which is what a token of the
        // decode path asks for. A decode token reads every weight once and does
        // a sixteenth of the arithmetic, so this is the column that says what
        // a token pays for the tensor and not what a prompt pays.
        backend
            .gemv(ty, &w, rows, cols, &x_one, &mut y_one)
            .expect("the kernel");
        backend.sync().expect("the wait");
        let started = std::time::Instant::now();
        for _ in 0..rounds {
            backend
                .gemv(ty, &w, rows, cols, &x_one, &mut y_one)
                .expect("the kernel");
            backend.sync().expect("the wait");
        }
        let one_each = started.elapsed().as_secs_f64() / rounds as f64;

        // A warp owns one row, so it does `cols * batch` multiply-adds for it:
        // every element of the row against every vector of the batch. It closes
        // the row with a butterfly over its 32 lanes, and that is five shuffles
        // for each of the `batch` answers.
        let fma_a_warp = cols as f64 * batch as f64;
        let shuffles_a_warp = 5.0 * batch as f64;

        println!(
            "{:<22} {:<7} {:>12} {:>10.4} {:>10.2} {:>10.1} {:>11.4} {:>9.4} {:>9.1}",
            label,
            format!("{ty:?}"),
            format!("{rows}x{cols}"),
            each * 1e3,
            2.0 * batch as f64 * rows as f64 * cols as f64 / each / 1e12,
            bytes as f64 / each / 1e9,
            shuffles_a_warp / fma_a_warp,
            one_each * 1e3,
            bytes as f64 / one_each / 1e9,
        );

        backend
            .gemv(ty, &w, rows, cols, &x_one, &mut y_one)
            .expect("the kernel");
        backend.sync().expect("the wait");
        let mut one = vec![0u8; rows * 4];
        backend.download(&y_one, &mut one).expect("the download");
        let mut all = vec![0u8; batch * rows * 4];
        backend.download(&y_all, &mut all).expect("the download");
        assert_eq!(
            one[..],
            all[..rows * 4],
            "{label} {rows}x{cols}: the first vector of the batch differs from a gemv"
        );
    }
}
