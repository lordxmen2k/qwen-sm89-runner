//! What one kernel launch costs the host, measured rather than assumed.
//!
//! The launches of a token are counted, and the count alone says nothing about
//! the time: a launch is cheap or dear depending on the driver, the number of
//! arguments and the work the host does around it. This measures the launch
//! path of this backend — the checks, the argument builder and the launch
//! itself — so the worth of cutting launches is a number and not a hope.
//!
//! It is ignored because it needs a card:
//!
//! ```powershell
//! cargo test --release -p kernels --test launch_cost -- --ignored --nocapture
//! ```

use std::time::Instant;

use kernels::Backend;

/// The launches one token of the 35B costs, so the measurement is reported in
/// the unit the question is asked in.
const LAUNCHES_OF_A_TOKEN: usize = 3440;

/// How many times the measurement is repeated, so one noisy run does not decide.
const ROUNDS: usize = 5;

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn the_host_cost_of_a_kernel_launch_is_measured() {
    let backend = match kernels::CudaBackend::new() {
        Ok(backend) => backend,
        Err(err) => panic!("the card is needed for this test: {err}"),
    };

    // A buffer small enough that the device work of a launch is nothing next to
    // the cost of the launch itself.
    let n = 256usize;
    let mut x = backend.alloc(n * 4).expect("the buffer");
    backend
        .upload(&mut x, &vec![1u8; n * 4])
        .expect("the upload");
    let mut y = backend.alloc(n * 4).expect("the buffer");
    backend.sync().expect("the wait");

    let mut host_nanos = Vec::with_capacity(ROUNDS);
    let mut with_wait_nanos = Vec::with_capacity(ROUNDS);
    for _ in 0..ROUNDS {
        let started = Instant::now();
        for _ in 0..LAUNCHES_OF_A_TOKEN {
            backend.scale(2.0, &x, n, &mut y).expect("the kernel");
        }
        let launched = started.elapsed();
        backend.sync().expect("the wait");
        let waited = started.elapsed();
        host_nanos.push(launched.as_nanos() as f64);
        with_wait_nanos.push(waited.as_nanos() as f64);
    }

    let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len() as f64;
    let host = mean(&host_nanos);
    let total = mean(&with_wait_nanos);
    println!(
        "{LAUNCHES_OF_A_TOKEN} launches: {:.2} ms of host time ({:.2} us a launch), \
         {:.2} ms once the device has finished",
        host / 1e6,
        host / LAUNCHES_OF_A_TOKEN as f64 / 1e3,
        total / 1e6
    );
    println!(
        "a token that launched {LAUNCHES_OF_A_TOKEN} kernels would spend {:.2} ms of its \
         host time in launches alone",
        host / 1e6
    );

    let stats = backend.stats().expect("the card backend measures");
    assert!(
        stats.launches >= (LAUNCHES_OF_A_TOKEN * ROUNDS) as u64,
        "the launches were not all counted: {}",
        stats.launches
    );
}
