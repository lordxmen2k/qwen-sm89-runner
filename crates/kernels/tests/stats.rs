//! What a backend measured, and what a backend that measures nothing says.
//!
//! The counters exist so a run can be explained: how many bytes were moved onto
//! the device, how long the copies took, how long the host waited for the
//! device, and how many kernels were launched. A backend that does not measure
//! says `None`, never a zero: the product prints `unknown` for a number it did
//! not take.

use kernels::{Backend, CpuRefBackend};

/// The CPU reference backend does not measure, so it has no numbers to report.
#[test]
fn a_backend_that_does_not_measure_reports_no_numbers() {
    let backend = CpuRefBackend::new();
    assert_eq!(
        backend.stats(),
        None,
        "a backend that measures nothing must not report zeros"
    );
}

/// The CUDA backend counts what it moves and what it waits for.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn the_card_backend_measures_what_it_uploads_downloads_and_waits_for() {
    let backend = match kernels::CudaBackend::new() {
        Ok(backend) => backend,
        Err(err) => panic!("the card is needed for this test: {err}"),
    };
    backend.reset_stats();
    let before = backend.stats().expect("the card backend measures");

    let bytes = 4096usize;
    let mut buf = backend.alloc(bytes).expect("the buffer");
    backend.upload(&mut buf, &vec![7u8; bytes]).expect("the upload");
    let mut out = vec![0u8; bytes];
    backend.download(&buf, &mut out).expect("the download");
    backend.sync().expect("the wait");

    let after = backend.stats().expect("the card backend measures");
    assert!(
        after.upload_bytes - before.upload_bytes >= bytes as u64,
        "an upload of {bytes} bytes was not counted: {} -> {}",
        before.upload_bytes,
        after.upload_bytes
    );
    assert!(
        after.download_bytes - before.download_bytes >= bytes as u64,
        "a download of {bytes} bytes was not counted: {} -> {}",
        before.download_bytes,
        after.download_bytes
    );
    assert!(
        after.syncs > before.syncs,
        "the wait for the device was not counted: {} -> {}",
        before.syncs,
        after.syncs
    );
    assert_eq!(out, vec![7u8; bytes], "the bytes that came back are not the bytes sent");
}

/// Forgetting the counters starts a measurement from zero.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn forgetting_the_counters_starts_a_measurement_from_zero() {
    let backend = match kernels::CudaBackend::new() {
        Ok(backend) => backend,
        Err(err) => panic!("the card is needed for this test: {err}"),
    };
    let mut buf = backend.alloc(1024).expect("the buffer");
    backend.upload(&mut buf, &vec![1u8; 1024]).expect("the upload");
    assert!(backend.stats().expect("the card backend measures").upload_bytes > 0);

    backend.reset_stats();
    let fresh = backend.stats().expect("the card backend measures");
    assert_eq!(fresh.upload_bytes, 0, "the upload counter was not forgotten");
    assert_eq!(fresh.download_bytes, 0, "the download counter was not forgotten");
    assert_eq!(fresh.syncs, 0, "the wait counter was not forgotten");
    assert_eq!(fresh.launches, 0, "the launch counter was not forgotten");
}

/// A kernel launch is counted, so a reader can tell how many kernels a token
/// costs.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn a_launch_is_counted() {
    let backend = match kernels::CudaBackend::new() {
        Ok(backend) => backend,
        Err(err) => panic!("the card is needed for this test: {err}"),
    };
    backend.reset_stats();
    let before = backend.stats().expect("the card backend measures");

    let n = 256usize;
    let mut x = backend.alloc(n * 4).expect("the buffer");
    backend.upload(&mut x, &vec![0u8; n * 4]).expect("the upload");
    let mut y = backend.alloc(n * 4).expect("the buffer");
    backend.scale(2.0, &x, n, &mut y).expect("the kernel");
    backend.sync().expect("the wait");

    let after = backend.stats().expect("the card backend measures");
    assert!(
        after.launches > before.launches,
        "a kernel was launched and not counted: {} -> {}",
        before.launches,
        after.launches
    );
}
