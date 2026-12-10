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

/// A backend that does not measure counts no kernel by name either.
#[test]
fn a_backend_that_does_not_measure_counts_no_kernel_by_name() {
    let backend = CpuRefBackend::new();
    assert_eq!(
        backend.launch_histogram(),
        None,
        "a backend that measures nothing must not report an empty histogram as a measurement"
    );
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
    backend
        .upload(&mut x, &vec![0u8; n * 4])
        .expect("the upload");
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

/// The launches are counted under the name of the kernel that was launched, so
/// a reader can tell which kernel the launches of a token were spent on.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn a_launch_is_counted_under_the_name_of_its_kernel() {
    let backend = match kernels::CudaBackend::new() {
        Ok(backend) => backend,
        Err(err) => panic!("the card is needed for this test: {err}"),
    };
    backend.reset_stats();

    let n = 256usize;
    let mut x = backend.alloc(n * 4).expect("the buffer");
    backend
        .upload(&mut x, &vec![0u8; n * 4])
        .expect("the upload");
    let mut y = backend.alloc(n * 4).expect("the buffer");
    backend.scale(2.0, &x, n, &mut y).expect("the kernel");
    backend.sync().expect("the wait");

    let names = backend
        .launch_histogram()
        .expect("the card backend counts its launches by name");
    let counted = names
        .iter()
        .find(|(name, _)| name == "vecadd_scale")
        .map(|(_, count)| *count);
    assert_eq!(
        counted,
        Some(1),
        "the one launch of vecadd_scale was not counted once under its name: {names:?}"
    );
}

/// The names add up to the launches, so no launch is counted twice and none is
/// lost between the two counters.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn the_names_of_the_kernels_add_up_to_the_launches() {
    let backend = match kernels::CudaBackend::new() {
        Ok(backend) => backend,
        Err(err) => panic!("the card is needed for this test: {err}"),
    };
    backend.reset_stats();

    let n = 256usize;
    let mut x = backend.alloc(n * 4).expect("the buffer");
    backend
        .upload(&mut x, &vec![3u8; n * 4])
        .expect("the upload");
    let mut y = backend.alloc(n * 4).expect("the buffer");
    backend.scale(2.0, &x, n, &mut y).expect("the kernel");
    // A range copy between two buffers is one launch: the two ranges cannot
    // alias, so no snapshot is taken.
    backend.copy_range(&x, 0, &mut y, 0, n).expect("the copy");
    backend.sync().expect("the wait");

    let stats = backend.stats().expect("the card backend measures");
    let names = backend
        .launch_histogram()
        .expect("the card backend counts its launches by name");
    let sum: u64 = names.iter().map(|(_, count)| *count).sum();
    assert_eq!(
        sum, stats.launches,
        "the launches by name do not add up to the launches: {names:?}"
    );
    let copies = names
        .iter()
        .find(|(name, _)| name == "copy_range")
        .map(|(_, count)| *count);
    assert_eq!(
        copies,
        Some(1),
        "a range copy between two buffers is one launch of copy_range: {names:?}"
    );
}

/// A copy between two buffers costs one launch, because the two ranges cannot
/// alias and the copy needs no snapshot.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn a_range_copy_between_two_buffers_is_one_launch() {
    let backend = match kernels::CudaBackend::new() {
        Ok(backend) => backend,
        Err(err) => panic!("the card is needed for this test: {err}"),
    };
    backend.reset_stats();

    let n = 256usize;
    let mut x = backend.alloc(n * 4).expect("the buffer");
    backend
        .upload(&mut x, &vec![9u8; n * 4])
        .expect("the upload");
    let mut y = backend.alloc(n * 4).expect("the buffer");
    backend.copy_range(&x, 0, &mut y, 0, n).expect("the copy");
    backend.sync().expect("the wait");

    let names = backend
        .launch_histogram()
        .expect("the card backend counts its launches by name");
    let copies = names
        .iter()
        .find(|(name, _)| name == "copy_range")
        .map(|(_, count)| *count);
    assert_eq!(
        copies,
        Some(1),
        "the copy was not one launch of copy_range: {names:?}"
    );

    // And the copy still moved the bytes it names.
    let mut out = vec![0u8; n * 4];
    backend.download(&y, &mut out).expect("the download");
    assert_eq!(out, vec![9u8; n * 4], "the copy did not move the bytes");
}

/// Forgetting the counters forgets the names of the kernels as well.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn forgetting_the_counters_forgets_the_names_of_the_kernels() {
    let backend = match kernels::CudaBackend::new() {
        Ok(backend) => backend,
        Err(err) => panic!("the card is needed for this test: {err}"),
    };

    let n = 256usize;
    let mut x = backend.alloc(n * 4).expect("the buffer");
    backend
        .upload(&mut x, &vec![0u8; n * 4])
        .expect("the upload");
    let mut y = backend.alloc(n * 4).expect("the buffer");
    backend.scale(2.0, &x, n, &mut y).expect("the kernel");
    backend.sync().expect("the wait");
    assert!(
        !backend
            .launch_histogram()
            .expect("the card backend counts its launches by name")
            .is_empty(),
        "the launch was not counted by name before the counters were forgotten"
    );

    backend.reset_stats();
    let names = backend
        .launch_histogram()
        .expect("the card backend counts its launches by name");
    assert!(
        names.is_empty(),
        "the names of the kernels were not forgotten: {names:?}"
    );
}
