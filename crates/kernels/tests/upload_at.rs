//! Copying into a place inside a buffer, on both backends.
//!
//! A mixture-of-experts layer gathers the experts a token uses into one buffer,
//! and each expert sits at its own offset. Copying them one at a time into that
//! buffer is what `upload_at` is for: the alternative is a copy on the host
//! into a staging vector first, which for a real model is a gigabyte a token.

use kernels::{Backend, CpuRefBackend};

#[test]
fn the_cpu_reference_copies_into_an_offset_and_leaves_the_rest_alone() {
    let backend = CpuRefBackend::new();
    let mut buf = backend.alloc(12).expect("the buffer");
    backend.upload(&mut buf, &[1u8; 12]).expect("the upload");

    backend.upload_at(&mut buf, 4, &[9, 9, 9, 9]).expect("the copy");

    let mut out = vec![0u8; 12];
    backend.download(&buf, &mut out).expect("the download");
    assert_eq!(
        out,
        vec![1, 1, 1, 1, 9, 9, 9, 9, 1, 1, 1, 1],
        "the copy has to land at the offset and touch nothing else"
    );
}

#[test]
fn a_copy_that_does_not_fit_is_refused_and_leaves_the_buffer_alone() {
    let backend = CpuRefBackend::new();
    let mut buf = backend.alloc(8).expect("the buffer");
    backend.upload(&mut buf, &[3u8; 8]).expect("the upload");

    let refused = backend.upload_at(&mut buf, 6, &[7, 7, 7, 7]);
    assert!(refused.is_err(), "a copy past the end must be refused");

    let mut out = vec![0u8; 8];
    backend.download(&buf, &mut out).expect("the download");
    assert_eq!(out, vec![3u8; 8], "a refused copy must not write anything");
}

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn the_card_copies_into_an_offset_and_leaves_the_rest_alone() {
    let backend = match kernels::CudaBackend::new() {
        Ok(backend) => backend,
        Err(err) => panic!("the card is needed for this test: {err}"),
    };
    let mut buf = backend.alloc(12).expect("the buffer");
    backend.upload(&mut buf, &[1u8; 12]).expect("the upload");

    backend.upload_at(&mut buf, 4, &[9, 9, 9, 9]).expect("the copy");
    backend.sync().expect("the wait");

    let mut out = vec![0u8; 12];
    backend.download(&buf, &mut out).expect("the download");
    assert_eq!(
        out,
        vec![1, 1, 1, 1, 9, 9, 9, 9, 1, 1, 1, 1],
        "the copy has to land at the offset and touch nothing else"
    );
}

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn the_card_refuses_a_copy_that_does_not_fit() {
    let backend = match kernels::CudaBackend::new() {
        Ok(backend) => backend,
        Err(err) => panic!("the card is needed for this test: {err}"),
    };
    let mut buf = backend.alloc(8).expect("the buffer");
    backend.upload(&mut buf, &[3u8; 8]).expect("the upload");

    let refused = backend.upload_at(&mut buf, 6, &[7, 7, 7, 7]);
    assert!(refused.is_err(), "a copy past the end must be refused");

    let mut out = vec![0u8; 8];
    backend.download(&buf, &mut out).expect("the download");
    assert_eq!(out, vec![3u8; 8], "a refused copy must not write anything");
}
