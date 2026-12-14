//! What an upload of an expert costs, from pageable memory and from pinned
//! memory.
//!
//! A token of this model moves 65.6 MiB of experts onto the card and spends
//! 8.4 ms doing it, which is 7.8 GiB/s. Nothing in the crate stages an upload
//! through pinned memory: `upload_at` copies straight from the mapping of the
//! model file, which is pageable, so the driver stages the copy through a
//! buffer of its own. This measures what that costs by timing the same upload
//! from a buffer that is already in memory, and the same upload through a
//! pinned buffer.
//!
//! It is not the same thing as a real upload, and the difference matters: the
//! source of a real upload is a 29.83 GiB file-backed mapping on a machine with
//! 31.7 GiB of memory, so part of the time a real upload takes may be page
//! faults rather than the copy. That is why this prints the rate of a resident
//! buffer beside the rate a decode token reports: if they agree, the copy is
//! the cost and pinned staging would help; if this is much faster, the cost is
//! the file and the fix is somewhere else.
//!
//! The bytes are made once and never rewritten inside the measurement, so
//! neither path pays for filling a buffer it is about to copy.
//!
//! It is ignored because it needs an NVIDIA GPU and the NVIDIA driver:
//!
//! ```powershell
//! cargo test --release -p kernels --test upload_speed -- --ignored --nocapture
//! ```
//!
//! Nothing here asserts a speed: a threshold that blocks a good change is a
//! threshold that has not been measured.

use cudarc::driver::{CudaContext, CudaSlice};

/// The bytes of one expert matrix of the model: the `gate` and the `up` of an
/// expert are 2048x512 of IQ4_XS, and its `down` is 512x2048 of Q4_K.
const EXPERT_BYTES: usize = 557_056;

/// What a decode token of this model moves and how long it takes, from the
/// profile of 2500 tokens: the number this test is read against.
const DECODE_MIB: f64 = 65.6;
const DECODE_MS: f64 = 8.4;

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn an_upload_of_an_expert_is_measured_from_pageable_and_from_pinned_memory() {
    let ctx = CudaContext::new(0).expect("the card is needed for this test");
    let stream = ctx.default_stream();
    let len = EXPERT_BYTES;
    let mut dst: CudaSlice<u8> = stream
        .alloc_zeros::<u8>(len)
        .expect("the buffer on the card");

    // The bytes of the upload, made once. They are never rewritten inside a
    // measurement, so what is timed is the copy and nothing else.
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let host: Vec<u8> = (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as u8
        })
        .collect();

    let rounds = 40u32;

    // A warm-up of each path, so the first copy does not carry the cost of the
    // first touch of a buffer.
    stream
        .memcpy_htod(&host[..], &mut dst)
        .expect("the copy onto the card");
    stream.synchronize().expect("the wait");

    let started = std::time::Instant::now();
    for _ in 0..rounds {
        stream
            .memcpy_htod(&host[..], &mut dst)
            .expect("the copy onto the card");
        stream.synchronize().expect("the wait");
    }
    let pageable = started.elapsed().as_secs_f64() / rounds as f64;

    let mut pinned = unsafe { ctx.alloc_pinned::<u8>(len) }.expect("the pinned buffer");
    {
        let staging = pinned.as_mut_slice().expect("the pinned slice");
        staging.copy_from_slice(&host);
    }
    stream
        .memcpy_htod(&pinned, &mut dst)
        .expect("the copy onto the card");
    stream.synchronize().expect("the wait");

    // The copy into the pinned buffer is inside the time, because a real upload
    // has to make that copy too: the bytes come from the mapping of the file
    // and cannot be handed to the driver where they are.
    let started = std::time::Instant::now();
    for _ in 0..rounds {
        {
            let staging = pinned.as_mut_slice().expect("the pinned slice");
            staging.copy_from_slice(&host);
        }
        stream
            .memcpy_htod(&pinned, &mut dst)
            .expect("the copy onto the card");
        stream.synchronize().expect("the wait");
    }
    let staged = started.elapsed().as_secs_f64() / rounds as f64;

    let mib = len as f64 / (1024.0 * 1024.0);
    let rate = |seconds: f64| mib / 1024.0 / seconds;
    println!("one expert matrix is {len} bytes, {mib:.3} MiB, {rounds} rounds a path");
    println!(
        "  pageable, already in memory: {:.3} ms, {:.2} GiB/s",
        pageable * 1e3,
        rate(pageable)
    );
    println!(
        "  staged through pinned memory: {:.3} ms, {:.2} GiB/s",
        staged * 1e3,
        rate(staged)
    );
    println!(
        "  a decode token moves {DECODE_MIB} MiB of experts in {DECODE_MS} ms, which is {:.2} GiB/s",
        DECODE_MIB / 1024.0 / (DECODE_MS / 1e3)
    );
    println!(
        "  what a token would take at each rate: {:.2} ms pageable, {:.2} ms staged",
        DECODE_MIB / 1024.0 / rate(pageable) * 1e3,
        DECODE_MIB / 1024.0 / rate(staged) * 1e3
    );
}
