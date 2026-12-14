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
//!
//! The two tests here measure the same card, and a card that is doing two
//! things at once measures neither: the first run of this file in parallel
//! reported a pageable rate of 0.68 GiB/s, which is the two copies sharing a
//! bus. So a test takes the lock below before it opens the card and keeps it
//! until it is done.

use cudarc::driver::{CudaContext, CudaSlice};
use std::sync::{Arc, Mutex, MutexGuard};

/// The card, which the tests of this file may only use one at a time.
static CARD: Mutex<()> = Mutex::new(());

/// The lock that keeps two measurements off the card at once.
///
/// A test that failed while it held the lock leaves it poisoned, and the next
/// test takes it anyway: the lock is here to keep the measurements apart, not
/// to report that a test failed.
fn card() -> MutexGuard<'static, ()> {
    CARD.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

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
    let _card = card();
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

/// Whether a copy from pageable memory waits for the stream, and a copy from
/// pinned memory does not.
///
/// A token of this model spends 8.4 ms moving experts onto the card while the
/// device has 15.4 ms of work to do. If the copy could overlap that work the
/// two would cost one token's time instead of the sum, and a token would go
/// from 30 ms to about 22 ms. Whether it can depends on one thing: the driver
/// documents that `cuMemcpyHtoDAsync` from pageable memory synchronises the
/// stream before it starts the copy, and that it does not for pinned memory.
///
/// This measures it. A chain of device-to-device copies is queued, which is
/// work the device does for a known time, and then a copy of an expert is
/// issued while that chain is still running. The time the host spends inside
/// the call is what is printed: if it is the length of the chain, the copy
/// waited for the device and nothing overlaps; if it is close to nothing, the
/// copy was queued behind the chain and overlaps it.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn a_copy_from_pageable_memory_waits_for_the_stream_and_one_from_pinned_memory_does_not() {
    let _card = card();
    let ctx = CudaContext::new(0).expect("the card is needed for this test");
    let stream = ctx.default_stream();
    let len = EXPERT_BYTES;

    // Two buffers big enough that a chain of copies between them is work the
    // device does for a time worth measuring.
    let big = 64 << 20;
    let a = stream.alloc_zeros::<u8>(big).expect("the first buffer");
    let mut b = stream.alloc_zeros::<u8>(big).expect("the second buffer");
    let mut dst: CudaSlice<u8> = stream
        .alloc_zeros::<u8>(len)
        .expect("the buffer on the card");
    let host: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();

    let copies = 40usize;
    let chain =
        |stream: &Arc<cudarc::driver::CudaStream>, a: &CudaSlice<u8>, b: &mut CudaSlice<u8>| {
            for _ in 0..copies {
                stream.memcpy_dtod(a, b).expect("the copy on the card");
            }
        };

    // The chain alone, so its length is a measured number and not an estimate.
    let started = std::time::Instant::now();
    chain(&stream, &a, &mut b);
    stream.synchronize().expect("the wait");
    let chain_seconds = started.elapsed().as_secs_f64();

    // The same chain, then a copy from pageable memory while it is still running.
    chain(&stream, &a, &mut b);
    let started = std::time::Instant::now();
    stream
        .memcpy_htod(&host[..], &mut dst)
        .expect("the copy onto the card");
    let pageable_wait = started.elapsed().as_secs_f64();
    stream.synchronize().expect("the wait");

    let mut pinned = unsafe { ctx.alloc_pinned::<u8>(len) }.expect("the pinned buffer");
    {
        let staging = pinned.as_mut_slice().expect("the pinned slice");
        staging.copy_from_slice(&host);
    }
    chain(&stream, &a, &mut b);
    let started = std::time::Instant::now();
    stream
        .memcpy_htod(&pinned, &mut dst)
        .expect("the copy onto the card");
    let pinned_wait = started.elapsed().as_secs_f64();
    stream.synchronize().expect("the wait");

    println!(
        "a chain of {copies} copies of {big} bytes on the card takes {:.3} ms",
        chain_seconds * 1e3
    );
    println!(
        "  issuing a copy of an expert from pageable memory while it runs: {:.3} ms on the host",
        pageable_wait * 1e3
    );
    println!(
        "  issuing the same copy from pinned memory while it runs:        {:.3} ms on the host",
        pinned_wait * 1e3
    );
    println!(
        "  a token spends 8.4 ms uploading and 15.4 ms on the device; the upload can overlap \
         the device only if the second line is close to nothing"
    );
}
