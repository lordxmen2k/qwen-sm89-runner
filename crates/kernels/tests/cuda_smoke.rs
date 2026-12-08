use std::path::Path;

use kernels::{Backend, CudaBackend};

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn read_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

#[test]
fn kernel_dir_contains_at_least_one_ptx_file() {
    let dir = CudaBackend::kernel_dir();
    assert!(dir.is_dir(), "kernel dir {} does not exist", dir.display());
    let ptx = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().map(|x| x == "ptx").unwrap_or(false))
        .count();
    assert!(ptx >= 1, "no .ptx files in {}", dir.display());
    assert!(Path::new(&dir).join("vecadd.ptx").is_file());
}

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn vecadd_scale_round_trips_through_ptx() {
    let b = CudaBackend::new().expect("cuda init");
    let input = vec![1.0f32, 2.0, 3.0, 4.0, 5.0];
    let dev_in = b.upload_bytes(&f32_bytes(&input)).unwrap();
    let mut dev_out = b.alloc_bytes(input.len() * 4).unwrap();

    b.smoke_vecadd_scale(&dev_in, &mut dev_out, input.len(), 2.0, 1.0)
        .unwrap();

    let mut host = vec![0u8; input.len() * 4];
    b.download_bytes(&dev_out, &mut host).unwrap();
    let got = read_f32(&host);
    for (g, x) in got.iter().zip(input.iter()) {
        let want = x * 2.0 + 1.0;
        assert!((g - want).abs() < 1e-6, "input {x}: got {g}, want {want}");
    }
}

#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn tracks_allocated_device_bytes() {
    let b = CudaBackend::new().unwrap();
    let before = b.device_bytes_allocated();
    let _buf = b.alloc_bytes(4096).unwrap();
    assert!(b.device_bytes_allocated() >= before + 4096);
}

/// The device byte count is what the process holds right now, not a running
/// total: the engine streams weights in and out of the card, so a buffer that
/// is dropped has to take its bytes back out of the number.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn device_bytes_returns_to_the_baseline_when_a_buffer_is_dropped() {
    let b = CudaBackend::new().unwrap();
    let before = b.device_bytes_allocated();

    {
        let _buf = b.alloc_bytes(4096).unwrap();
        assert_eq!(b.device_bytes_allocated(), before + 4096);
        assert_eq!(b.device_bytes(), before + 4096);
    }
    assert_eq!(b.device_bytes_allocated(), before);

    {
        let _buf = b.upload_bytes(&vec![0u8; 8192]).unwrap();
        assert_eq!(b.device_bytes_allocated(), before + 8192);
    }
    assert_eq!(b.device_bytes_allocated(), before);

    // Allocating again after the drop must not double count.
    let buf = b.alloc_bytes(4096).unwrap();
    assert_eq!(b.device_bytes_allocated(), before + 4096);
    drop(buf);
    assert_eq!(b.device_bytes_allocated(), before);
}

/// Uploading into a buffer replaces the device allocation with one of the
/// same size, so the count does not move.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn uploading_over_a_buffer_keeps_the_device_byte_count() {
    let b = CudaBackend::new().unwrap();
    let before = b.device_bytes_allocated();
    let mut buf = b.alloc_bytes(4096).unwrap();
    assert_eq!(b.device_bytes_allocated(), before + 4096);

    b.upload(&mut buf, &vec![7u8; 4096]).unwrap();
    assert_eq!(b.device_bytes_allocated(), before + 4096);

    drop(buf);
    assert_eq!(b.device_bytes_allocated(), before);
}

