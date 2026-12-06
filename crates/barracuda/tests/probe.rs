use barracuda::hardware::{parse_nvidia_smi_csv, GpuInfo, Hardware, HostInfo};

#[test]
fn the_nvidia_smi_output_is_parsed() {
    let text = "NVIDIA GeForce RTX 4070, 12282, 11000, 8, 9\n";
    let gpus = parse_nvidia_smi_csv(text).expect("the output parses");
    assert_eq!(gpus.len(), 1);
    assert_eq!(gpus[0].name, "NVIDIA GeForce RTX 4070");
    assert_eq!(gpus[0].total_vram_bytes, Some(12282 * 1024 * 1024));
    assert_eq!(gpus[0].free_vram_bytes, Some(11000 * 1024 * 1024));
    assert_eq!(gpus[0].compute_capability, Some((8, 9)));
}

#[test]
fn a_malformed_nvidia_smi_line_is_reported_not_guessed() {
    assert!(parse_nvidia_smi_csv("nonsense\n").is_err());
    assert!(parse_nvidia_smi_csv("").unwrap().is_empty());
}

#[test]
fn an_unknown_value_is_reported_as_unknown() {
    let hw = Hardware::from_parts(
        vec![GpuInfo {
            index: 0,
            name: "x".into(),
            compute_capability: Some((8, 9)),
            total_vram_bytes: None,
            free_vram_bytes: None,
        }],
        HostInfo {
            logical_cores: Some(8),
            physical_cores: None,
            total_ram_bytes: None,
            free_ram_bytes: None,
        },
    );
    assert!(hw.summary().contains("unknown"));
}

#[test]
fn the_probe_never_fails() {
    let hw = Hardware::probe();
    let _ = hw.summary();
}
