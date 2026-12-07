use barracuda::hardware::{
    disk_space, parse_nvidia_smi_csv, GpuInfo, Hardware, HostInfo,
};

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

/// The volume a directory lives on is measured, and the two numbers are
/// consistent with each other.
#[test]
fn the_disk_of_a_directory_that_is_there_is_measured() {
    let here = std::env::current_dir().expect("a current directory");
    let disk = disk_space(&here).expect("the volume of a real directory is measured");
    assert!(disk.total_bytes > 0, "a volume has a size");
    assert!(
        disk.free_bytes <= disk.total_bytes,
        "free {} cannot exceed total {}",
        disk.free_bytes,
        disk.total_bytes
    );
}

/// A path that is not there has no volume of its own, and a path whose parent
/// is not there either cannot be placed on one: that is reported rather than
/// guessed from the current directory.
#[test]
fn a_path_that_is_not_there_has_no_disk() {
    let missing = std::env::temp_dir()
        .join("barracuda-no-such-directory-4f1c9a")
        .join("deeper");
    assert!(disk_space(&missing).is_none());
}

/// A file that is not there yet still lives on the volume of its directory,
/// which is what the planner needs when it asks where a model would be written.
#[test]
fn a_file_that_is_not_there_reports_the_volume_of_its_directory() {
    let here = std::env::current_dir().expect("a current directory");
    let directory = disk_space(&here).expect("the volume of a real directory");
    let file = disk_space(&here.join("barracuda-no-such-file-4f1c9a.gguf"));
    assert_eq!(file, Some(directory));
}
