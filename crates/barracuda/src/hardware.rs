//! The hardware probe.
//!
//! The probe never fails and never panics: it reports what it could read and
//! `None` for everything else. A number that was not measured is never a
//! guess; the summary prints `unknown` for it.
//!
//! The GPUs are read through the CUDA driver API, with `nvidia-smi` as the
//! fallback that also knows the free memory and every device of the machine.
//! The host is read through two direct Win32 calls, so the project needs no
//! `windows` crate for them.

use std::path::Path;
use std::process::Command;

/// One volume of the machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DiskInfo {
    /// The bytes a caller may write.
    pub free_bytes: u64,
    /// The size of the volume.
    pub total_bytes: u64,
}

/// The volume that holds `path`.
///
/// A path that names a file is asked for through its parent, so a model file
/// that is not there yet still reports the volume it would be written to.
/// `None` when that directory is not there or the call could not be made: a
/// volume that was not measured is never reported as a number.
pub fn disk_space(path: &Path) -> Option<DiskInfo> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;

        // The call takes a directory, so a path that names a file is asked for
        // through its parent.
        let directory = if path.is_dir() {
            path.to_path_buf()
        } else {
            path.parent()?.to_path_buf()
        };
        let mut wide: Vec<u16> = directory.as_os_str().encode_wide().collect();
        wide.push(0);

        let mut free_to_caller: u64 = 0;
        let mut total: u64 = 0;
        let mut free_total: u64 = 0;
        let ok = unsafe {
            win32::GetDiskFreeSpaceExW(
                wide.as_ptr(),
                &mut free_to_caller,
                &mut total,
                &mut free_total,
            )
        };
        if ok == 0 || total == 0 {
            return None;
        }
        Some(DiskInfo {
            free_bytes: free_to_caller,
            total_bytes: total,
        })
    }
    #[cfg(not(windows))]
    {
        let _ = path;
        None
    }
}

/// One graphics card.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuInfo {
    /// The ordinal of the card, counted from zero.
    pub index: usize,
    /// The name the driver reports.
    pub name: String,
    /// The compute capability, when it could be read.
    pub compute_capability: Option<(u32, u32)>,
    /// The total memory of the card, in bytes.
    pub total_vram_bytes: Option<u64>,
    /// The free memory of the card, in bytes.
    pub free_vram_bytes: Option<u64>,
}

/// The machine the product runs on.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct HostInfo {
    pub logical_cores: Option<usize>,
    pub physical_cores: Option<usize>,
    pub total_ram_bytes: Option<u64>,
    pub free_ram_bytes: Option<u64>,
}

/// Everything the probe found.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Hardware {
    pub gpus: Vec<GpuInfo>,
    pub host: HostInfo,
}

impl Hardware {
    /// Reads the machine. Never fails and never panics.
    pub fn probe() -> Hardware {
        let host = HostInfo {
            logical_cores: std::thread::available_parallelism()
                .ok()
                .map(|n| n.get()),
            physical_cores: physical_core_count(),
            total_ram_bytes: total_physical_memory(),
            free_ram_bytes: available_physical_memory(),
        };

        // The driver API knows the identity of every card; nvidia-smi knows
        // the free memory and covers every card of the machine as well. The
        // rows of nvidia-smi win, and the driver fills in what nvidia-smi did
        // not report.
        let driver = cuda_devices();
        let mut gpus = nvidia_smi_devices();
        for (index, gpu) in gpus.iter_mut().enumerate() {
            let Some(known) = driver.get(index) else {
                continue;
            };
            if gpu.compute_capability.is_none() {
                gpu.compute_capability = known.compute_capability;
            }
            if gpu.total_vram_bytes.is_none() {
                gpu.total_vram_bytes = known.total_vram_bytes;
            }
            if gpu.name.trim().is_empty() {
                gpu.name = known.name.clone();
            }
        }
        if gpus.is_empty() {
            gpus = driver;
        }

        Hardware { gpus, host }
    }

    /// The hardware as it was given. Used by the tests and by the callers
    /// that already know the machine.
    pub fn from_parts(gpus: Vec<GpuInfo>, host: HostInfo) -> Hardware {
        Hardware { gpus, host }
    }

    /// One line that names everything the probe found.
    pub fn summary(&self) -> String {
        let gpus = if self.gpus.is_empty() {
            "no gpu".to_string()
        } else {
            self.gpus
                .iter()
                .map(|gpu| {
                    format!(
                        "gpu {} {}{} total {} free {}",
                        gpu.index,
                        gpu.name,
                        match gpu.compute_capability {
                            Some((major, minor)) => format!(" (sm_{major}{minor})"),
                            None => " (sm unknown)".to_string(),
                        },
                        mebibytes(gpu.total_vram_bytes),
                        mebibytes(gpu.free_vram_bytes),
                    )
                })
                .collect::<Vec<String>>()
                .join("; ")
        };
        let cpu = format!(
            "cpu {} logical cores, {} physical, {} total RAM",
            match self.host.logical_cores {
                Some(cores) => cores.to_string(),
                None => "unknown".to_string(),
            },
            match self.host.physical_cores {
                Some(cores) => cores.to_string(),
                None => "unknown".to_string(),
            },
            mebibytes(self.host.total_ram_bytes),
        );
        format!("{gpus} | {cpu}")
    }
}

/// A byte count in mebibytes, or `unknown`.
fn mebibytes(bytes: Option<u64>) -> String {
    match bytes {
        Some(bytes) => format!("{} MiB", bytes / (1024 * 1024)),
        None => "unknown".to_string(),
    }
}

/// Parses the CSV form of
/// `nvidia-smi --query-gpu=name,memory.total,memory.free,compute_cap --format=csv,noheader,nounits`.
///
/// A row that does not have the four fields of that query is an error: the
/// output of the tool is not what the caller asked for, and that is reported
/// instead of guessed. A field the tool itself reports as `[N/A]` is `None`.
///
/// The compute capability is accepted in the two forms it is written in: the
/// `major.minor` of the `compute_cap` query, and the two separate fields of
/// a `compute_cap_major`/`compute_cap_minor` query.
pub fn parse_nvidia_smi_csv(text: &str) -> Result<Vec<GpuInfo>, String> {
    let mut out: Vec<GpuInfo> = Vec::new();
    for (number, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split(',').map(|field| field.trim()).collect();
        if fields.len() != 4 && fields.len() != 5 {
            return Err(format!(
                "row {} of the nvidia-smi output is not a four-field row: {line:?}",
                number + 1
            ));
        }
        if fields[0].is_empty() {
            return Err(format!(
                "row {} of the nvidia-smi output has no device name: {line:?}",
                number + 1
            ));
        }
        let compute_capability = if fields.len() == 5 {
            compute_capability_pair(fields[3], fields[4], number)?
        } else {
            compute_capability(fields[3], number)?
        };
        out.push(GpuInfo {
            index: out.len(),
            name: fields[0].to_string(),
            compute_capability,
            total_vram_bytes: mebibyte_field(fields[1], number, "memory.total")?,
            free_vram_bytes: mebibyte_field(fields[2], number, "memory.free")?,
        });
    }
    Ok(out)
}

/// A memory field of the nvidia-smi output, in bytes.
fn mebibyte_field(field: &str, row: usize, what: &str) -> Result<Option<u64>, String> {
    if is_not_available(field) {
        return Ok(None);
    }
    let value: u64 = field.parse().map_err(|_| {
        format!(
            "row {} of the nvidia-smi output has an unreadable {what}: {field:?}",
            row + 1
        )
    })?;
    value
        .checked_mul(1024 * 1024)
        .map(Some)
        .ok_or_else(|| {
            format!(
                "row {} of the nvidia-smi output has a {what} that does not fit in a byte count: \
                 {field:?}",
                row + 1
            )
        })
}

/// The compute capability field of the nvidia-smi output, as major and minor.
fn compute_capability(field: &str, row: usize) -> Result<Option<(u32, u32)>, String> {
    if is_not_available(field) {
        return Ok(None);
    }
    let (major, minor) = match field.split_once('.') {
        Some((major, minor)) => (major, minor),
        None => (field, ""),
    };
    let major = capability_number(major, row, field)?;
    let minor = if minor.is_empty() {
        0
    } else {
        capability_number(minor, row, field)?
    };
    Ok(Some((major, minor)))
}

/// The compute capability of a row that carries the major and the minor in
/// two separate fields.
fn compute_capability_pair(
    major: &str,
    minor: &str,
    row: usize,
) -> Result<Option<(u32, u32)>, String> {
    if is_not_available(major) && is_not_available(minor) {
        return Ok(None);
    }
    if is_not_available(major) || is_not_available(minor) {
        return Err(format!(
            "row {} of the nvidia-smi output has half a compute capability: {major:?} {minor:?}",
            row + 1
        ));
    }
    Ok(Some((
        capability_number(major, row, major)?,
        capability_number(minor, row, minor)?,
    )))
}

/// One number of a compute capability.
fn capability_number(field: &str, row: usize, whole: &str) -> Result<u32, String> {
    field.parse().map_err(|_| {
        format!(
            "row {} of the nvidia-smi output has an unreadable compute capability: {whole:?}",
            row + 1
        )
    })
}

/// Whether the tool reported the field as not available.
fn is_not_available(field: &str) -> bool {
    let field = field.trim();
    field.is_empty() || field.eq_ignore_ascii_case("[n/a]") || field.eq_ignore_ascii_case("n/a")
}

/// The cards of the machine, as `nvidia-smi` reports them.
fn nvidia_smi_devices() -> Vec<GpuInfo> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,memory.free,compute_cap",
            "--format=csv,noheader,nounits",
        ])
        .output();
    let Ok(output) = output else {
        return Vec::new();
    };
    if !output.status.success() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&output.stdout);
    parse_nvidia_smi_csv(&text).unwrap_or_default()
}

/// The cards of the machine, as the CUDA driver API reports them.
fn cuda_devices() -> Vec<GpuInfo> {
    // The driver library is loaded on the first call, and cudarc panics when
    // it cannot be loaded. The probe must never take the process down, so the
    // call is guarded and the panic message is kept out of the output.
    let _guard = PanicGuard::new();
    match std::panic::catch_unwind(cuda_devices_inner) {
        Ok(devices) => devices,
        Err(_) => Vec::new(),
    }
}

/// The cards of the machine, read through the driver API.
fn cuda_devices_inner() -> Vec<GpuInfo> {
    use cudarc::driver::result;
    use cudarc::driver::sys::CUdevice_attribute;

    if result::init().is_err() {
        return Vec::new();
    }
    let Ok(count) = result::device::get_count() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for ordinal in 0..count.max(0) {
        let Ok(device) = result::device::get(ordinal) else {
            continue;
        };
        let name = result::device::get_name(device).unwrap_or_default();
        let major = unsafe {
            result::device::get_attribute(
                device,
                CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
            )
        }
        .ok();
        let minor = unsafe {
            result::device::get_attribute(
                device,
                CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
            )
        }
        .ok();
        let compute_capability = match (major, minor) {
            (Some(major), Some(minor)) if major >= 0 && minor >= 0 => {
                Some((major as u32, minor as u32))
            }
            _ => None,
        };
        let total_vram_bytes = unsafe { result::device::total_mem(device) }.ok().map(|b| b as u64);
        out.push(GpuInfo {
            index: out.len(),
            name,
            compute_capability,
            total_vram_bytes,
            free_vram_bytes: None,
        });
    }
    out
}

/// Keeps the panic message of a guarded call out of the output.
struct PanicGuard {
    previous: Option<Box<dyn Fn(&std::panic::PanicHookInfo<'_>) + Sync + Send>>,
}

impl PanicGuard {
    fn new() -> PanicGuard {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        PanicGuard {
            previous: Some(previous),
        }
    }
}

impl Drop for PanicGuard {
    fn drop(&mut self) {
        if let Some(previous) = self.previous.take() {
            std::panic::set_hook(previous);
        }
    }
}

/// The physical cores of the machine, when the call could be made.
#[cfg(windows)]
fn physical_core_count() -> Option<usize> {
    use std::collections::HashSet;

    // The layout of SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX is read by hand,
    // so no assumption about the size of the union is needed.
    const RELATION_PROCESSOR_CORE: u32 = 0;
    const GROUP_COUNT_OFFSET: usize = 30;
    const GROUP_MASK_OFFSET: usize = 32;
    const GROUP_MASK_SIZE: usize = 16;

    let mut buffer = vec![0u8; 64 * 1024];
    let returned = unsafe {
        win32::GetLogicalProcessorInformationEx(
            RELATION_PROCESSOR_CORE as i32,
            buffer.as_mut_ptr() as *mut std::ffi::c_void,
            &mut (buffer.len() as u32),
        )
    };
    if returned == 0 {
        return None;
    }
    let length = buffer.len() as u32 as usize;

    // Every core is one entry; the mask of the entry names the logical
    // processors of that core. Two entries of different groups are different
    // cores, so the group and the mask together identify one core.
    let mut cores: HashSet<(u16, u64)> = HashSet::new();
    let mut offset = 0usize;
    while offset + 8 <= length {
        let relationship = u32::from_le_bytes([
            buffer[offset],
            buffer[offset + 1],
            buffer[offset + 2],
            buffer[offset + 3],
        ]);
        let size = u32::from_le_bytes([
            buffer[offset + 4],
            buffer[offset + 5],
            buffer[offset + 6],
            buffer[offset + 7],
        ]) as usize;
        if size < 8 || offset + size > length {
            break;
        }
        if relationship == RELATION_PROCESSOR_CORE {
            let group_count_offset = offset + GROUP_COUNT_OFFSET;
            let group_count = if group_count_offset + 2 <= offset + size {
                u16::from_le_bytes([
                    buffer[group_count_offset],
                    buffer[group_count_offset + 1],
                ]) as usize
            } else {
                0
            };
            for group in 0..group_count {
                let at = offset + GROUP_MASK_OFFSET + group * GROUP_MASK_SIZE;
                if at + GROUP_MASK_SIZE > offset + size {
                    break;
                }
                let mask = u64::from_le_bytes([
                    buffer[at],
                    buffer[at + 1],
                    buffer[at + 2],
                    buffer[at + 3],
                    buffer[at + 4],
                    buffer[at + 5],
                    buffer[at + 6],
                    buffer[at + 7],
                ]);
                let group = u16::from_le_bytes([buffer[at + 8], buffer[at + 9]]);
                if mask != 0 {
                    cores.insert((group, mask));
                }
            }
        }
        offset += size;
    }
    if cores.is_empty() {
        None
    } else {
        Some(cores.len())
    }
}

/// The physical cores of the machine, when the call could be made.
#[cfg(not(windows))]
fn physical_core_count() -> Option<usize> {
    None
}

/// The total physical memory of the machine, in bytes.
#[cfg(windows)]
fn total_physical_memory() -> Option<u64> {
    memory_status().map(|status| status.ull_total_phys)
}

/// The free physical memory of the machine, in bytes.
#[cfg(windows)]
fn available_physical_memory() -> Option<u64> {
    memory_status().map(|status| status.ull_avail_phys)
}

/// The total physical memory of the machine, in bytes.
#[cfg(not(windows))]
fn total_physical_memory() -> Option<u64> {
    None
}

/// The free physical memory of the machine, in bytes.
#[cfg(not(windows))]
fn available_physical_memory() -> Option<u64> {
    None
}

/// The memory status of the machine.
#[cfg(windows)]
fn memory_status() -> Option<win32::MemoryStatusEx> {
    let mut status = win32::MemoryStatusEx {
        dw_length: std::mem::size_of::<win32::MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    let ok = unsafe { win32::GlobalMemoryStatusEx(&mut status) };
    if ok == 0 {
        None
    } else {
        Some(status)
    }
}

/// The two Win32 calls the probe needs, declared directly.
#[cfg(windows)]
mod win32 {
    /// The documented layout of `MEMORYSTATUSEX`.
    #[repr(C)]
    pub struct MemoryStatusEx {
        pub dw_length: u32,
        pub dw_memory_load: u32,
        pub ull_total_phys: u64,
        pub ull_avail_phys: u64,
        pub ull_total_page_file: u64,
        pub ull_avail_page_file: u64,
        pub ull_total_virtual: u64,
        pub ull_avail_virtual: u64,
        pub ull_avail_extended_virtual: u64,
    }

    #[link(name = "kernel32")]
    extern "system" {
        pub fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        pub fn GetLogicalProcessorInformationEx(
            relation: i32,
            buffer: *mut core::ffi::c_void,
            returned_length: *mut u32,
        ) -> i32;
        pub fn GetDiskFreeSpaceExW(
            lp_directory_name: *const u16,
            lp_free_bytes_available_to_caller: *mut u64,
            lp_total_number_of_bytes: *mut u64,
            lp_total_number_of_free_bytes: *mut u64,
        ) -> i32;
    }
}
