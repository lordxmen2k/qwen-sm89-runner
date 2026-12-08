//! The dialog that asks where a file is saved.
//!
//! The window has an "Export Log" button, and saving what happened to a place
//! the user chooses needs the common file dialog of the system. The product
//! declares the call itself, the way it declares every other Win32 call, and
//! pins the layout of the structure the call takes with a test: a structure
//! that is laid out wrongly is a crash and not an error message.
//!
//! A machine that is not Windows has no dialog: the answer there is `None`,
//! which the caller reads as "nothing was saved".

use std::path::PathBuf;

/// The name the dialog offers first, for a session.
///
/// A name is a session and a moment, so two exports never overwrite one
/// another by accident.
pub fn default_file_name(session: u64, now_unix_seconds: u64) -> String {
    format!("barracuda-session-{session}-{now_unix_seconds}.jsonl")
}

#[cfg(windows)]
mod windows {
    use super::PathBuf;
    use std::ffi::c_void;

    /// `OPENFILENAMEW` of `commdlg.h`, field for field.
    ///
    /// The layout is the one of the system header: every pointer is eight
    /// bytes and every `DWORD` four, so the structure is 152 bytes on a
    /// 64-bit machine, which `the_structure_the_dialog_takes_is_the_one_of_the_system`
    /// pins.
    #[repr(C)]
    pub struct OpenFileNameW {
        pub l_struct_size: u32,
        pub hwnd_owner: *mut c_void,
        pub h_instance: *mut c_void,
        pub lpstr_filter: *const u16,
        pub lpstr_custom_filter: *mut u16,
        pub n_max_cust_filter: u32,
        pub n_filter_index: u32,
        pub lpstr_file: *mut u16,
        pub n_max_file: u32,
        pub lpstr_file_title: *mut u16,
        pub n_max_file_title: u32,
        pub lpstr_initial_dir: *const u16,
        pub lpstr_title: *const u16,
        pub flags: u32,
        pub n_file_offset: u16,
        pub n_file_extension: u16,
        pub lpstr_def_ext: *const u16,
        pub l_param: isize,
        pub lpfn_hook: *mut c_void,
        pub lp_template_name: *const u16,
        pub pv_reserved: *mut c_void,
        pub dw_reserved: u32,
        pub flags_ex: u32,
    }

    /// The file name the user chose, or `None` when the dialog was cancelled
    /// or could not be shown.
    pub fn save_file(title: &str, offered: &str) -> Option<PathBuf> {
        // The filter is a list of pairs, each ended by a NUL, and the list
        // itself by one more.
        let filter: Vec<u16> = "JSON lines (*.jsonl)\0*.jsonl\0All files\0*.*\0\0"
            .encode_utf16()
            .collect();
        let title: Vec<u16> = title.encode_utf16().chain(std::iter::once(0)).collect();
        let extension: Vec<u16> = "jsonl\0".encode_utf16().collect();

        // The dialog writes the chosen name into this buffer.
        const ROOM: usize = 1024;
        let mut file: Vec<u16> = offered.encode_utf16().chain(std::iter::once(0)).collect();
        file.resize(ROOM, 0);

        let mut ofn = OpenFileNameW {
            l_struct_size: std::mem::size_of::<OpenFileNameW>() as u32,
            hwnd_owner: std::ptr::null_mut(),
            h_instance: std::ptr::null_mut(),
            lpstr_filter: filter.as_ptr(),
            lpstr_custom_filter: std::ptr::null_mut(),
            n_max_cust_filter: 0,
            n_filter_index: 1,
            lpstr_file: file.as_mut_ptr(),
            n_max_file: ROOM as u32,
            lpstr_file_title: std::ptr::null_mut(),
            n_max_file_title: 0,
            lpstr_initial_dir: std::ptr::null(),
            lpstr_title: title.as_ptr(),
            // Ask before a file is overwritten, and keep the working directory
            // of the process where it was.
            flags: 0x0000_0002 | 0x0000_0008 | 0x0000_0800,
            n_file_offset: 0,
            n_file_extension: 0,
            lpstr_def_ext: extension.as_ptr(),
            l_param: 0,
            lpfn_hook: std::ptr::null_mut(),
            lp_template_name: std::ptr::null(),
            pv_reserved: std::ptr::null_mut(),
            dw_reserved: 0,
            flags_ex: 0,
        };

        // SAFETY: every pointer of `ofn` is either null or points into a
        // buffer that lives until the call returns: `filter`, `title` and
        // `extension` are borrowed for the whole call, and `file` holds
        // `ROOM` units, which is the count the structure states.
        let chosen = unsafe { GetSaveFileNameW(&mut ofn) };
        if chosen == 0 {
            return None;
        }
        let end = file.iter().position(|unit| *unit == 0).unwrap_or(file.len());
        let name = String::from_utf16_lossy(&file[..end]);
        if name.is_empty() {
            return None;
        }
        Some(PathBuf::from(name))
    }

    #[link(name = "comdlg32")]
    extern "system" {
        /// `BOOL GetSaveFileNameW(LPOPENFILENAMEW)`: non-zero when the user
        /// chose a file.
        fn GetSaveFileNameW(ofn: *mut OpenFileNameW) -> i32;
    }
}

/// The path the user chose for a file to be saved, or `None` when the dialog
/// was cancelled or this machine has none.
pub fn save_file(title: &str, offered: &str) -> Option<PathBuf> {
    #[cfg(windows)]
    {
        windows::save_file(title, offered)
    }
    #[cfg(not(windows))]
    {
        let _ = (title, offered);
        None
    }
}

#[cfg(test)]
mod tests {
    use super::default_file_name;

    #[test]
    fn the_name_offered_first_is_a_session_and_a_moment() {
        let name = default_file_name(7, 1_700_000_000);
        assert_eq!(name, "barracuda-session-7-1700000000.jsonl");
        assert_ne!(name, default_file_name(8, 1_700_000_000));
        assert_ne!(name, default_file_name(7, 1_700_000_001));
    }

    #[cfg(all(windows, target_pointer_width = "64"))]
    #[test]
    fn the_structure_the_dialog_takes_is_the_one_of_the_system() {
        use super::windows::OpenFileNameW;
        use std::mem::{offset_of, size_of};

        assert_eq!(
            size_of::<OpenFileNameW>(),
            152,
            "OPENFILENAMEW is 152 bytes on a 64-bit machine"
        );
        assert_eq!(offset_of!(OpenFileNameW, hwnd_owner), 8);
        assert_eq!(offset_of!(OpenFileNameW, lpstr_file), 48);
        assert_eq!(offset_of!(OpenFileNameW, lpstr_title), 88);
        assert_eq!(offset_of!(OpenFileNameW, lpstr_def_ext), 104);
        assert_eq!(offset_of!(OpenFileNameW, flags_ex), 148);
    }

    #[cfg(not(windows))]
    #[test]
    fn a_machine_without_the_dialog_answers_that_nothing_was_saved() {
        assert!(super::save_file("Export log", "session.jsonl").is_none());
    }
}
