use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("kernels") => match kernels() {
            Ok(()) => ExitCode::SUCCESS,
            Err(msg) => {
                eprintln!("xtask kernels failed: {msg}");
                ExitCode::from(1)
            }
        },
        _ => {
            eprintln!("usage: cargo xtask kernels");
            ExitCode::from(2)
        }
    }
}

/// Compile every kernels/*.cu to kernels/*.ptx with nvcc -ptx -arch=sm_89.
/// The generated .ptx files are committed, so this only needs to run when a
/// .cu file changes.
fn kernels() -> Result<(), String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .ok_or_else(|| "cannot resolve the workspace root".to_string())?
        .to_path_buf();
    let dir = root.join("kernels");

    let mut sources: Vec<PathBuf> = fs::read_dir(&dir)
        .map_err(|e| format!("cannot read {}: {e}", dir.display()))?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().map(|x| x == "cu").unwrap_or(false))
        .collect();
    sources.sort();
    if sources.is_empty() {
        return Err(format!("no .cu files in {}", dir.display()));
    }

    let nvcc = env::var("NVCC").unwrap_or_else(|_| "nvcc".to_string());
    let ccbin = ccbin();
    if let Some(dir) = &ccbin {
        println!("using MSVC host compiler {}", dir.display());
    }

    for src in sources {
        let out = src.with_extension("ptx");
        let mut cmd = Command::new(&nvcc);
        cmd.args(["-ptx", "-arch=sm_89", "-O3"]);
        if let Some(dir) = &ccbin {
            cmd.arg("-ccbin").arg(dir);
        }
        let status = cmd
            .arg("-o")
            .arg(&out)
            .arg(&src)
            .status()
            .map_err(|e| {
                format!("cannot run {nvcc}: {e}. Install the CUDA Toolkit or set NVCC=/path/to/nvcc")
            })?;
        if !status.success() {
            return Err(format!(
                "nvcc failed for {}. On Windows nvcc also needs the MSVC host compiler: \
                 open a Developer PowerShell, or set NVCC_CCBIN to the directory holding cl.exe",
                src.display()
            ));
        }
        println!("wrote {}", out.display());
    }
    Ok(())
}

/// Directory to pass to nvcc as `-ccbin`, or `None` when nvcc can find its
/// host compiler by itself.
///
/// nvcc on Windows drives the MSVC toolchain for host code, so it needs
/// `cl.exe`. A shell that has already run `vcvarsall` has it on PATH and needs
/// nothing here. Otherwise we ask vswhere where the VC tools live. `NVCC_CCBIN`
/// overrides the search entirely.
fn ccbin() -> Option<PathBuf> {
    if let Ok(dir) = env::var("NVCC_CCBIN") {
        let dir = PathBuf::from(dir);
        return if dir.is_dir() { Some(dir) } else { None };
    }
    #[cfg(windows)]
    {
        if !on_path("cl.exe") {
            return find_msvc_bin();
        }
    }
    None
}

#[cfg(windows)]
fn on_path(exe: &str) -> bool {
    let Some(path) = env::var_os("PATH") else {
        return false;
    };
    env::split_paths(&path).any(|dir| dir.join(exe).is_file())
}

/// Ask vswhere for the newest Visual Studio installation that carries the
/// x64 C++ toolset, then return its `bin\Hostx64\x64` directory.
#[cfg(windows)]
fn find_msvc_bin() -> Option<PathBuf> {
    let vswhere = [
        env::var("ProgramFiles(x86)").ok(),
        env::var("ProgramFiles").ok(),
    ]
    .into_iter()
    .flatten()
    .map(|base| {
        PathBuf::from(base)
            .join("Microsoft Visual Studio")
            .join("Installer")
            .join("vswhere.exe")
    })
    .find(|p| p.is_file())?;

    let output = Command::new(&vswhere)
        .args([
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property",
            "installationPath",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let root = String::from_utf8(output.stdout).ok()?;
    let root = root.lines().map(str::trim).find(|l| !l.is_empty())?;
    let tools = Path::new(root).join("VC").join("Tools").join("MSVC");

    let mut versions: Vec<(Vec<u64>, PathBuf)> = fs::read_dir(&tools)
        .ok()?
        .filter_map(|e| e.ok())
        .filter(|e| e.path().is_dir())
        .map(|e| (parse_version(&e.file_name().to_string_lossy()), e.path()))
        .collect();
    versions.sort();
    let newest = versions.pop()?.1;

    let bin = newest.join("bin").join("Hostx64").join("x64");
    bin.join("cl.exe").is_file().then_some(bin)
}

/// "14.41.34120" -> [14, 41, 34120]. Unparsable components sort as 0, so a
/// directory with an unexpected name never wins over a real toolset version.
#[cfg(windows)]
fn parse_version(name: &str) -> Vec<u64> {
    name.split('.')
        .map(|part| part.parse::<u64>().unwrap_or(0))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    #[test]
    fn versions_sort_numerically_not_lexically() {
        let mut v = vec![
            parse_version("14.9.33130"),
            parse_version("14.41.34120"),
            parse_version("14.29.30133"),
        ];
        v.sort();
        assert_eq!(v.last().map(Vec::as_slice), Some(&[14, 41, 34120][..]));
    }

    #[cfg(windows)]
    #[test]
    fn unparsable_version_components_sort_lowest() {
        assert_eq!(parse_version("nightly.0"), vec![0, 0]);
        assert!(parse_version("14.41.34120") > parse_version("nightly.0"));
    }

    #[cfg(windows)]
    #[test]
    fn nvcc_ccbin_override_must_be_a_directory() {
        env::set_var("NVCC_CCBIN", "Z:\\definitely\\not\\here");
        assert!(ccbin().is_none());
        env::remove_var("NVCC_CCBIN");
    }
}
