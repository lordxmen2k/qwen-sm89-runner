//! Model reference resolution.
//!
//! Every subcommand that needs a model calls [`resolve`] first. A reference is
//! one of:
//!
//! * a path to a file that already exists — used as-is, nothing is downloaded;
//! * `owner/name:file.gguf` — a Hugging Face repository file;
//! * an `http(s)://` URL — downloaded verbatim.
//!
//! A download is skipped whenever the destination file already exists, which is
//! what makes "the app downloads the model unless it is already there" true.
//! Transfers land on `<file>.part` and are renamed only after they succeed (and
//! after the digest check, when one is given), so an interrupted download can
//! never be mistaken for a usable model on the next run.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::sha256;

/// The model used when no model argument is given.
pub const DEFAULT_MODEL: &str = "unsloth/Qwen3-0.6B-GGUF:Qwen3-0.6B-IQ4_XS.gguf";

/// Where models are kept unless `--out` or `QWEN_SM89_MODELS` says otherwise.
pub const DEFAULT_MODELS_DIR: &str = r"G:\models";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Source {
    /// A path on this machine. It may or may not exist yet.
    Local(PathBuf),
    /// A file inside a Hugging Face repository.
    HuggingFace { repo: String, file: String },
    /// A direct URL.
    Url { url: String, file: String },
}

/// Directory models are downloaded into.
pub fn default_models_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("QWEN_SM89_MODELS") {
        if !dir.trim().is_empty() {
            return PathBuf::from(dir);
        }
    }
    if cfg!(windows) {
        PathBuf::from(DEFAULT_MODELS_DIR)
    } else {
        PathBuf::from("models")
    }
}

/// Classify a model reference without touching the network.
pub fn parse(spec: &str) -> Result<Source, String> {
    let s = spec.trim();
    if s.is_empty() {
        return Err("the model reference is empty".to_string());
    }

    if s.starts_with("http://") || s.starts_with("https://") {
        let without_query = s.split(['?', '#']).next().unwrap_or(s);
        let file = without_query
            .rsplit('/')
            .find(|seg| !seg.is_empty())
            .unwrap_or("");
        if file.is_empty() || file.contains('\\') {
            return Err(format!("cannot derive a file name from the URL {s}"));
        }
        return Ok(Source::Url {
            url: s.to_string(),
            file: file.to_string(),
        });
    }

    // A Windows drive path ("C:\models\x.gguf") or anything with a backslash is
    // a local path, never a Hugging Face reference.
    let drive_path = s.len() >= 2 && s.as_bytes()[1] == b':';
    if drive_path || s.contains('\\') {
        return Ok(Source::Local(PathBuf::from(s)));
    }

    if let Some((repo, file)) = s.rsplit_once(':') {
        let repo_parts: Vec<&str> = repo.split('/').collect();
        if repo_parts.len() != 2 || repo_parts.iter().any(|p| p.is_empty()) {
            return Err(format!(
                "{repo:?} is not a Hugging Face repository id; expected owner/name:file.gguf"
            ));
        }
        if file.is_empty() || file.starts_with('/') || file.contains("..") {
            return Err(format!("{file:?} is not a usable file name inside {repo}"));
        }
        return Ok(Source::HuggingFace {
            repo: repo.to_string(),
            file: file.to_string(),
        });
    }

    if s.contains('/') {
        return Err(format!(
            "{s:?} looks like a repository id without a file; \
             a repository can hold several GGUFs, so name one as owner/name:file.gguf"
        ));
    }
    Ok(Source::Local(PathBuf::from(s)))
}

/// The resolve URL for a Hugging Face repository file.
pub fn hf_url(repo: &str, file: &str) -> String {
    format!("https://huggingface.co/{repo}/resolve/main/{file}")
}

/// Resolve a reference to a local file, downloading it only if it is missing.
pub fn resolve(spec: &str, out_dir: &Path, expect_sha256: Option<&str>) -> Result<PathBuf, String> {
    match parse(spec)? {
        Source::Local(path) => {
            if !path.is_file() {
                return Err(format!(
                    "no model file at {}; pass a path that exists, owner/name:file.gguf, or an https URL",
                    path.display()
                ));
            }
            verify_if_asked(&path, expect_sha256)?;
            Ok(path)
        }
        Source::HuggingFace { repo, file } => {
            fetch(&hf_url(&repo, &file), &out_dir.join(&file), expect_sha256)
        }
        Source::Url { url, file } => fetch(&url, &out_dir.join(&file), expect_sha256),
    }
}

fn fetch(url: &str, dest: &Path, expect_sha256: Option<&str>) -> Result<PathBuf, String> {
    if dest.is_dir() {
        return Err(format!(
            "{} is a directory, so it cannot hold the model file",
            dest.display()
        ));
    }
    if dest.is_file() {
        verify_if_asked(dest, expect_sha256)?;
        return Ok(dest.to_path_buf());
    }

    let parent = dest
        .parent()
        .ok_or_else(|| format!("{} has no parent directory", dest.display()))?;
    fs::create_dir_all(parent)
        .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;

    let file_name = dest
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .ok_or_else(|| format!("{} has no file name", dest.display()))?;
    let part = dest.with_file_name(format!("{file_name}.part"));
    if part.exists() {
        fs::remove_file(&part)
            .map_err(|e| format!("cannot remove the stale {}: {e}", part.display()))?;
    }

    println!("downloading {url}");
    println!("        into {}", dest.display());
    let curl = std::env::var("QWEN_SM89_CURL").unwrap_or_else(|_| "curl".to_string());
    let status = Command::new(&curl)
        .args(["-L", "--fail", "--retry", "3", "--retry-delay", "5", "-o"])
        .arg(&part)
        .arg(url)
        .status()
        .map_err(|e| {
            format!(
                "cannot run {curl}: {e}. curl ships with Windows 10+ and most Linux \
                 distributions; install it or set QWEN_SM89_CURL"
            )
        })?;
    if !status.success() {
        let _ = fs::remove_file(&part);
        return Err(format!("download failed: {curl} exited with {status} for {url}"));
    }

    if let Err(e) = verify_if_asked(&part, expect_sha256) {
        let _ = fs::remove_file(&part);
        return Err(e);
    }

    fs::rename(&part, dest).map_err(|e| {
        format!(
            "cannot move {} into place at {}: {e}",
            part.display(),
            dest.display()
        )
    })?;
    Ok(dest.to_path_buf())
}

fn verify_if_asked(path: &Path, expect_sha256: Option<&str>) -> Result<(), String> {
    let Some(expected) = expect_sha256 else {
        return Ok(());
    };
    let want = sha256::normalise_hex(expected)?;
    let got = sha256::sha256_file(path)?;
    if got != want {
        return Err(format!(
            "sha256 mismatch for {}: expected {want}, got {got}",
            path.display()
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("qwen-sm89-ref-{}-{tag}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn parses_a_hugging_face_reference() {
        assert_eq!(
            parse("unsloth/Qwen3-0.6B-GGUF:Qwen3-0.6B-IQ4_XS.gguf").unwrap(),
            Source::HuggingFace {
                repo: "unsloth/Qwen3-0.6B-GGUF".to_string(),
                file: "Qwen3-0.6B-IQ4_XS.gguf".to_string(),
            }
        );
    }

    #[test]
    fn builds_the_resolve_url() {
        assert_eq!(
            hf_url("unsloth/Qwen3-0.6B-GGUF", "Qwen3-0.6B-IQ4_XS.gguf"),
            "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-IQ4_XS.gguf"
        );
    }

    #[test]
    fn parses_a_url_and_derives_the_file_name() {
        let src = parse("https://huggingface.co/o/n/resolve/main/f.gguf?download=true").unwrap();
        assert_eq!(
            src,
            Source::Url {
                url: "https://huggingface.co/o/n/resolve/main/f.gguf?download=true".to_string(),
                file: "f.gguf".to_string(),
            }
        );
    }

    #[test]
    fn a_windows_path_is_local_even_though_it_contains_a_colon() {
        assert_eq!(
            parse(r"C:\models\UD-IQ4_XS\model.gguf").unwrap(),
            Source::Local(PathBuf::from(r"C:\models\UD-IQ4_XS\model.gguf"))
        );
    }

    #[test]
    fn a_bare_repository_id_is_refused_with_an_actionable_message() {
        let err = parse("unsloth/Qwen3-0.6B-GGUF").unwrap_err();
        assert!(err.contains("owner/name:file.gguf"), "unexpected: {err}");
    }

    #[test]
    fn a_malformed_reference_is_refused() {
        assert!(parse("").is_err());
        assert!(parse("notarepo:file.gguf").is_err());
        assert!(parse("o/n:").is_err());
        assert!(parse("o/n:../escape.gguf").is_err());
    }

    #[test]
    fn an_existing_local_file_resolves_without_downloading() {
        let dir = scratch("local");
        let path = dir.join("model.gguf");
        fs::write(&path, b"weights").unwrap();
        assert_eq!(resolve(&path.to_string_lossy(), &dir, None).unwrap(), path);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_missing_local_file_is_an_error_not_a_download() {
        let dir = scratch("missing");
        let err = resolve("no-such-model.gguf", &dir, None).unwrap_err();
        assert!(err.contains("no model file at"), "unexpected: {err}");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_existing_destination_is_reused_and_never_downloaded() {
        let dir = scratch("reuse");
        let dest = dir.join("Qwen3-0.6B-IQ4_XS.gguf");
        fs::write(&dest, b"already here").unwrap();
        // No network access happens here: if resolve tried to download, the
        // test would fail or hang instead of returning the existing path.
        let got = resolve(DEFAULT_MODEL, &dir, None).unwrap();
        assert_eq!(got, dest);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_existing_destination_is_checked_against_an_expected_digest() {
        let dir = scratch("digest");
        let dest = dir.join("Qwen3-0.6B-IQ4_XS.gguf");
        fs::write(&dest, b"already here").unwrap();
        let good = sha256::to_hex(&sha256::sha256_bytes(b"already here"));

        assert_eq!(resolve(DEFAULT_MODEL, &dir, Some(&good)).unwrap(), dest);

        let err = resolve(DEFAULT_MODEL, &dir, Some(&"0".repeat(64))).unwrap_err();
        assert!(err.contains("sha256 mismatch"), "unexpected: {err}");

        let err = resolve(DEFAULT_MODEL, &dir, Some("nope")).unwrap_err();
        assert!(err.contains("64-character"), "unexpected: {err}");

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_directory_in_the_way_is_refused() {
        let dir = scratch("dir");
        fs::create_dir_all(dir.join("Qwen3-0.6B-IQ4_XS.gguf")).unwrap();
        let err = resolve(DEFAULT_MODEL, &dir, None).unwrap_err();
        assert!(err.contains("is a directory"), "unexpected: {err}");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn default_models_dir_honours_the_environment_override() {
        std::env::set_var("QWEN_SM89_MODELS", r"D:\somewhere\else");
        assert_eq!(default_models_dir(), PathBuf::from(r"D:\somewhere\else"));
        std::env::remove_var("QWEN_SM89_MODELS");
        let fallback = default_models_dir();
        if cfg!(windows) {
            assert_eq!(fallback, PathBuf::from(DEFAULT_MODELS_DIR));
        } else {
            assert_eq!(fallback, PathBuf::from("models"));
        }
    }
}
