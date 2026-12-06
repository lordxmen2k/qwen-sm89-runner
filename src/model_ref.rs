//! Model reference resolution.
//!
//! Every subcommand that needs a model calls [`resolve`] first. A reference is
//! one of:
//!
//! * a path to a file that already exists — used as-is, nothing is downloaded;
//! * `owner/name:file.gguf` — a Hugging Face repository file;
//! * `owner/name` — a Hugging Face repository, resolved by listing it;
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
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::Duration;

use crate::hf;
use crate::sha256;

/// The model used when no model argument is given.
pub const DEFAULT_MODEL: &str = "unsloth/Qwen3-0.6B-GGUF:Qwen3-0.6B-IQ4_XS.gguf";

/// Where models are kept unless `--out` or `QWEN_SM89_MODELS` says otherwise.
pub const DEFAULT_MODELS_DIR: &str = r"G:\models";

/// How often the transfer is measured, in milliseconds.
const PROGRESS_INTERVAL_MS: u64 = 250;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Source {
    /// A path on this machine. It may or may not exist yet.
    Local(PathBuf),
    /// A file inside a Hugging Face repository.
    HuggingFace { repo: String, file: String },
    /// A Hugging Face repository, whose file is chosen by the selection rule.
    HuggingFaceRepo { repo: String },
    /// A direct URL.
    Url { url: String, file: String },
}

/// What the resolver tells the caller while it works.
///
/// The default implementation of the runner is [`PrintingSink`]; the product
/// uses its own sink and turns the callbacks into trace events.
pub trait ProgressSink {
    /// A transfer is about to begin.
    fn on_start(&mut self, url: &str, dest: &Path);
    /// The transfer is under way.
    fn on_progress(&mut self, received_bytes: u64, total_bytes: Option<u64>);
    /// The file is ready at `path`.
    fn on_finished(&mut self, path: &Path, bytes: u64, digest_checked: bool);
    /// The transfer failed.
    fn on_failed(&mut self, reason: &str);
}

/// The sink of the runner: the two lines the resolver has always printed.
pub struct PrintingSink;

impl ProgressSink for PrintingSink {
    fn on_start(&mut self, url: &str, dest: &Path) {
        println!("downloading {url}");
        println!("        into {}", dest.display());
    }

    fn on_progress(&mut self, _received_bytes: u64, _total_bytes: Option<u64>) {}

    fn on_finished(&mut self, _path: &Path, _bytes: u64, _digest_checked: bool) {}

    fn on_failed(&mut self, _reason: &str) {}
}

/// A sink that says nothing at all.
pub struct NullSink;

impl ProgressSink for NullSink {
    fn on_start(&mut self, _url: &str, _dest: &Path) {}

    fn on_progress(&mut self, _received_bytes: u64, _total_bytes: Option<u64>) {}

    fn on_finished(&mut self, _path: &Path, _bytes: u64, _digest_checked: bool) {}

    fn on_failed(&mut self, _reason: &str) {}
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

/// The curl binary to use. The environment wins, so a runner on a machine
/// without curl can point at one.
pub fn curl_binary() -> String {
    std::env::var("QWEN_SM89_CURL").unwrap_or_else(|_| "curl".to_string())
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

    // A path to a model file, with or without a directory, is a local path.
    if s.len() >= 5 && s[s.len() - 5..].eq_ignore_ascii_case(".gguf") {
        return Ok(Source::Local(PathBuf::from(s)));
    }

    // `owner/name` is a repository. Its file is chosen by the selection rule,
    // and a repository that offers more than one model is refused.
    if let Some((owner, name)) = s.split_once('/') {
        if !name.contains('/') && is_repo_segment(owner) && is_repo_segment(name) {
            return Ok(Source::HuggingFaceRepo {
                repo: s.to_string(),
            });
        }
    }

    if s.contains('/') {
        return Err(format!(
            "{s:?} looks like a repository id without a file; \
             a repository can hold several GGUFs, so name one as owner/name:file.gguf"
        ));
    }
    Ok(Source::Local(PathBuf::from(s)))
}

/// Whether one segment of a repository id is usable.
fn is_repo_segment(segment: &str) -> bool {
    !segment.is_empty()
        && segment != "."
        && segment != ".."
        && segment
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// The resolve URL for a Hugging Face repository file.
pub fn hf_url(repo: &str, file: &str) -> String {
    format!("https://huggingface.co/{repo}/resolve/main/{file}")
}

/// Resolve a reference to a local file, downloading it only if it is missing.
pub fn resolve(spec: &str, out_dir: &Path, expect_sha256: Option<&str>) -> Result<PathBuf, String> {
    resolve_with(spec, out_dir, expect_sha256, &mut PrintingSink)
}

/// Resolve a reference to a local file and tell the caller how it goes.
pub fn resolve_with(
    spec: &str,
    out_dir: &Path,
    expect_sha256: Option<&str>,
    sink: &mut dyn ProgressSink,
) -> Result<PathBuf, String> {
    match parse(spec)? {
        Source::Local(path) => {
            if !path.is_file() {
                let reason = format!(
                    "no model file at {}; pass a path that exists, owner/name:file.gguf, \
                     owner/name, or an https URL",
                    path.display()
                );
                sink.on_failed(&reason);
                return Err(reason);
            }
            if let Err(e) = verify_if_asked(&path, expect_sha256) {
                sink.on_failed(&e);
                return Err(e);
            }
            let bytes = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            sink.on_finished(&path, bytes, expect_sha256.is_some());
            Ok(path)
        }
        Source::HuggingFace { repo, file } => {
            fetch_with(&hf_url(&repo, &file), &out_dir.join(&file), expect_sha256, sink)
        }
        Source::HuggingFaceRepo { repo } => resolve_repository(&repo, out_dir, expect_sha256, sink),
        Source::Url { url, file } => {
            fetch_with(&url, &out_dir.join(&file), expect_sha256, sink)
        }
    }
}

/// Resolve a bare repository id to one model file.
///
/// The curated table comes first, so the default model resolves without a
/// round trip. Every other id is listed, and the selection rule refuses
/// anything but a single candidate.
fn resolve_repository(
    repo: &str,
    out_dir: &Path,
    expect_sha256: Option<&str>,
    sink: &mut dyn ProgressSink,
) -> Result<PathBuf, String> {
    if let Some((file, sha256)) = hf::curated(repo) {
        return fetch_with(
            &hf_url(repo, file),
            &out_dir.join(file),
            Some(sha256),
            sink,
        );
    }

    let files = match hf::list_repo_files(repo, &curl_binary()) {
        Ok(files) => files,
        Err(reason) => {
            sink.on_failed(&reason);
            return Err(reason);
        }
    };

    let (file, digest) = match hf::select_model(&files) {
        Ok(hf::Selection::Single(file)) => (file, expect_sha256),
        Ok(hf::Selection::Split { base, shards }) => {
            // The first shard is downloaded; `crates/gguf` finds the others.
            (format!("{base}-00001-of-{shards:05}.gguf"), expect_sha256)
        }
        Err(err) => {
            let reason = selection_message(repo, &err);
            sink.on_failed(&reason);
            return Err(reason);
        }
    };

    fetch_with(&hf_url(repo, &file), &out_dir.join(&file), digest, sink)
}

/// The refusal message of a repository that offers no single candidate.
fn selection_message(repo: &str, err: &hf::SelectionError) -> String {
    let mut message = match err {
        hf::SelectionError::NoCandidates(files) => {
            let mut message = format!("the repository {repo} holds no usable GGUF file");
            if !files.is_empty() {
                message.push_str("; it holds ");
                message.push_str(&files.join(", "));
            }
            message
        }
        hf::SelectionError::Ambiguous(candidates) => format!(
            "the repository {repo} holds several model files: {}",
            candidates.join(", ")
        ),
    };
    let warnings = hf::selection_warnings();
    if !warnings.is_empty() {
        message.push_str("; ");
        message.push_str(&warnings.join("; "));
    }
    message.push_str(&format!(". Name the one you want as {repo}:file.gguf"));
    message
}

/// Download a file, unless it is already there.
fn fetch_with(
    url: &str,
    dest: &Path,
    expect_sha256: Option<&str>,
    sink: &mut dyn ProgressSink,
) -> Result<PathBuf, String> {
    if dest.is_dir() {
        let reason = format!(
            "{} is a directory, so it cannot hold the model file",
            dest.display()
        );
        sink.on_failed(&reason);
        return Err(reason);
    }
    if dest.is_file() {
        if let Err(e) = verify_if_asked(dest, expect_sha256) {
            sink.on_failed(&e);
            return Err(e);
        }
        let bytes = fs::metadata(dest).map(|m| m.len()).unwrap_or(0);
        sink.on_finished(dest, bytes, expect_sha256.is_some());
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

    sink.on_start(url, dest);
    transfer(url, &part, dest, expect_sha256, sink)
}

/// The transfer itself: curl writes to `<file>.part`, a monitor thread
/// measures it, and the file is renamed into place only after it succeeded and
/// the digest, when one is known, was checked.
fn transfer(
    url: &str,
    part: &Path,
    dest: &Path,
    expect_sha256: Option<&str>,
    sink: &mut dyn ProgressSink,
) -> Result<PathBuf, String> {
    let curl = curl_binary();
    let total = remote_size(url, &curl);

    let mut child = Command::new(&curl)
        .args([
            "-L",
            "--fail",
            "--retry",
            "3",
            "--retry-delay",
            "5",
            "--no-progress-meter",
            "-o",
        ])
        .arg(part)
        .arg(url)
        .spawn()
        .map_err(|e| {
            format!(
                "cannot run {curl}: {e}. curl ships with Windows 10+ and most Linux \
                 distributions; install it or set QWEN_SM89_CURL"
            )
        })?;

    let (tx, rx) = mpsc::channel::<(u64, Option<u64>)>();
    let stop = Arc::new(AtomicBool::new(false));
    let monitor_stop = Arc::clone(&stop);
    let monitor_part = part.to_path_buf();
    let monitor = thread::spawn(move || {
        while !monitor_stop.load(Ordering::Relaxed) {
            let received = fs::metadata(&monitor_part).map(|m| m.len()).unwrap_or(0);
            if tx.send((received, total)).is_err() {
                break;
            }
            thread::sleep(Duration::from_millis(PROGRESS_INTERVAL_MS));
        }
    });

    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {}
            Err(e) => {
                stop.store(true, Ordering::Relaxed);
                let _ = monitor.join();
                let reason = format!("cannot wait for {curl}: {e}");
                sink.on_failed(&reason);
                return Err(reason);
            }
        }
        while let Ok((received, total)) = rx.try_recv() {
            sink.on_progress(received, total);
        }
        thread::sleep(Duration::from_millis(100));
    };

    stop.store(true, Ordering::Relaxed);
    let _ = monitor.join();
    while let Ok((received, total)) = rx.try_recv() {
        sink.on_progress(received, total);
    }

    if !status.success() {
        let _ = fs::remove_file(part);
        let reason = format!("download failed: {curl} exited with {status} for {url}");
        sink.on_failed(&reason);
        return Err(reason);
    }

    if let Err(e) = verify_if_asked(part, expect_sha256) {
        let _ = fs::remove_file(part);
        sink.on_failed(&e);
        return Err(e);
    }

    fs::rename(part, dest).map_err(|e| {
        let reason = format!(
            "cannot move {} into place at {}: {e}",
            part.display(),
            dest.display()
        );
        sink.on_failed(&reason);
        reason
    })?;
    let bytes = fs::metadata(dest).map(|m| m.len()).unwrap_or(0);
    sink.on_finished(dest, bytes, expect_sha256.is_some());
    Ok(dest.to_path_buf())
}

/// The size of a remote file, when the server says it.
///
/// The answer is a convenience: when it is not available the caller shows a
/// byte count only.
fn remote_size(url: &str, curl: &str) -> Option<u64> {
    let output = Command::new(curl)
        .args([
            "-L",
            "--fail",
            "--silent",
            "--show-error",
            "--no-progress-meter",
            "--head",
        ])
        .arg(url)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let mut size = None;
    for line in text.lines() {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        if name.trim().eq_ignore_ascii_case("content-length") {
            if let Ok(value) = value.trim().parse::<u64>() {
                // A redirect chain has one header per hop; the last one is
                // the file itself.
                size = Some(value);
            }
        }
    }
    size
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
    fn a_bare_repository_id_is_classified_as_a_repository() {
        assert_eq!(
            parse("unsloth/Qwen3-0.6B-GGUF").unwrap(),
            Source::HuggingFaceRepo { repo: "unsloth/Qwen3-0.6B-GGUF".into() }
        );
    }

    #[test]
    fn a_relative_gguf_path_is_still_a_local_path() {
        assert_eq!(
            parse(r"models\model.gguf").unwrap(),
            Source::Local(PathBuf::from(r"models\model.gguf"))
        );
    }

    #[test]
    fn a_relative_gguf_path_with_forward_slashes_is_a_local_path() {
        assert_eq!(
            parse("models/model.gguf").unwrap(),
            Source::Local(PathBuf::from("models/model.gguf"))
        );
    }

    #[test]
    fn a_two_segment_name_without_a_gguf_extension_is_a_repository() {
        assert_eq!(
            parse("owner/name").unwrap(),
            Source::HuggingFaceRepo { repo: "owner/name".into() }
        );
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
    fn a_curated_repository_is_resolved_through_the_curated_digest() {
        let dir = scratch("curated");
        let dest = dir.join("Qwen3-0.6B-IQ4_XS.gguf");
        fs::write(&dest, b"already here").unwrap();
        // The curated table names one file of the default repository and one
        // digest. The file is already there, so the repository is never
        // listed and nothing is fetched, and the curated digest is checked
        // against what is on the disk.
        let err = resolve("unsloth/Qwen3-0.6B-GGUF", &dir, None).unwrap_err();
        assert!(err.contains("sha256 mismatch"), "unexpected: {err}");
        assert!(
            err.contains("Qwen3-0.6B-IQ4_XS.gguf"),
            "the curated file must be the one that is checked: {err}"
        );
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

    /// A sink that remembers what it was told.
    #[derive(Default)]
    struct RecordingSink {
        started: Vec<String>,
        progress: Vec<(u64, Option<u64>)>,
        finished: Vec<(PathBuf, u64, bool)>,
        failed: Vec<String>,
    }

    impl ProgressSink for RecordingSink {
        fn on_start(&mut self, url: &str, _dest: &Path) {
            self.started.push(url.to_string());
        }

        fn on_progress(&mut self, received_bytes: u64, total_bytes: Option<u64>) {
            self.progress.push((received_bytes, total_bytes));
        }

        fn on_finished(&mut self, path: &Path, bytes: u64, digest_checked: bool) {
            self.finished.push((path.to_path_buf(), bytes, digest_checked));
        }

        fn on_failed(&mut self, reason: &str) {
            self.failed.push(reason.to_string());
        }
    }

    #[test]
    fn a_transfer_lands_on_the_part_file_and_is_renamed_afterwards() {
        let curl = curl_binary();
        if Command::new(&curl).arg("--version").output().is_err() {
            eprintln!("{curl} is not available here, so the transfer is not exercised");
            return;
        }
        let dir = scratch("transfer");
        let source = dir.join("source.bin");
        fs::write(&source, b"0123456789").unwrap();
        let dest = dir.join("out").join("model.bin");

        // A file URL needs no network: curl reads it from the disk.
        let url = format!(
            "file:///{}",
            source.to_string_lossy().replace('\\', "/")
        );
        let mut sink = RecordingSink::default();
        let got = fetch_with(&url, &dest, None, &mut sink).unwrap();

        assert_eq!(got, dest);
        assert_eq!(fs::read(&dest).unwrap(), b"0123456789");
        assert!(!dest.with_file_name("model.bin.part").exists());
        assert_eq!(sink.started.len(), 1);
        assert_eq!(sink.finished.len(), 1);
        assert_eq!(sink.finished[0].1, 10);
        assert!(sink.failed.is_empty(), "unexpected: {:?}", sink.failed);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_failed_transfer_is_reported_to_the_sink() {
        let dir = scratch("failed");
        let dest = dir.join("out").join("model.bin");
        let mut sink = RecordingSink::default();
        let err = fetch_with("file:///no/such/file.bin", &dest, None, &mut sink).unwrap_err();
        assert!(err.contains("download failed"), "unexpected: {err}");
        assert_eq!(sink.failed.len(), 1);
        assert!(sink.finished.is_empty());
        fs::remove_dir_all(&dir).unwrap();
    }
}
