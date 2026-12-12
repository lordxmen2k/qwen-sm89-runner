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
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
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

/// Whether a reference names a model the next run could load.
///
/// A file of this machine is a model when it is there: a path is used as it
/// is, and a bare name is looked for where it was written and then in the
/// directory the models are kept in, exactly as [`resolve_local`] looks. A
/// reference the network serves is a model whether or not it is downloaded
/// yet. A text that is neither names no model: a path to a file that is not
/// there, a name that is nowhere, or a text that is not a reference at all.
pub fn names_a_model(spec: &str, models_dir: &Path) -> bool {
    match parse(spec) {
        Ok(Source::Local(path)) => {
            path.is_file() || (is_bare_name(&path) && models_dir.join(&path).is_file())
        }
        Ok(Source::HuggingFace { .. } | Source::HuggingFaceRepo { .. } | Source::Url { .. }) => {
            true
        }
        Err(_) => false,
    }
}

/// The resolve URL for a Hugging Face repository file.
pub fn hf_url(repo: &str, file: &str) -> String {
    hf_url_at(repo, file, hf::API_BASE)
}

/// The resolve URL of a repository file at a base of the caller's choosing.
pub(crate) fn hf_url_at(repo: &str, file: &str, base: &str) -> String {
    format!("{base}/{repo}/resolve/main/{file}")
}

/// Resolve a reference to a local file, downloading it only if it is missing.
pub fn resolve(spec: &str, out_dir: &Path, expect_sha256: Option<&str>) -> Result<PathBuf, String> {
    resolve_with(spec, out_dir, expect_sha256, &mut PrintingSink)
}

/// Resolve a reference to a local file and tell the caller how it goes.
///
/// The token of the environment is read only for a reference that Hugging
/// Face serves: a reference that names a file of this machine needs no
/// network, and a token that cannot be used must not stop it.
pub fn resolve_with(
    spec: &str,
    out_dir: &Path,
    expect_sha256: Option<&str>,
    sink: &mut dyn ProgressSink,
) -> Result<PathBuf, String> {
    let source = parse(spec)?;
    let token = if may_carry_a_token(&source) {
        hf::token_from_env()?
    } else {
        None
    };
    resolve_source(source, out_dir, expect_sha256, sink, token.as_ref())
}

/// Resolve a reference with a token the caller already holds.
///
/// A caller that holds a token of its own — a test, or a tool that reads the
/// token from somewhere else — uses this and never touches the environment.
pub fn resolve_with_token(
    spec: &str,
    out_dir: &Path,
    expect_sha256: Option<&str>,
    sink: &mut dyn ProgressSink,
    token: Option<&hf::Token>,
) -> Result<PathBuf, String> {
    resolve_source(parse(spec)?, out_dir, expect_sha256, sink, token)
}

/// Whether a source may be sent a token at all.
///
/// A file of this machine needs no network, and a URL of another host must
/// never be sent the token: that would hand a secret to somebody else.
fn may_carry_a_token(source: &Source) -> bool {
    match source {
        Source::Local(_) => false,
        Source::HuggingFace { .. } | Source::HuggingFaceRepo { .. } => true,
        Source::Url { url, .. } => hf::is_hugging_face_url(url),
    }
}

/// The token a source is asked with.
fn token_for<'a>(source: &Source, token: Option<&'a hf::Token>) -> Option<&'a hf::Token> {
    if may_carry_a_token(source) {
        token
    } else {
        None
    }
}

/// Resolve a classified reference.
fn resolve_source(
    source: Source,
    out_dir: &Path,
    expect_sha256: Option<&str>,
    sink: &mut dyn ProgressSink,
    token: Option<&hf::Token>,
) -> Result<PathBuf, String> {
    resolve_source_at(source, out_dir, expect_sha256, sink, token, hf::API_BASE)
}

/// Resolve a classified reference against a Hugging Face of the caller's
/// choosing.
///
/// The base is not a knob of the product: it exists so that a test can point
/// the very same resolution at a listener on this machine and read back what
/// it asked for.
fn resolve_source_at(
    source: Source,
    out_dir: &Path,
    expect_sha256: Option<&str>,
    sink: &mut dyn ProgressSink,
    token: Option<&hf::Token>,
    base: &str,
) -> Result<PathBuf, String> {
    let token = token_for(&source, token);
    match source {
        Source::Local(path) => resolve_local(&path, out_dir, expect_sha256, sink),
        Source::HuggingFace { repo, file } => {
            let dest = out_dir.join(&file);
            let digest = digest_to_check(&repo, &file, &dest, expect_sha256, token, base);
            fetch_with_token(
                &hf_url_at(&repo, &file, base),
                &dest,
                digest.as_deref(),
                sink,
                token,
            )
        }
        Source::HuggingFaceRepo { repo } => {
            resolve_repository(&repo, out_dir, expect_sha256, sink, token, base)
        }
        Source::Url { url, file } => {
            fetch_with_token(&url, &out_dir.join(&file), expect_sha256, sink, token)
        }
    }
}

/// Whether a reference names a file and nothing else.
fn is_bare_name(path: &Path) -> bool {
    path.parent()
        .map(|parent| parent.as_os_str().is_empty())
        .unwrap_or(false)
}

/// Resolve a reference that names a file of this machine.
///
/// A path that names a directory is used as it is. A bare file name is looked
/// for where it was written first — the working directory — and then in the
/// directory the models are kept in, so a model that is already downloaded is
/// found by its name alone.
fn resolve_local(
    path: &Path,
    out_dir: &Path,
    expect_sha256: Option<&str>,
    sink: &mut dyn ProgressSink,
) -> Result<PathBuf, String> {
    let bare = is_bare_name(path);
    let in_models = out_dir.join(path);
    let found = if path.is_file() {
        Some(path.to_path_buf())
    } else if bare && in_models.is_file() {
        Some(in_models.clone())
    } else {
        None
    };

    let Some(found) = found else {
        let reason = if bare {
            format!(
                "no model file at {}, and none at {}; pass a path that exists, \
                 owner/name:file.gguf, owner/name, or an https URL",
                path.display(),
                in_models.display()
            )
        } else {
            format!(
                "no model file at {}; pass a path that exists, owner/name:file.gguf, \
                 owner/name, or an https URL",
                path.display()
            )
        };
        sink.on_failed(&reason);
        return Err(reason);
    };

    if let Err(e) = verify_if_asked(&found, expect_sha256) {
        sink.on_failed(&e);
        return Err(e);
    }
    let bytes = fs::metadata(&found).map(|m| m.len()).unwrap_or(0);
    sink.on_finished(&found, bytes, expect_sha256.is_some());
    Ok(found)
}

/// The digest a file of a repository is checked against.
///
/// The digest the caller gave wins. A file that is already on this machine is
/// used without asking anything — no network call is made for a model that is
/// there. A file that is about to be fetched is checked against the digest
/// Hugging Face publishes for it, when the repository publishes one.
fn digest_to_check(
    repo: &str,
    file: &str,
    dest: &Path,
    expect_sha256: Option<&str>,
    token: Option<&hf::Token>,
    base: &str,
) -> Option<String> {
    if let Some(digest) = expect_sha256 {
        return Some(digest.to_string());
    }
    if dest.is_file() {
        return None;
    }
    published_digest(repo, file, token, base)
}

/// The digest a repository publishes for one of its files, when it publishes
/// one and the tree of the file can be read.
///
/// The file may live in a directory of the repository: a large model is
/// ordinarily published under a quantisation directory, and its digest is
/// read from the tree of that directory.
fn published_digest(
    repo: &str,
    file: &str,
    token: Option<&hf::Token>,
    base: &str,
) -> Option<String> {
    hf::file_digest_at(repo, file, &curl_binary(), token, base)
}

/// Resolve a bare repository id to one model file.
///
/// The curated table comes first, so the default model resolves without a
/// round trip. Every other id is listed, and the selection rule refuses
/// anything but a single candidate. A model that is split into shards is
/// fetched whole: `crates/gguf` opens the first shard and reads the others
/// beside it, so a set that is only half there cannot be opened.
fn resolve_repository(
    repo: &str,
    out_dir: &Path,
    expect_sha256: Option<&str>,
    sink: &mut dyn ProgressSink,
    token: Option<&hf::Token>,
    base: &str,
) -> Result<PathBuf, String> {
    if let Some((file, sha256)) = hf::curated(repo) {
        return fetch_with_token(
            &hf_url_at(repo, file, base),
            &out_dir.join(file),
            Some(sha256),
            sink,
            token,
        );
    }

    let files = match hf::list_repo_files_at(repo, &curl_binary(), token, base) {
        Ok(files) => files,
        Err(reason) => {
            sink.on_failed(&reason);
            return Err(reason);
        }
    };

    let chosen: Vec<String> = match hf::select_model(&files) {
        Ok(hf::Selection::Single(file)) => vec![file],
        Ok(hf::Selection::Split { files, .. }) => files,
        Err(err) => {
            let reason = selection_message(repo, &err);
            sink.on_failed(&reason);
            return Err(reason);
        }
    };

    // The digests the repository publishes are read once, and only when
    // something is missing: a set that is already on this machine costs no
    // network call at all. Every file the selection rule can choose is a file
    // of the root, so the tree of the root answers for all of them.
    let digests = if chosen.iter().any(|file| !out_dir.join(file).is_file()) {
        hf::repo_digests_at(repo, &curl_binary(), token, base)
    } else {
        None
    };

    let mut first: Option<PathBuf> = None;
    for file in &chosen {
        let dest = out_dir.join(file);
        // The digest of the caller names one file, so it is used only when
        // the repository offers exactly one.
        let digest = match expect_sha256 {
            Some(digest) if chosen.len() == 1 => Some(digest.to_string()),
            _ if dest.is_file() => None,
            _ => digests.as_ref().and_then(|digests| digests.get(file).cloned()),
        };
        let path = fetch_with_token(
            &hf_url_at(repo, file, base),
            &dest,
            digest.as_deref(),
            sink,
            token,
        )?;
        if first.is_none() {
            first = Some(path);
        }
    }

    first.ok_or_else(|| format!("the repository {repo} names no file"))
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
fn fetch_with_token(
    url: &str,
    dest: &Path,
    expect_sha256: Option<&str>,
    sink: &mut dyn ProgressSink,
    token: Option<&hf::Token>,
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
    transfer(url, &part, dest, expect_sha256, sink, token)
}

/// The transfer itself: curl writes to `<file>.part`, a monitor thread
/// measures it, and the file is renamed into place only after it succeeded and
/// the digest, when one is known, was checked.
///
/// The token goes to curl on its standard input, so it is never an argument
/// of the process. What curl says on its standard error is read on a thread
/// of its own: a call that wrote more than a pipe holds could never block the
/// transfer, and the reason of a failure can quote what curl said.
fn transfer(
    url: &str,
    part: &Path,
    dest: &Path,
    expect_sha256: Option<&str>,
    sink: &mut dyn ProgressSink,
    token: Option<&hf::Token>,
) -> Result<PathBuf, String> {
    let curl = curl_binary();
    let total = remote_size(url, &curl, token);

    let mut command = Command::new(&curl);
    command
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
        .arg(url);
    let config = hf::with_token(&mut command, token);
    command.stderr(Stdio::piped());

    let mut child = command.spawn().map_err(|e| {
        format!(
            "cannot run {curl}: {e}. curl ships with Windows 10+ and most Linux \
             distributions; install it or set QWEN_SM89_CURL"
        )
    })?;

    if let Some(text) = config {
        if let Some(mut pipe) = child.stdin.take() {
            if let Err(e) = pipe.write_all(text.as_bytes()) {
                let _ = child.kill();
                let _ = child.wait();
                let reason = format!("cannot give {curl} its configuration: {e}");
                sink.on_failed(&reason);
                return Err(reason);
            }
        }
    }

    let (said_tx, said_rx) = mpsc::channel::<String>();
    let stderr_pipe = child.stderr.take();
    let reader = thread::spawn(move || {
        let mut text = String::new();
        if let Some(mut pipe) = stderr_pipe {
            let _ = pipe.read_to_string(&mut text);
        }
        let _ = said_tx.send(text);
    });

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
                let _ = reader.join();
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
    let _ = reader.join();
    while let Ok((received, total)) = rx.try_recv() {
        sink.on_progress(received, total);
    }
    let said = said_rx.try_recv().unwrap_or_default();

    if !status.success() {
        let _ = fs::remove_file(part);
        let reason = hf::refusal(
            "download failed",
            &curl,
            &status.to_string(),
            url,
            &said,
            token,
        );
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
/// byte count only. The token is sent, so the size of a file in a private
/// repository is known as well.
fn remote_size(url: &str, curl: &str, token: Option<&hf::Token>) -> Option<u64> {
    let mut command = Command::new(curl);
    command
        .args([
            "-L",
            "--fail",
            "--silent",
            "--show-error",
            "--no-progress-meter",
            "--head",
        ])
        .arg(url);
    let stdin = hf::with_token(&mut command, token);
    let output = hf::run(&mut command, stdin).ok()?;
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
        let got = fetch_with_token(&url, &dest, None, &mut sink, None).unwrap();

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
        let err =
            fetch_with_token("file:///no/such/file.bin", &dest, None, &mut sink, None).unwrap_err();
        assert!(err.contains("download failed"), "unexpected: {err}");
        assert_eq!(sink.failed.len(), 1);
        assert!(sink.finished.is_empty());
        fs::remove_dir_all(&dir).unwrap();
    }

    // --- the token -------------------------------------------------------

    /// The tests that talk to a listener need curl, as the transfer above
    /// does: a machine without it says so instead of failing.
    fn curl_is_available() -> bool {
        Command::new(curl_binary()).arg("--version").output().is_ok()
    }

    #[test]
    fn a_token_is_only_ever_sent_to_hugging_face() {
        let token = hf::Token::new("hf_abc123").unwrap().expect("a token");

        let file = parse("unsloth/Qwen3-0.6B-GGUF:Qwen3-0.6B-IQ4_XS.gguf").unwrap();
        assert!(token_for(&file, Some(&token)).is_some());

        let repository = parse("unsloth/Qwen3-0.6B-GGUF").unwrap();
        assert!(token_for(&repository, Some(&token)).is_some());

        let on_hugging_face = parse("https://huggingface.co/o/n/resolve/main/f.gguf").unwrap();
        assert!(token_for(&on_hugging_face, Some(&token)).is_some());

        // A file that is already on this machine needs no network at all,
        // and a URL of another host must never be sent the token: it would
        // hand a secret to somebody else.
        let local = parse(r"C:\models\model.gguf").unwrap();
        assert!(token_for(&local, Some(&token)).is_none());
        let elsewhere = parse("https://example.invalid/f.gguf").unwrap();
        assert!(token_for(&elsewhere, Some(&token)).is_none());
    }

    #[test]
    fn a_download_sends_the_token_on_the_wire() {
        if !curl_is_available() {
            eprintln!("curl is not available here, so the token is not put on the wire");
            return;
        }
        let listener = crate::test_http::Listener::start(2, |request| {
            if request
                .to_ascii_lowercase()
                .contains("authorization: bearer hf_download")
            {
                crate::test_http::reply("200 OK", b"0123456789", request)
            } else {
                crate::test_http::reply("401 Unauthorized", b"", request)
            }
        });
        let dir = scratch("token-download");
        let dest = dir.join("model.bin");
        let token = hf::Token::new("hf_download").unwrap().expect("a token");
        let mut sink = RecordingSink::default();
        let url = format!("{}/model.bin", listener.base);

        fetch_with_token(&url, &dest, None, &mut sink, Some(&token)).unwrap();

        assert_eq!(fs::read(&dest).unwrap(), b"0123456789");
        let asked = listener.asked();
        assert_eq!(asked.len(), 2, "one HEAD and one GET: {asked:?}");
        for request in &asked {
            assert!(
                request
                    .to_ascii_lowercase()
                    .contains("authorization: bearer hf_download"),
                "the token must reach the wire: {request}"
            );
        }
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_download_that_needs_a_token_says_so_when_none_is_set() {
        if !curl_is_available() {
            eprintln!("curl is not available here, so the refusal is not exercised");
            return;
        }
        let listener = crate::test_http::Listener::start(2, |request| {
            crate::test_http::reply("401 Unauthorized", b"", request)
        });
        let dir = scratch("token-needed");
        let dest = dir.join("model.bin");
        let mut sink = RecordingSink::default();
        let url = format!("{}/model.bin", listener.base);

        let err = fetch_with_token(&url, &dest, None, &mut sink, None).unwrap_err();

        assert!(err.contains("BARRACUDA_HF_TOKEN"), "unexpected: {err}");
        assert!(err.contains("401"), "unexpected: {err}");
        assert!(!dest.exists(), "a failed download leaves no file behind");
        for request in listener.asked() {
            assert!(
                !request.to_ascii_lowercase().contains("authorization"),
                "no token was set, so none may be sent: {request}"
            );
        }
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_token_is_never_sent_to_a_host_that_is_not_hugging_face() {
        if !curl_is_available() {
            eprintln!("curl is not available here, so the wire is not exercised");
            return;
        }
        let listener = crate::test_http::Listener::start(2, |request| {
            crate::test_http::reply("200 OK", b"0123456789", request)
        });
        let dir = scratch("foreign-host");
        let token = hf::Token::new("hf_foreign_guard").unwrap().expect("a token");
        let mut sink = RecordingSink::default();
        let url = format!("{}/model.bin", listener.base);

        let got = resolve_with_token(&url, &dir, None, &mut sink, Some(&token)).unwrap();

        assert_eq!(fs::read(&got).unwrap(), b"0123456789");
        for request in listener.asked() {
            assert!(
                !request.to_ascii_lowercase().contains("authorization"),
                "a host that is not Hugging Face must never be sent the token: {request}"
            );
        }
        fs::remove_dir_all(&dir).unwrap();
    }

    // --- what is already on this machine, and what is fetched ---------------

    #[test]
    fn a_bare_file_name_is_looked_for_in_the_models_directory() {
        let dir = scratch("bare-name");
        let path = dir.join("model.gguf");
        fs::write(&path, b"weights").unwrap();
        // The name alone names a model that is already downloaded.
        assert_eq!(resolve("model.gguf", &dir, None).unwrap(), path);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_bare_file_name_that_is_nowhere_names_both_places_it_was_looked_for() {
        let dir = scratch("bare-missing");
        let err = resolve("no-such-model.gguf", &dir, None).unwrap_err();
        assert!(err.contains("no model file at"), "unexpected: {err}");
        assert!(
            err.contains(&dir.display().to_string()),
            "the models directory must be named: {err}"
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_file_fetched_from_a_repository_is_checked_against_the_digest_it_publishes() {
        if !curl_is_available() {
            eprintln!("curl is not available here, so the published digest is not exercised");
            return;
        }
        const BODY: &[u8] = b"0123456789";
        let tree = format!(
            r#"[{{"type":"file","path":"model.gguf","size":10,"lfs":{{"oid":"{}","size":10}}}}]"#,
            sha256::to_hex(&sha256::sha256_bytes(BODY))
        );
        let listener = crate::test_http::Listener::start(3, move |request| {
            let line = request.lines().next().unwrap_or_default();
            let path = line.split_whitespace().nth(1).unwrap_or_default();
            if path.ends_with("/tree/main") {
                crate::test_http::reply("200 OK", tree.as_bytes(), request)
            } else {
                crate::test_http::reply("200 OK", BODY, request)
            }
        });
        let dir = scratch("published-digest");
        let mut sink = RecordingSink::default();

        let got = resolve_source_at(
            parse("owner/name:model.gguf").unwrap(),
            &dir,
            None,
            &mut sink,
            None,
            &listener.base,
        )
        .unwrap();

        assert_eq!(got, dir.join("model.gguf"));
        assert_eq!(sink.finished.len(), 1);
        assert!(
            sink.finished[0].2,
            "the digest the repository publishes must be checked: {:?}",
            sink.finished
        );
        listener.asked();
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_file_whose_digest_is_not_the_one_published_is_refused() {
        if !curl_is_available() {
            eprintln!("curl is not available here, so the refusal is not exercised");
            return;
        }
        const BODY: &[u8] = b"0123456789";
        let tree = format!(
            r#"[{{"type":"file","path":"model.gguf","size":10,"lfs":{{"oid":"{}","size":10}}}}]"#,
            "0".repeat(64)
        );
        let listener = crate::test_http::Listener::start(3, move |request| {
            let line = request.lines().next().unwrap_or_default();
            let path = line.split_whitespace().nth(1).unwrap_or_default();
            if path.ends_with("/tree/main") {
                crate::test_http::reply("200 OK", tree.as_bytes(), request)
            } else {
                crate::test_http::reply("200 OK", BODY, request)
            }
        });
        let dir = scratch("wrong-digest");
        let mut sink = RecordingSink::default();

        let err = resolve_source_at(
            parse("owner/name:model.gguf").unwrap(),
            &dir,
            None,
            &mut sink,
            None,
            &listener.base,
        )
        .unwrap_err();

        assert!(err.contains("sha256 mismatch"), "unexpected: {err}");
        assert!(!dir.join("model.gguf").exists(), "no file may be left");
        assert!(!dir.join("model.gguf.part").exists(), "no part may be left");
        listener.asked();
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn every_shard_of_a_split_set_is_fetched() {
        if !curl_is_available() {
            eprintln!("curl is not available here, so the split set is not fetched");
            return;
        }
        const FIRST: &[u8] = b"shard-one";
        const SECOND: &[u8] = b"shard-two";
        let listing = r#"{"siblings":[{"rfilename":"m-00001-of-00002.gguf"},{"rfilename":"m-00002-of-00002.gguf"}]}"#;
        let tree = format!(
            r#"[{{"type":"file","path":"m-00001-of-00002.gguf","size":9,"lfs":{{"oid":"{}","size":9}}}},{{"type":"file","path":"m-00002-of-00002.gguf","size":9,"lfs":{{"oid":"{}","size":9}}}}]"#,
            sha256::to_hex(&sha256::sha256_bytes(FIRST)),
            sha256::to_hex(&sha256::sha256_bytes(SECOND)),
        );
        let listener = crate::test_http::Listener::start(6, move |request| {
            let line = request.lines().next().unwrap_or_default();
            let path = line.split_whitespace().nth(1).unwrap_or_default();
            if path.ends_with("/tree/main") {
                crate::test_http::reply("200 OK", tree.as_bytes(), request)
            } else if path.starts_with("/api/models/") {
                crate::test_http::reply("200 OK", listing.as_bytes(), request)
            } else if path.ends_with("m-00001-of-00002.gguf") {
                crate::test_http::reply("200 OK", FIRST, request)
            } else {
                crate::test_http::reply("200 OK", SECOND, request)
            }
        });
        let dir = scratch("split-set");
        let mut sink = RecordingSink::default();

        let got = resolve_source_at(
            parse("owner/name").unwrap(),
            &dir,
            None,
            &mut sink,
            None,
            &listener.base,
        )
        .unwrap();

        assert_eq!(got, dir.join("m-00001-of-00002.gguf"));
        assert_eq!(fs::read(dir.join("m-00001-of-00002.gguf")).unwrap(), FIRST);
        assert_eq!(fs::read(dir.join("m-00002-of-00002.gguf")).unwrap(), SECOND);
        assert_eq!(sink.finished.len(), 2, "both shards: {:?}", sink.finished);
        assert!(
            sink.finished.iter().all(|(_, _, checked)| *checked),
            "both shards are checked against the digest the repository publishes: {:?}",
            sink.finished
        );
        listener.asked();
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_reference_names_a_model_when_the_next_run_could_load_it() {
        let dir = scratch("names-a-model");
        let models = dir.join("models");
        fs::create_dir_all(&models).unwrap();
        let here = dir.join("here.gguf");
        fs::write(&here, b"x").unwrap();
        fs::write(models.join("bare.gguf"), b"x").unwrap();

        // A file of this machine, by its path and by its bare name.
        assert!(names_a_model(&here.to_string_lossy(), &models));
        assert!(names_a_model("bare.gguf", &models));
        // A reference the network serves, downloaded or not.
        assert!(names_a_model("owner/name:file.gguf", &models));
        assert!(names_a_model("owner/name", &models));
        assert!(names_a_model(DEFAULT_MODEL, &models));
        // A path to a file that is not there, a name that is nowhere, and a
        // text that is not a reference at all.
        assert!(!names_a_model(
            &dir.join("nothing.ggu").to_string_lossy(),
            &models
        ));
        assert!(!names_a_model("nowhere.gguf", &models));
        assert!(!names_a_model("", &models));

        fs::remove_dir_all(&dir).unwrap();
    }
}
