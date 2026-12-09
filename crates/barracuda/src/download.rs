//! Model acquisition: the destination policy, the transfer and the progress
//! that goes into the trace.
//!
//! The resolution and the transfer belong to the runner, which already does
//! them and already checks a digest when one is known. This module decides
//! where a model lands, calls the runner, and turns the progress of the
//! transfer into trace events.

use std::path::{Path, PathBuf};

use qwen_sm89_runner::hf;
use qwen_sm89_runner::model_ref::{self, ProgressSink, Source};
use thiserror::Error;
use trace::{EventKind, SourceKind, TraceHandle};

/// Where the models are kept.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DestinationPolicy {
    /// The directory the models are downloaded into.
    pub models_dir: PathBuf,
}

impl Default for DestinationPolicy {
    /// The environment wins, so the installer can point the product at a
    /// directory of its own. Without it, the models live in the per-user
    /// directory of the product. Never a hard-coded drive letter.
    fn default() -> Self {
        DestinationPolicy {
            models_dir: default_models_dir(),
        }
    }
}

/// The model that is on the machine now.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Acquired {
    /// Where the model file is.
    pub path: PathBuf,
    /// How many bytes it holds.
    pub bytes: u64,
    /// Whether the digest was checked. The product never claims a check it
    /// did not make.
    pub digest_checked: bool,
    /// Whether a transfer was made. A file that was already on this machine is
    /// acquired without one, and the caller must be able to tell the two
    /// apart: it may not say a model was downloaded when nothing was.
    pub transferred: bool,
    /// Where it came from.
    pub source: SourceKind,
}

/// Why a model could not be acquired.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum DownloadError {
    /// The reference was refused.
    #[error("{0}")]
    Refused(String),
    /// The models directory could not be used.
    #[error("{0}")]
    Io(String),
}

/// What a reference resolves to, as the trace shows it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Resolution {
    /// Where the model comes from.
    pub source: SourceKind,
    /// The file it names.
    pub file: String,
    /// How it was named.
    pub how: String,
}

/// The path a reference will land on, without touching the network.
///
/// A path on this machine is used as it is. A repository file, a repository
/// of the curated table and a URL land in the models directory. A repository
/// that is not in the curated table holds no known file name, so it is
/// refused: the file has to be named.
pub fn destination_for(spec: &str, policy: DestinationPolicy) -> Result<PathBuf, DownloadError> {
    Ok(match model_ref::parse(spec).map_err(DownloadError::Refused)? {
        Source::Local(path) => path,
        Source::HuggingFace { file, .. } => policy.models_dir.join(file_name(&file)?),
        Source::HuggingFaceRepo { repo } => {
            let (file, _) = hf::curated(&repo).ok_or_else(|| {
                DownloadError::Refused(format!(
                    "the repository {repo} is not in the curated table; name the file you want \
                     as {repo}:file.gguf"
                ))
            })?;
            policy.models_dir.join(file_name(file)?)
        }
        Source::Url { file, .. } => policy.models_dir.join(file_name(&file)?),
    })
}

/// What a reference resolves to, as the trace shows it.
pub fn describe(spec: &str) -> Result<Resolution, DownloadError> {
    Ok(match model_ref::parse(spec).map_err(DownloadError::Refused)? {
        Source::Local(path) => Resolution {
            source: SourceKind::LocalPath,
            file: path.to_string_lossy().into_owned(),
            how: "the model file is already on this machine".to_string(),
        },
        Source::HuggingFace { file, .. } => Resolution {
            source: SourceKind::HuggingFaceFile,
            file,
            how: "the repository names the file".to_string(),
        },
        Source::HuggingFaceRepo { repo } => {
            let curated = hf::curated(&repo);
            Resolution {
                source: SourceKind::HuggingFaceRepositoryListing,
                file: curated
                    .map(|(file, _)| file.to_string())
                    .unwrap_or_else(|| repo.clone()),
                how: match curated {
                    Some(_) => "the curated table names the file".to_string(),
                    None => "the repository is listed and one file is chosen".to_string(),
                },
            }
        }
        Source::Url { file, .. } => Resolution {
            source: SourceKind::Url,
            file,
            how: "the URL names the file".to_string(),
        },
    })
}

/// Resolve and, when needed, download, reporting every step through the sink
/// and into the trace.
///
/// The resolution and the transfer belong to the runner. A file that is
/// already on the machine is never downloaded again; the trace records that
/// it is in place.
pub fn acquire(
    spec: &str,
    policy: &DestinationPolicy,
    sink: &mut dyn ProgressSink,
    trace: &TraceHandle,
) -> Result<Acquired, DownloadError> {
    let resolution = match describe(spec) {
        Ok(resolution) => resolution,
        Err(e) => {
            report_failure(sink, trace, &e.to_string());
            return Err(e);
        }
    };

    // The models directory is created when it does not exist.
    if let Err(e) = std::fs::create_dir_all(&policy.models_dir) {
        let reason = format!("cannot create {}: {e}", policy.models_dir.display());
        report_failure(sink, trace, &reason);
        return Err(DownloadError::Io(reason));
    }

    let mut reporting = Reporting {
        sink,
        trace,
        failed: false,
        finished: None,
        started: false,
    };
    let path = match model_ref::resolve_with(spec, &policy.models_dir, None, &mut reporting) {
        Ok(path) => path,
        Err(reason) => {
            // The runner reports most of its failures itself. The ones it
            // does not are reported here, so the trace always carries the
            // reason.
            if !reporting.failed {
                report_failure(reporting.sink, reporting.trace, &reason);
            }
            return Err(DownloadError::Refused(reason));
        }
    };

    let (bytes, digest_checked) = match &reporting.finished {
        Some((_, bytes, digest_checked)) => (*bytes, *digest_checked),
        None => {
            let bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            (bytes, false)
        }
    };

    Ok(Acquired {
        path,
        bytes,
        digest_checked,
        transferred: reporting.started,
        source: resolution.source,
    })
}

/// A sink that tells the caller and the trace what the runner reports.
struct Reporting<'a> {
    sink: &'a mut dyn ProgressSink,
    trace: &'a TraceHandle,
    /// Whether a failure was reported.
    failed: bool,
    /// The size of the file and whether its digest was checked.
    finished: Option<(PathBuf, u64, bool)>,
    /// Whether a transfer was started. The runner reports a file that is
    /// already on the machine with `on_finished` alone, and the trace must not
    /// call that a download.
    started: bool,
}

impl ProgressSink for Reporting<'_> {
    fn on_start(&mut self, url: &str, dest: &std::path::Path) {
        self.sink.on_start(url, dest);
        self.started = true;
        self.trace.emit(EventKind::DownloadStarted {
            url: url.to_string(),
            total_bytes: None,
        });
    }

    fn on_progress(&mut self, received_bytes: u64, total_bytes: Option<u64>) {
        self.sink.on_progress(received_bytes, total_bytes);
        self.trace.emit(EventKind::DownloadProgress {
            received_bytes,
            total_bytes,
        });
    }

    fn on_finished(&mut self, path: &std::path::Path, bytes: u64, digest_checked: bool) {
        self.sink.on_finished(path, bytes, digest_checked);
        self.finished = Some((path.to_path_buf(), bytes, digest_checked));
        if self.started {
            self.trace.emit(EventKind::DownloadFinished {
                path: path.to_string_lossy().into_owned(),
                bytes,
                digest_checked,
            });
        } else {
            // No transfer happened: the file was already on this machine. The
            // trace says exactly that, so it never claims a download it did
            // not make.
            self.trace.emit(EventKind::Note {
                text: format!(
                    "the model was already on this machine: {} ({bytes} bytes, digest checked: {})",
                    path.display(),
                    if digest_checked { "yes" } else { "no" }
                ),
            });
        }
    }

    fn on_failed(&mut self, reason: &str) {
        self.failed = true;
        self.sink.on_failed(reason);
        self.trace.emit(EventKind::ResolveRefused {
            reason: reason.to_string(),
        });
    }
}

/// Tells the caller and the trace that something went wrong.
fn report_failure(sink: &mut dyn ProgressSink, trace: &TraceHandle, reason: &str) {
    sink.on_failed(reason);
    trace.emit(EventKind::ResolveRefused {
        reason: reason.to_string(),
    });
}

/// A file name that cannot escape the models directory.
fn file_name(name: &str) -> Result<String, DownloadError> {
    if name.is_empty() {
        return Err(DownloadError::Refused(
            "the reference has no file name".to_string(),
        ));
    }
    if name.contains('/') || name.contains('\\') || name.contains("..") {
        return Err(DownloadError::Refused(format!(
            "{name:?} is not a usable file name; it must not hold a path"
        )));
    }
    Ok(name.to_string())
}

/// The directory the models are kept in.
///
/// `BARRACUDA_MODELS_DIR` wins, so an operator or the installer can point the
/// product at a directory of its own. Without it the product keeps the
/// runner's default — `G:\models` on this machine, overridable with
/// `QWEN_SM89_MODELS` — so a model that is already on the machine is found and
/// never downloaded a second time.
pub fn default_models_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("BARRACUDA_MODELS_DIR") {
        if !dir.trim().is_empty() {
            return PathBuf::from(dir);
        }
    }
    model_ref::default_models_dir()
}

/// The directory the models are kept in: the one the user chose, or the
/// default when the user chose none.
///
/// A folder the user did not choose is never invented: the default is the
/// place the models already are, so a model that is on the machine is found
/// and never downloaded a second time.
pub fn models_dir_of(chosen: Option<&Path>) -> PathBuf {
    match chosen {
        Some(dir) if !dir.as_os_str().is_empty() => dir.to_path_buf(),
        _ => default_models_dir(),
    }
}

/// Makes a folder ready to hold the models, and says why it cannot when it
/// cannot.
///
/// A folder that is not there is created, so the folder the user typed is a
/// folder that exists before the next download looks for it. A path that is a
/// file is refused, because it cannot hold a model.
pub fn prepare_models_dir(dir: &Path) -> Result<(), String> {
    if dir.as_os_str().is_empty() {
        return Err("the model folder is empty".to_string());
    }
    if dir.is_file() {
        return Err(format!(
            "{} is a file, so it cannot hold the models",
            dir.display()
        ));
    }
    std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))
}

#[cfg(test)]
mod tests {
    use super::default_models_dir;
    use qwen_sm89_runner::model_ref::DEFAULT_MODELS_DIR;
    use std::path::PathBuf;

    /// The two environment variables are process-wide, so this test owns them
    /// and no other test in this binary may read them.
    #[test]
    fn the_product_keeps_the_runner_default_unless_it_is_told_otherwise() {
        std::env::remove_var("BARRACUDA_MODELS_DIR");
        std::env::remove_var("QWEN_SM89_MODELS");
        let expected = if cfg!(windows) {
            PathBuf::from(DEFAULT_MODELS_DIR)
        } else {
            PathBuf::from("models")
        };
        assert_eq!(
            default_models_dir(),
            expected,
            "an existing model must be found where the runner keeps it"
        );

        std::env::set_var("BARRACUDA_MODELS_DIR", r"D:\barracuda\models");
        assert_eq!(default_models_dir(), PathBuf::from(r"D:\barracuda\models"));
        std::env::remove_var("BARRACUDA_MODELS_DIR");
    }
}
