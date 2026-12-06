//! The Hugging Face listing, the curated table and the selection rule.
//!
//! A repository can hold several GGUFs — the same model in several
//! quantisations, or a model split into shards — so a bare repository id can
//! only be resolved by a rule, never by a guess. The rule is the one of
//! section 7 of the design document: keep the root-level `.gguf` files, group
//! the split sets, keep only the complete ones, and refuse anything but a
//! single candidate.

use std::collections::BTreeMap;
use std::process::Command;
use std::sync::Mutex;

use crate::json::parse;

/// The repository the runner already records as its default.
pub const DEFAULT_REPO: &str = "unsloth/Qwen3-0.6B-GGUF";
pub const DEFAULT_FILE: &str = "Qwen3-0.6B-IQ4_XS.gguf";
pub const DEFAULT_SHA256: &str = "dacc1fe1dc6f4799f366ac3385299f71c7e02c58b8702448a174f14d91b1c64d";

/// The curated table: repository id -> (file, sha256).
///
/// Only entries whose digest is known are listed here.
pub fn curated(repo: &str) -> Option<(&'static str, &'static str)> {
    match repo {
        DEFAULT_REPO => Some((DEFAULT_FILE, DEFAULT_SHA256)),
        _ => None,
    }
}

/// The file names in a repository, from the Hugging Face model listing.
pub fn list_repo_files(repo: &str, curl: &str) -> Result<Vec<String>, String> {
    if !is_usable_repo_id(repo) {
        return Err(format!(
            "{repo:?} is not a usable repository id; expected owner/name"
        ));
    }
    let url = format!("https://huggingface.co/api/models/{repo}");
    let output = Command::new(curl)
        .args([
            "-L",
            "--fail",
            "--silent",
            "--show-error",
            "--no-progress-meter",
        ])
        .arg(&url)
        .output()
        .map_err(|e| {
            format!(
                "cannot run {curl}: {e}. curl ships with Windows 10+ and most Linux \
                 distributions; install it or set QWEN_SM89_CURL"
            )
        })?;
    if !output.status.success() {
        return Err(format!(
            "the listing of {repo} failed: {curl} exited with {} for {url}",
            output.status
        ));
    }
    let text = String::from_utf8_lossy(&output.stdout).into_owned();
    parse_siblings(&text)
}

/// The `rfilename` values of a captured listing response.
pub fn parse_siblings(text: &str) -> Result<Vec<String>, String> {
    let value = parse(text).map_err(|e| format!("the listing is not valid JSON: {e}"))?;
    let siblings = value
        .get("siblings")
        .and_then(|s| s.as_array())
        .ok_or_else(|| "the listing has no siblings array".to_string())?;
    let mut names = Vec::new();
    for sibling in siblings {
        let name = sibling
            .get("rfilename")
            .and_then(|n| n.as_str())
            .ok_or_else(|| "a sibling of the listing has no rfilename".to_string())?;
        names.push(name.to_string());
    }
    Ok(names)
}

/// The logical model a repository offers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Selection {
    Single(String),
    Split { base: String, shards: usize },
}

/// Why a repository could not be resolved to one model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SelectionError {
    /// The repository holds no model file at all.
    NoCandidates(Vec<String>),
    /// The repository holds more than one model file.
    Ambiguous(Vec<String>),
}

/// The incomplete split sets that were dropped by the last selection.
pub fn selection_warnings() -> Vec<String> {
    match SELECTION_WARNINGS.lock() {
        Ok(guard) => guard.clone(),
        Err(poisoned) => poisoned.into_inner().clone(),
    }
}

/// The warnings of the last selection.
static SELECTION_WARNINGS: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// The candidate a selection offers, with the file that names it.
struct Candidate {
    /// The file the caller would name as `owner/name:file.gguf`.
    file: String,
    /// What the candidate is.
    selection: Selection,
}

/// Apply the selection rule of section 7 to the files of a repository.
///
/// The rule never guesses: exactly one candidate is chosen, none is an error
/// and more than one is an error that names them.
pub fn select_model(files: &[String]) -> Result<Selection, SelectionError> {
    let mut warnings: Vec<String> = Vec::new();
    let mut candidates: Vec<Candidate> = Vec::new();

    // Only the root-level `.gguf` files are candidates. A file in a
    // subdirectory is never a model of its own.
    let mut singles: Vec<String> = Vec::new();
    let mut splits: BTreeMap<(String, usize, String), BTreeMap<usize, String>> = BTreeMap::new();
    for name in files {
        if name.contains('/') || !is_gguf(name) {
            continue;
        }
        match shard_of(name) {
            Some((base, index, total, total_text)) => {
                splits
                    .entry((base, total, total_text))
                    .or_default()
                    .insert(index, name.clone());
            }
            None => singles.push(name.clone()),
        }
    }

    for name in singles {
        candidates.push(Candidate {
            file: name.clone(),
            selection: Selection::Single(name),
        });
    }

    for ((base, total, total_text), shards) in splits {
        let missing: Vec<usize> = (1..=total).filter(|i| !shards.contains_key(i)).collect();
        if missing.is_empty() {
            let first = shards
                .get(&1)
                .cloned()
                .unwrap_or_else(|| format!("{base}-00001-of-{total_text}.gguf"));
            candidates.push(Candidate {
                file: first,
                selection: Selection::Split {
                    base: base.clone(),
                    shards: total,
                },
            });
        } else {
            let present: Vec<String> = shards.values().cloned().collect();
            let missing_names: Vec<String> = missing
                .iter()
                .map(|i| format!("{base}-{i:05}-of-{total_text}.gguf"))
                .collect();
            warnings.push(format!(
                "the split set {base} is incomplete: {} of {total} shards are present ({}); \
                 the missing shards are {}",
                present.len(),
                present.join(", "),
                missing_names.join(", ")
            ));
        }
    }

    let mut guard = match SELECTION_WARNINGS.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    *guard = warnings;
    drop(guard);

    match candidates.len() {
        0 => Err(SelectionError::NoCandidates(files.to_vec())),
        1 => Ok(candidates.remove(0).selection),
        _ => Err(SelectionError::Ambiguous(
            candidates.into_iter().map(|c| c.file).collect(),
        )),
    }
}

/// Whether a name is a GGUF file.
fn is_gguf(name: &str) -> bool {
    name.len() >= 5 && name[name.len() - 5..].eq_ignore_ascii_case(".gguf")
}

/// The parts of a shard file name.
///
/// The runner and `crates/gguf` name a shard `<base>-<index:05>-of-<total>.gguf`.
fn shard_of(name: &str) -> Option<(String, usize, usize, String)> {
    if !is_gguf(name) {
        return None;
    }
    let stem = &name[..name.len() - 5];
    let of_at = stem.rfind("-of-")?;
    let total_text = &stem[of_at + 4..];
    if total_text.is_empty() || !total_text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let total: usize = total_text.parse().ok()?;
    let head = &stem[..of_at];
    let dash = head.rfind('-')?;
    let index_text = &head[dash + 1..];
    if index_text.len() != 5 || !index_text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let index: usize = index_text.parse().ok()?;
    if index == 0 || total == 0 || index > total {
        return None;
    }
    let base = &head[..dash];
    if base.is_empty() {
        return None;
    }
    Some((base.to_string(), index, total, total_text.to_string()))
}

/// Whether a repository id can be put into a URL.
///
/// The id must look like `owner/name` and must hold nothing but letters,
/// digits, dots, dashes, underscores and slashes, so it cannot smuggle a
/// query string or a fragment into the URL.
fn is_usable_repo_id(repo: &str) -> bool {
    let mut segments = repo.split('/');
    let owner = match segments.next() {
        Some(owner) => owner,
        None => return false,
    };
    let name = match segments.next() {
        Some(name) => name,
        None => return false,
    };
    if segments.next().is_some() {
        return false;
    }
    is_repo_segment(owner) && is_repo_segment(name)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_single_gguf_is_selected() {
        let sel = select_model(&["README.md".into(), "model.gguf".into()]).unwrap();
        assert_eq!(sel, Selection::Single("model.gguf".into()));
    }

    #[test]
    fn a_complete_split_set_is_selected() {
        let files = vec![
            "m-00001-of-00002.gguf".to_string(),
            "m-00002-of-00002.gguf".to_string(),
        ];
        let sel = select_model(&files).unwrap();
        assert_eq!(sel, Selection::Split { base: "m".into(), shards: 2 });
    }

    #[test]
    fn an_incomplete_split_set_is_dropped_and_named() {
        let files = vec!["m-00001-of-00002.gguf".to_string(), "model.gguf".to_string()];
        let sel = select_model(&files).unwrap();
        assert_eq!(sel, Selection::Single("model.gguf".into()));
        // and the dropped set must be reported
        assert!(
            selection_warnings()
                .iter()
                .any(|w| w.contains("m-00001-of-00002")),
            "the dropped split set must be named: {:?}",
            selection_warnings()
        );
    }

    #[test]
    fn several_quantisations_are_refused_with_the_candidate_list() {
        let files = vec!["a-IQ4_XS.gguf".into(), "a-Q4_K_M.gguf".into()];
        let err = select_model(&files).unwrap_err();
        match err {
            SelectionError::Ambiguous(candidates) => {
                assert_eq!(candidates.len(), 2);
                assert!(candidates.iter().any(|c| c.contains("Q4_K_M")));
            }
            other => panic!("expected an ambiguity, got {other:?}"),
        }
    }

    #[test]
    fn a_repository_without_gguf_files_is_refused() {
        let err = select_model(&["README.md".into(), "tokenizer.json".into()]).unwrap_err();
        assert!(matches!(err, SelectionError::NoCandidates(_)));
    }

    #[test]
    fn the_curated_table_resolves_the_default_repository() {
        let (file, sha) = curated("unsloth/Qwen3-0.6B-GGUF").expect("the default repo is curated");
        assert_eq!(file, "Qwen3-0.6B-IQ4_XS.gguf");
        assert_eq!(sha, "dacc1fe1dc6f4799f366ac3385299f71c7e02c58b8702448a174f14d91b1c64d");
    }

    #[test]
    fn a_hugging_face_listing_response_parses() {
        // The fixture is a captured response; see the note below.
        let text = include_str!("fixtures/hf_model_listing.json");
        let files = parse_siblings(text).expect("the fixture parses");
        assert!(files.iter().any(|f| f == "Qwen3-0.6B-IQ4_XS.gguf"));
    }

    #[test]
    fn a_file_in_a_subdirectory_is_not_a_candidate() {
        let files = vec!["sub/model.gguf".to_string()];
        let err = select_model(&files).unwrap_err();
        assert!(matches!(err, SelectionError::NoCandidates(_)));
    }

    #[test]
    fn a_repository_id_must_be_usable_in_a_url() {
        assert!(is_usable_repo_id("unsloth/Qwen3-0.6B-GGUF"));
        assert!(!is_usable_repo_id("unsloth/Qwen3?a=b"));
        assert!(!is_usable_repo_id("unsloth/Qwen3#f"));
        assert!(!is_usable_repo_id("unsloth"));
        assert!(!is_usable_repo_id("a/b/c"));
        assert!(!is_usable_repo_id("unsloth/"));
    }

    #[test]
    fn a_listing_without_siblings_is_an_error() {
        assert!(parse_siblings("{\"id\":\"x\"}").is_err());
        assert!(parse_siblings("not json").is_err());
    }
}
