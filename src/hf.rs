//! The Hugging Face listing, the curated table and the selection rule.
//!
//! A repository can hold several GGUFs — the same model in several
//! quantisations, or a model split into shards — so a bare repository id can
//! only be resolved by a rule, never by a guess. The rule is the one of
//! section 7 of the design document: keep the root-level `.gguf` files, group
//! the split sets, keep only the complete ones, and refuse anything but a
//! single candidate.

use std::collections::BTreeMap;
use std::io::Write;
use std::process::{Command, Output, Stdio};
use std::sync::Mutex;

use crate::json::parse;

/// The repository the runner already records as its default.
pub const DEFAULT_REPO: &str = "unsloth/Qwen3-0.6B-GGUF";
pub const DEFAULT_FILE: &str = "Qwen3-0.6B-IQ4_XS.gguf";
pub const DEFAULT_SHA256: &str = "dacc1fe1dc6f4799f366ac3385299f71c7e02c58b8702448a174f14d91b1c64d";

/// The base of the Hugging Face API and of the files it serves.
pub const API_BASE: &str = "https://huggingface.co";

/// The environment variables a token is read from, in the order they are read.
///
/// The variable of the product wins, so an operator can give the product a
/// token of its own without changing the token of the machine.
pub const TOKEN_VARIABLES: [&str; 2] = ["BARRACUDA_HF_TOKEN", "HF_TOKEN"];

/// A Hugging Face access token that can be sent in an HTTP header.
///
/// A token is never printed: the `Debug` of a token says that it is a token
/// and nothing else, so a log, a trace event or a panic message can never
/// carry a secret.
#[derive(Clone, PartialEq, Eq)]
pub struct Token(String);

impl Token {
    /// A token from raw text.
    ///
    /// Text that holds nothing but blanks is no token at all, so a variable
    /// that was exported empty counts as unset. A token that cannot be sent
    /// in a header is refused rather than mangled: a quote would end the
    /// value of the curl configuration, a backslash would escape the next
    /// character, a control character would end the line and a byte outside
    /// ASCII is not a header value at all.
    pub fn new(raw: &str) -> Result<Option<Token>, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }
        if let Some(bad) = trimmed.chars().find(|c| !is_header_byte(*c)) {
            return Err(format!(
                "it holds {bad:?}, and a token cannot hold a quote, a backslash, \
                 a control character or a byte outside ASCII"
            ));
        }
        Ok(Some(Token(trimmed.to_string())))
    }

    /// The token itself.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// The header that carries the token.
    pub fn header(&self) -> String {
        format!("Authorization: Bearer {}", self.0)
    }
}

impl std::fmt::Debug for Token {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Token(<redacted>)")
    }
}

/// Whether a character can stand in a header value that curl reads from a
/// configuration.
fn is_header_byte(c: char) -> bool {
    c.is_ascii() && !c.is_ascii_control() && c != '"' && c != '\\'
}

/// The token of this machine, when one is set.
///
/// The variable of the product wins, and a variable that holds nothing but
/// blanks counts as unset, so the next variable answers.
pub fn token_from_env() -> Result<Option<Token>, String> {
    for name in TOKEN_VARIABLES {
        let Ok(raw) = std::env::var(name) else {
            continue;
        };
        match Token::new(&raw) {
            Ok(Some(token)) => return Ok(Some(token)),
            Ok(None) => continue,
            Err(reason) => {
                return Err(format!("{name} holds a token that cannot be used: {reason}"))
            }
        }
    }
    Ok(None)
}

/// The curl configuration that carries the token.
///
/// The token goes to the standard input of curl and never to its arguments:
/// an argument is visible in the process list of the machine, in a shell
/// history and in a log, and a token must never be any of those.
pub fn curl_config(token: Option<&Token>) -> String {
    match token {
        Some(token) => format!("header = \"{}\"\n", token.header()),
        None => String::new(),
    }
}

/// Add the token to a curl command.
///
/// The command is told to read its configuration from the standard input, and
/// the text that has to be written there is returned. A command without a
/// token is left exactly as it was, so an anonymous call is the call curl
/// would have made anyway.
pub fn with_token(command: &mut Command, token: Option<&Token>) -> Option<String> {
    let token = token?;
    command.stdin(Stdio::piped());
    command.args(["--config", "-"]);
    Some(curl_config(Some(token)))
}

/// Run a curl command to completion, writing `stdin` when there is one.
///
/// The pipe is closed as soon as the text is written, so curl reads the whole
/// configuration and sees the end of it. The output of curl is captured here:
/// a command that is spawned without a pipe of its own would write to the
/// console of the process and the caller would read nothing.
pub(crate) fn run(command: &mut Command, stdin: Option<String>) -> std::io::Result<Output> {
    let Some(text) = stdin else {
        return command.output();
    };
    command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = command.spawn()?;
    if let Some(mut pipe) = child.stdin.take() {
        if let Err(e) = pipe.write_all(text.as_bytes()) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(e);
        }
    }
    child.wait_with_output()
}

/// Whether a call without a token was refused because it needs one.
fn needs_a_token(stderr: &str) -> bool {
    stderr.lines().any(|line| {
        let line = line.to_ascii_lowercase();
        (line.contains("401") || line.contains("403")) && line.contains("error")
    })
}

/// Remove a secret from a text that is about to be shown.
fn redact(text: &str, token: Option<&Token>) -> String {
    match token {
        Some(token) if !token.as_str().is_empty() => text.replace(token.as_str(), "<redacted>"),
        _ => text.to_string(),
    }
}

/// The reason a curl call failed, as one sentence.
///
/// The reason says what curl said, and when a call without a token was
/// refused it names the variable that would let it through. It never repeats
/// a token, whatever curl printed.
pub(crate) fn refusal(
    what: &str,
    curl: &str,
    status: &str,
    url: &str,
    stderr: &str,
    token: Option<&Token>,
) -> String {
    let mut reason = format!("{what}: {curl} exited with {status} for {url}");
    let said = stderr.trim();
    if !said.is_empty() {
        reason.push_str(&format!("; {curl} said: {}", redact(said, token)));
    }
    if token.is_none() && needs_a_token(stderr) {
        reason.push_str(&format!(
            "; the server refused a request without a token, so the repository is private or \
             gated: set {} (or {}) to a Hugging Face access token and try again",
            TOKEN_VARIABLES[0], TOKEN_VARIABLES[1]
        ));
    }
    reason
}

/// Whether a URL is served by Hugging Face.
pub fn is_hugging_face_url(url: &str) -> bool {
    let url = url.to_ascii_lowercase();
    url.starts_with("https://huggingface.co/") || url.starts_with("http://huggingface.co/")
}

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
///
/// The token of the environment is used when one is set, so a private or a
/// gated repository can be listed.
pub fn list_repo_files(repo: &str, curl: &str) -> Result<Vec<String>, String> {
    let token = token_from_env()?;
    list_repo_files_with(repo, curl, token.as_ref())
}

/// The file names in a repository, with the token to ask with.
pub fn list_repo_files_with(
    repo: &str,
    curl: &str,
    token: Option<&Token>,
) -> Result<Vec<String>, String> {
    list_repo_files_at(repo, curl, token, API_BASE)
}

/// The listing of a repository at a base of the caller's choosing.
///
/// The base is not a knob of the product: it exists so that a test can point
/// the very same call at a listener on this machine and read back the request
/// it made.
pub(crate) fn list_repo_files_at(
    repo: &str,
    curl: &str,
    token: Option<&Token>,
    base: &str,
) -> Result<Vec<String>, String> {
    if !is_usable_repo_id(repo) {
        return Err(format!(
            "{repo:?} is not a usable repository id; expected owner/name"
        ));
    }
    let url = format!("{base}/api/models/{repo}");
    let mut command = Command::new(curl);
    command
        .args([
            "-L",
            "--fail",
            "--silent",
            "--show-error",
            "--no-progress-meter",
        ])
        .arg(&url);
    let stdin = with_token(&mut command, token);
    let output = run(&mut command, stdin).map_err(|e| {
        format!(
            "cannot run {curl}: {e}. curl ships with Windows 10+ and most Linux \
             distributions; install it or set QWEN_SM89_CURL"
        )
    })?;
    if !output.status.success() {
        return Err(refusal(
            &format!("the listing of {repo} failed"),
            curl,
            &output.status.to_string(),
            &url,
            &String::from_utf8_lossy(&output.stderr),
            token,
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

/// The digests Hugging Face publishes for the files of a tree, by path.
///
/// Only a file that is stored as LFS carries one: the `oid` of its LFS entry
/// is the SHA-256 of the file itself. A file that is not stored that way has
/// no published digest, and nothing is claimed for it.
///
/// The key is the path the tree gives the entry, which is the path inside the
/// repository: an entry of a directory listing is `directory/file`, so a model
/// published under a quantisation directory is found under its whole path.
///
/// A text that is not a listing of a tree yields nothing at all, so a caller
/// can never take a malformed answer for a repository without digests.
pub fn parse_tree(text: &str) -> Option<BTreeMap<String, String>> {
    let value = parse(text).ok()?;
    let entries = value.as_array()?;
    let mut digests = BTreeMap::new();
    for entry in entries {
        let Some(path) = entry.get("path").and_then(|path| path.as_str()) else {
            continue;
        };
        let Some(oid) = entry
            .get("lfs")
            .and_then(|lfs| lfs.get("oid"))
            .and_then(|oid| oid.as_str())
        else {
            continue;
        };
        digests.insert(path.to_string(), oid.to_string());
    }
    Some(digests)
}

/// The digests a repository publishes for its files, when they can be read.
///
/// A tree that cannot be read yields nothing at all: a caller then claims no
/// digest rather than a check it did not make.
pub fn repo_digests(
    repo: &str,
    curl: &str,
    token: Option<&Token>,
) -> Option<BTreeMap<String, String>> {
    repo_digests_at(repo, curl, token, API_BASE)
}

/// The digests of a repository at a base of the caller's choosing.
pub(crate) fn repo_digests_at(
    repo: &str,
    curl: &str,
    token: Option<&Token>,
    base: &str,
) -> Option<BTreeMap<String, String>> {
    if !is_usable_repo_id(repo) {
        return None;
    }
    tree_digests_at(&format!("{base}/api/models/{repo}/tree/main"), curl, token)
}

/// The digests one tree of a repository publishes.
///
/// A tree that cannot be read yields nothing at all: a caller then claims no
/// digest rather than a check it did not make.
fn tree_digests_at(
    url: &str,
    curl: &str,
    token: Option<&Token>,
) -> Option<BTreeMap<String, String>> {
    let mut command = Command::new(curl);
    command
        .args([
            "-L",
            "--fail",
            "--silent",
            "--show-error",
            "--no-progress-meter",
        ])
        .arg(url);
    let stdin = with_token(&mut command, token);
    let output = run(&mut command, stdin).ok()?;
    if !output.status.success() {
        return None;
    }
    parse_tree(&String::from_utf8_lossy(&output.stdout))
}

/// The digest a repository publishes for one of its files, when it publishes
/// one and the tree of the file can be read.
///
/// The file may live in a directory of the repository, and a model published
/// under a quantisation directory is the ordinary case for a large model. The
/// tree of the directory that holds the file is listed, so such a file is
/// checked like a file at the root. Asking for the whole tree of a repository
/// instead would answer with the first page of a listing that can be longer
/// than one page, and a file that is not on that page would silently lose its
/// digest.
///
/// A path that could leave the repository yields nothing at all, and no
/// request is made for it.
pub(crate) fn file_digest_at(
    repo: &str,
    file: &str,
    curl: &str,
    token: Option<&Token>,
    base: &str,
) -> Option<String> {
    if !is_usable_repo_id(repo) || file.is_empty() {
        return None;
    }
    let (directory, name) = match file.rsplit_once('/') {
        Some((directory, name)) => (directory, name),
        None => ("", file),
    };
    if name.is_empty() || name == "." || name == ".." {
        return None;
    }
    if !directory.is_empty() && !directory.split('/').all(is_tree_segment) {
        return None;
    }
    let digests = if directory.is_empty() {
        repo_digests_at(repo, curl, token, base)?
    } else {
        let url = format!("{base}/api/models/{repo}/tree/main/{directory}");
        tree_digests_at(&url, curl, token)?
    };
    digests.get(file).cloned()
}

/// Whether one segment of a path inside a repository is usable in a tree
/// request. A segment that is empty, a dot, two dots, or anything but the
/// characters a repository path is written with is refused.
fn is_tree_segment(segment: &str) -> bool {
    !segment.is_empty()
        && segment != "."
        && segment != ".."
        && segment
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// The logical model a repository offers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Selection {
    Single(String),
    /// A model split into shards.
    ///
    /// The names are the ones the repository really uses, in the order of
    /// their index: a split set is fetched whole, so every name matters.
    Split { base: String, files: Vec<String> },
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
            let files: Vec<String> = (1..=total)
                .filter_map(|index| shards.get(&index).cloned())
                .collect();
            let first = files
                .first()
                .cloned()
                .unwrap_or_else(|| format!("{base}-00001-of-{total_text}.gguf"));
            candidates.push(Candidate {
                file: first,
                selection: Selection::Split {
                    base: base.clone(),
                    files,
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
        assert_eq!(
            sel,
            Selection::Split {
                base: "m".into(),
                files: vec![
                    "m-00001-of-00002.gguf".to_string(),
                    "m-00002-of-00002.gguf".to_string()
                ]
            }
        );
    }

    #[test]
    fn a_complete_split_set_names_every_shard_in_order() {
        // The names are the ones the repository really uses, in the order of
        // their index: a shard set is fetched whole, so every name matters.
        let files = vec![
            "m-00002-of-00002.gguf".to_string(),
            "m-00001-of-00002.gguf".to_string(),
        ];
        let sel = select_model(&files).unwrap();
        match sel {
            Selection::Split { base, files } => {
                assert_eq!(base, "m");
                assert_eq!(
                    files,
                    vec![
                        "m-00001-of-00002.gguf".to_string(),
                        "m-00002-of-00002.gguf".to_string()
                    ]
                );
            }
            other => panic!("expected a split set, got {other:?}"),
        }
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

    // --- the token -------------------------------------------------------

    #[test]
    fn blank_text_is_no_token() {
        assert_eq!(Token::new("").unwrap(), None);
        assert_eq!(Token::new("   \r\n\t ").unwrap(), None);
    }

    #[test]
    fn a_token_becomes_an_authorization_header_on_the_standard_input() {
        let token = Token::new("  hf_abc123  ").unwrap().expect("a token");
        assert_eq!(token.as_str(), "hf_abc123");
        assert_eq!(
            curl_config(Some(&token)),
            "header = \"Authorization: Bearer hf_abc123\"\n"
        );

        let mut command = Command::new("curl");
        command.args(["-L", "--fail"]);
        let stdin = with_token(&mut command, Some(&token));
        let args: Vec<String> = command
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        assert_eq!(args, vec!["-L", "--fail", "--config", "-"]);
        assert!(
            !args.iter().any(|arg| arg.contains("hf_abc123")),
            "the token must never be an argument of curl: {args:?}"
        );
        assert_eq!(
            stdin.as_deref(),
            Some("header = \"Authorization: Bearer hf_abc123\"\n")
        );
    }

    #[test]
    fn without_a_token_curl_is_left_exactly_as_it_was() {
        assert_eq!(curl_config(None), "");
        let mut command = Command::new("curl");
        command.args(["-L"]);
        assert!(with_token(&mut command, None).is_none());
        let args: Vec<String> = command
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        assert_eq!(args, vec!["-L"]);
    }

    #[test]
    fn a_token_that_cannot_be_sent_in_a_header_is_refused() {
        // A quote would end the value of the curl configuration, a backslash
        // would escape the next character, a control character would end the
        // line and a byte outside ASCII is not a header value at all.
        for raw in [
            "hf_a\"b",
            "hf_a\\b",
            "hf_a\nb",
            "hf_a\rb",
            "hf_a\tb",
            "hf_a\u{e9}b",
        ] {
            let err = Token::new(raw).unwrap_err();
            assert!(
                !err.contains("hf_a"),
                "the refusal must not repeat the token: {err}"
            );
        }
        // and a real token is not refused
        assert!(Token::new("hf_abc123").unwrap().is_some());
    }

    #[test]
    fn a_token_is_never_printed() {
        let token = Token::new("hf_abc123").unwrap().expect("a token");
        let shown = format!("{token:?}");
        assert!(
            !shown.contains("hf_abc123"),
            "a token must never be printed: {shown}"
        );
    }

    #[test]
    fn a_refusal_never_repeats_the_token() {
        let token = Token::new("hf_leak_guard").unwrap().expect("a token");
        let reason = refusal(
            "the listing of owner/name failed",
            "curl",
            "exit code: 22",
            "https://huggingface.co/api/models/owner/name",
            "curl: (22) hf_leak_guard was refused",
            Some(&token),
        );
        assert!(
            !reason.contains("hf_leak_guard"),
            "a refusal must never repeat the token: {reason}"
        );
        assert!(reason.contains("<redacted>"), "unexpected: {reason}");
    }

    #[test]
    fn an_anonymous_refusal_names_the_variable_that_would_let_it_through() {
        let reason = refusal(
            "the listing of owner/name failed",
            "curl",
            "exit code: 22",
            "https://huggingface.co/api/models/owner/name",
            "curl: (22) The requested URL returned error: 401",
            None,
        );
        assert!(reason.contains("BARRACUDA_HF_TOKEN"), "unexpected: {reason}");
        assert!(reason.contains("HF_TOKEN"), "unexpected: {reason}");
    }

    #[test]
    fn a_refusal_that_is_not_about_access_does_not_blame_the_token() {
        let reason = refusal(
            "the listing of owner/name failed",
            "curl",
            "exit code: 22",
            "https://huggingface.co/api/models/owner/name",
            "curl: (22) The requested URL returned error: 404",
            None,
        );
        assert!(
            !reason.contains("BARRACUDA_HF_TOKEN"),
            "a missing file is not a missing token: {reason}"
        );
    }

    /// The two variables are process-wide, so this test owns them and no other
    /// test of this binary reads them.
    #[test]
    fn the_token_of_the_environment_is_the_first_variable_that_holds_one() {
        std::env::remove_var("BARRACUDA_HF_TOKEN");
        std::env::remove_var("HF_TOKEN");
        assert_eq!(token_from_env().unwrap(), None);

        std::env::set_var("HF_TOKEN", "hf_fallback");
        assert_eq!(
            token_from_env().unwrap().map(|t| t.as_str().to_string()),
            Some("hf_fallback".to_string())
        );

        std::env::set_var("BARRACUDA_HF_TOKEN", "hf_primary");
        assert_eq!(
            token_from_env().unwrap().map(|t| t.as_str().to_string()),
            Some("hf_primary".to_string())
        );

        // A variable that holds nothing but blanks is not set.
        std::env::set_var("BARRACUDA_HF_TOKEN", "   ");
        assert_eq!(
            token_from_env().unwrap().map(|t| t.as_str().to_string()),
            Some("hf_fallback".to_string())
        );

        std::env::remove_var("BARRACUDA_HF_TOKEN");
        std::env::remove_var("HF_TOKEN");
    }

    #[test]
    fn a_listing_is_asked_with_the_token_on_the_wire() {
        let body = r#"{"siblings":[{"rfilename":"model.gguf"}]}"#;
        let listener = crate::test_http::Listener::start(1, move |request| {
            crate::test_http::reply("200 OK", body.as_bytes(), request)
        });
        let token = Token::new("hf_wire_token").unwrap().expect("a token");
        let files = list_repo_files_at("owner/name", "curl", Some(&token), &listener.base)
            .expect("the listing is answered");
        assert_eq!(files, vec!["model.gguf".to_string()]);

        let asked = listener.asked();
        assert_eq!(asked.len(), 1);
        assert!(
            asked[0]
                .to_ascii_lowercase()
                .contains("authorization: bearer hf_wire_token"),
            "the token must reach the wire: {}",
            asked[0]
        );
    }

    #[test]
    fn a_listing_that_needs_a_token_says_so_when_none_is_set() {
        let listener = crate::test_http::Listener::start(1, |request| {
            crate::test_http::reply("401 Unauthorized", b"", request)
        });
        let err = list_repo_files_at("owner/name", "curl", None, &listener.base).unwrap_err();
        assert!(err.contains("BARRACUDA_HF_TOKEN"), "unexpected: {err}");

        let asked = listener.asked();
        assert!(
            !asked[0].to_ascii_lowercase().contains("authorization"),
            "no token was set, so none may be sent: {}",
            asked[0]
        );
    }

    // --- the digests a repository publishes --------------------------------

    #[test]
    fn the_published_digests_of_a_repository_are_read_from_its_tree() {
        // The fixture is a real capture of the tree of the default repository.
        let text = include_str!("fixtures/hf_tree_listing.json");
        let digests = parse_tree(text).expect("the captured tree parses");
        assert_eq!(
            digests.get("Qwen3-0.6B-IQ4_XS.gguf").map(String::as_str),
            Some(DEFAULT_SHA256),
            "the digest Hugging Face publishes for the default model is the curated one"
        );
        assert!(digests.contains_key("Qwen3-0.6B-Q4_K_M.gguf"));
    }

    #[test]
    fn a_file_that_is_not_stored_as_lfs_has_no_published_digest() {
        let tree = r#"[{"type":"file","path":"README.md","size":12,"oid":"abc"}]"#;
        let digests = parse_tree(tree).expect("the tree parses");
        assert!(digests.is_empty(), "unexpected: {digests:?}");
    }

    #[test]
    fn a_tree_that_is_not_a_list_yields_no_digest_at_all() {
        assert!(parse_tree("not json").is_none());
        assert!(parse_tree("{\"siblings\":[]}").is_none());
    }

    #[test]
    fn the_digests_of_a_directory_listing_are_found_under_their_whole_path() {
        // A directory listing names its entries with the path inside the
        // repository, so a model published under a quantisation directory is
        // found under its whole path.
        let tree = r#"[{"type":"file","path":"UD-IQ4_XS/model.gguf","size":10,"lfs":{"oid":"bb","size":10}}]"#;
        let digests = parse_tree(tree).expect("the tree parses");
        assert_eq!(
            digests.get("UD-IQ4_XS/model.gguf").map(String::as_str),
            Some("bb"),
            "unexpected: {digests:?}"
        );
    }

    #[test]
    fn a_file_in_a_directory_of_a_repository_has_a_published_digest() {
        let tree = r#"[{"type":"file","path":"UD-IQ4_XS/model.gguf","size":10,"lfs":{"oid":"bb","size":10}}]"#;
        let listener = crate::test_http::Listener::start(1, move |request| {
            crate::test_http::reply("200 OK", tree.as_bytes(), request)
        });
        let digest = file_digest_at(
            "owner/name",
            "UD-IQ4_XS/model.gguf",
            "curl",
            None,
            &listener.base,
        );
        assert_eq!(digest.as_deref(), Some("bb"));
        let asked = listener.asked();
        assert!(
            asked[0].contains("/api/models/owner/name/tree/main/UD-IQ4_XS"),
            "the tree of the directory was asked for: {}",
            asked[0]
        );
    }

    #[test]
    fn a_file_at_the_root_is_asked_for_in_the_root_tree() {
        let tree =
            r#"[{"type":"file","path":"model.gguf","size":10,"lfs":{"oid":"aa","size":10}}]"#;
        let listener = crate::test_http::Listener::start(1, move |request| {
            crate::test_http::reply("200 OK", tree.as_bytes(), request)
        });
        let digest = file_digest_at("owner/name", "model.gguf", "curl", None, &listener.base);
        assert_eq!(digest.as_deref(), Some("aa"));
        let asked = listener.asked();
        assert!(
            asked[0].contains("/api/models/owner/name/tree/main"),
            "the tree of the root was asked for: {}",
            asked[0]
        );
        assert!(
            !asked[0].contains("/tree/main/"),
            "no directory was asked for: {}",
            asked[0]
        );
    }

    #[test]
    fn a_path_that_could_leave_the_repository_is_never_asked_for() {
        let listener = crate::test_http::Listener::start(0, |request| {
            crate::test_http::reply("200 OK", b"[]", request)
        });
        for file in [
            "../secret",
            "a//b",
            "dir/..",
            "dir/",
            "",
            ".",
            "..",
            "a/./b",
        ] {
            assert_eq!(
                file_digest_at("owner/name", file, "curl", None, &listener.base),
                None,
                "{file:?}"
            );
        }
        assert!(listener.asked().is_empty(), "no request was made");
    }

    #[test]
    fn the_tree_of_a_repository_is_asked_with_the_token() {
        let tree = r#"[{"type":"file","path":"model.gguf","size":10,"lfs":{"oid":"aa","size":10}}]"#;
        let listener = crate::test_http::Listener::start(1, move |request| {
            if request
                .to_ascii_lowercase()
                .contains("authorization: bearer hf_tree")
            {
                crate::test_http::reply("200 OK", tree.as_bytes(), request)
            } else {
                crate::test_http::reply("401 Unauthorized", b"", request)
            }
        });
        let token = Token::new("hf_tree").unwrap().expect("a token");
        let digests = repo_digests_at("owner/name", "curl", Some(&token), &listener.base);
        assert_eq!(
            digests.and_then(|d| d.get("model.gguf").cloned()),
            Some("aa".to_string())
        );
        let asked = listener.asked();
        assert!(
            asked[0]
                .to_ascii_lowercase()
                .contains("authorization: bearer hf_tree"),
            "the token must reach the wire: {}",
            asked[0]
        );
    }

    #[test]
    fn a_tree_that_cannot_be_read_yields_no_digest_at_all() {
        let listener = crate::test_http::Listener::start(1, |request| {
            crate::test_http::reply("404 Not Found", b"", request)
        });
        assert!(repo_digests_at("owner/name", "curl", None, &listener.base).is_none());
        listener.asked();
    }
}
