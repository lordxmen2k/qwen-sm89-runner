//! The list of models the window offers.
//!
//! The list is the references the user opened before and the model files of
//! the folder the models are kept in. Nothing here downloads anything and
//! nothing here reads a weight: a row of the list is a reference, a label and
//! whether the file that reference names is on this machine now.
//!
//! A model that was taken out of the list stays out of it. The file is never
//! touched — a model is expensive to fetch and it may be the only copy — so
//! the reference is remembered as hidden and the row is not offered again
//! until the user opens that model once more.

use std::path::{Path, PathBuf};

use crate::download::{destination_for, DestinationPolicy};

/// Where a row of the list comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Origin {
    /// A reference the user opened before; the settings keep it.
    Saved,
    /// A model file of the folder the models are kept in.
    InFolder,
}

/// One model of the list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    /// The reference a load is made with.
    pub reference: String,
    /// What the row shows.
    pub label: String,
    /// Where the row comes from.
    pub origin: Origin,
    /// Whether the file the reference names is on this machine now.
    pub on_disk: bool,
}

/// How deep the folder is read: the folder itself and the folders inside it.
///
/// A model that was downloaded in shards is kept in a folder of its own, so
/// one level below the folder is where those models are. Nothing below that is
/// read: a folder of a folder of models is not a place this product writes to,
/// and walking a whole drive to fill a dropdown would cost more than it gives.
const DEPTH: usize = 2;

/// The model files of a folder, one file per model.
///
/// A model that is split into shards is one model, and it is offered by its
/// first shard, because that is the file a load is made with. A file that is
/// not a `.gguf` is not a model, and a folder that cannot be read holds
/// nothing: a list that is empty is a true answer, not a failure.
pub fn scan(dir: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    collect(dir, DEPTH, &mut found);
    found.sort_by_key(|path| path.to_string_lossy().to_lowercase());
    found
}

/// The models the list offers.
///
/// The references that were saved come first, newest first, and then the model
/// files of the folder that no saved reference already names. A reference that
/// was taken out of the list is not offered, whatever it names.
pub fn entries(saved: &[String], hidden: &[String], dir: &Path) -> Vec<Entry> {
    let policy = DestinationPolicy {
        models_dir: dir.to_path_buf(),
    };
    let mut list: Vec<Entry> = Vec::new();
    let mut named: Vec<PathBuf> = Vec::new();

    for reference in saved.iter().rev() {
        if hidden
            .iter()
            .any(|other| same_reference(other, reference, &policy, dir))
        {
            continue;
        }
        let path = file_of(reference, &policy, dir);
        if let Some(path) = &path {
            if named.iter().any(|other| same_path(other, path)) {
                continue;
            }
            named.push(path.clone());
        }
        let on_disk = path.as_ref().is_some_and(|path| path.is_file());
        list.push(Entry {
            reference: reference.clone(),
            label: label_of(reference, path.as_deref(), on_disk, dir),
            origin: Origin::Saved,
            on_disk,
        });
    }

    for file in scan(dir) {
        if named.iter().any(|other| same_path(other, &file)) {
            continue;
        }
        if hidden
            .iter()
            .any(|other| resolves_to(other, &file, &policy, dir))
        {
            continue;
        }
        list.push(Entry {
            reference: file.to_string_lossy().into_owned(),
            label: label_of(&file.to_string_lossy(), Some(&file), true, dir),
            origin: Origin::InFolder,
            on_disk: true,
        });
    }

    list
}

/// Reads one folder, and the folders inside it while there is depth left.
fn collect(dir: &Path, depth: usize, found: &mut Vec<PathBuf>) {
    if depth == 0 {
        return;
    }
    let Ok(reading) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in reading.flatten() {
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        let path = entry.path();
        if kind.is_dir() {
            collect(&path, depth - 1, found);
        } else if kind.is_file() && is_a_model(&path) {
            found.push(path);
        }
    }
}

/// Whether a file is a model a load can be made with.
fn is_a_model(path: &Path) -> bool {
    let Some(name) = path.file_name().map(|name| name.to_string_lossy()) else {
        return false;
    };
    let name = name.to_ascii_lowercase();
    if !name.ends_with(".gguf") {
        return false;
    }
    // The shards of a split model are named `<model>-00001-of-00002.gguf`, and
    // the first one is the file a load is made with.
    match shard_number(&name[..name.len() - ".gguf".len()]) {
        Some(number) => number == 1,
        None => true,
    }
}

/// The number of a shard in its name, when the name is the name of a shard.
fn shard_number(stem: &str) -> Option<u32> {
    let (left, count) = stem.rsplit_once("-of-")?;
    if count.is_empty() || !count.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let (_, index) = left.rsplit_once('-')?;
    if index.is_empty() || !index.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    index.parse().ok()
}

/// What the row of a model shows.
///
/// A model that is in the folder is shown by its place in that folder, so two
/// models of the same name in two folders are told apart. A model that is
/// somewhere else is shown by its whole path. A model whose file is not on
/// this machine is shown by the reference itself, because the path alone
/// would not say where it comes from.
///
/// The extension is left out of a name: the reference field beside the
/// dropdown already carries it, and a row that repeats it says nothing.
fn label_of(reference: &str, path: Option<&Path>, on_disk: bool, dir: &Path) -> String {
    if !on_disk {
        return reference.to_string();
    }
    match path {
        Some(path) => {
            let shown = match path.strip_prefix(dir) {
                Ok(relative) => relative.to_string_lossy().replace('\\', "/"),
                Err(_) => path.to_string_lossy().into_owned(),
            };
            strip_model_extension(&shown)
        }
        None => reference.to_string(),
    }
}

/// A name without the extension of a model file.
fn strip_model_extension(name: &str) -> String {
    if name.len() >= ".gguf".len() && name[name.len() - ".gguf".len()..].eq_ignore_ascii_case(".gguf")
    {
        return name[..name.len() - ".gguf".len()].to_string();
    }
    name.to_string()
}

/// Whether two references are the same model.
fn same_reference(a: &str, b: &str, policy: &DestinationPolicy, dir: &Path) -> bool {
    if a == b {
        return true;
    }
    match (file_of(a, policy, dir), file_of(b, policy, dir)) {
        (Some(x), Some(y)) => same_path(&x, &y),
        _ => false,
    }
}

/// Whether a reference names a file.
fn resolves_to(reference: &str, file: &Path, policy: &DestinationPolicy, dir: &Path) -> bool {
    match file_of(reference, policy, dir) {
        Some(path) => same_path(&path, file),
        None => false,
    }
}

/// The file a reference names, when it names one.
///
/// A bare file name is looked for the way the loader looks for it: where it
/// was written first, and then in the folder the models are kept in. A name
/// that is not found anywhere is still the path the reference names, so the
/// row can say that the model is not on this machine.
fn file_of(reference: &str, policy: &DestinationPolicy, dir: &Path) -> Option<PathBuf> {
    let path = destination_for(reference, policy.clone()).ok()?;
    if path.is_file() {
        return Some(path);
    }
    let bare = path
        .parent()
        .map(|parent| parent.as_os_str().is_empty())
        .unwrap_or(false);
    if bare {
        let in_folder = dir.join(&path);
        if in_folder.is_file() {
            return Some(in_folder);
        }
    }
    Some(path)
}

/// Whether two paths are the same file.
///
/// A path that exists is compared as the system names it, so two spellings of
/// one file are one file. A path that is not there is compared as it was
/// written, without regard to case, which is how this system names files.
fn same_path(a: &Path, b: &Path) -> bool {
    if let (Ok(x), Ok(y)) = (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        return x == y;
    }
    a.to_string_lossy().to_lowercase() == b.to_string_lossy().to_lowercase()
}
