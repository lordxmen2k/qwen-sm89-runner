//! Every model on this machine is read and judged for a reason that names what
//! is wrong.
//!
//! This is the check that found a plain dense Qwen3-32B being refused with
//! "the tensor list could not be read": the file was readable, and one tensor
//! type this build did not decode made the whole list unreadable. A model that
//! cannot be read cannot be run, so this holds the reading itself.
//!
//! It is ignored because it needs the models directory of this machine. Run it
//! with:
//!
//! ```powershell
//! cargo test -p model --test models_on_disk -- --ignored --nocapture
//! ```
//!
//! The directory is `BARRACUDA_MODELS_DIR`, then `QWEN_SM89_MODELS_DIR`, then
//! `G:\models`. A machine without any of them has nothing to check and the test
//! says so.

use std::path::{Path, PathBuf};

use gguf::GgufModel;
use model::detect::detect_model;

fn models_dir() -> Option<PathBuf> {
    for name in ["BARRACUDA_MODELS_DIR", "QWEN_SM89_MODELS_DIR"] {
        if let Ok(value) = std::env::var(name) {
            let path = PathBuf::from(value);
            if path.is_dir() {
                return Some(path);
            }
        }
    }
    let default = PathBuf::from("G:/models");
    default.is_dir().then_some(default)
}

fn gguf_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            gguf_files(&path, out);
        } else if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")) {
            out.push(path);
        }
    }
}

#[test]
#[ignore]
fn every_model_on_this_machine_is_read_and_judged() {
    let Some(root) = models_dir() else {
        println!("no models directory on this machine: nothing to check");
        return;
    };
    let mut files = Vec::new();
    gguf_files(&root, &mut files);
    files.sort();
    assert!(!files.is_empty(), "{} holds no .gguf file", root.display());

    for path in files {
        let model = GgufModel::open(&path)
            .unwrap_or_else(|why| panic!("{} cannot be opened: {why}", path.display()));

        let infos = model.tensor_infos();
        assert!(
            !infos.is_empty(),
            "{} holds no tensor header",
            path.display()
        );

        let detection = detect_model(&model);
        println!(
            "{}: {} tensors, architecture {}, {}",
            path.display(),
            infos.len(),
            detection.architecture.as_deref().unwrap_or("unknown"),
            match detection.refusal_reason() {
                None => "this build runs it".to_owned(),
                Some(reason) => reason,
            }
        );

        if let Some(reason) = detection.refusal_reason() {
            assert!(
                !reason.contains("could not be read"),
                "{} is refused for an unreadable tensor list: {reason}",
                path.display()
            );
        }
        assert!(
            !detection
                .notes
                .iter()
                .any(|note| note.contains("metadata alone")),
            "{} was judged from its metadata alone: {:?}",
            path.display(),
            detection.notes
        );
    }
}
