// The list of models the dropdown offers. What must stay true is written
// here: a model of the folder is offered once, a split model is offered by its
// first shard, a reference that was taken out of the list stays out of it, and
// a reference whose file is gone is still offered and says so.

use barracuda::library::{entries, scan, Origin};
use std::path::{Path, PathBuf};

fn write(dir: &Path, name: &str) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, b"not really a model").unwrap();
    path
}

fn references(list: &[barracuda::library::Entry]) -> Vec<String> {
    list.iter().map(|entry| entry.reference.clone()).collect()
}

#[test]
fn a_model_of_the_folder_is_offered() {
    let dir = tempfile::tempdir().unwrap();
    let model = write(dir.path(), "tiny.gguf");

    assert_eq!(scan(dir.path()), vec![model.clone()]);

    let list = entries(&[], &[], dir.path());
    assert_eq!(
        references(&list),
        vec![model.to_string_lossy().into_owned()]
    );
    assert_eq!(list[0].origin, Origin::InFolder);
    assert!(list[0].on_disk, "the file is there");
    assert_eq!(list[0].label, "tiny");
}

#[test]
fn a_file_that_is_not_a_model_is_not_offered() {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), "notes.txt");
    write(dir.path(), "tiny.gguf.part");
    write(dir.path(), "tiny.gguf.curlpart");
    write(dir.path(), "tiny.GGUF");

    let found = scan(dir.path());
    assert_eq!(
        found,
        vec![dir.path().join("tiny.GGUF")],
        "only a file that is a model is offered"
    );
}

#[test]
fn a_model_in_a_folder_of_the_folder_is_offered() {
    let dir = tempfile::tempdir().unwrap();
    let inner = dir.path().join("UD-Q3_K_XL");
    std::fs::create_dir_all(&inner).unwrap();
    let model = write(&inner, "model.gguf");

    assert_eq!(scan(dir.path()), vec![model.clone()]);

    let list = entries(&[], &[], dir.path());
    assert_eq!(list[0].label, "UD-Q3_K_XL/model");
    assert_eq!(list[0].reference, model.to_string_lossy().into_owned());
}

#[test]
fn a_shard_that_is_not_the_first_is_not_offered() {
    let dir = tempfile::tempdir().unwrap();
    let first = write(dir.path(), "model-00001-of-00002.gguf");
    write(dir.path(), "model-00002-of-00002.gguf");

    assert_eq!(
        scan(dir.path()),
        vec![first],
        "a split model is offered by the file a load is made with"
    );
}

#[test]
fn a_split_model_of_one_shard_is_still_offered() {
    let dir = tempfile::tempdir().unwrap();
    let only = write(dir.path(), "model-00001-of-00001.gguf");

    assert_eq!(scan(dir.path()), vec![only]);
}

#[test]
fn a_name_that_only_looks_like_a_shard_is_a_model_of_its_own() {
    let dir = tempfile::tempdir().unwrap();
    let a = write(dir.path(), "a-of-b.gguf");
    let b = write(dir.path(), "model-of-00002.gguf");

    let mut expected = vec![a, b];
    expected.sort();
    assert_eq!(scan(dir.path()), expected);
}

#[test]
fn a_folder_that_is_not_there_offers_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("no-such-folder");

    assert!(scan(&missing).is_empty());
    assert!(entries(&[], &[], &missing).is_empty());
}

#[test]
fn the_models_of_the_folder_are_offered_in_a_stable_order() {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), "beta.gguf");
    write(dir.path(), "Alpha.gguf");
    write(dir.path(), "gamma.gguf");

    let labels: Vec<String> = entries(&[], &[], dir.path())
        .into_iter()
        .map(|entry| entry.label)
        .collect();
    assert_eq!(labels, vec!["Alpha", "beta", "gamma"]);
}

#[test]
fn a_saved_reference_is_offered_before_the_files_of_the_folder_and_newest_first() {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), "in-folder.gguf");
    let saved = vec![
        "owner/older:older.gguf".to_string(),
        "owner/newer:newer.gguf".to_string(),
    ];

    let list = entries(&saved, &[], dir.path());
    assert_eq!(
        references(&list),
        vec![
            "owner/newer:newer.gguf".to_string(),
            "owner/older:older.gguf".to_string(),
            dir.path()
                .join("in-folder.gguf")
                .to_string_lossy()
                .into_owned(),
        ]
    );
    assert_eq!(list[0].origin, Origin::Saved);
    assert_eq!(list[2].origin, Origin::InFolder);
}

#[test]
fn a_saved_reference_and_the_file_it_names_are_one_entry() {
    let dir = tempfile::tempdir().unwrap();
    let model = write(dir.path(), "tiny.gguf");
    let saved = vec![model.to_string_lossy().into_owned()];

    let list = entries(&saved, &[], dir.path());
    assert_eq!(
        references(&list),
        vec![model.to_string_lossy().into_owned()]
    );
    assert_eq!(list[0].origin, Origin::Saved);
}

#[test]
fn a_saved_reference_that_names_a_file_of_the_folder_is_not_offered_twice() {
    let dir = tempfile::tempdir().unwrap();
    let model = write(dir.path(), "tiny.gguf");
    let saved = vec!["owner/name:tiny.gguf".to_string()];

    let list = entries(&saved, &[], dir.path());
    assert_eq!(references(&list), vec!["owner/name:tiny.gguf".to_string()]);
    assert!(
        list[0].on_disk,
        "the repository file is the file of the folder"
    );
    assert_eq!(list[0].label, "tiny");
    let _ = model;
}

#[test]
fn a_saved_reference_whose_file_is_gone_is_offered_and_says_so() {
    let dir = tempfile::tempdir().unwrap();
    let saved = vec!["owner/name:gone.gguf".to_string()];

    let list = entries(&saved, &[], dir.path());
    assert_eq!(references(&list), vec!["owner/name:gone.gguf".to_string()]);
    assert_eq!(list[0].origin, Origin::Saved);
    assert!(!list[0].on_disk, "the file is not on this machine");
    assert_eq!(list[0].label, "owner/name:gone.gguf");
}

#[test]
fn a_saved_reference_outside_the_folder_keeps_its_whole_path_as_its_label() {
    let dir = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let model = write(outside.path(), "elsewhere.gguf");
    let saved = vec![model.to_string_lossy().into_owned()];

    let list = entries(&saved, &[], dir.path());
    assert_eq!(list.len(), 1);
    assert!(list[0].on_disk);
    assert_eq!(list[0].label, model.to_string_lossy().trim_end_matches(".gguf"));
}

#[test]
fn a_saved_reference_that_is_a_bare_name_is_the_file_of_the_folder() {
    // The loader looks for a bare file name in the folder the models are kept
    // in, so the list must not say that the model is not on this machine.
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), "tiny.gguf");
    let saved = vec!["tiny.gguf".to_string()];

    let list = entries(&saved, &[], dir.path());

    assert_eq!(list.len(), 1, "one model is one row: {list:?}");
    assert!(list[0].on_disk, "the bare name is the file of the folder");
    assert_eq!(list[0].label, "tiny");
}

#[test]
fn a_bare_name_that_is_not_in_the_folder_is_not_on_this_machine() {
    let dir = tempfile::tempdir().unwrap();
    let saved = vec!["tiny.gguf".to_string()];

    let list = entries(&saved, &[], dir.path());

    assert_eq!(list.len(), 1);
    assert!(!list[0].on_disk);
    // A model whose file is not here is shown by the reference itself, so what
    // the user typed is what the row says.
    assert_eq!(list[0].label, "tiny.gguf");
}

#[test]
fn a_reference_that_was_taken_out_of_the_list_is_not_offered() {
    let dir = tempfile::tempdir().unwrap();
    let model = write(dir.path(), "tiny.gguf");
    let hidden = vec![model.to_string_lossy().into_owned()];

    assert!(entries(&[], &hidden, dir.path()).is_empty());
}

#[test]
fn a_reference_that_was_taken_out_of_the_list_hides_the_file_it_names() {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), "tiny.gguf");
    let hidden = vec!["owner/name:tiny.gguf".to_string()];

    assert!(entries(&[], &hidden, dir.path()).is_empty());
}

#[test]
fn a_reference_that_was_taken_out_of_the_list_is_not_offered_from_the_saved_ones_either() {
    let dir = tempfile::tempdir().unwrap();
    let saved = vec!["owner/name:tiny.gguf".to_string()];
    let hidden = vec!["owner/name:tiny.gguf".to_string()];

    assert!(entries(&saved, &hidden, dir.path()).is_empty());
}
