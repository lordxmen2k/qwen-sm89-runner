//! A process that is killed cannot remove the endpoint file it wrote, so the
//! file can outlive the endpoint it names. These tests hold what the product
//! does with such a file when an endpoint starts.

use std::io::Write;
use std::net::TcpListener;
use std::path::{Path, PathBuf};

use barracuda::persist;

/// Writes an endpoint file and gives its path back.
fn write_file(dir: &Path, text: &str) -> PathBuf {
    let path = dir.join("endpoint.txt");
    let mut file = std::fs::File::create(&path).expect("the file is written");
    file.write_all(text.as_bytes())
        .expect("the text is written");
    path
}

/// A port that was bound and given back is one nothing serves.
fn dead_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a port is bound");
    let port = listener.local_addr().expect("the address is read").port();
    drop(listener);
    port
}

#[test]
fn a_file_that_names_a_port_nothing_serves_is_removed() {
    let dir = tempfile::tempdir().expect("the directory is there");
    let port = dead_port();
    let url = format!("http://127.0.0.1:{port}/v1");
    let path = write_file(dir.path(), &format!("{url}\n"));

    let removed = persist::remove_stale_endpoint_file(&path);

    assert_eq!(
        removed.as_deref(),
        Some(url.as_str()),
        "the address that was removed is not the one the file held"
    );
    assert!(
        !path.exists(),
        "the file that named a port nothing serves is still there"
    );
}

#[test]
fn a_file_that_names_a_port_that_answers_is_kept() {
    let dir = tempfile::tempdir().expect("the directory is there");
    let live = TcpListener::bind("127.0.0.1:0").expect("a port is bound");
    let port = live.local_addr().expect("the address is read").port();
    let path = write_file(dir.path(), &format!("http://127.0.0.1:{port}/v1\n"));

    let removed = persist::remove_stale_endpoint_file(&path);

    assert!(
        removed.is_none(),
        "the file of an endpoint that answers was removed: {removed:?}"
    );
    assert!(
        path.exists(),
        "the file of an endpoint that answers was removed"
    );
    drop(live);
}

#[test]
fn a_file_that_is_not_there_is_left_alone() {
    let dir = tempfile::tempdir().expect("the directory is there");
    let path = dir.path().join("endpoint.txt");

    assert!(
        persist::remove_stale_endpoint_file(&path).is_none(),
        "a file that is not there was reported as removed"
    );
    assert!(!path.exists(), "a file that was not there was written");
}

#[test]
fn a_file_that_cannot_be_understood_is_left_alone() {
    let dir = tempfile::tempdir().expect("the directory is there");
    let path = write_file(dir.path(), "not a url\n");

    assert!(
        persist::remove_stale_endpoint_file(&path).is_none(),
        "a file the product cannot read was reported as removed"
    );
    assert!(
        path.exists(),
        "a file the product cannot read was removed: it may not be ours"
    );
}
