//! Which upload a backend spent its upload time on.
//!
//! The counters of a backend add every host-to-device copy into one number, so
//! a run that moves three gigabytes onto the card says nothing about which
//! weights those were. A [`kernels::UploadScope`] names the copies made inside
//! it, and a backend that measures counts them under that name. The counts of
//! the sites add up to [`kernels::BackendStats::upload_bytes`] and
//! [`kernels::BackendStats::upload_nanos`], so a reader can trust the split:
//! nothing is counted twice and nothing is lost between the two counters.
//!
//! A backend that does not measure reports `None`, never an empty list: an
//! empty list would read as "no upload was made" where no count was taken.

use kernels::{Backend, CpuRefBackend, UploadScope, UNLABELLED_SITE};

/// Outside every scope a thread names no site.
#[test]
fn a_thread_outside_a_scope_names_no_site() {
    assert_eq!(
        kernels::upload_site(),
        None,
        "a thread that is inside no scope must name no site"
    );
}

/// A scope names the site of the uploads made inside it, and the name is gone
/// once the scope is dropped.
#[test]
fn a_scope_names_the_site_of_the_uploads_made_inside_it() {
    {
        let _site = UploadScope::new("site.a");
        assert_eq!(
            kernels::upload_site(),
            Some("site.a"),
            "the site of a scope is not the name the scope was made with"
        );
    }
    assert_eq!(
        kernels::upload_site(),
        None,
        "the name of a scope outlived the scope"
    );
}

/// A scope that names uploads does not name downloads: the two directions are
/// counted apart, so a reader who asks which weights were uploaded is not told
/// about the scores that came back.
#[test]
fn a_scope_that_names_uploads_does_not_name_downloads() {
    let _site = UploadScope::new("site.a");
    assert_eq!(
        kernels::download_site(),
        None,
        "an upload scope named the downloads of the thread as well"
    );
}

/// The innermost scope names the site, and dropping it restores the outer one:
/// an upload made between two scopes of the same function is attributed to the
/// scope it is actually inside.
#[test]
fn a_nested_scope_names_the_innermost_site_and_restores_the_outer_one() {
    let _outer = UploadScope::new("outer");
    {
        let _inner = UploadScope::new("inner");
        assert_eq!(
            kernels::upload_site(),
            Some("inner"),
            "a nested scope did not name the innermost site"
        );
    }
    assert_eq!(
        kernels::upload_site(),
        Some("outer"),
        "dropping a nested scope did not restore the site around it"
    );
}

/// A scope is released by a panic as well, so one failing call site cannot
/// mislabel every upload that follows it.
#[test]
fn a_scope_that_ends_in_a_panic_still_restores_the_site_around_it() {
    let _outer = UploadScope::new("outer");
    let outcome = std::panic::catch_unwind(|| {
        let _inner = UploadScope::new("inner");
        panic!("the site under test ends here");
    });
    assert!(outcome.is_err(), "the panic under test did not happen");
    assert_eq!(
        kernels::upload_site(),
        Some("outer"),
        "a scope that ended in a panic left its name behind"
    );
}

/// A backend that does not measure reports no sites at all, rather than an
/// empty list that would read as a measurement.
#[test]
fn a_backend_that_does_not_measure_reports_no_sites() {
    let backend = CpuRefBackend::new();
    assert_eq!(
        backend.upload_sites(),
        None,
        "a backend that measures nothing must not report an empty list of sites"
    );
}

/// An upload made inside a scope is counted under that name, with the bytes it
/// moved and the time it took.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn an_upload_inside_a_scope_is_counted_under_that_site() {
    let backend = match kernels::CudaBackend::new() {
        Ok(backend) => backend,
        Err(err) => panic!("the card is needed for this test: {err}"),
    };
    backend.reset_stats();

    let bytes = 4096usize;
    let mut buf = backend.alloc(bytes).expect("the buffer");
    {
        let _site = UploadScope::new("site.a");
        backend
            .upload(&mut buf, &vec![7u8; bytes])
            .expect("the upload");
    }

    let sites = backend
        .upload_sites()
        .expect("the card backend counts its uploads by site");
    let site = sites
        .iter()
        .find(|site| site.name == "site.a")
        .unwrap_or_else(|| panic!("the upload was not counted under its site: {sites:?}"));
    assert_eq!(site.calls, 1, "one upload was counted {site:?}");
    assert_eq!(
        site.bytes, bytes as u64,
        "the site counted the wrong number of bytes: {site:?}"
    );
    assert!(site.nanos > 0, "the site counted no time at all: {site:?}");
}

/// Every way a buffer can be filled is counted under the site it was filled
/// in: a whole buffer, a buffer that keeps its allocation, and a part of one.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn every_way_of_uploading_is_counted_under_the_site_it_was_made_in() {
    let backend = match kernels::CudaBackend::new() {
        Ok(backend) => backend,
        Err(err) => panic!("the card is needed for this test: {err}"),
    };
    backend.reset_stats();

    let bytes = 2048usize;
    let mut buf = backend.alloc(bytes).expect("the buffer");
    {
        let _site = UploadScope::new("whole");
        backend
            .upload(&mut buf, &vec![1u8; bytes])
            .expect("the upload of a whole buffer");
    }
    {
        let _site = UploadScope::new("into");
        backend
            .upload_into(&mut buf, &vec![2u8; bytes])
            .expect("the upload into a buffer that keeps its allocation");
    }
    {
        let _site = UploadScope::new("part");
        backend
            .upload_at(&mut buf, 512, &vec![3u8; 256])
            .expect("the upload of a part of a buffer");
    }

    let sites = backend
        .upload_sites()
        .expect("the card backend counts its uploads by site");
    let bytes_of = |name: &str| {
        sites
            .iter()
            .find(|site| site.name == name)
            .map(|site| (site.calls, site.bytes))
            .unwrap_or_else(|| panic!("{name} was not counted: {sites:?}"))
    };
    assert_eq!(
        bytes_of("whole"),
        (1, bytes as u64),
        "the upload of a whole buffer: {sites:?}"
    );
    assert_eq!(
        bytes_of("into"),
        (1, bytes as u64),
        "the upload into a buffer: {sites:?}"
    );
    assert_eq!(
        bytes_of("part"),
        (1, 256),
        "the upload of a part of a buffer: {sites:?}"
    );
}

/// An upload made outside every scope is still counted, under the name that
/// says so: a copy that no scope named is not a copy that was lost.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn an_upload_outside_every_scope_is_counted_under_the_unlabelled_site() {
    let backend = match kernels::CudaBackend::new() {
        Ok(backend) => backend,
        Err(err) => panic!("the card is needed for this test: {err}"),
    };
    backend.reset_stats();

    let bytes = 2048usize;
    let mut buf = backend.alloc(bytes).expect("the buffer");
    backend
        .upload(&mut buf, &vec![3u8; bytes])
        .expect("the upload");

    let sites = backend
        .upload_sites()
        .expect("the card backend counts its uploads by site");
    let site = sites
        .iter()
        .find(|site| site.name == UNLABELLED_SITE)
        .unwrap_or_else(|| panic!("the upload outside every scope was lost: {sites:?}"));
    assert_eq!(site.calls, 1, "the unlabelled upload was counted {site:?}");
    assert_eq!(
        site.bytes, bytes as u64,
        "the unlabelled site counted the wrong number of bytes: {site:?}"
    );
}

/// An upload made inside two scopes belongs to the innermost one, which is the
/// call site that actually made it.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn an_upload_inside_two_scopes_is_counted_under_the_innermost_one() {
    let backend = match kernels::CudaBackend::new() {
        Ok(backend) => backend,
        Err(err) => panic!("the card is needed for this test: {err}"),
    };
    backend.reset_stats();

    let bytes = 1024usize;
    let mut buf = backend.alloc(bytes).expect("the buffer");
    let _outer = UploadScope::new("outer");
    {
        let _inner = UploadScope::new("inner");
        backend
            .upload(&mut buf, &vec![5u8; bytes])
            .expect("the upload");
    }

    let sites = backend
        .upload_sites()
        .expect("the card backend counts its uploads by site");
    let inner = sites.iter().find(|site| site.name == "inner");
    let outer = sites.iter().find(|site| site.name == "outer");
    assert_eq!(
        inner.map(|site| site.calls),
        Some(1),
        "the upload was not counted under the innermost site: {sites:?}"
    );
    assert_eq!(
        outer.map(|site| site.calls),
        None,
        "the upload was counted under the outer site as well: {sites:?}"
    );
}

/// The sites add up to the counters, so the split is the same measurement as
/// the total and not a second one taken beside it.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn the_sites_add_up_to_the_upload_counters() {
    let backend = match kernels::CudaBackend::new() {
        Ok(backend) => backend,
        Err(err) => panic!("the card is needed for this test: {err}"),
    };
    backend.reset_stats();

    for (at, name) in ["site.a", "site.b", "site.a"].iter().enumerate() {
        let bytes = 512 * (at + 1);
        let mut buf = backend.alloc(bytes).expect("the buffer");
        let _site = UploadScope::new(name);
        backend
            .upload(&mut buf, &vec![1u8; bytes])
            .expect("the upload");
    }

    let stats = backend.stats().expect("the card backend measures");
    let sites = backend
        .upload_sites()
        .expect("the card backend counts its uploads by site");
    let bytes: u64 = sites.iter().map(|site| site.bytes).sum();
    let nanos: u64 = sites.iter().map(|site| site.nanos).sum();
    let calls: u64 = sites.iter().map(|site| site.calls).sum();
    assert_eq!(
        bytes, stats.upload_bytes,
        "the bytes of the sites do not add up to the upload counter: {sites:?}"
    );
    assert_eq!(
        nanos, stats.upload_nanos,
        "the time of the sites does not add up to the upload counter: {sites:?}"
    );
    assert_eq!(
        calls, 3,
        "the three uploads were not counted three times: {sites:?}"
    );
    let repeated = sites
        .iter()
        .find(|site| site.name == "site.a")
        .unwrap_or_else(|| panic!("the site used twice is missing: {sites:?}"));
    assert_eq!(
        repeated.calls, 2,
        "a site used twice was not counted twice: {sites:?}"
    );
}

/// A download made inside an upload scope is not an upload, and it is not
/// named by the scope either: the two directions are counted apart, so a reader
/// who asks which weights were uploaded is never told about the scores that
/// came back, and a download no scope named is counted as the unlabelled one.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn a_download_inside_an_upload_scope_is_not_counted_as_an_upload() {
    let backend = match kernels::CudaBackend::new() {
        Ok(backend) => backend,
        Err(err) => panic!("the card is needed for this test: {err}"),
    };
    backend.reset_stats();

    let bytes = 512usize;
    let mut buf = backend.alloc(bytes).expect("the buffer");
    backend
        .upload(&mut buf, &vec![4u8; bytes])
        .expect("the upload");
    let mut out = vec![0u8; bytes];
    {
        let _site = UploadScope::new("site.a");
        backend.download(&buf, &mut out).expect("the download");
    }

    let uploads = backend
        .upload_sites()
        .expect("the card backend counts its uploads by site");
    let downloads = backend
        .download_sites()
        .expect("the card backend counts its downloads by site");
    assert!(
        uploads.iter().all(|site| site.name != "site.a"),
        "a download was counted as an upload of its scope: {uploads:?}"
    );
    assert_eq!(
        downloads
            .iter()
            .find(|site| site.name == UNLABELLED_SITE)
            .map(|site| (site.calls, site.bytes)),
        Some((1, bytes as u64)),
        "the download was not counted as the unlabelled one: {downloads:?}"
    );
}

/// Forgetting the counters forgets the sites as well, so a measurement starts
/// from zero.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn forgetting_the_counters_forgets_the_sites() {
    let backend = match kernels::CudaBackend::new() {
        Ok(backend) => backend,
        Err(err) => panic!("the card is needed for this test: {err}"),
    };

    let bytes = 512usize;
    let mut buf = backend.alloc(bytes).expect("the buffer");
    {
        let _site = UploadScope::new("site.a");
        backend
            .upload(&mut buf, &vec![2u8; bytes])
            .expect("the upload");
    }
    assert!(
        !backend
            .upload_sites()
            .expect("the card backend counts its uploads by site")
            .is_empty(),
        "the upload was not counted by site before the counters were forgotten"
    );

    backend.reset_stats();
    let sites = backend
        .upload_sites()
        .expect("the card backend counts its uploads by site");
    assert!(
        sites.is_empty(),
        "the sites of the uploads were not forgotten: {sites:?}"
    );
}
