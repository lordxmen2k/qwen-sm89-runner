//! Which download a backend spent its download time on.
//!
//! The counters of a backend add every device-to-host copy into one number, so
//! a run that spends 17 ms a token downloading says nothing about which copy
//! that was. A [`kernels::DownloadScope`] names the copies made inside it, and
//! a backend that measures counts them under that name. The counts of the sites
//! add up to [`kernels::BackendStats::download_bytes`] and
//! [`kernels::BackendStats::download_nanos`], so a reader can trust the split:
//! nothing is counted twice and nothing is lost between the two counters.
//!
//! A backend that does not measure reports `None`, never an empty list: an
//! empty list would read as "no download was made" where no count was taken.

use kernels::{Backend, CpuRefBackend, DownloadScope, UNLABELLED_SITE};

/// Outside every scope a thread names no site.
#[test]
fn a_thread_outside_a_scope_names_no_site() {
    assert_eq!(
        kernels::download_site(),
        None,
        "a thread that is inside no scope must name no site"
    );
}

/// A scope names the site of the downloads made inside it, and the name is
/// gone once the scope is dropped.
#[test]
fn a_scope_names_the_site_of_the_downloads_made_inside_it() {
    {
        let _site = DownloadScope::new("site.a");
        assert_eq!(
            kernels::download_site(),
            Some("site.a"),
            "the site of a scope is not the name the scope was made with"
        );
    }
    assert_eq!(
        kernels::download_site(),
        None,
        "the name of a scope outlived the scope"
    );
}

/// The innermost scope names the site, and dropping it restores the outer one:
/// a download made between two scopes of the same function is attributed to
/// the scope it is actually inside.
#[test]
fn a_nested_scope_names_the_innermost_site_and_restores_the_outer_one() {
    let _outer = DownloadScope::new("outer");
    {
        let _inner = DownloadScope::new("inner");
        assert_eq!(
            kernels::download_site(),
            Some("inner"),
            "a nested scope did not name the innermost site"
        );
    }
    assert_eq!(
        kernels::download_site(),
        Some("outer"),
        "dropping a nested scope did not restore the site around it"
    );
}

/// A scope is released by a panic as well, so one failing call site cannot
/// mislabel every download that follows it.
#[test]
fn a_scope_that_ends_in_a_panic_still_restores_the_site_around_it() {
    let _outer = DownloadScope::new("outer");
    let outcome = std::panic::catch_unwind(|| {
        let _inner = DownloadScope::new("inner");
        panic!("the site under test ends here");
    });
    assert!(outcome.is_err(), "the panic under test did not happen");
    assert_eq!(
        kernels::download_site(),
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
        backend.download_sites(),
        None,
        "a backend that measures nothing must not report an empty list of sites"
    );
}

/// A download made inside a scope is counted under that name, with the bytes
/// it moved and the time it took.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn a_download_inside_a_scope_is_counted_under_that_site() {
    let backend = match kernels::CudaBackend::new() {
        Ok(backend) => backend,
        Err(err) => panic!("the card is needed for this test: {err}"),
    };
    backend.reset_stats();

    let bytes = 4096usize;
    let mut buf = backend.alloc(bytes).expect("the buffer");
    backend
        .upload(&mut buf, &vec![7u8; bytes])
        .expect("the upload");
    let mut out = vec![0u8; bytes];
    {
        let _site = DownloadScope::new("site.a");
        backend.download(&buf, &mut out).expect("the download");
    }

    let sites = backend
        .download_sites()
        .expect("the card backend counts its downloads by site");
    let site = sites
        .iter()
        .find(|site| site.name == "site.a")
        .unwrap_or_else(|| panic!("the download was not counted under its site: {sites:?}"));
    assert_eq!(site.calls, 1, "one download was counted {site:?}");
    assert_eq!(
        site.bytes, bytes as u64,
        "the site counted the wrong number of bytes: {site:?}"
    );
    assert!(site.nanos > 0, "the site counted no time at all: {site:?}");
}

/// A download made outside every scope is still counted, under the name that
/// says so: a copy that no scope named is not a copy that was lost.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn a_download_outside_every_scope_is_counted_under_the_unlabelled_site() {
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
    let mut out = vec![0u8; bytes];
    backend.download(&buf, &mut out).expect("the download");

    let sites = backend
        .download_sites()
        .expect("the card backend counts its downloads by site");
    let site = sites
        .iter()
        .find(|site| site.name == UNLABELLED_SITE)
        .unwrap_or_else(|| panic!("the download outside every scope was lost: {sites:?}"));
    assert_eq!(
        site.calls, 1,
        "the unlabelled download was counted {site:?}"
    );
    assert_eq!(
        site.bytes, bytes as u64,
        "the unlabelled site counted the wrong number of bytes: {site:?}"
    );
}

/// A download made inside two scopes belongs to the innermost one, which is the
/// call site that actually made it.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn a_download_inside_two_scopes_is_counted_under_the_innermost_one() {
    let backend = match kernels::CudaBackend::new() {
        Ok(backend) => backend,
        Err(err) => panic!("the card is needed for this test: {err}"),
    };
    backend.reset_stats();

    let bytes = 1024usize;
    let mut buf = backend.alloc(bytes).expect("the buffer");
    backend
        .upload(&mut buf, &vec![5u8; bytes])
        .expect("the upload");
    let mut out = vec![0u8; bytes];
    let _outer = DownloadScope::new("outer");
    {
        let _inner = DownloadScope::new("inner");
        backend.download(&buf, &mut out).expect("the download");
    }

    let sites = backend
        .download_sites()
        .expect("the card backend counts its downloads by site");
    let inner = sites.iter().find(|site| site.name == "inner");
    let outer = sites.iter().find(|site| site.name == "outer");
    assert_eq!(
        inner.map(|site| site.calls),
        Some(1),
        "the download was not counted under the innermost site: {sites:?}"
    );
    assert_eq!(
        outer.map(|site| site.calls),
        None,
        "the download was counted under the outer site as well: {sites:?}"
    );
}

/// The sites add up to the counters, so the split is the same measurement as
/// the total and not a second one taken beside it.
#[test]
#[ignore = "requires an NVIDIA GPU and the NVIDIA driver"]
fn the_sites_add_up_to_the_download_counters() {
    let backend = match kernels::CudaBackend::new() {
        Ok(backend) => backend,
        Err(err) => panic!("the card is needed for this test: {err}"),
    };
    backend.reset_stats();

    for (at, name) in ["site.a", "site.b", "site.a"].iter().enumerate() {
        let bytes = 512 * (at + 1);
        let mut buf = backend.alloc(bytes).expect("the buffer");
        backend
            .upload(&mut buf, &vec![1u8; bytes])
            .expect("the upload");
        let mut out = vec![0u8; bytes];
        let _site = DownloadScope::new(name);
        backend.download(&buf, &mut out).expect("the download");
    }

    let stats = backend.stats().expect("the card backend measures");
    let sites = backend
        .download_sites()
        .expect("the card backend counts its downloads by site");
    let bytes: u64 = sites.iter().map(|site| site.bytes).sum();
    let nanos: u64 = sites.iter().map(|site| site.nanos).sum();
    let calls: u64 = sites.iter().map(|site| site.calls).sum();
    assert_eq!(
        bytes, stats.download_bytes,
        "the bytes of the sites do not add up to the download counter: {sites:?}"
    );
    assert_eq!(
        nanos, stats.download_nanos,
        "the time of the sites does not add up to the download counter: {sites:?}"
    );
    assert_eq!(
        calls, 3,
        "the three downloads were not counted three times: {sites:?}"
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
    backend
        .upload(&mut buf, &vec![2u8; bytes])
        .expect("the upload");
    let mut out = vec![0u8; bytes];
    {
        let _site = DownloadScope::new("site.a");
        backend.download(&buf, &mut out).expect("the download");
    }
    assert!(
        !backend
            .download_sites()
            .expect("the card backend counts its downloads by site")
            .is_empty(),
        "the download was not counted by site before the counters were forgotten"
    );

    backend.reset_stats();
    let sites = backend
        .download_sites()
        .expect("the card backend counts its downloads by site");
    assert!(
        sites.is_empty(),
        "the sites of the downloads were not forgotten: {sites:?}"
    );
}
