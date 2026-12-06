//! The legal lines must be true, and they must be the repository's own.
//!
//! The Apache-2.0 notice and the no-warranty line are compared against the
//! `LICENSE` of this repository, so the two cannot drift apart. The division
//! line is a placeholder until the owner supplies it, and the test says so.

use barracuda::branding::*;

#[test]
fn the_product_name_is_exact() {
    assert_eq!(PRODUCT_NAME, "Barracuda AI Systems Accelerator");
}

#[test]
fn the_copyright_line_is_exact() {
    assert_eq!(COPYRIGHT_LINE, "© 2026 Tico Internet LLC. All rights reserved.");
}

#[test]
fn the_licence_notice_matches_the_repository_licence() {
    let licence = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../LICENSE")
    ).expect("the repository licence is readable");
    assert!(normalise(&licence).contains(&normalise(&LICENSE_NOTICE)),
        "the notice is not the licence's");
}

#[test]
fn the_no_warranty_line_matches_the_repository_licence() {
    let licence = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../LICENSE")
    ).expect("the repository licence is readable");
    assert!(normalise(&licence).contains(&normalise(&NO_WARRANTY)),
        "the no-warranty line is not the licence's");
}

#[test]
fn no_legal_line_claims_a_registration_or_a_certification() {
    for line in legal_lines() {
        for forbidden in ["®", "™", "Registered", "U.S. Reg", "Patent", "Certified", "ISO 9001"] {
            assert!(!line.contains(forbidden), "{forbidden:?} found in {line:?}");
        }
    }
}

#[test]
fn the_division_line_is_flagged_until_the_owner_supplies_it() {
    assert!(is_placeholder(DIVISION_LINE));
    assert_eq!(unverified_lines(), vec!["division line"]);
}

#[test]
fn the_version_line_names_a_version_and_a_commit_or_unknown() {
    let line = version_line();
    assert!(line.starts_with(PRODUCT_NAME));
    assert!(line.contains(env!("CARGO_PKG_VERSION")));
    assert!(line.contains("commit "));
}

/// Collapses runs of whitespace to a single space and trims, because the
/// `LICENSE` appendix wraps its text across lines.
fn normalise(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}
