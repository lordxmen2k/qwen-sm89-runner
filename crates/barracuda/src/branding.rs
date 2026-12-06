//! The branding of the product and its legal lines.
//!
//! Every line here is rendered **verbatim**. Nothing is paraphrased, and
//! nothing is claimed that the product cannot show. The division line is a
//! placeholder until the owner supplies its text: a substitute would be a
//! false legal claim, so the placeholder is rendered as it is and reported
//! by [`unverified_lines`] until it is replaced.

/// The full name of the product.
pub const PRODUCT_NAME: &str = "Barracuda AI Systems Accelerator";

/// The short name of the product.
pub const SHORT_NAME: &str = "Barracuda";

/// PLACEHOLDER — the division line's text is not known. It is to be supplied
/// by the owner. No substitute may be invented, and this placeholder must be
/// rendered verbatim until the real text is supplied.
pub const DIVISION_LINE: &str =
    "DIVISION LINE — to be supplied by the owner; no substitute may be invented";

/// The copyright line. The holder is the company, never a person.
pub const COPYRIGHT_LINE: &str = "© 2026 Tico Internet LLC. All rights reserved.";

/// The Apache-2.0 notice, as the appendix of the repository's own `LICENSE`
/// carries it.
pub const LICENSE_NOTICE: &str = "Licensed under the Apache License, Version 2.0 (the \"License\"); you may not use this file except in compliance with the License. You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0";

/// The no-warranty line, as the appendix of the repository's own `LICENSE`
/// carries it.
pub const NO_WARRANTY: &str = "Unless required by applicable law or agreed to in writing, software distributed under the License is distributed on an \"AS IS\" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific language governing permissions and limitations under the License.";

/// The marker that tells a placeholder line from a supplied one.
pub const PLACEHOLDER_MARKER: &str = "to be supplied by the owner";

/// The legal lines, in the order they are rendered, with the name each one is
/// reported under.
const LEGAL_LINES: [(&str, &str); 5] = [
    ("product name", PRODUCT_NAME),
    ("division line", DIVISION_LINE),
    ("copyright line", COPYRIGHT_LINE),
    ("licence notice", LICENSE_NOTICE),
    ("no-warranty line", NO_WARRANTY),
];

/// Whether a line is still a placeholder.
///
/// A placeholder is a line whose text the owner has not supplied yet. The
/// product renders it verbatim and says so, rather than hiding it.
pub fn is_placeholder(line: &str) -> bool {
    line.contains(PLACEHOLDER_MARKER)
}

/// The legal lines, in the order they are rendered.
///
/// The version line is not a legal line and is not in this list; it is
/// rendered separately.
pub fn legal_lines() -> Vec<&'static str> {
    LEGAL_LINES.iter().map(|(_, line)| *line).collect()
}

/// The names of the lines that are still placeholders.
///
/// The list is empty once every line has been supplied by the owner. The
/// release gate stays red while it is not.
pub fn unverified_lines() -> Vec<&'static str> {
    LEGAL_LINES
        .iter()
        .filter(|(_, line)| is_placeholder(line))
        .map(|(name, _)| *name)
        .collect()
}

/// The version, build and commit line.
///
/// The commit is the one the build script found, or `unknown` when there was
/// none. A commit is never invented.
pub fn version_line() -> String {
    format!(
        "{PRODUCT_NAME} {} (build {}, commit {})",
        env!("CARGO_PKG_VERSION"),
        env!("BARRACUDA_BUILD_DATE"),
        env!("BARRACUDA_COMMIT")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_short_name_is_the_first_word_of_the_product_name() {
        assert!(PRODUCT_NAME.starts_with(SHORT_NAME));
    }

    #[test]
    fn a_supplied_line_is_not_a_placeholder() {
        assert!(!is_placeholder(COPYRIGHT_LINE));
        assert!(!is_placeholder(LICENSE_NOTICE));
        assert!(!is_placeholder(NO_WARRANTY));
        assert!(!is_placeholder(PRODUCT_NAME));
    }

    #[test]
    fn the_legal_lines_are_in_the_rendered_order() {
        assert_eq!(
            legal_lines(),
            vec![
                PRODUCT_NAME,
                DIVISION_LINE,
                COPYRIGHT_LINE,
                LICENSE_NOTICE,
                NO_WARRANTY
            ]
        );
    }

    #[test]
    fn the_version_line_names_the_build_and_the_commit() {
        let line = version_line();
        assert!(line.contains("build "));
        assert!(line.contains("commit "));
        assert!(line.contains(env!("CARGO_PKG_VERSION")));
    }
}
