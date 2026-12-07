//! The build script of the product crate.
//!
//! It reports the commit the binary was built from and the moment it was
//! built. It never fails the build: a missing git is `unknown`, not a
//! fabricated hash, and a tree whose state cannot be read is dirty, not
//! clean.

use std::path::Path;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    // HEAD alone is not enough: its contents do not change when a commit
    // lands on the branch it names, so a build script that watches only HEAD
    // keeps the commit it saw when the branch was created. The ref HEAD points
    // at is watched as well, and so are the packed refs.
    //
    // The paths come from `git rev-parse --git-path`, which is the only form
    // that is right in a linked worktree too: there the refs live in the
    // common directory and not in the directory `--git-dir` names.
    //
    // Only paths that exist are watched. Cargo decides with the modification
    // time of the file, and a path that is not there has none, so watching one
    // would run this script on every build.
    watch_git_path("HEAD");
    if let Some(reference) = git_output(&["symbolic-ref", "--quiet", "HEAD"]) {
        let reference = reference.trim();
        if !reference.is_empty() {
            watch_git_path(reference);
        }
    }
    watch_git_path("packed-refs");

    println!("cargo:rustc-env=BARRACUDA_COMMIT={}", commit());
    println!("cargo:rustc-env=BARRACUDA_BUILD_DATE={}", build_date());
}

/// Watches a path of the git directory, when git has one and the path is there.
fn watch_git_path(name: &str) {
    let Some(path) = git_output(&["rev-parse", "--git-path", name]) else {
        return;
    };
    let path = path.trim();
    if path.is_empty() || !Path::new(path).exists() {
        return;
    }
    println!("cargo:rerun-if-changed={path}");
}

/// The commit the working tree stands on, with `-dirty` when the tree is not
/// clean.
///
/// A git that is not there is `unknown`. A tree whose state cannot be read
/// is dirty: the line never claims a clean tree that was not clean.
fn commit() -> String {
    let hash = match git_output(&["rev-parse", "--short", "HEAD"]) {
        Some(text) if !text.trim().is_empty() => text.trim().to_string(),
        _ => return "unknown".to_string(),
    };
    let dirty = match git_output(&["status", "--porcelain"]) {
        Some(text) => !text.trim().is_empty(),
        None => true,
    };
    if dirty {
        format!("{hash}-dirty")
    } else {
        hash
    }
}

/// The build moment as RFC 3339 in UTC.
///
/// `SOURCE_DATE_EPOCH` wins when it is set, so a reproducible build reports
/// the moment the owner asked for.
fn build_date() -> String {
    let seconds = match std::env::var("SOURCE_DATE_EPOCH") {
        Ok(value) => value.trim().parse::<i64>().ok(),
        Err(_) => None,
    };
    let seconds = seconds.unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|since| since.as_secs() as i64)
            .unwrap_or(0)
    });
    rfc3339_utc(seconds)
}

/// The output of a git command, or `None` when git is not there or the
/// command failed.
fn git_output(args: &[&str]) -> Option<String> {
    let output = Command::new("git").args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// A count of seconds since the Unix epoch as RFC 3339 in UTC.
///
/// The conversion is done by hand: the product carries no date crate.
fn rfc3339_utc(seconds: i64) -> String {
    let days = seconds.div_euclid(86_400);
    let rest = seconds.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}Z",
        rest / 3600,
        (rest % 3600) / 60,
        rest % 60
    )
}

/// The civil date of a count of days since 1970-01-01.
///
/// This is the standard days-to-civil conversion: the era is shifted so that
/// the leap day lands at the end of the four-year cycle.
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let shifted = days + 719_468;
    let era = if shifted >= 0 {
        shifted
    } else {
        shifted - 146_096
    } / 146_097;
    let day_of_era = (shifted - era * 146_097) as u64;
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let year = year_of_era as i64 + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_prime = (5 * day_of_year + 2) / 153;
    let day = (day_of_year - (153 * month_prime + 2) / 5 + 1) as u32;
    let month = if month_prime < 10 {
        month_prime + 3
    } else {
        month_prime - 9
    } as u32;
    let year = if month <= 2 { year + 1 } else { year };
    (year, month, day)
}
