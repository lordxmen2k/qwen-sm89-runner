//! The `barracuda` binary: the desktop application and the headless modes.
//!
//! The exit codes are those of section 11 of the design document: 0 for a
//! success, 2 for a usage error, 3 for a model, a reference or a download
//! error, 4 for a GPU or a hardware error, 5 for a verification mismatch and
//! 6 for the legal-line gate.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};

/// A model, a reference or a download error.
const MODEL: u8 = 3;

/// A GPU or a hardware error.
const HARDWARE: u8 = 4;

/// The legal-line gate: at least one line is still a placeholder.
const LEGAL: u8 = 6;

#[derive(Parser)]
#[command(name = "barracuda", about = "Barracuda AI Systems Accelerator")]
struct Cli {
    #[command(subcommand)]
    mode: Option<Mode>,
}

#[derive(Subcommand)]
enum Mode {
    /// Run the desktop application
    Gui,
    /// Resolve and download a model, then print its path
    Fetch {
        /// A local path, a repository id, or owner/name:file.gguf
        #[arg(long)]
        model: String,
        /// The directory the models are kept in
        #[arg(long)]
        models_dir: Option<PathBuf>,
        /// The digest the model file must have
        #[arg(long)]
        sha256: Option<String>,
    },
    /// Print the hardware probe
    Probe,
    /// Serve the OpenAI-compatible endpoint until the process is interrupted
    Serve,
    /// Print the legal lines; exit 6 when a line is still a placeholder
    LegalCheck,
    /// Print the version line
    Version,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    ExitCode::from(match cli.mode {
        // The window could not be opened: that is a hardware error.
        None | Some(Mode::Gui) => code(barracuda::run_gui(), HARDWARE),
        // The model could not be resolved or fetched.
        Some(Mode::Fetch {
            model,
            models_dir,
            sha256,
        }) => code(
            barracuda::run_fetch(&model, models_dir.as_deref(), sha256.as_deref()),
            MODEL,
        ),
        Some(Mode::Probe) => code(barracuda::run_probe(), HARDWARE),
        // The endpoint could not be bound: that is a hardware error.
        Some(Mode::Serve) => code(barracuda::run_serve(), HARDWARE),
        Some(Mode::LegalCheck) => legal_code(),
        Some(Mode::Version) => code(barracuda::run_version(), MODEL),
    })
}

/// The exit code of a mode, and the message of its failure.
fn code(outcome: Result<(), barracuda::error::BarracudaError>, failure: u8) -> u8 {
    match outcome {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("barracuda: {e}");
            failure
        }
    }
}

/// The exit code of the legal-line gate.
///
/// The only error of the gate is a line that is still a placeholder, so the
/// exit code is 6 while there is one. The check is made against the branding
/// module itself, so the code and the message can never disagree.
fn legal_code() -> u8 {
    match barracuda::run_legal_check() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("barracuda: {e}");
            if barracuda::branding::unverified_lines().is_empty() {
                MODEL
            } else {
                LEGAL
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{code, legal_code, HARDWARE, LEGAL, MODEL};

    /// A failure of a mode, of the kind the modes refuse with.
    fn refusal() -> barracuda::error::BarracudaError {
        barracuda::error::BarracudaError::Message("the model is not there".to_string())
    }

    #[test]
    fn a_mode_that_succeeds_exits_zero() {
        assert_eq!(code(Ok(()), MODEL), 0);
    }

    #[test]
    fn a_mode_that_fails_exits_with_the_code_of_its_kind() {
        assert_eq!(code(Err(refusal()), MODEL), MODEL);
        assert_eq!(code(Err(refusal()), HARDWARE), HARDWARE);
    }

    #[test]
    fn the_gate_is_red_while_a_line_is_a_placeholder() {
        // The test says which way the gate is, not that it is red: the owner
        // may supply the division line.
        let expected = if barracuda::branding::unverified_lines().is_empty() {
            0
        } else {
            LEGAL
        };
        assert_eq!(legal_code(), expected);
    }
}
