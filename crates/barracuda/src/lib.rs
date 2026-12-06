//! Barracuda AI Systems Accelerator.
//!
//! The product crate: the hardware probe, the tuning policy, the runtime that
//! runs a model on a worker thread and records every step as a trace, and the
//! model acquisition that feeds the runtime.
//!
//! The functions at the bottom are the modes of the binary: the desktop
//! application and the headless modes that print what the product knows.

pub mod branding;
pub mod download;
pub mod error;
pub mod hardware;
pub mod persist;
pub mod runtime;
pub mod tuning;
pub mod ui;

use std::path::Path;

use crate::error::BarracudaError;

/// Opens the desktop application.
///
/// The window holds one tab per trace, and the title of the window is the
/// name of the product. The title carries no version string: the version line
/// lives in the About panel, so there is one place where it can be wrong and
/// one place where it is checked.
pub fn run_gui() -> Result<(), BarracudaError> {
    let settings_path = persist::default_settings_path();
    let startup = ui::app::BarracudaApp::read_settings(&settings_path);
    let size = startup
        .settings
        .window
        .as_ref()
        .map(|window| (window.width, window.height))
        .unwrap_or(ui::app::DEFAULT_WINDOW);

    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title(branding::PRODUCT_NAME)
            .with_inner_size(eframe::egui::vec2(size.0, size.1))
            .with_min_inner_size(eframe::egui::vec2(
                ui::app::MIN_WINDOW.0,
                ui::app::MIN_WINDOW.1,
            )),
        ..Default::default()
    };

    eframe::run_native(
        branding::PRODUCT_NAME,
        options,
        Box::new(
            move |_cc| -> Result<Box<dyn eframe::App>, Box<dyn std::error::Error + Send + Sync>> {
                Ok(Box::new(ui::app::BarracudaApp::new(
                    startup.settings,
                    settings_path,
                    startup.problem,
                )))
            },
        ),
    )
    .map_err(|e| BarracudaError::Message(format!("cannot open the window: {e}")))?;

    Ok(())
}

/// Resolves a model, fetches it when it is missing, and prints its path.
///
/// A model that is already on the machine is never fetched again: the
/// resolver skips a file that is there, and it checks the digest of a
/// curated model on the way.
pub fn run_fetch(
    model: &str,
    models_dir: Option<&Path>,
    sha256: Option<&str>,
) -> Result<(), BarracudaError> {
    let directory = match models_dir {
        Some(dir) => dir.to_path_buf(),
        // The directory of the product wins, so an operator or the installer
        // can point it at a directory of its own.
        None => download::DestinationPolicy::default().models_dir,
    };
    let path = qwen_sm89_runner::model_ref::resolve_with(
        model,
        &directory,
        sha256,
        &mut qwen_sm89_runner::model_ref::PrintingSink,
    )
    .map_err(|reason| BarracudaError::Refused {
        spec: model.to_string(),
        reason,
    })?;
    println!("{}", path.display());
    Ok(())
}

/// Prints the hardware probe.
///
/// The probe never fails: it reports what it could read and `unknown` for
/// everything else.
pub fn run_probe() -> Result<(), BarracudaError> {
    let hardware = hardware::Hardware::probe();
    println!("{}", hardware.summary());
    Ok(())
}

/// Prints every legal line and the version line.
///
/// The gate refuses a build that still holds a placeholder: the error names
/// the lines that are still placeholders, and the binary turns it into the
/// exit code of the gate.
pub fn run_legal_check() -> Result<(), BarracudaError> {
    for line in branding::legal_lines() {
        println!("{line}");
    }
    println!("{}", branding::version_line());

    let unverified = branding::unverified_lines();
    if !unverified.is_empty() {
        return Err(BarracudaError::Message(format!(
            "these lines are still placeholders: {}",
            unverified.join(", ")
        )));
    }
    Ok(())
}

/// Prints the version line.
pub fn run_version() -> Result<(), BarracudaError> {
    println!("{}", branding::version_line());
    Ok(())
}
