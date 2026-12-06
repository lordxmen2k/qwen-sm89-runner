//! The About panel: the branding and the legal lines.
//!
//! Every line is rendered **verbatim**, as the branding module writes it. The
//! division line is a placeholder until the owner supplies its text, and it
//! is rendered as it is, so that nobody can mistake it for a legal claim. The
//! version line is under the legal lines: it is not a legal line, and it is
//! the one place where the version of the build is shown.

use egui::Context;

use crate::branding;

/// The title of the window.
const TITLE: &str = "About";

/// Paints the About window.
///
/// The window is a window of its own, so it can be closed and opened again
/// without disturbing the tabs.
pub fn window(ctx: &Context, open: &mut bool) {
    egui::Window::new(TITLE)
        .open(open)
        .resizable(true)
        .show(ctx, |ui| {
            for line in branding::legal_lines() {
                // Every legal line is rendered as it is written.
                ui.label(line);
            }

            ui.separator();

            // The version line is under the legal lines.
            ui.label(branding::version_line());
        });
}
