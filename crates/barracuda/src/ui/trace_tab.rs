//! The painting of one trace.
//!
//! The tab of a trace shows what the view model produced: the header of the
//! trace, the prompt that is called, the calls of the trace and its errors.
//! The module paints and decides nothing about the trace: every fact it shows
//! comes from the view model, and every action it reports back to the
//! application.

use egui::Ui;
use trace::Level;

use crate::ui::theme;
use crate::ui::view_model::{CallSummary, TraceDetail, TraceSummary};

/// What the tab of a trace asks the application to do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    /// Run a call with this prompt on the trace of the tab.
    Call(String),
}

/// The width of the column of the sequence numbers.
const SEQ_WIDTH: usize = 5;

/// The height of the timeline, in points.
const TIMELINE_HEIGHT: f32 = 220.0;

/// Paints the tab of one trace.
///
/// The prompt is painted with the fields that are shown, and the call is
/// reported back to the application, which owns the runtime. The module never
/// runs anything itself.
pub fn paint(
    ui: &mut Ui,
    palette: &theme::Palette,
    summary: &TraceSummary,
    detail: &TraceDetail,
    prompt: &mut String,
) -> Option<Action> {
    ui.horizontal(|ui| {
        ui.heading(short_label(&summary.title));
        ui.label(format!("[{}]", summary.state.label()));
    });

    if !detail.header.is_empty() {
        egui::Grid::new("trace-header")
            .num_columns(2)
            .striped(true)
            .show(ui, |ui| {
                for (label, value) in &detail.header {
                    ui.label(label);
                    ui.label(value.as_str());
                    ui.end_row();
                }
            });
    }

    ui.separator();

    let mut call = None;
    ui.horizontal(|ui| {
        ui.label("Prompt");
        ui.text_edit_singleline(prompt);
        if ui.button("Call").clicked() {
            call = Some(prompt.clone());
        }
    });
    if let Some(prompt) = call {
        return Some(Action::Call(prompt));
    }

    if !detail.calls.is_empty() {
        ui.separator();
        ui.heading("Calls");
        for summary in &detail.calls {
            paint_call(ui, summary, &palette);
        }
    }

    if !detail.timeline.is_empty() {
        ui.separator();
        ui.heading("Timeline");
        // The timeline follows the newest events: a load takes minutes, and a
        // tab that stays on its first rows looks frozen while the work is
        // running. The height takes what is left of the tab, so more rows are
        // visible than the old fixed height allowed.
        let height = ui.available_height().max(TIMELINE_HEIGHT);
        egui::ScrollArea::vertical()
            .max_height(height)
            .stick_to_bottom(true)
            .show(ui, |ui| {
                for row in &detail.timeline {
                    ui.horizontal(|ui| {
                        ui.monospace(format!("{:>SEQ_WIDTH$}", row.seq));
                        ui.monospace(row.time.as_str());
                        ui.label(level_label(row.level));
                        ui.label(row.text.as_str());
                    });
                }
            });
    }

    if !detail.errors.is_empty() {
        ui.separator();
        ui.heading("Errors");
        for error in &detail.errors {
            // The reason is shown as the engine wrote it.
            ui.colored_label(palette.error, error.as_str());
        }
    }

    None
}

/// Paints one call of a trace.
fn paint_call(ui: &mut Ui, call: &CallSummary, palette: &theme::Palette) {
    egui::Grid::new(format!("call-{}", call.call_id))
        .num_columns(2)
        .striped(true)
        .show(ui, |ui| {
            ui.label("Prompt");
            ui.label(call.prompt.as_str());
            ui.end_row();

            ui.label("Parameters");
            ui.label(call.params.as_str());
            ui.end_row();

            ui.label("Tokens");
            ui.label(call.tokens.to_string());
            ui.end_row();

            ui.label("Elapsed");
            ui.label(format!("{} ms", call.elapsed_ms));
            ui.end_row();

            if call.finished {
                ui.label("Rate");
                ui.label(format!("{:.2} tok/s", call.tokens_per_second));
                ui.end_row();
            }
        });

    if !call.output.is_empty() {
        ui.label("Output");
        ui.monospace(call.output.as_str());
    }

    if let Some(error) = &call.error {
        // The reason is shown as the engine wrote it.
        ui.colored_label(palette.error, error.as_str());
    }

    ui.separator();
}

/// The name of a level, as the timeline shows it.
fn level_label(level: Level) -> &'static str {
    match level {
        Level::Debug => "debug",
        Level::Info => "info",
        Level::Warn => "warn",
        Level::Error => "error",
    }
}

/// The short label of a trace: the model file name and the repository of the
/// reference.
///
/// The reference of a trace is a path, a repository file, a repository or a
/// URL. The label names the file the model is in and the repository it came
/// from, which is what a tab bar has room for. A reference that names no
/// file is shown as it is.
pub fn short_label(reference: &str) -> String {
    let reference = reference.trim();
    if reference.is_empty() {
        return "trace".to_string();
    }

    // "owner/name:file.gguf" names a file inside a repository.
    if let Some((repository, file)) = reference.rsplit_once(':') {
        if !file.is_empty() && !file.contains('/') && !file.contains('\\') {
            return format!("{file} — {repository}");
        }
    }

    // A path and a URL both end in the name of the file. A reference that
    // names no file is a repository, and it is shown as it is.
    let file = reference
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(reference)
        .trim();
    if !file.is_empty() && file.contains('.') {
        file.to_string()
    } else {
        reference.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::short_label;

    #[test]
    fn the_label_of_a_repository_file_names_the_file_and_the_repository() {
        assert_eq!(
            short_label("unsloth/Qwen3-0.6B-GGUF:Qwen3-0.6B-IQ4_XS.gguf"),
            "Qwen3-0.6B-IQ4_XS.gguf — unsloth/Qwen3-0.6B-GGUF"
        );
    }

    #[test]
    fn the_label_of_a_path_is_the_name_of_the_file() {
        assert_eq!(
            short_label(r"G:\models\Qwen3-0.6B-IQ4_XS.gguf"),
            "Qwen3-0.6B-IQ4_XS.gguf"
        );
        assert_eq!(short_label("models/model.gguf"), "model.gguf");
    }

    #[test]
    fn the_label_of_a_url_is_the_name_of_the_file() {
        assert_eq!(
            short_label("https://huggingface.co/owner/name/resolve/main/file.gguf"),
            "file.gguf"
        );
    }

    #[test]
    fn a_reference_with_no_file_is_shown_as_it_is() {
        assert_eq!(short_label("owner/name"), "owner/name");
        assert_eq!(short_label("   "), "trace");
    }
}
