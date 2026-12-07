//! The painting of one trace.
//!
//! The tab of a trace holds three panels: the facts of the session, the
//! conversation with the model and the log of the trace. Every panel paints
//! what the egui-free units produced, and the module decides nothing about
//! the trace itself: the facts come from the view model and the report of
//! the runtime, and the actions are reported back to the application, which
//! owns the runtime.
//!
//! The log is a terminal: it follows the newest line while the user has not
//! scrolled away, and it says so. A user that scrolls up is never fought
//! with, and the newest line is never silently left off the screen.

use egui::Ui;
use trace::Level;

use crate::chat::{self, Conversation};
use crate::runtime::SessionReport;
use crate::ui::theme;
use crate::ui::view_model::{self, TraceDetail, TraceSummary};

/// What the tab of a trace asks the application to do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    /// Run a call with this prompt on the trace of the tab.
    Call(String),
    /// Send this message to the model of the session.
    Chat(String),
    /// Start a new conversation, without dropping the session.
    ClearChat,
    /// Follow the newest line of the log again.
    Follow,
    /// Ask the remote endpoint about itself.
    RemoteConnect,
}

/// The width of the column of the sequence numbers.
const SEQ_WIDTH: usize = 5;

/// The width of the column of the time.
const TIME_WIDTH: usize = 8;

/// The smallest height of the log.
const MIN_LOG_HEIGHT: f32 = 120.0;

/// The smallest height of the conversation.
const MIN_CHAT_HEIGHT: f32 = 120.0;

/// The largest height of the conversation.
const MAX_CHAT_HEIGHT: f32 = 320.0;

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
    report: Option<&SessionReport>,
    prompt: &mut String,
    conversation: &mut Conversation,
    input: &mut String,
    follow: &mut bool,
) -> Option<Action> {
    let mut action: Option<Action> = None;

    // The facts of the session: a grid of muted labels and aligned values.
    egui::Frame::group(ui.style())
        .inner_margin(egui::Margin::symmetric(10.0, 8.0))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(
                    egui::RichText::new(short_label(&summary.title)).strong(),
                );
                ui.add_space(8.0);
                ui.colored_label(palette.dim, format!("[{}]", summary.state.label()));
            });
            if let Some(report) = report {
                egui::Grid::new("session-facts")
                    .num_columns(4)
                    .spacing([16.0, 2.0])
                    .show(ui, |ui| {
                        for (label, value) in view_model::session_stats(report) {
                            ui.colored_label(palette.dim, label.as_str());
                            ui.label(value.as_str());
                            ui.end_row();
                        }
                    });
            }
        });

    ui.add_space(6.0);

    // The prompt of the single call, and the button that runs it.
    egui::Frame::group(ui.style())
        .inner_margin(egui::Margin::symmetric(10.0, 8.0))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("Prompt");
                ui.text_edit_singleline(prompt);
                if ui.button("Call").clicked() {
                    action = Some(Action::Call(prompt.clone()));
                }
            });
        });

    ui.add_space(6.0);

    // The conversation and the log share the height that is left.
    let available = ui.available_height();
    let chat_height = (available * 0.45).clamp(MIN_CHAT_HEIGHT, MAX_CHAT_HEIGHT);
    let log_height = (available - chat_height - 12.0).max(MIN_LOG_HEIGHT);

    if let Some(sent) = paint_chat(ui, palette, conversation, input, chat_height) {
        action = Some(sent);
    }

    ui.add_space(6.0);

    paint_log(ui, palette, detail, log_height, follow, &mut action);

    action
}

/// Paints the conversation of a session.
///
/// The messages are a conversation: the user and the model are told apart,
/// the reply that is being produced grows as its tokens arrive, and the
/// numbers of the reply are in a muted line under it.
pub fn paint_chat(
    ui: &mut Ui,
    palette: &theme::Palette,
    conversation: &Conversation,
    input: &mut String,
    height: f32,
) -> Option<Action> {
    let mut action: Option<Action> = None;
    egui::Frame::group(ui.style())
        .inner_margin(egui::Margin::symmetric(10.0, 8.0))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Conversation").strong());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("Clear").clicked() {
                        action = Some(Action::ClearChat);
                    }
                });
            });

            egui::ScrollArea::vertical()
                .max_height(height)
                .stick_to_bottom(true)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    for message in conversation.messages() {
                        paint_message(ui, palette, message);
                    }
                    if let Some(reply) = conversation.reply() {
                        paint_message(ui, palette, reply);
                    }
                    if let Some(error) = conversation.error() {
                        ui.colored_label(palette.error, error);
                    }
                    if conversation.messages().is_empty()
                        && conversation.reply().is_none()
                        && conversation.error().is_none()
                    {
                        ui.colored_label(
                            palette.dim,
                            "Ask the model something. Every message is sent with the whole \
                             conversation, so it answers in context.",
                        );
                    }
                });

            ui.horizontal(|ui| {
                let response = ui.text_edit_singleline(input);
                let enter = ui.input(|input| input.key_pressed(egui::Key::Enter));
                let send = ui.button("Send").clicked();
                if (send || (response.lost_focus() && enter)) && !input.trim().is_empty() {
                    action = Some(Action::Chat(input.trim().to_string()));
                }
            });
        });
    action
}

/// Paints one message of a conversation.
fn paint_message(ui: &mut Ui, palette: &theme::Palette, message: &chat::Message) {
    let (label, colour) = match message.role {
        chat::Role::User => ("You", palette.accent),
        chat::Role::Assistant => ("Assistant", palette.text),
        chat::Role::System => ("System", palette.dim),
    };
    ui.add_space(4.0);
    ui.colored_label(colour, egui::RichText::new(label).strong());
    let text = egui::RichText::new(message.content.as_str());
    let text = match message.role {
        chat::Role::Assistant => text.monospace(),
        _ => text,
    };
    ui.add(egui::Label::new(text).wrap());
}

/// Paints the log of a trace.
///
/// The log follows the newest line while the user has not scrolled away, and
/// it says when it follows. The height of the log is the height that is
/// left, so that the newest line is really on the screen.
fn paint_log(
    ui: &mut Ui,
    palette: &theme::Palette,
    detail: &TraceDetail,
    height: f32,
    follow: &mut bool,
    action: &mut Option<Action>,
) {
    egui::Frame::group(ui.style())
        .inner_margin(egui::Margin::symmetric(10.0, 8.0))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Log").strong());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if *follow {
                        ui.colored_label(palette.dim, "following");
                    } else if ui.button("Follow").clicked() {
                        *follow = true;
                        *action = Some(Action::Follow);
                    }
                });
            });

            let output = egui::ScrollArea::vertical()
                .max_height(height)
                .stick_to_bottom(*follow)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    for row in &detail.timeline {
                        ui.horizontal(|ui| {
                            ui.monospace(format!("{:>SEQ_WIDTH$} ", row.seq));
                            ui.monospace(format!("{:<TIME_WIDTH$} ", row.time));
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(row.text.as_str())
                                        .color(level_colour(palette, row.level)),
                                )
                                .wrap(),
                            );
                        });
                    }
                    if detail.timeline.is_empty() {
                        ui.colored_label(palette.dim, "the trace has no events yet");
                    }
                });

            // A user that scrolled away from the bottom is not fought with:
            // the log stops following, and the control to follow again
            // appears.
            if output.content_size.y > 0.0
                && output.state.offset.y + output.inner_rect.height()
                    < output.content_size.y - 1.0
            {
                *follow = false;
            }
        });
}

/// The colour of a level of the log.
fn level_colour(palette: &theme::Palette, level: Level) -> egui::Color32 {
    match level {
        Level::Debug => palette.dim,
        Level::Info => palette.dim,
        Level::Warn => palette.warn,
        Level::Error => palette.error,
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
