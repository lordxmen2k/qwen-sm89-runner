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
use trace::{Level, TraceId};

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
    /// Ask the endpoint of the product about itself.
    ClientConnect,
}

/// The width of the column of the sequence numbers.
const SEQ_WIDTH: usize = 5;

/// The width of the column of the time.
const TIME_WIDTH: usize = 8;

/// The gap between the log and the conversation.
pub const PANEL_GAP: f32 = 8.0;

/// The share of the height the facts may take.
///
/// The facts are capped, so the log and the conversation always get their
/// share of the window however many facts a session has. Under the cap the
/// facts take the height they need and no more.
const FACTS_SHARE: f32 = 0.45;

/// The smallest height of the facts.
const MIN_FACTS_HEIGHT: f32 = 72.0;

/// The largest height of the facts.
const MAX_FACTS_HEIGHT: f32 = 320.0;

/// The share of the width the conversation takes.
const CHAT_SHARE: f32 = 0.38;

/// The smallest width of the conversation.
pub const MIN_CHAT_WIDTH: f32 = 260.0;

/// The largest width of the conversation.
pub const MAX_CHAT_WIDTH: f32 = 460.0;

/// The smallest width of the log.
pub const MIN_LOG_WIDTH: f32 = 240.0;

/// The smallest height of a panel that scrolls.
const MIN_SCROLL_HEIGHT: f32 = 60.0;

/// The gap between two rows of facts.
const FACT_ROW_GAP: f32 = 3.0;

/// The gap between the label and the value of one pair of facts.
const FACT_LABEL_GAP: f32 = 12.0;

/// The gap between two pairs of facts that share a row.
const FACT_PAIR_GAP: f32 = 28.0;

/// The gap between two groups of facts that sit side by side.
const FACT_GROUP_GAP: f32 = 32.0;

/// The smallest width of one pair of facts.
const FACT_PAIR_MIN: f32 = 240.0;

/// The largest width of one pair of facts.
///
/// A pair that is wider than this reads as a table whose columns drift apart,
/// so the pairs of a group are capped and the group is left aligned.
const FACT_PAIR_MAX: f32 = 460.0;

/// The smallest width of the value of a pair of facts.
///
/// A value narrower than this would break words in the middle, which is how a
/// model name becomes unreadable.
const FACT_VALUE_MIN: f32 = 96.0;

/// The height the row of the input of the conversation takes.
const INPUT_ROW_HEIGHT: f32 = 30.0;

/// The smallest width of a field that has a button beside it.
const MIN_INPUT_WIDTH: f32 = 60.0;

/// Paints the tab of one trace.
///
/// The tab is three panels: the facts of the session, the log of the trace
/// and the conversation with the model. The facts are capped and scroll on
/// their own; the log and the conversation sit side by side and take the
/// height that is left, so both are always on the screen.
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
    trace: TraceId,
) -> Option<Action> {
    let mut action: Option<Action> = None;
    // Every panel of a trace carries the id of the trace in the salt of its
    // scroll area, so two traces never share the scroll offset of a panel.
    let salt = |name: &str| format!("{name}-{}", trace.0);

    // The facts of the session: muted labels and aligned values, under a cap
    // of their own. The cap never exceeds the height there is.
    let available_height = ui.available_height();
    let facts_height = (available_height * FACTS_SHARE)
        .min(MAX_FACTS_HEIGHT)
        .max(MIN_FACTS_HEIGHT.min(available_height));
    egui::Frame::group(ui.style())
        .inner_margin(egui::Margin::symmetric(10.0, 8.0))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(short_label(&summary.title)).strong());
                ui.add_space(8.0);
                ui.colored_label(palette.dim, format!("[{}]", summary.state.label()));
            });
            if let Some(report) = report {
                egui::ScrollArea::vertical()
                    .id_salt(salt("trace-facts"))
                    .max_height(facts_height)
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        // The session and the last call sit side by side when
                        // both fit; a window too narrow for two columns gets
                        // one group a row rather than a group that is cut off.
                        // The decision of the tuner, whose reason is a sentence,
                        // takes a line of its own.
                        let (tuner, facts): (Vec<_>, Vec<_>) = view_model::session_groups(report)
                            .into_iter()
                            .partition(|(title, _)| *title == "Tuner");
                        if fact_groups_fit(ui.available_width(), facts.len()) {
                            let group_width = fact_group_width(ui.available_width(), facts.len());
                            ui.horizontal_top(|ui| {
                                for (index, (title, rows)) in facts.iter().enumerate() {
                                    if index > 0 {
                                        ui.add_space(FACT_GROUP_GAP);
                                    }
                                    ui.allocate_ui_with_layout(
                                        egui::vec2(group_width, ui.available_height()),
                                        egui::Layout::top_down(egui::Align::Min),
                                        |ui| paint_facts(ui, palette, title, rows, false),
                                    );
                                }
                            });
                        } else {
                            for (index, (title, rows)) in facts.iter().enumerate() {
                                if index > 0 {
                                    ui.add_space(6.0);
                                }
                                paint_facts(ui, palette, title, rows, false);
                            }
                        }
                        for (title, rows) in &tuner {
                            ui.add_space(6.0);
                            paint_facts(ui, palette, title, rows, true);
                        }
                    });
            }
        });

    ui.add_space(6.0);

    // The prompt of the single call, and the button that runs it.
    egui::Frame::group(ui.style())
        .inner_margin(egui::Margin::symmetric(10.0, 6.0))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("Prompt");
                ui.add(egui::TextEdit::singleline(prompt).desired_width(field_width(ui, "Call")));
                if ui.button("Call").clicked() {
                    action = Some(Action::Call(prompt.clone()));
                }
            });
        });

    ui.add_space(6.0);

    // The log and the conversation share the height that is left. A wide
    // window shows them side by side; a window too narrow for both stacks
    // them, so the field a message is typed in is never off the screen.
    let height = ui.available_height().max(0.0);
    let width = ui.available_width();
    let chat_salt = salt("trace-chat");
    if width >= MIN_CHAT_WIDTH + MIN_LOG_WIDTH + PANEL_GAP {
        let chat_width = (width * CHAT_SHARE).clamp(MIN_CHAT_WIDTH, MAX_CHAT_WIDTH);
        let log_width = (width - chat_width - PANEL_GAP).max(MIN_LOG_WIDTH);
        ui.horizontal_top(|ui| {
            ui.allocate_ui_with_layout(
                egui::vec2(log_width, height),
                egui::Layout::top_down(egui::Align::Min),
                |ui| paint_log(ui, palette, detail, follow, &mut action, &salt("trace-log")),
            );
            ui.add_space(PANEL_GAP);
            ui.allocate_ui_with_layout(
                egui::vec2(chat_width, height),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    if let Some(sent) = paint_chat(ui, palette, conversation, input, &chat_salt) {
                        action = Some(sent);
                    }
                },
            );
        });
    } else {
        let log_height = ((height - PANEL_GAP) / 2.0).max(MIN_SCROLL_HEIGHT);
        let chat_height = (height - PANEL_GAP - log_height).max(MIN_SCROLL_HEIGHT);
        ui.vertical(|ui| {
            ui.allocate_ui_with_layout(
                egui::vec2(width, log_height),
                egui::Layout::top_down(egui::Align::Min),
                |ui| paint_log(ui, palette, detail, follow, &mut action, &salt("trace-log")),
            );
            ui.add_space(PANEL_GAP);
            ui.allocate_ui_with_layout(
                egui::vec2(width, chat_height),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    if let Some(sent) = paint_chat(ui, palette, conversation, input, &chat_salt) {
                        action = Some(sent);
                    }
                },
            );
        });
    }

    action
}

/// Paints one group of facts: a muted name and rows of labels and values.
///
/// The pairs are laid out with widths of their own instead of a grid, because
/// a grid hands a wrapping value whatever width is left of the row and a long
/// model name is then broken in the middle. Every value gets at least
/// [`FACT_VALUE_MIN`] of width and wraps at the edge of its own column.
///
/// `stretch` lets the single pair of a group whose value is a sentence take
/// the width of the panel; a group of short facts is capped so its columns do
/// not drift apart.
fn paint_facts(
    ui: &mut Ui,
    palette: &theme::Palette,
    title: &str,
    rows: &[(String, String)],
    stretch: bool,
) {
    ui.colored_label(palette.dim, title);
    let available = ui.available_width();
    let pairs = if stretch { 1 } else { fact_pairs(available) };
    let pair = fact_pair_width(available, pairs, stretch);
    let widest_label = rows
        .iter()
        .map(|(label, _)| text_width(ui, label))
        .fold(0.0, f32::max);
    let label_width = fact_label_width(pair, widest_label);
    let value_width = fact_value_width(pair, label_width);

    for row in rows.chunks(pairs) {
        ui.horizontal_top(|ui| {
            for (index, (label, value)) in row.iter().enumerate() {
                if index > 0 {
                    ui.add_space(FACT_PAIR_GAP);
                }
                ui.allocate_ui_with_layout(
                    egui::vec2(label_width, ui.available_height()),
                    egui::Layout::top_down(egui::Align::Min),
                    |ui| {
                        // The label wraps in its own column, so a label that is
                        // longer than the column reads whole instead of
                        // pushing the value off the panel.
                        ui.add(
                            egui::Label::new(egui::RichText::new(label.as_str()).color(palette.dim))
                                .wrap(),
                        );
                    },
                );
                ui.add_space(FACT_LABEL_GAP);
                ui.allocate_ui_with_layout(
                    egui::vec2(value_width, ui.available_height()),
                    egui::Layout::top_down(egui::Align::Min),
                    |ui| {
                        ui.add(egui::Label::new(value.as_str()).wrap());
                    },
                );
            }
        });
        ui.add_space(FACT_ROW_GAP);
    }
}

/// How many pairs of facts may share a row at this width.
///
/// Two pairs need their own width and the gap between them; a narrower panel
/// gets one pair a row rather than values that are broken in the middle.
fn fact_pairs(available: f32) -> usize {
    if available >= FACT_PAIR_MIN * 2.0 + FACT_PAIR_GAP {
        2
    } else {
        1
    }
}

/// The width of one pair of facts, from the width of the group.
fn fact_pair_width(available: f32, pairs: usize, stretch: bool) -> f32 {
    let pairs = pairs.max(1) as f32;
    let width = (available - FACT_PAIR_GAP * (pairs - 1.0)) / pairs;
    if stretch {
        width.max(FACT_PAIR_MIN)
    } else {
        width.clamp(FACT_PAIR_MIN, FACT_PAIR_MAX)
    }
}

/// Whether the groups of facts fit side by side at this width.
///
/// Every group needs the smallest width of a pair, and the gaps between the
/// groups are part of what has to fit. A window too narrow for that gets one
/// group a row: a group that is cut off at the edge is worse than a group that
/// takes a row of its own.
fn fact_groups_fit(available: f32, groups: usize) -> bool {
    if groups <= 1 {
        // One group is a row of its own whatever the width: there is nothing
        // to put beside it.
        return true;
    }
    let groups = groups as f32;
    available >= FACT_PAIR_MIN * groups + FACT_GROUP_GAP * (groups - 1.0)
}

/// The width of one group of facts when several groups sit side by side.
///
/// The width never exceeds what there is: a floor that is wider than the
/// panel would push the last group off the screen.
fn fact_group_width(available: f32, groups: usize) -> f32 {
    let groups = groups.max(1) as f32;
    let share = (available - FACT_GROUP_GAP * (groups - 1.0)) / groups;
    share.max(FACT_PAIR_MIN.min(available))
}

/// The width of the column of the labels of a group.
///
/// A label is never allowed to take so much of a pair that the value would be
/// squeezed below its own minimum: the label wraps instead.
fn fact_label_width(pair: f32, widest_label: f32) -> f32 {
    widest_label.min((pair - FACT_LABEL_GAP - FACT_VALUE_MIN).max(0.0))
}

/// The width of the value of a pair, from the width of the pair and the width
/// of the column of the labels.
fn fact_value_width(pair: f32, label_width: f32) -> f32 {
    (pair - label_width - FACT_LABEL_GAP).max(FACT_VALUE_MIN)
}

/// The width a text takes on one line.
fn text_width(ui: &Ui, text: &str) -> f32 {
    let font = egui::TextStyle::Body.resolve(ui.style());
    ui.painter()
        .layout_no_wrap(text.to_string(), font, egui::Color32::PLACEHOLDER)
        .size()
        .x
}

/// The width a text field takes when a button stands beside it.
///
/// A single-line field asks for the whole width of the row, which pushes the
/// button out of a narrow panel. The field is given what is left once the
/// button has its own width, so the button is always on the screen.
pub(crate) fn field_width(ui: &Ui, button: &str) -> f32 {
    let spacing = ui.spacing();
    let button_width = text_width(ui, button) + 2.0 * spacing.button_padding.x;
    (ui.available_width() - button_width - spacing.item_spacing.x).max(MIN_INPUT_WIDTH)
}

/// Paints the conversation of a session.
///
/// The messages are a conversation: the user and the model are told apart,
/// the reply that is being produced grows as its tokens arrive, and a reply
/// that was cut short says so under it. The numbers of a reply are not painted
/// here: they are the facts of the trace the call belongs to.
pub fn paint_chat(
    ui: &mut Ui,
    palette: &theme::Palette,
    conversation: &Conversation,
    input: &mut String,
    id_salt: &str,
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

            // The messages take the height that is left above the row of the
            // input, so the input is always on the screen.
            let height = (ui.available_height() - INPUT_ROW_HEIGHT).max(MIN_SCROLL_HEIGHT);
            egui::ScrollArea::vertical()
                .id_salt(id_salt)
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
                    // A reply that was cut off by the number of tokens it was
                    // allowed reads like a whole reply unless it says so.
                    if conversation.cut_short() {
                        let tokens = conversation
                            .timings()
                            .and_then(|timings| timings.completion_tokens)
                            .map(|tokens| format!(" at {tokens} tokens"))
                            .unwrap_or_default();
                        ui.colored_label(
                            palette.warn,
                            format!(
                                "the reply was cut short{tokens}: the turn reached the limit of \
                                 its tokens or of the context, so the answer is not whole"
                            ),
                        );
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
                let response = ui.add(
                    egui::TextEdit::singleline(input)
                        .desired_width(field_width(ui, "Send")),
                );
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
    follow: &mut bool,
    action: &mut Option<Action>,
    id_salt: &str,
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

            let height = ui.available_height().max(MIN_SCROLL_HEIGHT);
            let output = egui::ScrollArea::vertical()
                .id_salt(id_salt)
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
    use super::{
        fact_group_width, fact_groups_fit, fact_label_width, fact_pair_width, fact_pairs,
        fact_value_width, short_label, FACT_GROUP_GAP, FACT_LABEL_GAP, FACT_PAIR_GAP,
        FACT_PAIR_MAX, FACT_PAIR_MIN, FACT_VALUE_MIN,
    };

    #[test]
    fn a_wide_panel_shows_two_pairs_a_row() {
        assert_eq!(fact_pairs(1300.0), 2);
        assert_eq!(fact_pairs(FACT_PAIR_MIN * 2.0 + FACT_PAIR_GAP), 2);
    }

    #[test]
    fn a_narrow_panel_shows_one_pair_a_row_rather_than_broken_values() {
        assert_eq!(fact_pairs(FACT_PAIR_MIN * 2.0 + FACT_PAIR_GAP - 1.0), 1);
        assert_eq!(fact_pairs(200.0), 1);
    }

    #[test]
    fn a_pair_is_capped_so_the_columns_do_not_drift_apart() {
        assert_eq!(fact_pair_width(1400.0, 2, false), FACT_PAIR_MAX);
        assert_eq!(fact_pair_width(1400.0, 1, false), FACT_PAIR_MAX);
    }

    #[test]
    fn two_groups_side_by_side_still_give_every_pair_its_smallest_width() {
        let group = fact_group_width(1300.0, 2);
        assert!(group >= FACT_PAIR_MIN, "group {group}");
        assert!(fact_pair_width(group, 2, false) >= FACT_PAIR_MIN);
    }

    #[test]
    fn a_pair_shares_the_width_of_its_group() {
        // A group narrow enough that neither pair reaches the cap: the gap is
        // taken once and what is left is shared.
        let available = 700.0;
        let width = fact_pair_width(available, 2, false);
        assert_eq!(width, (available - FACT_PAIR_GAP) / 2.0);
        assert!(width >= FACT_PAIR_MIN && width <= FACT_PAIR_MAX);
    }

    #[test]
    fn a_value_keeps_its_smallest_width_whatever_the_label_takes() {
        // The width of the value is what the constant protects, so it is the
        // width of the value that is checked — with a label far wider than any
        // pair the product lays out.
        for pair in [FACT_PAIR_MIN, 300.0, FACT_PAIR_MAX] {
            for widest in [0.0, 60.0, 120.0, 400.0, 4000.0] {
                let label = fact_label_width(pair, widest);
                let value = fact_value_width(pair, label);
                assert!(
                    value >= FACT_VALUE_MIN,
                    "value {value} for pair {pair} and label {widest}"
                );
                assert!(
                    label + FACT_LABEL_GAP + value <= pair + f32::EPSILON,
                    "the row is wider than the pair: {} for pair {pair}",
                    label + FACT_LABEL_GAP + value
                );
            }
        }
    }

    #[test]
    fn a_label_that_is_wider_than_its_column_wraps_instead_of_pushing_the_value_out() {
        let pair = FACT_PAIR_MIN;
        let label = fact_label_width(pair, 4000.0);
        assert_eq!(label, pair - FACT_LABEL_GAP - FACT_VALUE_MIN);
        assert_eq!(fact_value_width(pair, label), FACT_VALUE_MIN);
    }

    #[test]
    fn a_label_that_fits_takes_the_width_it_needs() {
        assert_eq!(fact_label_width(400.0, 100.0), 100.0);
        assert_eq!(fact_value_width(400.0, 100.0), 400.0 - 100.0 - FACT_LABEL_GAP);
    }

    #[test]
    fn a_stretched_pair_takes_the_width_of_the_panel() {
        assert_eq!(fact_pair_width(1300.0, 1, true), 1300.0);
        assert_eq!(fact_pair_width(100.0, 1, true), FACT_PAIR_MIN);
    }

    #[test]
    fn a_group_that_shares_the_panel_takes_its_share() {
        assert_eq!(fact_group_width(1300.0, 2), (1300.0 - FACT_GROUP_GAP) / 2.0);
        assert_eq!(fact_group_width(1300.0, 1), 1300.0);
    }

    #[test]
    fn a_group_is_never_wider_than_the_panel_it_is_in() {
        // A floor that is wider than the panel would push the last group off
        // the screen, which is what the check for the fit is there to prevent.
        for available in [0.0, 60.0, 200.0, 480.0, 1300.0] {
            for groups in [0usize, 1, 2, 3] {
                assert!(
                    fact_group_width(available, groups) <= available.max(1.0),
                    "group wider than {available} for {groups} groups"
                );
            }
        }
    }

    #[test]
    fn groups_sit_side_by_side_only_when_every_one_of_them_fits() {
        // Two groups and the gap between them need 2 * 240 + 32 = 512.
        assert!(fact_groups_fit(1300.0, 2));
        assert!(fact_groups_fit(FACT_PAIR_MIN * 2.0 + FACT_GROUP_GAP, 2));
        assert!(!fact_groups_fit(FACT_PAIR_MIN * 2.0 + FACT_GROUP_GAP - 1.0, 2));
        // One group always fits side by side with nothing: it is a row.
        assert!(fact_groups_fit(0.0, 1));
        assert!(fact_groups_fit(0.0, 0));
    }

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
