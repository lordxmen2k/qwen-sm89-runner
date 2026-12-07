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

/// The gap between the conversation and the log.
pub const PANEL_GAP: f32 = 8.0;

/// The gap the product adds between two rows of the tab.
pub const ROW_GAP: f32 = 6.0;

/// The share of the height the facts may take.
///
/// The facts are capped, so the conversation and the log always get their
/// share of the window however many facts a session has. Under the cap the
/// facts take the height they need and no more.
const FACTS_SHARE: f32 = 0.45;

/// The smallest height of the facts.
pub const MIN_FACTS_HEIGHT: f32 = 72.0;

/// The largest height of the facts.
const MAX_FACTS_HEIGHT: f32 = 320.0;

/// The share of the height under the facts that the conversation takes.
///
/// The conversation takes the larger share because it carries the field a
/// message is written in, the buttons under it and the line that says how a
/// message is sent: the log is a terminal and needs only rows.
const CHAT_SHARE: f32 = 0.6;

/// The smallest height of the panel of the conversation.
pub const MIN_CHAT_HEIGHT: f32 = 180.0;

/// The smallest height of the panel of the log.
pub const MIN_LOG_HEIGHT: f32 = 110.0;

/// The smallest height of the panel of the facts: its title and its margins,
/// with nothing in the part that scrolls.
pub const MIN_FACTS_PANEL: f32 = 44.0;

/// The smallest height a panel that scrolls.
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

/// The fewest rows of text the input of the conversation shows.
///
/// The field is a box of text rather than a line, so a message that needs a
/// paragraph is written as one instead of scrolling sideways out of sight.
pub const INPUT_ROWS: usize = 3;

/// The most rows the input of the conversation grows to.
///
/// Past this the field scrolls inside itself, so a message pasted in whole
/// never pushes the conversation off the screen.
pub const MAX_INPUT_ROWS: usize = 8;

/// The frame the field of text draws around its rows.
///
/// The field draws this margin itself and the style does not expose it, so it
/// is named here: the height of the field is its rows plus this frame.
const INPUT_FRAME: egui::Vec2 = egui::Vec2::new(8.0, 4.0);

/// What the panel of the conversation says about the keys of its input.
///
/// Enter starts a new line once the field has rows of its own, so the keys
/// that send a message are said where the message is written.
const SEND_HINT: &str = "Enter starts a new line. Ctrl+Enter sends.";

/// The smallest width of a field that has a button beside it.
const MIN_INPUT_WIDTH: f32 = 60.0;

/// Paints the tab of one trace.
///
/// The tab is three rows: the facts of the session, the conversation with the
/// model and the log of the trace. The facts are capped and scroll on their
/// own; the conversation stands above the log, and each takes a row of the
/// height that is left, so the log can never push the conversation aside and
/// the field a message is typed in is always on the screen.
///
/// The message the user sends is reported back to the application, which owns
/// the runtime. The module never runs anything itself.
pub fn paint(
    ui: &mut Ui,
    palette: &theme::Palette,
    summary: &TraceSummary,
    detail: &TraceDetail,
    report: Option<&SessionReport>,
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
    // of their own. The cap never takes the height the rows under the facts
    // need, so a session with many facts cannot squeeze the conversation.
    let spacing = ui.spacing().item_spacing.y;
    let facts_height = facts_height(ui.available_height(), min_tab_height(spacing));
    theme::panel(ui.style(), palette)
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
                    // A scroll area is never shorter than 64 px unless it is
                    // told otherwise, and a cap of nothing would then take
                    // 64 px of the height the rows below need.
                    .min_scrolled_height(0.0)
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

    ui.add_space(ROW_GAP);

    // The conversation and the log share the height that is left, one above
    // the other: the conversation just under the facts, the log as the last
    // row. Each takes the whole width of the panel, so a wide log is a wide
    // terminal and the field a message is typed in is never squeezed.
    //
    // The space the product adds between the two panels is not the whole gap:
    // egui puts a gap of its own before every widget, and the row holds three
    // widgets — the conversation, the space and the log — so the space and the
    // two panels would take more than the height they are given and the border
    // of the log would leave the window.
    let chat_salt = salt("trace-chat");
    ui.vertical(|ui| {
        let height = ui.available_height().max(0.0);
        let width = ui.available_width();
        let (chat_height, log_height) = stacked_heights(height, PANEL_GAP + 3.0 * spacing);
        ui.allocate_ui_with_layout(
            egui::vec2(width, chat_height),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                if let Some(sent) = paint_chat(ui, palette, conversation, input, &chat_salt) {
                    action = Some(sent);
                }
            },
        );
        ui.add_space(PANEL_GAP);
        ui.allocate_ui_with_layout(
            egui::vec2(width, log_height),
            egui::Layout::top_down(egui::Align::Min),
            |ui| paint_log(ui, palette, detail, follow, &mut action, &salt("trace-log")),
        );
    });

    action
}

/// The smallest height the tab of a trace needs: the panel of the facts with
/// nothing in the part that scrolls, the conversation, the log, and the gaps
/// between them.
///
/// `spacing` is the vertical gap egui puts before every widget. The column
/// holds five widgets — the facts, the space under them, the conversation, the
/// space between the two rows and the log — and each of them takes a gap of
/// its own.
pub fn min_tab_height(spacing: f32) -> f32 {
    MIN_FACTS_PANEL + MIN_CHAT_HEIGHT + MIN_LOG_HEIGHT + ROW_GAP + PANEL_GAP + 5.0 * spacing
}

/// The height the facts may take, from the height there is and the height the
/// rows under them need.
///
/// The facts take their share of the height, under their cap, but never more
/// than what is left once the conversation and the log have the smallest
/// heights they need: a session with many facts must not push the field a
/// message is typed in off the bottom of the window.
fn facts_height(available: f32, below: f32) -> f32 {
    (available * FACTS_SHARE)
        .min(MAX_FACTS_HEIGHT)
        .max(MIN_FACTS_HEIGHT.min(available))
        .min((available - below).max(0.0))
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

/// The heights of the conversation and of the log when the conversation
/// stands above the log in a panel of this height.
///
/// `gap` is the whole gap between them: the space the product adds and the
/// gaps egui puts between two widgets. Each panel takes its smallest height
/// first and the two share what is left, so a panel that is taller than its
/// share can never push the field a message is typed in off the bottom of the
/// window, and a window too short for both still shows both.
fn stacked_heights(height: f32, gap: f32) -> (f32, f32) {
    let room = (height - gap).max(0.0);
    let wanted = MIN_CHAT_HEIGHT + MIN_LOG_HEIGHT;
    if room >= wanted {
        let chat = MIN_CHAT_HEIGHT + (room - wanted) * CHAT_SHARE;
        return (chat, room - chat);
    }
    // Too short for both to have their smallest height: what there is is
    // shared in the proportion of the smallest heights, so neither panel
    // vanishes.
    let chat = room * MIN_CHAT_HEIGHT / wanted;
    (chat, room - chat)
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

/// The height the input of the conversation takes for the rows it shows.
///
/// The field shows [`INPUT_ROWS`] rows and grows with the text up to
/// [`MAX_INPUT_ROWS`] rows, after which it scrolls inside itself. The frame
/// the field draws is added to the rows, because the height has to bound the
/// whole field and not only its text.
fn input_height(rows: f32, row_height: f32) -> f32 {
    rows.max(INPUT_ROWS as f32).min(MAX_INPUT_ROWS as f32) * row_height + INPUT_FRAME.y
}

/// The rows a text takes when it is laid out at a height of its own.
///
/// A text that wraps part of a row still takes the whole row, or the last
/// line of a message would be cut off.
fn rows_of(galley_height: f32, row_height: f32) -> f32 {
    (galley_height / row_height).ceil().max(1.0)
}

/// The rows a text takes when it is wrapped at this width.
///
/// The text is laid out the way the field of the input lays it out, so the
/// height that is reserved for the field is the height the field takes.
fn wrapped_rows(ui: &Ui, text: &str, wrap_width: f32, row_height: f32) -> f32 {
    let font = egui::FontSelection::Default.resolve(ui.style());
    let height = ui.fonts(|fonts| {
        fonts
            .layout_job(egui::text::LayoutJob::simple(
                text.to_string(),
                font,
                egui::Color32::PLACEHOLDER,
                wrap_width,
            ))
            .size()
            .y
    });
    rows_of(height, row_height)
}

/// The heights of the field of the input and of the messages of a
/// conversation, for the height that is left in the panel.
///
/// `room` is what is left once the title of the panel and the gap under it
/// have been taken, so the rows that stand under the messages are counted
/// here: the field, the row of the buttons and the line that says how a
/// message is sent, with the gaps between them.
///
/// The field takes the rows the message needs, between the rows it shows and
/// the most rows it may take, and the messages take what is left. A panel too
/// short for the rows the field grew to gives the field whole rows and takes
/// them from the messages, so the field and the buttons under it are never
/// pushed off the bottom of the panel.
fn chat_layout(
    room: f32,
    rows: f32,
    hint_rows: f32,
    row_height: f32,
    buttons: f32,
    spacing: f32,
) -> (f32, f32) {
    let fixed = buttons + hint_rows * row_height + 3.0 * spacing;
    let wanted = rows.max(INPUT_ROWS as f32).min(MAX_INPUT_ROWS as f32);
    // The whole rows that leave the messages their smallest height.
    let fitting = ((room - fixed - MIN_SCROLL_HEIGHT - INPUT_FRAME.y) / row_height).floor();
    let field_rows = wanted.min(fitting.max(INPUT_ROWS as f32));
    let field = input_height(field_rows, row_height);
    let messages = (room - fixed - field).max(0.0);
    (field, messages)
}

/// Whether the keys that were pressed ask for the message to be sent.
///
/// Enter belongs to the text once the field has rows of its own: it starts a
/// new line. Ctrl+Enter sends, and so does Command+Enter, which is what the
/// same key is on a Mac. A press that carries a modifier the field cannot
/// turn into a new line still sends, so no combination of keys is swallowed
/// and lost.
fn send_shortcut(modifiers: egui::Modifiers, enter: bool) -> bool {
    enter && (modifiers.ctrl || modifiers.command)
}

/// Paints the conversation of a session.
///
/// The messages are a conversation: the user and the model are told apart,
/// the reply that is being produced grows as its tokens arrive, and a reply
/// that was cut short says so under it. The numbers of a reply are not painted
/// here: they are the facts of the trace the call belongs to.
///
/// The input is a box of text of [`INPUT_ROWS`] rows that grows with the
/// message up to [`MAX_INPUT_ROWS`] rows, and takes the whole width of the
/// panel. Enter starts a new line and Ctrl+Enter sends, which the panel says
/// under the field. Send and Clear stand together at the bottom right, under
/// the field they act on.
pub fn paint_chat(
    ui: &mut Ui,
    palette: &theme::Palette,
    conversation: &Conversation,
    input: &mut String,
    id_salt: &str,
) -> Option<Action> {
    let mut action: Option<Action> = None;
    theme::panel(ui.style(), palette)
        .inner_margin(egui::Margin::symmetric(10.0, 8.0))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Conversation").strong());
            });

            // The input is a box of text that grows with the message, up to
            // the most rows it may take. The row of its buttons and the line
            // that says how a message is sent stand under it. Their height is
            // measured before anything is painted, so the messages take what
            // is left above them and the field is always on the screen.
            let font = egui::FontSelection::Default.resolve(ui.style());
            let row_height = ui.fonts(|fonts| fonts.row_height(&font));
            // The field stands in a scroll area of its own, so that it can
            // scroll inside itself past the rows it may take. A scroll area
            // that does not scroll sideways grows to the width of what it
            // holds, so the field is narrower than the panel by the room a
            // bar of the scroll area takes: the panel is never pushed wider
            // than the share it was given.
            let bar = ui.spacing().scroll.allocated_width();
            let inner_width =
                (ui.available_width() - INPUT_FRAME.x - bar).max(MIN_INPUT_WIDTH);
            let input_rows = wrapped_rows(ui, input, inner_width, row_height);
            let hint_rows = wrapped_rows(ui, SEND_HINT, ui.available_width(), row_height);
            // A button is as tall as its text and its padding, and never
            // shorter than the size of a widget that can be clicked.
            let buttons_height = (ui.text_style_height(&egui::TextStyle::Button)
                + 2.0 * ui.spacing().button_padding.y)
                .max(ui.spacing().interact_size.y);
            let (field_height, messages_height) = chat_layout(
                ui.available_height(),
                input_rows,
                hint_rows,
                row_height,
                buttons_height,
                ui.spacing().item_spacing.y,
            );

            egui::ScrollArea::vertical()
                .id_salt(id_salt)
                .max_height(messages_height)
                // The height that is left is what the messages get: a scroll
                // area is never shorter than 64 px unless it is told so, and
                // that would push the field off the panel.
                .min_scrolled_height(0.0)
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

            // The field takes the whole width of the panel: a message is
            // written in it, and the buttons that act on it stand under it
            // rather than squeezing it from the side.
            let area = egui::ScrollArea::vertical()
                .id_salt(format!("{id_salt}-input"))
                .max_height(field_height)
                // A scroll area is never shorter than 64 px unless it is told
                // otherwise, which would make the field taller than the rows
                // it was given and push the buttons off the panel.
                .min_scrolled_height(0.0)
                .auto_shrink([false, false])
                .show(ui, |ui| {
                    ui.add(
                        egui::TextEdit::multiline(input)
                            .desired_rows(INPUT_ROWS)
                            .desired_width(inner_width),
                    )
                });
            let response = area.inner;

            // Both buttons act on the conversation, so both stand in one row
            // at the bottom right of the panel, under the field they act on.
            let (send, clear) = ui
                .horizontal(|ui| {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let send = ui.button("Send").clicked();
                        let clear = ui.button("Clear").clicked();
                        (send, clear)
                    })
                    .inner
                })
                .inner;
            if clear {
                action = Some(Action::ClearChat);
            }

            let (enter, modifiers) =
                ui.input(|state| (state.key_pressed(egui::Key::Enter), state.modifiers));
            let asked = send || (response.has_focus() && send_shortcut(modifiers, enter));
            if asked && !input.trim().is_empty() {
                action = Some(Action::Chat(input.trim().to_string()));
            }

            ui.add(egui::Label::new(egui::RichText::new(SEND_HINT).color(palette.dim)).wrap());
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
    theme::panel(ui.style(), palette)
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

            // The log takes the height that is left in its row, and never
            // more: a floor that is taller than the row would push the border
            // of the panel off the bottom of the window.
            let height = ui.available_height().max(0.0);
            let output = egui::ScrollArea::vertical()
                .id_salt(id_salt)
                .max_height(height)
                // A scroll area is never shorter than 64 px unless it is told
                // otherwise, and a log row shorter than that would push the
                // border of the panel off the bottom of the window.
                .min_scrolled_height(0.0)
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
        chat_layout, fact_group_width, fact_groups_fit, fact_label_width, fact_pair_width,
        fact_pairs, fact_value_width, facts_height, input_height, min_tab_height, paint,
        paint_chat, rows_of, send_shortcut, short_label, stacked_heights, FACTS_SHARE,
        FACT_GROUP_GAP, FACT_LABEL_GAP, FACT_PAIR_GAP, FACT_PAIR_MAX, FACT_PAIR_MIN,
        FACT_VALUE_MIN, INPUT_FRAME, INPUT_ROWS, MAX_FACTS_HEIGHT, MAX_INPUT_ROWS,
        MIN_CHAT_HEIGHT, MIN_LOG_HEIGHT, MIN_SCROLL_HEIGHT,
    };
    use crate::ui::view_model::{TimelineRow, TraceDetail, TraceState, TraceSummary};

    #[test]
    fn the_input_of_the_conversation_shows_at_least_three_rows() {
        // The field is a box of text: a message that needs a paragraph is
        // written as one instead of scrolling sideways out of sight. The
        // requirement is checked when the crate is built and not only when
        // the tests run, so a field of two rows cannot be shipped.
        const { assert!(INPUT_ROWS >= 3) };
        const { assert!(MAX_INPUT_ROWS >= INPUT_ROWS) };
        // A message of one line is still given the rows the field shows.
        let row = 14.0;
        assert_eq!(input_height(1.0, row), INPUT_ROWS as f32 * row + INPUT_FRAME.y);
    }

    #[test]
    fn the_input_grows_with_the_message_up_to_its_most_rows() {
        // The cap is what keeps a message pasted in whole from pushing the
        // conversation off the screen: past it the field scrolls inside itself.
        let row = 14.0;
        assert_eq!(input_height(5.0, row), 5.0 * row + INPUT_FRAME.y);
        assert_eq!(
            input_height(40.0, row),
            MAX_INPUT_ROWS as f32 * row + INPUT_FRAME.y
        );
        // Never under the rows the field shows, whatever the text measures.
        assert_eq!(input_height(0.0, row), INPUT_ROWS as f32 * row + INPUT_FRAME.y);
    }

    #[test]
    fn the_rows_of_a_text_are_whole_rows() {
        // A text that wraps part of a row still takes the whole row, or the
        // last line of a message would be cut off.
        assert_eq!(rows_of(0.0, 14.0), 1.0);
        assert_eq!(rows_of(14.0, 14.0), 1.0);
        assert_eq!(rows_of(14.5, 14.0), 2.0);
        assert_eq!(rows_of(42.0, 14.0), 3.0);
    }

    /// Paints a conversation in a share of a panel of this size and answers
    /// the size of what it painted and the size of the share it was given.
    ///
    /// The conversation is painted in a share of the panel and not in the
    /// whole of it, the way the tab of a trace paints it beside the log: a
    /// panel that grows past its share pushes its own border out of the
    /// window.
    fn painted(input: &str, size: egui::Vec2) -> (egui::Vec2, egui::Vec2) {
        let ctx = egui::Context::default();
        crate::ui::theme::apply(&ctx, crate::ui::theme::ThemeChoice::Dark);
        let palette = crate::ui::theme::palette(crate::ui::theme::ThemeChoice::Dark);
        let conversation = crate::chat::Conversation::new();
        let mut text = input.to_string();
        let mut content = egui::Vec2::ZERO;
        let _ = ctx.run(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(size.x * 2.0, size.y * 2.0),
                )),
                ..Default::default()
            },
            |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    ui.allocate_ui_with_layout(
                        size,
                        egui::Layout::top_down(egui::Align::Min),
                        |ui| {
                            let _ = paint_chat(ui, &palette, &conversation, &mut text, "test");
                            content = ui.min_rect().size();
                        },
                    );
                });
            },
        );
        (content, size)
    }

    /// Paints the whole tab of a trace in a panel of this size and answers
    /// the size of what it painted and the size it was given.
    ///
    /// The tab is painted in a share of the panel and not in the whole of it,
    /// the way the window paints it beside the side panel: a row that grows
    /// past its share pushes its own border out of the window.
    fn painted_tab(size: egui::Vec2) -> (egui::Vec2, egui::Vec2) {
        let ctx = egui::Context::default();
        crate::ui::theme::apply(&ctx, crate::ui::theme::ThemeChoice::Dark);
        let palette = crate::ui::theme::palette(crate::ui::theme::ThemeChoice::Dark);
        let summary = TraceSummary {
            id: trace::TraceId(1),
            title: "Qwen3-0.6B-IQ4_XS.gguf — unsloth/Qwen3-0.6B-GGUF".to_string(),
            state: TraceState::Ready,
            calls: 1,
            events: 200,
            dropped: 0,
        };
        let detail = TraceDetail {
            header: Vec::new(),
            timeline: (0..200)
                .map(|seq| TimelineRow {
                    seq,
                    at: std::time::SystemTime::UNIX_EPOCH,
                    time: "17:26:08".to_string(),
                    level: trace::Level::Info,
                    text: "a line of the log that is long enough to wrap in a narrow window"
                        .to_string(),
                })
                .collect(),
            calls: Vec::new(),
            errors: Vec::new(),
        };
        let mut conversation = crate::chat::Conversation::new();
        conversation.push_user("a message that was sent");
        let mut input = String::new();
        let mut follow = true;
        let mut content = egui::Vec2::ZERO;
        let _ = ctx.run(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(size.x * 2.0, size.y * 2.0),
                )),
                ..Default::default()
            },
            |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    ui.allocate_ui_with_layout(
                        size,
                        egui::Layout::top_down(egui::Align::Min),
                        |ui| {
                            let _ = paint(
                                ui,
                                &palette,
                                &summary,
                                &detail,
                                None,
                                &mut conversation,
                                &mut input,
                                &mut follow,
                                summary.id,
                            );
                            content = ui.min_rect().size();
                        },
                    );
                });
            },
        );
        (content, size)
    }

    #[test]
    fn a_tab_of_its_smallest_height_paints_inside_its_panel() {
        // The heights the layout reserves are the heights the panels really
        // take: a constant smaller than the panel would let the panel paint
        // past the row it was given, and the last row would leave the window.
        let height = min_tab_height(6.0);
        for width in [400.0, 644.0, 1210.0] {
            let (content, panel) = painted_tab(egui::vec2(width, height));
            assert!(
                content.y <= panel.y + 0.5,
                "painted {} px high in a panel of {} px at {width} px wide",
                content.y,
                panel.y
            );
            assert!(
                content.x <= panel.x + 0.5,
                "painted {} px wide in a panel of {} px at {width} px wide",
                content.x,
                panel.x
            );
        }
    }

    #[test]
    fn the_conversation_stands_above_the_log_and_neither_leaves_the_panel() {
        // The two panels stand one above the other, each in a row of its own:
        // the log never pushes the conversation aside. The conversation takes
        // the larger share, because it carries the field a message is written
        // in, the buttons under it and the line that says how a message is
        // sent.
        for height in [0.0, 60.0, 120.0, 290.0, 300.0, 800.0] {
            for gap in [0.0, 8.0, 20.0] {
                let (chat, log) = stacked_heights(height, gap);
                let room = (height - gap).max(0.0);
                assert!(
                    chat + log <= room + 0.01,
                    "conversation {chat} and log {log} with a gap of {gap} in {height} px"
                );
                assert!(chat >= 0.0 && log >= 0.0, "chat {chat}, log {log}");
                if room >= MIN_CHAT_HEIGHT + MIN_LOG_HEIGHT {
                    assert!(chat >= MIN_CHAT_HEIGHT - 0.01, "conversation {chat}");
                    assert!(log >= MIN_LOG_HEIGHT - 0.01, "log {log}");
                    assert!(
                        chat >= log,
                        "the conversation {chat} is shorter than the log {log}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_facts_never_take_the_height_the_rows_below_them_need() {
        // A cap is not a right: however many facts a session has, the
        // conversation and the log keep the smallest heights they need, or the
        // field a message is typed in leaves the window.
        for available in [0.0, 200.0, 400.0, 600.0, 1200.0] {
            for below in [0.0, 100.0, 300.0, 600.0] {
                let facts = facts_height(available, below);
                assert!(facts >= 0.0, "facts {facts}");
                assert!(facts <= available + 0.01, "facts {facts} in {available} px");
                assert!(
                    facts <= (available - below).max(0.0) + 0.01,
                    "facts {facts} took the height of rows that need {below} px in {available} px"
                );
            }
        }
        // With room to spare the facts take their share, under their cap.
        assert_eq!(facts_height(1200.0, 0.0), MAX_FACTS_HEIGHT);
        assert_eq!(facts_height(400.0, 0.0), 400.0 * FACTS_SHARE);
        // A window too short for the rows below gives the facts nothing rather
        // than push the conversation off the bottom.
        assert_eq!(facts_height(300.0, 400.0), 0.0);
    }

    #[test]
    fn no_row_of_a_tab_is_pushed_off_the_panel() {
        // The tab is three rows: the facts, the conversation and the log. The
        // conversation stands above the log, and each takes a row of its own.
        // The window never gives the tab less than the height the rows need —
        // `the_smallest_window_leaves_room_for_every_row_of_a_trace` holds the
        // smallest window to that — and from that height up nothing may leave
        // the panel, however wide or narrow it is.
        let smallest = min_tab_height(6.0);
        for size in [
            egui::vec2(1210.0, 700.0),
            egui::vec2(900.0, 600.0),
            egui::vec2(644.0, 500.0),
            egui::vec2(644.0, smallest),
            egui::vec2(400.0, smallest),
        ] {
            let (content, panel) = painted_tab(size);
            assert!(
                content.y <= panel.y + 0.5,
                "painted {} px high in a panel of {} px at {size:?}",
                content.y,
                panel.y
            );
            assert!(
                content.x <= panel.x + 0.5,
                "painted {} px wide in a panel of {} px at {size:?}",
                content.x,
                panel.x
            );
        }
    }

    #[test]
    fn nothing_the_conversation_paints_is_pushed_off_the_panel() {
        // The field, the row of its buttons and the line that says how a
        // message is sent stand under the messages, so a panel too short for
        // them must shrink the messages rather than push them off the bottom.
        // And nothing may be wider than the share the panel was given: a
        // label that does not wrap is as wide as its text, and a scroll area
        // that holds it grows to that width.
        let long = "a line of a message\n".repeat(40);
        for size in [
            egui::vec2(460.0, 400.0),
            egui::vec2(445.0, 300.0),
            egui::vec2(300.0, 240.0),
            egui::vec2(260.0, 200.0),
        ] {
            for message in ["", "one line", long.as_str()] {
                let (content, panel) = painted(message, size);
                assert!(
                    content.y <= panel.y + 0.5,
                    "painted {} px high in a share of {} px for a message of {} chars at {size:?}",
                    content.y,
                    panel.y,
                    message.len()
                );
                assert!(
                    content.x <= panel.x + 0.5,
                    "painted {} px wide in a share of {} px for a message of {} chars at {size:?}",
                    content.x,
                    panel.x,
                    message.len()
                );
            }
        }
    }

    #[test]
    fn the_field_keeps_its_rows_and_the_messages_take_what_is_left() {
        let row = 19.0;
        let buttons = 24.0;
        let spacing = 6.0;
        // The line that says how a message is sent, and the three gaps
        // between the rows that stand under the messages.
        let fixed = buttons + row + 3.0 * spacing;

        // A panel with room: the field takes the rows the message needs.
        let (field, messages) = chat_layout(400.0, 5.0, 1.0, row, buttons, spacing);
        assert_eq!(field, 5.0 * row + INPUT_FRAME.y);
        assert_eq!(messages, 400.0 - fixed - field);

        // A message of forty lines is capped at the most rows, and the
        // messages keep a height of their own.
        let (field, messages) = chat_layout(400.0, 40.0, 1.0, row, buttons, spacing);
        assert_eq!(field, MAX_INPUT_ROWS as f32 * row + INPUT_FRAME.y);
        assert!(messages >= MIN_SCROLL_HEIGHT, "messages {messages}");

        // A panel too short for the rows the field grew to: the field keeps
        // whole rows, the rows it shows at the fewest, and the messages take
        // what is left rather than push the field off the bottom.
        let (field, messages) = chat_layout(200.0, 40.0, 1.0, row, buttons, spacing);
        assert_eq!(field, INPUT_ROWS as f32 * row + INPUT_FRAME.y);
        assert!(messages > 0.0, "messages {messages}");
        assert!(field + fixed + messages <= 200.0 + f32::EPSILON);

        // Whatever the panel, the field is never under the rows it shows and
        // never over the most rows it may take, and it is always whole rows.
        for room in [150.0, 200.0, 260.0, 400.0, 900.0] {
            for rows in [0.0, 1.0, 3.0, 8.0, 40.0] {
                let (field, messages) = chat_layout(room, rows, 1.0, row, buttons, spacing);
                assert!(field >= INPUT_ROWS as f32 * row + INPUT_FRAME.y, "{field}");
                assert!(field <= MAX_INPUT_ROWS as f32 * row + INPUT_FRAME.y, "{field}");
                assert!(
                    ((field - INPUT_FRAME.y) / row - ((field - INPUT_FRAME.y) / row).round())
                        .abs()
                        < 1e-4,
                    "the field is {field} px, which is not whole rows of {row} px"
                );
                assert!(messages >= 0.0);
            }
        }
    }

    #[test]
    fn enter_starts_a_new_line_instead_of_sending() {
        // Enter belongs to the text once the field has rows of its own.
        assert!(!send_shortcut(egui::Modifiers::default(), true));
        assert!(!send_shortcut(egui::Modifiers::SHIFT, true));
        assert!(!send_shortcut(egui::Modifiers::ALT, true));
    }

    #[test]
    fn ctrl_enter_sends_and_nothing_else_does() {
        assert!(send_shortcut(egui::Modifiers::CTRL, true));
        assert!(send_shortcut(egui::Modifiers::COMMAND, true));
        // Ctrl+Enter with Shift or Alt is still an Enter that cannot start a
        // line, so it must still send rather than do nothing at all.
        assert!(send_shortcut(
            egui::Modifiers::CTRL | egui::Modifiers::SHIFT,
            true
        ));
        assert!(send_shortcut(
            egui::Modifiers::COMMAND | egui::Modifiers::ALT,
            true
        ));
        // A press that is not Enter never sends, whatever else is held.
        assert!(!send_shortcut(egui::Modifiers::CTRL, false));
        assert!(!send_shortcut(egui::Modifiers::default(), false));
    }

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
