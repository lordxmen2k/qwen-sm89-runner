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

use std::time::SystemTime;

use egui::Ui;
use trace::{Level, TraceId};

use crate::chat::{self, Conversation};
use crate::resources::ResourceSample;
use crate::runtime::SessionReport;
use crate::ui::theme;
use crate::ui::view_model::{self, LiveCall, TraceDetail, TraceSummary};

/// What the tab of a trace asks the application to do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    /// Send this message to the model of the session.
    Chat(String),
    /// Start a new conversation, without dropping the session.
    ClearChat,
    /// Follow the newest line of the log again.
    Follow,
    /// Save what happened in this session to a file the user chooses.
    ExportLog,
    /// Ask the endpoint of the product about itself.
    ClientConnect,
}

/// The title of the group of the call that is running.
pub const LIVE_TITLE: &str = "Live";

/// The title of the group of the resources of the machine.
pub const RESOURCES_TITLE: &str = "Resources";

/// The words of the button that saves what happened in a session.
pub const EXPORT_LABEL: &str = "Export Log";

/// What the stats show besides the report of the session.
///
/// The live numbers of the call that is running and the resources of the
/// machine are not in the report: the report is what a session measured when it
/// was last asked, and these are what the product sees right now.
#[derive(Debug, Clone, Copy)]
pub struct StatsExtras<'a> {
    /// The call that is running, when one is.
    pub live: Option<&'a LiveCall>,
    /// The newest sample of the machine, when one has arrived.
    pub resources: Option<&'a ResourceSample>,
    /// The moment the panel is painted at, which the live numbers count to.
    pub now: SystemTime,
}

impl StatsExtras<'_> {
    /// Extras that hold nothing: a session that is not running and a machine
    /// that has not been measured.
    pub fn none() -> StatsExtras<'static> {
        StatsExtras {
            live: None,
            resources: None,
            now: SystemTime::UNIX_EPOCH,
        }
    }
}

/// Where the log of a trace stands.
///
/// The log is a terminal of whole rows: it shows rows from a first row and
/// never part of one, at the top or at the bottom. While it follows, the first
/// row is the one that puts the newest row on the screen; a user that scrolled
/// away is never fought with, and the log stays on the row it was left on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogScroll {
    /// Whether the log follows the newest row.
    pub follow: bool,
    /// The first row the log shows.
    pub first: usize,
    /// The part of a row the wheel has turned and the log has not moved yet.
    pub owed: f32,
}

impl Default for LogScroll {
    fn default() -> Self {
        Self {
            follow: true,
            first: 0,
            owed: 0.0,
        }
    }
}

/// The width of the column of the sequence numbers.
const SEQ_WIDTH: usize = 5;

/// The width of the column of the time.
const TIME_WIDTH: usize = 8;

/// The gap between the conversation and the log.
pub const PANEL_GAP: f32 = 8.0;

/// The gap the product adds between two rows of the tab.
pub const ROW_GAP: f32 = 6.0;

/// The title of the panel of the stats.
pub const STATS_TITLE: &str = "Stats";

/// The share of the height under the stats that the conversation takes.
///
/// The two panels share what is left of the window evenly: the conversation
/// carries the field a message is written in, the buttons under it and the
/// line that says how a message is sent, and the log is a terminal that needs
/// rows and nothing else. A log that is a slit is not a terminal, so the log
/// is given as much of the height as the conversation.
const CHAT_SHARE: f32 = 0.5;

/// The smallest height of the panel of the conversation.
pub const MIN_CHAT_HEIGHT: f32 = 180.0;

/// The smallest height of the panel of the log.
///
/// The panel carries its title and its margins, so this is more than the rows
/// it shows: the smallest log still shows several whole rows, which
/// `the_smallest_log_still_shows_several_whole_rows` measures.
pub const MIN_LOG_HEIGHT: f32 = 180.0;

/// The smallest height of the panel of the stats: its title and its margins.
pub const MIN_STATS_PANEL: f32 = 44.0;

/// The smallest height a panel that scrolls.
const MIN_SCROLL_HEIGHT: f32 = 60.0;

/// How much of a row the arithmetic of a layout may be over, in rows.
///
/// A galley that holds two rows measures two rows and a few thousandths of a
/// pixel more; without this the count would round up and every line of the log
/// would carry an empty row under it.
const ROW_TOLERANCE: f32 = 1e-3;

/// How far a row may reach past the bottom of the log, in points.
///
/// A row that ends exactly at the bottom of the log is whole; the arithmetic
/// that added the heights may leave it a hundredth of a pixel over, which is
/// not a row that was cut.
const LOG_EPS: f32 = 0.01;

/// The gap between two rows of facts.
///
/// The rows of the stats are the lines of a table and not the fields of a
/// form: they stand closer than the widgets of the rest of the window, because
/// the panel shows everything a session measured at once.
const FACT_ROW_GAP: f32 = 4.0;

/// The gap between the label and the value of one pair of facts.
const FACT_LABEL_GAP: f32 = 12.0;

/// The gap between two pairs of facts that share a row.
const FACT_PAIR_GAP: f32 = 28.0;

/// The gap between two groups of facts.
const FACT_GROUP_GAP: f32 = 6.0;

/// The margin the panel of the stats draws above and below its content.
const STATS_MARGIN: f32 = 8.0;

/// The smallest width of the value of a pair of facts.
///
/// A value narrower than this would break words in the middle, which is how a
/// model name becomes unreadable: a label never takes so much of the panel
/// that the value is squeezed below this.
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
    extras: StatsExtras<'_>,
    conversation: &mut Conversation,
    input: &mut String,
    log: &mut LogScroll,
    trace: TraceId,
) -> Option<Action> {
    let mut action: Option<Action> = None;
    // Every panel of a trace carries the id of the trace in the salt of its
    // scroll area, so two traces never share the scroll offset of a panel.
    let salt = |name: &str| format!("{name}-{}", trace.0);
    let spacing = ui.spacing().item_spacing.y;

    // The stats of the session: everything the product measured. The panel
    // takes the height its facts need, up to what is left once the
    // conversation and the log have the heights they were built for. Past that
    // the stats are the row that scrolls — under a title that does not move, so
    // the button that saves the log stays on the screen — rather than squeeze
    // the log into a slit that shows no row at all.
    let stats_height = stats_cap(ui.available_height(), spacing);
    if let Some(asked) = paint_stats(ui, palette, summary, report, extras, stats_height) {
        action = Some(asked);
    }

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
            |ui| {
                let _ = paint_log(ui, palette, detail, log, &mut action);
            },
        );
    });

    action
}

/// The smallest height the tab of a trace needs: the panel of the stats with
/// nothing but its title, the conversation, the log, and the gaps between
/// them.
///
/// `spacing` is the vertical gap egui puts before every widget. The column
/// holds five widgets — the stats, the space under them, the conversation, the
/// space between the two rows and the log — and each of them takes a gap of
/// its own.
pub fn min_tab_height(spacing: f32) -> f32 {
    MIN_STATS_PANEL + MIN_CHAT_HEIGHT + MIN_LOG_HEIGHT + ROW_GAP + PANEL_GAP + 5.0 * spacing
}

/// The height the panel of the stats may take in a tab of `available` height.
///
/// The conversation and the log keep the heights they were built for, so what
/// is left goes to the stats. A panel that is given less than its facts need
/// scrolls under its title; it never takes a pixel from the log.
pub fn stats_cap(available: f32, spacing: f32) -> f32 {
    let below = MIN_CHAT_HEIGHT + MIN_LOG_HEIGHT + ROW_GAP + PANEL_GAP + 4.0 * spacing;
    (available - below).max(0.0)
}

/// Paints the stats of a session: everything the product measured, at once.
///
/// The panel takes the height its content needs and does not scroll in a
/// window the product can open: the pairs of every group are packed into rows
/// at the width they need, so a session with many facts is a table and not a
/// scroll, and the window is never smaller than what the stats of a session
/// need — which `the_stats_of_a_full_session_are_shown_all_at_once` measures.
///
/// `max_height` is the height the panel may take. The window always gives it
/// more than the stats need, so the area never scrolls; it is there for a
/// monitor that cannot give the window the height it asks for, where the stats
/// scroll rather than push the conversation off the screen.
pub fn paint_stats(
    ui: &mut Ui,
    palette: &theme::Palette,
    summary: &TraceSummary,
    report: Option<&SessionReport>,
    extras: StatsExtras<'_>,
    max_height: f32,
) -> Option<Action> {
    let mut action: Option<Action> = None;
    theme::panel(ui.style(), palette)
        .inner_margin(egui::Margin::symmetric(10.0, STATS_MARGIN))
        .show(ui, |ui| {
            // Every gap in the panel is one this module adds: the rows of the
            // stats are the lines of a table, and the width a row of pairs
            // takes is exactly the width the packing of the rows counted.
            ui.spacing_mut().item_spacing = egui::vec2(0.0, FACT_ROW_GAP);
            // The title and the button that saves the log stand above the
            // facts and never scroll: a panel too short for its facts scrolls
            // under a title that stays where the user left it.
            let title = ui
                .horizontal(|ui| {
                    ui.label(egui::RichText::new(STATS_TITLE).strong());
                    ui.add_space(8.0);
                    ui.label(egui::RichText::new(short_label(&summary.title)).strong());
                    ui.add_space(8.0);
                    ui.colored_label(palette.dim, format!("[{}]", summary.state.label()));
                    // Saving what happened is asked for from the panel that
                    // shows what happened, at the far end of its title.
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button(EXPORT_LABEL).clicked() {
                            action = Some(Action::ExportLog);
                        }
                    });
                })
                .response
                .rect
                .height();
            let room = (max_height - 2.0 * STATS_MARGIN - title - FACT_ROW_GAP).max(0.0);
            egui::ScrollArea::vertical()
                .id_salt(format!("trace-stats-{}", summary.id.0))
                .max_height(room)
                // A scroll area is never shorter than 64 px unless it is told
                // so, which would make a session that has measured nothing
                // taller than the panel it stands in.
                .min_scrolled_height(0.0)
                // The panel keeps the width it was given and takes the height
                // of its content, so it is exactly as tall as the stats.
                .auto_shrink([false, true])
                .show(ui, |ui| {
                    if let Some(report) = report {
                        for (index, (title, rows, title_colour, value_colour)) in
                            stats_groups(report, extras, palette).iter().enumerate()
                        {
                            if index > 0 {
                                ui.add_space(FACT_GROUP_GAP);
                            }
                            paint_facts(ui, palette, title, rows, *title_colour, *value_colour);
                        }
                    }
                });
        });
    action
}

/// One group of the stats: its name, its rows, and the colours of its title
/// and of its values.
type StatsGroup = (
    &'static str,
    Vec<(String, String)>,
    egui::Color32,
    egui::Color32,
);

/// The groups of the stats, in the order they are painted, with the colour of
/// the title and of the values of each.
///
/// The call that is running comes first and in a colour of its own — it is the
/// one number a reader watches — and the resources of the machine stand under
/// it, so what the model uses is visible whether or not a call is running.
/// Everything else keeps the colours of the rest of the window.
fn stats_groups(
    report: &SessionReport,
    extras: StatsExtras<'_>,
    palette: &theme::Palette,
) -> Vec<StatsGroup> {
    let mut groups: Vec<StatsGroup> = Vec::new();
    if let Some(live) = extras.live {
        groups.push((
            LIVE_TITLE,
            view_model::live_rows(live, extras.now),
            palette.accent,
            palette.accent,
        ));
    }
    groups.push((
        RESOURCES_TITLE,
        view_model::resource_rows(
            extras.resources.map(|sample| &sample.hardware),
            extras.resources.and_then(|sample| sample.disk.as_ref()),
        ),
        palette.dim,
        palette.text,
    ));
    for (title, rows) in view_model::session_groups(report) {
        groups.push((title, rows, palette.dim, palette.text));
    }
    groups
}

/// One pair of facts, measured: the width of its label and of its value.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Fact<'a> {
    /// The name of the fact.
    label: &'a str,
    /// What the product measured, or read from the file.
    value: &'a str,
    /// The width of the column of the labels of the group the pair is in.
    label_width: f32,
    /// The width the value is painted in.
    value_width: f32,
}

impl Fact<'_> {
    /// The width the pair takes in a row.
    fn width(&self) -> f32 {
        self.label_width + FACT_LABEL_GAP + self.value_width
    }
}

/// Paints one group of facts: a muted name and rows of pairs.
///
/// Every pair takes the width it needs and no more, so the short facts of a
/// session stand together in one row and a group of ten facts is three rows
/// rather than five. The pairs are laid out with widths of their own instead
/// of a grid, because a grid hands a wrapping value whatever width is left of
/// the row and a long model name is then broken in the middle; a value that is
/// wider than the panel wraps at the edge of the panel instead.
fn paint_facts(
    ui: &mut Ui,
    palette: &theme::Palette,
    title: &str,
    rows: &[(String, String)],
    title_colour: egui::Color32,
    value_colour: egui::Color32,
) {
    ui.colored_label(title_colour, title);
    let available = ui.available_width();
    let widest_label = rows
        .iter()
        .map(|(label, _)| text_width(ui, label))
        .fold(0.0, f32::max);
    let label_width = fact_label_width(available, widest_label);
    let facts: Vec<Fact<'_>> = rows
        .iter()
        .map(|(label, value)| Fact {
            label: label.as_str(),
            value: value.as_str(),
            label_width,
            value_width: fact_value_width(available, label_width, text_width(ui, value)),
        })
        .collect();

    for line in fact_lines(&facts, available) {
        ui.horizontal_top(|ui| {
            for (index, fact) in line.iter().enumerate() {
                if index > 0 {
                    ui.add_space(FACT_PAIR_GAP);
                }
                paint_pair(ui, palette, &facts[*fact], value_colour);
            }
        });
    }
}

/// Paints one pair of facts: a muted label and the value beside it.
///
/// The label wraps in its own column, so a label that is longer than the
/// column reads whole instead of pushing the value off the panel.
fn paint_pair(
    ui: &mut Ui,
    palette: &theme::Palette,
    fact: &Fact<'_>,
    value_colour: egui::Color32,
) {
    ui.allocate_ui_with_layout(
        egui::vec2(fact.label_width, ui.available_height()),
        egui::Layout::top_down(egui::Align::Min),
        |ui| {
            ui.add(egui::Label::new(egui::RichText::new(fact.label).color(palette.dim)).wrap());
        },
    );
    ui.add_space(FACT_LABEL_GAP);
    ui.allocate_ui_with_layout(
        egui::vec2(fact.value_width, ui.available_height()),
        egui::Layout::top_down(egui::Align::Min),
        |ui| {
            ui.add(egui::Label::new(egui::RichText::new(fact.value).color(value_colour)).wrap());
        },
    );
}

/// The rows the pairs of a group are painted in, from the pairs themselves.
///
/// A pair takes the width it needs and no more, so short facts share a row and
/// the panel is as short as the facts allow. A pair that is wider than the
/// panel takes a row of its own and wraps there: it is never cut, and it never
/// pushes the row it stands in out of the panel. Every pair is in a row, in
/// the order it was given, and no row is wider than the panel.
fn fact_lines(facts: &[Fact<'_>], available: f32) -> Vec<Vec<usize>> {
    let mut lines: Vec<Vec<usize>> = Vec::new();
    let mut current: Vec<usize> = Vec::new();
    let mut used = 0.0_f32;
    for (index, fact) in facts.iter().enumerate() {
        let need = fact.width();
        if current.is_empty() {
            current.push(index);
            used = need;
            continue;
        }
        if used + FACT_PAIR_GAP + need <= available {
            current.push(index);
            used += FACT_PAIR_GAP + need;
        } else {
            lines.push(std::mem::take(&mut current));
            current.push(index);
            used = need;
        }
    }
    if !current.is_empty() {
        lines.push(current);
    }
    lines
}

/// The width of the column of the labels of a group.
///
/// A label is never allowed to take so much of the panel that the value would
/// be squeezed below its own minimum: the label wraps instead.
fn fact_label_width(available: f32, widest_label: f32) -> f32 {
    widest_label.min((available - FACT_LABEL_GAP - FACT_VALUE_MIN).max(0.0))
}

/// The width the value of a pair is painted in, from the width of the panel,
/// the width of the column of the labels and the width the value needs.
///
/// A value takes the width it needs and never more than the panel has: a value
/// that is wider than the panel wraps instead of pushing the row it stands in
/// out of the panel. The window never gives the stats a panel narrower than
/// the smallest value, so a value is never squeezed below
/// [`FACT_VALUE_MIN`] in a window the product can open.
fn fact_value_width(available: f32, label_width: f32, natural: f32) -> f32 {
    let room = (available - label_width - FACT_LABEL_GAP).max(FACT_VALUE_MIN);
    natural.min(room)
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
/// window. When there is not enough for both to have their smallest height,
/// the conversation keeps the height it needs and the log is the row that
/// gives way: it is the one that scrolls.
fn stacked_heights(height: f32, gap: f32) -> (f32, f32) {
    let room = (height - gap).max(0.0);
    let wanted = MIN_CHAT_HEIGHT + MIN_LOG_HEIGHT;
    if room >= wanted {
        let chat = MIN_CHAT_HEIGHT + (room - wanted) * CHAT_SHARE;
        return (chat, room - chat);
    }
    let chat = room.min(MIN_CHAT_HEIGHT);
    (chat, room - chat)
}

/// The width the buttons that end a row take, with the gaps between them.
///
/// A single-line field asks for the whole width of the row, which pushes the
/// buttons out of a narrow panel. A field that stands before buttons is given
/// what is left once every button has its own width, so the last button is
/// always on the screen.
pub(crate) fn buttons_width(ui: &Ui, buttons: &[&str]) -> f32 {
    let spacing = ui.spacing();
    buttons
        .iter()
        .map(|button| text_width(ui, button) + 2.0 * spacing.button_padding.x)
        .sum::<f32>()
        + spacing.item_spacing.x * buttons.len() as f32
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

/// How many rows of text a height is worth, rounded up to whole rows.
///
/// A text that wraps part of a row still takes the whole row, or the last
/// line of a message would be cut off. A height that is a hair over a whole
/// number of rows — which the arithmetic of a layout produces — is that many
/// rows and not one more, so no empty row is added to every line. A height
/// that is not a number, or a row of no height, answers one row rather than
/// dividing by nothing.
fn rows_of(galley_height: f32, row_height: f32) -> f32 {
    if !galley_height.is_finite() || !row_height.is_finite() || row_height <= 0.0 {
        return 1.0;
    }
    ((galley_height / row_height) - ROW_TOLERANCE).ceil().max(1.0)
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

/// What the panel says while a model reasons and has not answered yet.
///
/// The reasoning itself is not painted: it is not the answer, and a reply that
/// is half reasoning reads as a broken answer. The reasoning stays in the
/// trace of the call and in `reasoning_content` of the endpoint.
const THINKING_HINT: &str = "thinking…";

/// What the panel shows of a reply: its answer, and whether the model is still
/// reasoning and has not answered yet.
fn shown_reply(content: &str) -> (&str, bool) {
    let (reasoning, answer) = chat::split_thinking(content);
    (answer, answer.is_empty() && !reasoning.is_empty())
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
    let (text, thinking) = match message.role {
        chat::Role::Assistant => {
            let (answer, thinking) = shown_reply(&message.content);
            (egui::RichText::new(answer).monospace(), thinking)
        }
        _ => (egui::RichText::new(message.content.as_str()), false),
    };
    if thinking {
        ui.colored_label(palette.dim, THINKING_HINT);
    } else {
        ui.add(egui::Label::new(text).wrap());
    }
}

/// What one painting of the log did.
///
/// The rows are painted from these rectangles and nothing else, so a test can
/// tell that no row was cut without looking at a pixel.
#[derive(Debug, Clone, PartialEq)]
struct LogPainted {
    /// The rectangle the rows were painted in.
    area: egui::Rect,
    /// Every row that was painted, oldest first, with the rectangle it took.
    rows: Vec<(usize, egui::Rect)>,
    /// The height of one row of text of the log.
    row_height: f32,
}

/// The first row a log of `total` rows shows when it follows the newest one:
/// the last rows that fit, whole, in `room`.
///
/// A row that would not fit whole is left out rather than cut, so the log
/// never shows part of a row. When not even the newest row fits, the log
/// stays on the newest row and paints nothing: a row cut in half is worse than
/// no row at all.
fn tail_first(total: usize, room: f32, height_of: impl Fn(usize) -> f32) -> usize {
    let mut used = 0.0_f32;
    let mut first = total;
    let mut index = total;
    while index > 0 {
        index -= 1;
        let height = height_of(index);
        if !height.is_finite() || used + height > room + LOG_EPS {
            break;
        }
        used += height;
        first = index;
    }
    if first == total {
        total.saturating_sub(1)
    } else {
        first
    }
}

/// The first row a log shows after the wheel moved by `delta` points, and the
/// part of a row that is still owed.
///
/// A positive delta is the content moving down, which is the user scrolling
/// up, so the log shows earlier rows; the log moves by whole rows and never
/// by part of one. The wheel of a mouse is spread over many frames, and one
/// frame may carry less than half a row: what is owed is kept and added to
/// the next frame, so the log moves by the whole of what the user turned and
/// no part of it is lost.
///
/// The first row is never under the first row of the log and never past the
/// row a following log would show, so the wheel can never leave the log in a
/// place it cannot paint; at either end nothing is owed, because a wheel that
/// cannot move the log must not save up a debt. A delta that is not a number,
/// or a row of no height, leaves the log where it was.
fn scrolled_first(
    first: usize,
    delta: f32,
    row_height: f32,
    tail: usize,
    owed: f32,
) -> (usize, f32) {
    let limit = i64::MAX as usize;
    let first = first.min(limit) as i64;
    let tail = tail.min(limit) as i64;
    if !delta.is_finite() || !row_height.is_finite() || !owed.is_finite() || row_height <= 0.0 {
        return (first.min(tail) as usize, 0.0);
    }
    let turned = owed + delta;
    // `as` saturates, so a wheel of a million rows cannot overflow.
    let steps = (turned / row_height).round() as i64;
    let wanted = first.saturating_sub(steps);
    let moved = wanted.clamp(0, tail);
    let rest = if moved == wanted {
        turned - steps as f32 * row_height
    } else {
        0.0
    };
    (moved as usize, rest)
}

/// The rows a log paints in an area, from a first row: every row that fits
/// whole, and not one that would be cut.
///
/// The rows start at the top of the area and stand on each other, so no row
/// starts in the middle of the row before it; a row that would end under the
/// bottom of the area is left out, so nothing is cut at the bottom either.
fn log_rows(
    area: egui::Rect,
    first: usize,
    total: usize,
    height_of: impl Fn(usize) -> f32,
) -> Vec<(usize, egui::Rect)> {
    let mut rows = Vec::new();
    let mut top = area.min.y;
    let mut index = first.min(total);
    while index < total {
        let height = height_of(index);
        if !height.is_finite() || top + height > area.max.y + LOG_EPS {
            break;
        }
        rows.push((
            index,
            egui::Rect::from_min_size(egui::pos2(area.min.x, top), egui::vec2(area.width(), height)),
        ));
        top += height;
        index += 1;
    }
    rows
}

/// Paints the log of a trace.
///
/// The log is a terminal: it follows the newest row while the user has not
/// scrolled away, and it says when it follows. The rows are painted in a
/// rectangle of their own, a whole row at a time, so no row is ever cut at
/// the top or at the bottom and no row ever starts in the middle of the row
/// before it. The wheel moves the log by whole rows, and a user that scrolled
/// away is never fought with: the log stays where it was left until the
/// button that follows again is pressed.
fn paint_log(
    ui: &mut Ui,
    palette: &theme::Palette,
    detail: &TraceDetail,
    log: &mut LogScroll,
    action: &mut Option<Action>,
) -> LogPainted {
    let mut painted = LogPainted {
        area: egui::Rect::NOTHING,
        rows: Vec::new(),
        row_height: 1.0,
    };
    theme::panel(ui.style(), palette)
        .inner_margin(egui::Margin::symmetric(10.0, 8.0))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Log").strong());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if log.follow {
                        ui.colored_label(palette.dim, "following");
                    } else if ui.button("Follow").clicked() {
                        log.follow = true;
                        *action = Some(Action::Follow);
                    }
                });
            });

            if detail.timeline.is_empty() {
                ui.colored_label(palette.dim, "the trace has no events yet");
                return;
            }

            // The log takes the height that is left in its row, and never
            // more: a floor that is taller than the row would push the border
            // of the panel off the bottom of the window.
            let height = ui.available_height().max(0.0);
            let width = ui.available_width().max(0.0);
            let (area, _) = ui.allocate_exact_size(egui::vec2(width, height), egui::Sense::hover());

            // One row of the log is one row of the tallest of its two fonts,
            // so the columns and the text stand on the same lines.
            let body = egui::TextStyle::Body.resolve(ui.style());
            let mono = egui::TextStyle::Monospace.resolve(ui.style());
            let row_height = ui
                .fonts(|fonts| fonts.row_height(&body).max(fonts.row_height(&mono)))
                .max(1.0);
            if !row_height.is_finite() {
                return;
            }
            // The columns of the sequence number and of the time take the
            // width they need, and the text wraps in what is left, so a long
            // line is read whole instead of running off the panel.
            let probe = format!("{:>SEQ_WIDTH$} {:<TIME_WIDTH$} ", 0u64, "00:00:00");
            let columns = ui
                .fonts(|fonts| {
                    fonts.layout_no_wrap(probe, mono.clone(), egui::Color32::PLACEHOLDER)
                })
                .size()
                .x;
            let text_width = (area.width() - columns).max(1.0);

            let height_of = |index: usize| -> f32 {
                let row = &detail.timeline[index];
                let text = ui.fonts(|fonts| {
                    fonts.layout_job(egui::text::LayoutJob::simple(
                        row.text.clone(),
                        body.clone(),
                        egui::Color32::PLACEHOLDER,
                        text_width,
                    ))
                });
                rows_of(text.size().y, row_height) * row_height
            };

            // The row the log would show if it followed the newest one. A log
            // that follows snaps to it every frame, so a row that arrives is
            // on the screen at once; a log that does not follow stays where it
            // was left, and is only brought back if the log grew past it.
            let total = detail.timeline.len();
            let tail = tail_first(total, area.height(), height_of);
            if log.follow {
                log.first = tail;
                // A log that follows is at the bottom, where nothing is owed.
                log.owed = 0.0;
            } else {
                log.first = log.first.min(tail);
            }

            // The wheel moves the log by whole rows, and only while the
            // pointer is over it. The delta is taken once the log has used it,
            // so a scroll over the log never moves the conversation as well.
            // What is owed is kept from frame to frame: a wheel is spread over
            // several frames, and a frame that carries less than half a row
            // must not be thrown away.
            let delta = ui.ctx().input(|input| input.smooth_scroll_delta.y);
            if delta != 0.0 && ui.rect_contains_pointer(area) {
                let (first, owed) = scrolled_first(log.first, delta, row_height, tail, log.owed);
                log.follow = first == tail;
                log.first = first;
                log.owed = owed;
                ui.ctx()
                    .input_mut(|input| input.smooth_scroll_delta.y = 0.0);
            }

            let rows = log_rows(area, log.first, total, height_of);
            let painter = ui.painter().with_clip_rect(area);
            for (index, rect) in &rows {
                let row = &detail.timeline[*index];
                let colour = level_colour(palette, row.level);
                let columns = format!("{:>SEQ_WIDTH$} {:<TIME_WIDTH$} ", row.seq, row.time);
                let columns = ui
                    .fonts(|fonts| fonts.layout_no_wrap(columns, mono.clone(), palette.text));
                painter.galley(rect.min, columns.clone(), palette.text);
                let text = ui.fonts(|fonts| {
                    fonts.layout_job(egui::text::LayoutJob::simple(
                        row.text.clone(),
                        body.clone(),
                        colour,
                        text_width,
                    ))
                });
                painter.galley(
                    egui::pos2(rect.min.x + columns.size().x, rect.min.y),
                    text,
                    colour,
                );
            }

            painted = LogPainted {
                area,
                rows,
                row_height,
            };
        });
    painted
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
        chat_layout, fact_label_width, fact_lines, fact_value_width, input_height, log_rows,
        min_tab_height, paint, paint_chat, paint_log, paint_stats, rows_of,
        scrolled_first, send_shortcut, short_label, shown_reply, stacked_heights, stats_cap,
        stats_groups, tail_first, Action, Fact, LogPainted, LogScroll, StatsExtras, EXPORT_LABEL,
        FACT_LABEL_GAP, FACT_PAIR_GAP, FACT_VALUE_MIN, INPUT_FRAME, INPUT_ROWS, LIVE_TITLE,
        MAX_INPUT_ROWS, MIN_CHAT_HEIGHT, MIN_LOG_HEIGHT, MIN_SCROLL_HEIGHT, PANEL_GAP,
        RESOURCES_TITLE, ROW_GAP, STATS_TITLE,
    };
    use crate::resources::ResourceSample;
    use crate::runtime::SessionReport;
    use crate::ui::view_model::{LiveCall, TimelineRow, TraceDetail, TraceState, TraceSummary};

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
        // A height that is a hair over a whole number of rows is that many
        // rows: the arithmetic of the layout must not add an empty row to
        // every line of the log.
        assert_eq!(rows_of(14.0001, 14.0), 1.0);
        assert_eq!(rows_of(28.0001, 14.0), 2.0);
        // A height that is not a number, or a row of no height, answers one
        // row rather than nothing at all.
        assert_eq!(rows_of(f32::NAN, 14.0), 1.0);
        assert_eq!(rows_of(14.0, 0.0), 1.0);
        assert_eq!(rows_of(14.0, -1.0), 1.0);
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

    /// The summary of a trace that is ready.
    fn summary() -> TraceSummary {
        TraceSummary {
            id: trace::TraceId(1),
            title: "Qwen3-0.6B-IQ4_XS.gguf — unsloth/Qwen3-0.6B-GGUF".to_string(),
            state: TraceState::Ready,
            calls: 1,
            events: 200,
            dropped: 0,
        }
    }

    /// The detail of a trace of two hundred rows of the same text.
    fn detail() -> TraceDetail {
        TraceDetail {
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
        }
    }

    /// Paints the whole tab of a trace in a panel of this size and answers
    /// the size of what it painted and the size it was given.
    ///
    /// The tab is painted in a share of the panel and not in the whole of it,
    /// the way the window paints it beside the side panel: a row that grows
    /// past its share pushes its own border out of the window.
    fn painted_tab(size: egui::Vec2) -> (egui::Vec2, egui::Vec2) {
        painted_tab_with(size, None, StatsExtras::none())
    }

    /// Paints the whole tab of a trace that has a report, in a panel of this
    /// size, and answers what it painted.
    fn painted_tab_with(
        size: egui::Vec2,
        report: Option<&SessionReport>,
        extras: StatsExtras<'_>,
    ) -> (egui::Vec2, egui::Vec2) {
        let ctx = egui::Context::default();
        crate::ui::theme::apply(&ctx, crate::ui::theme::ThemeChoice::Dark);
        let palette = crate::ui::theme::palette(crate::ui::theme::ThemeChoice::Dark);
        let summary = summary();
        let detail = detail();
        let mut conversation = crate::chat::Conversation::new();
        conversation.push_user("a message that was sent");
        let mut input = String::new();
        let mut log = LogScroll::default();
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
                                report,
                                extras,
                                &mut conversation,
                                &mut input,
                                &mut log,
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

    /// Paints the log of a trace of `rows` rows in a share of a panel of this
    /// size and answers what it painted.
    ///
    /// Every row carries the same text, so a text that wraps takes the same
    /// number of rows everywhere and the tests can tell exactly which rows fit
    /// whole in the panel.
    fn painted_log(rows: usize, text: &str, size: egui::Vec2, log: LogScroll) -> LogPainted {
        let ctx = egui::Context::default();
        crate::ui::theme::apply(&ctx, crate::ui::theme::ThemeChoice::Dark);
        let palette = crate::ui::theme::palette(crate::ui::theme::ThemeChoice::Dark);
        let detail = TraceDetail {
            header: Vec::new(),
            timeline: (0..rows)
                .map(|seq| TimelineRow {
                    seq: seq as u64,
                    at: std::time::SystemTime::UNIX_EPOCH,
                    time: "17:26:08".to_string(),
                    level: trace::Level::Info,
                    text: text.to_string(),
                })
                .collect(),
            calls: Vec::new(),
            errors: Vec::new(),
        };
        let mut log = log;
        let mut action: Option<super::Action> = None;
        let mut painted: Option<LogPainted> = None;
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
                            painted = Some(paint_log(ui, &palette, &detail, &mut log, &mut action));
                        },
                    );
                });
            },
        );
        painted.expect("the log was painted")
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

    // ---------------------------------------------------------------------
    // The stats: everything a session measured, shown at once.
    // ---------------------------------------------------------------------

    /// A session with every group of stats the product shows: the session
    /// itself, what the detector found, the last call and the tuner.
    fn full_report() -> SessionReport {
        SessionReport {
            id: trace::TraceId(1),
            model_ref: "unsloth/Qwen3-0.6B-GGUF:Qwen3-0.6B-IQ4_XS.gguf".into(),
            path: Some(r"G:\models\Qwen3-0.6B-IQ4_XS.gguf".into()),
            architecture: Some("qwen3".into()),
            quantisation: Some("iq4_xs".into()),
            backend: Some("cuda".into()),
            context: Some(2048),
            max_tokens: Some(512),
            device_bytes: Some(597_422_592),
            ready: true,
            failure: None,
            acquired: false,
            started_at: None,
            ready_at: None,
            calibration: Some(crate::runtime::Calibration {
                chosen: "cuda ctx 2048".into(),
                tokens_per_second: Some(9.96),
                reason: "fastest measured: 9.96 tok/s over 16 calibration tokens".into(),
            }),
            calls: 1,
            prompt_tokens: 24,
            generated_tokens: 64,
            last_call: Some(trace::CallTimings {
                prompt_tokens: 24,
                prefill_ms: 1768.9,
                prefill_tokens_per_second: Some(13.57),
                decode_tokens: 64,
                decode_ms: 6422.6,
                decode_tokens_per_second: Some(9.96),
                total_ms: 8191.5,
            }),
            last_stop: Some(trace::StopReason::Length),
            engine_failures: 0,
            detection: Some(model::detect::Detection {
                architecture: Some("qwen3".into()),
                kind: model::detect::ModelKind::Dense,
                facts: model::detect::ModelFacts {
                    layer_count: Some(28),
                    embedding_length: Some(1024),
                    feed_forward_length: Some(3072),
                    head_count: Some(16),
                    head_count_kv: Some(8),
                    key_length: Some(128),
                    value_length: Some(128),
                    context_length: Some(32_768),
                    vocab_size: Some(151_936),
                    expert_blocks: None,
                    dominant_quantisation: Some("IQ4_XS".into()),
                    dominant_quantisation_share: Some(0.97),
                    tensor_count: 310,
                },
                support: model::detect::Support::Supported,
                unsupported_components: Vec::new(),
                contradictions: Vec::new(),
                notes: Vec::new(),
            }),
        }
    }

    /// A session the detector refused: a hybrid model of thirty-three
    /// components this build does not run, with the reason the detector writes
    /// for it, which is a paragraph.
    fn refused_report() -> SessionReport {
        let components: Vec<model::detect::UnsupportedComponent> = (0..33)
            .map(|index| model::detect::UnsupportedComponent {
                role: format!("component_{index}"),
                blocks: 30,
                example: format!("blk.0.component_{index}.weight"),
            })
            .collect();
        let reason = format!(
            "this is a hybrid model mixing 11 attention layers with 30 ssm layers, and a \
             mixture-of-experts model (256 experts, 8 used per token) with architecture qwen4exp; \
             this build does not run it: {}; 30 blocks are missing the attention tensors attn_norm, \
             attn_q, attn_k, attn_v, attn_output; the architecture qwen4exp rotates its queries and \
             keys with IMROPE, which this build does not implement",
            components
                .iter()
                .map(|c| format!("{} ({} blocks, e.g. {})", c.role, c.blocks, c.example))
                .collect::<Vec<_>>()
                .join(", ")
        );
        SessionReport {
            ready: false,
            failure: Some(reason.clone()),
            calibration: None,
            calls: 0,
            prompt_tokens: 0,
            generated_tokens: 0,
            last_call: None,
            last_stop: None,
            engine_failures: 0,
            context: None,
            device_bytes: None,
            backend: None,
            detection: Some(model::detect::Detection {
                architecture: Some("qwen4exp".into()),
                kind: model::detect::ModelKind::Hybrid {
                    other_block_kind: "ssm".into(),
                    attention_blocks: Some(11),
                    other_blocks: Some(30),
                    experts: Some(model::detect::ExpertCounts {
                        expert_count: Some(256),
                        experts_used: Some(8),
                    }),
                },
                facts: model::detect::ModelFacts {
                    layer_count: Some(41),
                    ..model::detect::ModelFacts::default()
                },
                support: model::detect::Support::Unsupported { reason },
                unsupported_components: components,
                contradictions: Vec::new(),
                notes: Vec::new(),
            }),
            ..full_report()
        }
    }

    /// The width of the tab in the smallest window the product opens.
    fn smallest_tab_width() -> f32 {
        crate::ui::app::MIN_WINDOW.0 - crate::ui::app::SIDEBAR_WIDTH
    }

    /// The height of the tab in the smallest window the product opens.
    fn smallest_tab_height() -> f32 {
        crate::ui::app::MIN_WINDOW.1 - crate::ui::app::WINDOW_CHROME
    }

    /// Paints the stats of a session in a panel of this width and answers the
    /// height they took.
    ///
    /// The panel is given more height than the stats of a session can need, so
    /// what is measured is the height the stats take and not a cap.
    fn painted_stats(width: f32, report: &SessionReport, extras: StatsExtras<'_>) -> f32 {
        painted_stats_in(width, 1000.0, Some(report), extras)
    }

    /// Paints the stats of a session in a panel of this width that may take
    /// this height, and answers the height the panel took.
    fn painted_stats_in(
        width: f32,
        max_height: f32,
        report: Option<&SessionReport>,
        extras: StatsExtras<'_>,
    ) -> f32 {
        let ctx = egui::Context::default();
        crate::ui::theme::apply(&ctx, crate::ui::theme::ThemeChoice::Dark);
        let palette = crate::ui::theme::palette(crate::ui::theme::ThemeChoice::Dark);
        let summary = summary();
        let mut height = 0.0;
        let _ = ctx.run(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(width * 2.0, 2000.0),
                )),
                ..Default::default()
            },
            |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    ui.allocate_ui_with_layout(
                        egui::vec2(width, 1000.0),
                        egui::Layout::top_down(egui::Align::Min),
                        |ui| {
                            let _ = paint_stats(ui, &palette, &summary, report, extras, max_height);
                            height = ui.min_rect().height();
                        },
                    );
                });
            },
        );
        height
    }

    /// A call that is running, for the stats that show one.
    fn live_call() -> LiveCall {
        LiveCall {
            prompt_tokens: Some(24),
            tokens: 12,
            started: std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(100),
        }
    }

    /// A machine that was measured, for the stats that show one.
    fn resource_sample() -> ResourceSample {
        ResourceSample {
            hardware: crate::hardware::Hardware::from_parts(
                vec![crate::hardware::GpuInfo {
                    index: 0,
                    name: "RTX 4070 SUPER".into(),
                    compute_capability: Some((8, 9)),
                    total_vram_bytes: Some(12 << 30),
                    free_vram_bytes: Some(2 << 30),
                }],
                crate::hardware::HostInfo {
                    logical_cores: Some(16),
                    physical_cores: Some(8),
                    total_ram_bytes: Some(32 << 30),
                    free_ram_bytes: Some(8 << 30),
                },
            ),
            disk: Some(crate::hardware::DiskInfo {
                free_bytes: 300 << 30,
                total_bytes: 1000 << 30,
            }),
        }
    }

    /// The moment the stats of a call that is running are painted at.
    fn painted_at() -> std::time::SystemTime {
        std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(102)
    }

    /// The shapes the extras of the stats can take: a call that is running and
    /// a machine that was measured, a call whose prompt was never counted and a
    /// machine that measured nothing, a machine of several cards, and a session
    /// with no call running at all.
    fn stats_shapes() -> Vec<(&'static str, Option<LiveCall>, ResourceSample)> {
        let unmeasured = LiveCall {
            prompt_tokens: None,
            tokens: 0,
            started: std::time::SystemTime::UNIX_EPOCH,
        };
        let nothing = ResourceSample {
            hardware: crate::hardware::Hardware::default(),
            disk: None,
        };
        let mut several = resource_sample();
        several.hardware.gpus.push(crate::hardware::GpuInfo {
            index: 1,
            name: "RTX 4070 SUPER".into(),
            compute_capability: Some((8, 9)),
            total_vram_bytes: Some(12 << 30),
            free_vram_bytes: Some(2 << 30),
        });
        vec![
            ("measured", Some(live_call()), resource_sample()),
            ("nothing measured", Some(unmeasured), nothing),
            ("several cards", Some(live_call()), several),
            ("no call running", None, resource_sample()),
        ]
    }

    /// The panel is the one the user asked for by name.
    #[test]
    fn the_stats_panel_is_named_stats() {
        assert_eq!(STATS_TITLE, "Stats");
    }

    /// The panel shows the answer of a reply and never the reasoning the model
    /// wrote before it; while the model is still reasoning it says so in one
    /// dim line instead of painting half a thought as if it were the answer.
    #[test]
    fn the_reasoning_of_a_reply_is_not_painted_as_the_answer() {
        assert_eq!(
            shown_reply("<think>\nthe user greeted me\n</think>\n\nHello!"),
            ("Hello!", false)
        );
        assert_eq!(shown_reply("<think>still thinking"), ("", true));
        assert_eq!(shown_reply("just an answer"), ("just an answer", false));
        assert_eq!(shown_reply(""), ("", false));
    }

    /// Everything a session measured is on the screen at once: the stats take
    /// the height they need, and the smallest window the product opens gives
    /// the panel of the stats that height while the conversation and the log
    /// keep the heights they were built for.
    ///
    /// The tallest stats the product paints are the ones of a session that has
    /// every group, a call that is running and a machine that was measured.
    /// The other shapes the extras can take are measured too, so the smallest
    /// window holds whichever of them is on the screen.
    #[test]
    fn the_stats_of_a_full_session_are_shown_all_at_once() {
        let report = full_report();
        let spacing = crate::ui::app::WINDOW_ITEM_SPACING;
        let smallest = smallest_tab_width();
        let cap = stats_cap(smallest_tab_height(), spacing);
        for (name, live, sample) in stats_shapes() {
            let extras = StatsExtras {
                live: live.as_ref(),
                resources: Some(&sample),
                now: painted_at(),
            };
            for width in [smallest, smallest * 1.5, smallest * 2.0] {
                let stats = painted_stats(width, &report, extras);
                assert!(
                    stats <= cap + 0.5,
                    "the {name} stats take {stats} px at {width} px wide, but the smallest \
                     window lets the panel of the stats take {cap} px once the conversation \
                     and the log have the heights they need"
                );
            }
        }
    }

    /// The stats of a model this build refuses are no taller than the stats of
    /// a session it runs, and they fit the smallest window like the others.
    ///
    /// The reason the detector writes for a refused model is a paragraph. A
    /// paragraph in the facts pushed the log off the screen, which is what the
    /// user saw: the facts carry a short support line and the whole reason
    /// stays in the log line of the detection.
    #[test]
    fn the_stats_of_a_refused_model_are_no_taller_than_the_stats_of_a_session_that_runs() {
        let spacing = crate::ui::app::WINDOW_ITEM_SPACING;
        let cap = stats_cap(smallest_tab_height(), spacing);
        let smallest = smallest_tab_width();
        let sample = resource_sample();
        let extras = StatsExtras {
            live: None,
            resources: Some(&sample),
            now: painted_at(),
        };
        let ran = painted_stats(smallest, &full_report(), extras);
        for width in [smallest, smallest * 1.5, smallest * 2.0] {
            let refused = painted_stats(width, &refused_report(), extras);
            assert!(
                refused <= ran + 0.5,
                "the stats of a refused model take {refused} px at {width} px wide, more than \
                 the {ran} px of a session that runs"
            );
            assert!(
                refused <= cap + 0.5,
                "the stats of a refused model take {refused} px at {width} px wide, more than \
                 the {cap} px the smallest window lets the panel take"
            );
        }
    }

    /// The stats only scroll on a monitor that cannot give the window the
    /// height it asks for: there they take the height they are given and
    /// scroll, rather than push the conversation off the screen.
    #[test]
    fn the_stats_take_the_height_they_are_given_when_it_is_less_than_they_need() {
        let report = full_report();
        let width = smallest_tab_width();
        let live = live_call();
        let sample = resource_sample();
        let extras = StatsExtras {
            live: Some(&live),
            resources: Some(&sample),
            now: painted_at(),
        };
        let stats = painted_stats(width, &report, extras);
        for max_height in [60.0, 120.0, stats - 1.0] {
            let painted = painted_stats_in(width, max_height, Some(&report), extras);
            assert!(
                painted <= max_height + 0.5,
                "the stats painted {painted} px in a panel that may take {max_height} px"
            );
        }
        // And with the height the window gives them, they take what they need.
        let painted = painted_stats_in(width, stats + 10.0, Some(&report), extras);
        assert!(
            (painted - stats).abs() < 0.5,
            "the stats painted {painted} px where they need {stats} px"
        );
    }

    /// The tab really reserves the height of the stats: a panel that scrolled
    /// inside a cap would paint a shorter tab than the stats need.
    #[test]
    fn the_tab_reserves_the_whole_height_of_the_stats() {
        let report = full_report();
        let width = smallest_tab_width();
        let live = live_call();
        let sample = resource_sample();
        let extras = StatsExtras {
            live: Some(&live),
            resources: Some(&sample),
            now: painted_at(),
        };
        let stats = painted_stats(width, &report, extras);
        let size = egui::vec2(width, smallest_tab_height());
        let (content, panel) = painted_tab_with(size, Some(&report), extras);

        assert!(
            content.y + 0.5 >= stats + MIN_CHAT_HEIGHT + MIN_LOG_HEIGHT + ROW_GAP + PANEL_GAP,
            "the tab painted {} px and the stats alone need {stats} px",
            content.y
        );
        assert!(
            content.y <= panel.y + 0.5,
            "painted {} px high in a panel of {} px",
            content.y,
            panel.y
        );
    }

    /// The call that is running is the first thing the stats show, in a colour
    /// of its own, and the resources of the machine stand under it.
    #[test]
    fn the_live_numbers_are_painted_in_a_colour_of_their_own() {
        let report = full_report();
        let palette = crate::ui::theme::palette(crate::ui::theme::ThemeChoice::Dark);
        let live = live_call();
        let sample = resource_sample();
        let extras = StatsExtras {
            live: Some(&live),
            resources: Some(&sample),
            now: painted_at(),
        };

        let groups = stats_groups(&report, extras, &palette);

        assert_eq!(groups[0].0, LIVE_TITLE, "the call that is running comes first");
        assert_eq!(
            groups[0].2, palette.accent,
            "the title of the live numbers is the accent"
        );
        assert_eq!(
            groups[0].3, palette.accent,
            "the values of the live numbers are the accent"
        );
        let live_labels: Vec<&str> = groups[0].1.iter().map(|(label, _)| label.as_str()).collect();
        assert_eq!(
            live_labels,
            vec!["Prompt tokens", "Generated tokens", "Elapsed", "Tokens per second"],
            "the live numbers are the ones a reader watches while a call runs"
        );
        assert_eq!(
            groups[0].1[0].1, "24",
            "the prompt tokens the call counted are shown"
        );
        assert_eq!(groups[0].1[1].1, "12", "the tokens produced so far are shown");

        assert_eq!(groups[1].0, RESOURCES_TITLE);
        let kinds: Vec<&str> = groups[1].1.iter().map(|(label, _)| label.as_str()).collect();
        assert_eq!(
            kinds,
            vec!["GPU memory", "System memory", "Disk"],
            "every kind of resource is a row of its own"
        );

        // Every other group keeps the colours of the rest of the window, so the
        // live numbers are the only ones that stand out.
        for (title, _, title_colour, value_colour) in &groups[2..] {
            assert_eq!(*title_colour, palette.dim, "{title}");
            assert_eq!(*value_colour, palette.text, "{title}");
        }
    }

    /// A session with nothing running shows the machine and nothing live: a
    /// group that has nothing to say is not there.
    #[test]
    fn a_session_with_nothing_running_shows_no_live_group() {
        let report = full_report();
        let palette = crate::ui::theme::palette(crate::ui::theme::ThemeChoice::Dark);

        let groups = stats_groups(&report, StatsExtras::none(), &palette);

        assert_eq!(groups[0].0, RESOURCES_TITLE);
        for (_, value) in &groups[0].1 {
            assert_eq!(
                value, "not measured",
                "a machine that was not measured claims no number"
            );
        }
        assert!(
            !groups.iter().any(|(title, ..)| *title == LIVE_TITLE),
            "no call is running, so there are no live numbers"
        );
    }

    /// A machine that was measured shows what it uses, and a session that has
    /// run no call still shows it: the resources are there at all times.
    #[test]
    fn the_resources_are_shown_even_when_no_call_is_running() {
        let report = full_report();
        let palette = crate::ui::theme::palette(crate::ui::theme::ThemeChoice::Dark);
        let sample = resource_sample();
        let extras = StatsExtras {
            live: None,
            resources: Some(&sample),
            now: painted_at(),
        };

        let groups = stats_groups(&report, extras, &palette);

        assert_eq!(groups[0].0, RESOURCES_TITLE);
        assert_eq!(groups[0].1[0].1, "10.00 GiB of 12.00 GiB used");
        assert_eq!(groups[0].1[1].1, "24.00 GiB of 32.00 GiB used");
        assert_eq!(groups[0].1[2].1, "700.00 GiB of 1000.00 GiB used");
    }

    /// The button that saves what happened is at the far end of the title of
    /// the stats, and pressing it asks for the log to be saved.
    #[test]
    fn the_export_button_asks_for_the_log_to_be_saved() {
        let report = full_report();
        let palette = crate::ui::theme::palette(crate::ui::theme::ThemeChoice::Dark);
        let summary = summary();
        let width = smallest_tab_width();
        let ctx = egui::Context::default();
        crate::ui::theme::apply(&ctx, crate::ui::theme::ThemeChoice::Dark);
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(width * 2.0, 2000.0));

        // The stats are painted once to find where the panel really stands.
        let mut panel = egui::Rect::NOTHING;
        let _ = ctx.run(
            egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            },
            |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    ui.allocate_ui_with_layout(
                        egui::vec2(width, 1000.0),
                        egui::Layout::top_down(egui::Align::Min),
                        |ui| {
                            let _ = paint_stats(
                                ui,
                                &palette,
                                &summary,
                                Some(&report),
                                StatsExtras::none(),
                                1000.0,
                            );
                            panel = ui.min_rect();
                        },
                    );
                });
            },
        );

        // The button stands at the far end of the title row of the panel: the
        // press lands inside it, and inside nothing else.
        let press = egui::pos2(panel.max.x - 30.0, panel.min.y + 20.0);
        let mut action = None;
        let _ = ctx.run(
            egui::RawInput {
                screen_rect: Some(screen),
                events: vec![
                    egui::Event::PointerMoved(press),
                    egui::Event::PointerButton {
                        pos: press,
                        button: egui::PointerButton::Primary,
                        pressed: true,
                        modifiers: egui::Modifiers::default(),
                    },
                    egui::Event::PointerButton {
                        pos: press,
                        button: egui::PointerButton::Primary,
                        pressed: false,
                        modifiers: egui::Modifiers::default(),
                    },
                ],
                ..Default::default()
            },
            |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    ui.allocate_ui_with_layout(
                        egui::vec2(width, 1000.0),
                        egui::Layout::top_down(egui::Align::Min),
                        |ui| {
                            action = paint_stats(
                                ui,
                                &palette,
                                &summary,
                                Some(&report),
                                StatsExtras::none(),
                                1000.0,
                            );
                        },
                    );
                });
            },
        );

        assert_eq!(
            action,
            Some(Action::ExportLog),
            "pressing the button of the stats asks for the log to be saved"
        );
    }

    /// The words of the button are the ones the product shows.
    #[test]
    fn the_export_button_is_named_export_log() {
        assert_eq!(EXPORT_LABEL, "Export Log");
        assert_eq!(LIVE_TITLE, "Live");
        assert_eq!(RESOURCES_TITLE, "Resources");
    }

    /// The button that saves the log stays on the screen when the stats
    /// scroll: a panel too short for its facts scrolls under a title that does
    /// not move, so the button is always where the user left it.
    #[test]
    fn the_export_button_stays_on_the_screen_when_the_stats_scroll() {
        let report = full_report();
        let palette = crate::ui::theme::palette(crate::ui::theme::ThemeChoice::Dark);
        let summary = summary();
        let width = smallest_tab_width();
        let ctx = egui::Context::default();
        crate::ui::theme::apply(&ctx, crate::ui::theme::ThemeChoice::Dark);
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(width * 2.0, 2000.0));

        // A panel that may take 60 px: far less than the stats need, so the
        // facts scroll under the title.
        let cap = 60.0;
        let mut panel = egui::Rect::NOTHING;
        let _ = ctx.run(
            egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            },
            |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    ui.allocate_ui_with_layout(
                        egui::vec2(width, 1000.0),
                        egui::Layout::top_down(egui::Align::Min),
                        |ui| {
                            let _ = paint_stats(
                                ui,
                                &palette,
                                &summary,
                                Some(&report),
                                StatsExtras::none(),
                                cap,
                            );
                            panel = ui.min_rect();
                        },
                    );
                });
            },
        );

        let press = egui::pos2(panel.max.x - 30.0, panel.min.y + 20.0);
        let mut action = None;
        let _ = ctx.run(
            egui::RawInput {
                screen_rect: Some(screen),
                events: vec![
                    egui::Event::PointerMoved(press),
                    egui::Event::PointerButton {
                        pos: press,
                        button: egui::PointerButton::Primary,
                        pressed: true,
                        modifiers: egui::Modifiers::default(),
                    },
                    egui::Event::PointerButton {
                        pos: press,
                        button: egui::PointerButton::Primary,
                        pressed: false,
                        modifiers: egui::Modifiers::default(),
                    },
                ],
                ..Default::default()
            },
            |ctx| {
                egui::CentralPanel::default().show(ctx, |ui| {
                    ui.allocate_ui_with_layout(
                        egui::vec2(width, 1000.0),
                        egui::Layout::top_down(egui::Align::Min),
                        |ui| {
                            action = paint_stats(
                                ui,
                                &palette,
                                &summary,
                                Some(&report),
                                StatsExtras::none(),
                                cap,
                            );
                        },
                    );
                });
            },
        );

        assert_eq!(
            action,
            Some(Action::ExportLog),
            "the button is on the screen even when the facts under it scroll"
        );
    }

    /// The log keeps the height it needs: the stats are capped so that the
    /// conversation and the log both keep the heights they were built for, and
    /// the stats are the row that scrolls when the window cannot give more.
    #[test]
    fn the_log_keeps_the_height_it_needs() {
        let spacing = crate::ui::app::WINDOW_ITEM_SPACING;
        for available in [500.0, 700.0, smallest_tab_height()] {
            let cap = stats_cap(available, spacing);
            assert!(cap >= 0.0, "a cap is never negative: {cap}");
            let left = available - cap;
            let room = left - ROW_GAP;
            let (chat, log) = stacked_heights(room, PANEL_GAP + 3.0 * spacing);
            assert!(
                log >= MIN_LOG_HEIGHT - 0.01,
                "at {available} px the log is {log} px, under the {MIN_LOG_HEIGHT} px it needs"
            );
            assert!(
                chat >= MIN_CHAT_HEIGHT - 0.01,
                "at {available} px the conversation is {chat} px"
            );
        }
        // And at the smallest window the stats still get a panel worth having.
        assert!(
            stats_cap(smallest_tab_height(), spacing) >= 300.0,
            "the stats of the smallest window may take {} px",
            stats_cap(smallest_tab_height(), spacing)
        );
    }

    /// The log is the row that gives way: it is the one that scrolls, so it
    /// takes what is left once the conversation has the height it needs.
    #[test]
    fn the_log_is_the_row_that_gives_way() {
        for height in [0.0, 60.0, 120.0, 200.0, 290.0, 800.0] {
            for gap in [0.0, 8.0, 20.0] {
                let (chat, log) = stacked_heights(height, gap);
                let room = (height - gap).max(0.0);
                assert!(chat + log <= room + 0.01, "chat {chat}, log {log}");
                assert!(log >= -0.01, "the log never has a negative height: {log}");
                if room < MIN_CHAT_HEIGHT {
                    assert!(
                        (chat - room).abs() < 0.01,
                        "the conversation takes what there is: {chat} of {room}"
                    );
                } else {
                    assert!(
                        chat >= MIN_CHAT_HEIGHT - 0.01,
                        "the conversation keeps the height it needs: {chat}"
                    );
                }
            }
        }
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

    /// A pair of facts of a given width, for the packing of the rows.
    fn fact<'a>(label: &'a str, value: &'a str, label_width: f32, value_width: f32) -> Fact<'a> {
        Fact {
            label,
            value,
            label_width,
            value_width,
        }
    }

    #[test]
    fn every_pair_is_in_a_row_in_the_order_it_was_given() {
        // Nothing is dropped and nothing is reordered: the reader finds every
        // fact where the product put it.
        let facts: Vec<Fact<'_>> = (0..10)
            .map(|index| fact("label", "value", 40.0, 20.0 + index as f32 * 7.0))
            .collect();
        for available in [240.0, 400.0, 640.0, 1300.0] {
            let lines = fact_lines(&facts, available);
            let order: Vec<usize> = lines.iter().flatten().copied().collect();
            assert_eq!(order, (0..10).collect::<Vec<_>>(), "at {available} px");
        }
    }

    #[test]
    fn short_facts_share_a_row_so_the_panel_is_as_short_as_the_facts_allow() {
        // Three pairs of 100 px and a gap of 28 px: two pairs fit in 240 px and
        // the third starts a row of its own; in 400 px all three share a row.
        let facts = vec![
            fact("a", "1", 40.0, 48.0),
            fact("b", "2", 40.0, 48.0),
            fact("c", "3", 40.0, 48.0),
        ];
        assert_eq!(fact_lines(&facts, 240.0), vec![vec![0, 1], vec![2]]);
        assert_eq!(fact_lines(&facts, 400.0), vec![vec![0, 1, 2]]);
        // A group of nothing has no row at all.
        assert!(fact_lines(&[], 400.0).is_empty());
    }

    #[test]
    fn a_pair_that_is_wider_than_the_panel_takes_a_row_of_its_own() {
        // The middle pair needs 452 px in a panel of 300 px: it is painted
        // alone and wraps there, and the pairs around it are not pushed out of
        // the panel.
        let facts = vec![
            fact("a", "1", 40.0, 40.0),
            fact("b", "2", 40.0, 400.0),
            fact("c", "3", 40.0, 40.0),
        ];
        assert_eq!(
            fact_lines(&facts, 300.0),
            vec![vec![0], vec![1], vec![2]]
        );
    }

    #[test]
    fn no_row_of_pairs_is_wider_than_the_panel_it_is_in() {
        // A row that reached past the panel would push the border of the stats
        // out of the window. A row of one pair may be wider than the panel —
        // that pair wraps — and every other row fits.
        let facts: Vec<Fact<'_>> = (0..12)
            .map(|index| fact("label", "value", 60.0, 30.0 + 25.0 * index as f32))
            .collect();
        for available in [240.0, 400.0, 640.0, 860.0, 1300.0] {
            for line in fact_lines(&facts, available) {
                let width = line.iter().map(|index| facts[*index].width()).sum::<f32>()
                    + FACT_PAIR_GAP * (line.len() as f32 - 1.0);
                if line.len() > 1 {
                    assert!(
                        width <= available + 0.01,
                        "a row of {} pairs takes {width} px in a panel of {available} px",
                        line.len()
                    );
                }
            }
        }
    }

    #[test]
    fn a_value_takes_the_width_it_needs_and_never_more_than_the_panel() {
        // The value is never wider than the text it holds, and never narrower
        // than the text unless the panel forces it down to its smallest width.
        for available in [240.0, 400.0, 1300.0] {
            for label in [0.0, 60.0, 120.0] {
                for natural in [0.0, 40.0, 200.0, 4000.0] {
                    let value = fact_value_width(available, label, natural);
                    assert!(
                        value <= natural + 0.01,
                        "value {value} is wider than the {natural} px it needs"
                    );
                    assert!(
                        value >= natural.min(FACT_VALUE_MIN) - 0.01,
                        "value {value} is under the {natural} px it needs"
                    );
                }
            }
        }
        // And in a panel the window can give, the pair it belongs to fits.
        for available in [240.0, 400.0, 640.0, 1300.0] {
            let label = fact_label_width(available, 4000.0);
            let value = fact_value_width(available, label, 4000.0);
            assert!(
                label + FACT_LABEL_GAP + value <= available + 0.01,
                "a pair of {} px in a panel of {available} px",
                label + FACT_LABEL_GAP + value
            );
        }
    }

    #[test]
    fn a_label_that_is_wider_than_the_panel_wraps_instead_of_pushing_the_value_out() {
        let available = 240.0;
        let label = fact_label_width(available, 4000.0);
        assert_eq!(label, available - FACT_LABEL_GAP - FACT_VALUE_MIN);
        assert_eq!(fact_value_width(available, label, 4000.0), FACT_VALUE_MIN);
    }

    #[test]
    fn a_label_that_fits_takes_the_width_it_needs() {
        assert_eq!(fact_label_width(400.0, 100.0), 100.0);
        assert_eq!(fact_value_width(400.0, 100.0, 40.0), 40.0);
        // A value that needs more than the panel has takes what there is.
        assert_eq!(
            fact_value_width(400.0, 100.0, 4000.0),
            400.0 - 100.0 - FACT_LABEL_GAP
        );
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
    fn a_wheel_over_the_log_moves_it_by_whole_rows_and_stops_following() {
        // The user turned the wheel up over the log: the log moves up by whole
        // rows, it stops following, and no row is cut at either end.
        let (before, after, log) = wheeled_log(
            60,
            "a row of the log",
            egui::vec2(900.0, 300.0),
            LogScroll::default(),
            true,
            51.0,
        );
        assert!(!log.follow, "the log still follows after the user scrolled away");
        let steps = (51.0 / before.row_height).round() as usize;
        assert!(steps >= 1, "a wheel of 51 points moves no row of {} px", before.row_height);
        let first = before.rows[0].0;
        assert_eq!(
            after.rows.first().map(|(index, _)| *index),
            Some(first - steps),
            "the log moved {} rows instead of {steps}",
            first as i64 - after.rows[0].0 as i64
        );
        for (index, rect) in &after.rows {
            assert!(rect.min.y >= after.area.min.y - 0.01, "row {index} starts above the log");
            assert!(
                rect.max.y <= after.area.max.y + 0.01,
                "row {index} is cut by the bottom of the log"
            );
        }
    }

    #[test]
    fn a_wheel_outside_the_log_leaves_the_log_alone() {
        // The wheel belongs to the panel the pointer is over: a wheel turned
        // over the conversation must not move the log under it.
        let (before, after, log) = wheeled_log(
            60,
            "a row of the log",
            egui::vec2(900.0, 300.0),
            LogScroll::default(),
            false,
            51.0,
        );
        assert!(log.follow, "the log stopped following without a wheel over it");
        assert_eq!(after.rows[0].0, before.rows[0].0);
    }

    #[test]
    fn a_reference_with_no_file_is_shown_as_it_is() {
        assert_eq!(short_label("owner/name"), "owner/name");
        assert_eq!(short_label("   "), "trace");
    }

    /// Paints the log of a trace of `rows` rows twice: once as it stands, and
    /// once after the wheel turned by `delta` points with the pointer over the
    /// log — or over the panel above it, when `over` is false.
    ///
    /// The wheel is a real event of the input of egui, so this exercises the
    /// path a user takes: the pointer, the wheel, the rows that move and the
    /// state the log is left in.
    fn wheeled_log(
        rows: usize,
        text: &str,
        size: egui::Vec2,
        log: LogScroll,
        over: bool,
        delta: f32,
    ) -> (LogPainted, LogPainted, LogScroll) {
        let ctx = egui::Context::default();
        crate::ui::theme::apply(&ctx, crate::ui::theme::ThemeChoice::Dark);
        let palette = crate::ui::theme::palette(crate::ui::theme::ThemeChoice::Dark);
        let detail = TraceDetail {
            header: Vec::new(),
            timeline: (0..rows)
                .map(|seq| TimelineRow {
                    seq: seq as u64,
                    at: std::time::SystemTime::UNIX_EPOCH,
                    time: "17:26:08".to_string(),
                    level: trace::Level::Info,
                    text: text.to_string(),
                })
                .collect(),
            calls: Vec::new(),
            errors: Vec::new(),
        };
        let mut log = log;
        let mut action: Option<super::Action> = None;
        let mut painted: Option<LogPainted> = None;
        let raw = |events: Vec<egui::Event>| egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(size.x * 2.0, size.y * 2.0),
            )),
            events,
            ..Default::default()
        };
        let frame = |ctx: &egui::Context,
                         out: &mut Option<LogPainted>,
                         log: &mut LogScroll,
                         action: &mut Option<super::Action>| {
            egui::CentralPanel::default().show(ctx, |ui| {
                ui.allocate_ui_with_layout(
                    size,
                    egui::Layout::top_down(egui::Align::Min),
                    |ui| {
                        *out = Some(paint_log(ui, &palette, &detail, log, action));
                    },
                );
            });
        };

        let _ = ctx.run(raw(Vec::new()), |ctx| {
            frame(ctx, &mut painted, &mut log, &mut action)
        });
        let before = painted.take().expect("the log was painted");

        let target = if over {
            before.area.center()
        } else {
            egui::pos2(before.area.center().x, before.area.min.y - 40.0)
        };
        let _ = ctx.run(
            raw(vec![
                egui::Event::PointerMoved(target),
                egui::Event::MouseWheel {
                    unit: egui::MouseWheelUnit::Point,
                    delta: egui::vec2(0.0, delta),
                    modifiers: egui::Modifiers::default(),
                },
            ]),
            |ctx| frame(ctx, &mut painted, &mut log, &mut action),
        );
        // A notched wheel is spread over many frames by egui, so the frames
        // that carry the rest of it are painted as well: the log must end up
        // where the whole wheel puts it.
        for _ in 0..200 {
            let _ = ctx.run(raw(Vec::new()), |ctx| {
                frame(ctx, &mut painted, &mut log, &mut action)
            });
        }
        let after = painted.take().expect("the log was painted again");
        (before, after, log)
    }

    #[test]
    fn the_log_shows_whole_rows_and_never_part_of_one() {
        // The log is a terminal: a row is shown whole or not at all. Nothing
        // may start above the top of the log, nothing may end under its
        // bottom, no row may start in the middle of the row before it, and
        // every row must be whole rows of text — the last line of a wrapped
        // row is never cut off.
        let long = "a line of the log that is long enough to wrap in a narrow panel ".repeat(4);
        for size in [
            egui::vec2(900.0, 300.0),
            egui::vec2(900.0, MIN_LOG_HEIGHT),
            egui::vec2(400.0, 400.0),
            egui::vec2(400.0, 120.0),
        ] {
            for text in ["a row of the log", long.as_str()] {
                let painted = painted_log(60, text, size, LogScroll::default());
                let mut top = painted.area.min.y;
                for (index, rect) in &painted.rows {
                    assert!(
                        rect.min.y >= painted.area.min.y - 0.01,
                        "row {index} starts above the log at {size:?}"
                    );
                    assert!(
                        rect.max.y <= painted.area.max.y + 0.01,
                        "row {index} is cut by the bottom of the log: {} > {} at {size:?}",
                        rect.max.y,
                        painted.area.max.y
                    );
                    assert!(
                        (rect.min.y - top).abs() < 0.01,
                        "row {index} does not start where the row before it ends at {size:?}"
                    );
                    let rows = rect.height() / painted.row_height;
                    assert!(
                        (rows - rows.round()).abs() < 1e-3,
                        "row {index} is {} px, which is not whole rows of {} px",
                        rect.height(),
                        painted.row_height
                    );
                    top = rect.max.y;
                }
            }
        }
    }

    #[test]
    fn the_log_shows_the_newest_row_while_it_follows() {
        // While the log follows, the newest row is on the screen: a terminal
        // that leaves the last line off the bottom is not a terminal.
        let painted = painted_log(60, "a row of the log", egui::vec2(900.0, 300.0), LogScroll::default());
        assert!(!painted.rows.is_empty(), "the log shows no row at all");
        assert_eq!(
            painted.rows.last().map(|(index, _)| *index),
            Some(59),
            "the newest row is not on the screen"
        );
    }

    #[test]
    fn a_log_that_does_not_follow_stays_on_the_row_it_was_left_on() {
        // A user that scrolled away is never fought with: the log keeps the
        // row it was left on and does not jump to the newest one.
        let log = LogScroll {
            follow: false,
            first: 12,
            owed: 0.0,
        };
        let painted = painted_log(60, "a row of the log", egui::vec2(900.0, 300.0), log);
        assert_eq!(painted.rows.first().map(|(index, _)| *index), Some(12));
        assert_ne!(painted.rows.last().map(|(index, _)| *index), Some(59));
    }

    #[test]
    fn a_log_of_no_rows_paints_no_row() {
        let painted = painted_log(0, "a row", egui::vec2(900.0, 300.0), LogScroll::default());
        assert!(painted.rows.is_empty());
    }

    #[test]
    fn the_smallest_log_still_shows_several_whole_rows() {
        // The panel of the log carries its title and its margins; what is left
        // is the room for rows. The smallest log the window gives a trace must
        // still be a terminal a person can read, and not a slit that shows one
        // line and a half.
        let painted = painted_log(
            60,
            "a row of the log",
            egui::vec2(900.0, MIN_LOG_HEIGHT),
            LogScroll::default(),
        );
        assert!(
            painted.rows.len() >= 6,
            "the smallest log shows {} rows",
            painted.rows.len()
        );
    }

    #[test]
    fn a_row_that_does_not_fit_whole_is_left_out_rather_than_cut() {
        let area = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(200.0, 50.0));
        // Rows of 10 px in 50 px: five fit whole, and the sixth would end past
        // the bottom, so it is left out.
        let rows = log_rows(area, 0, 8, |_| 10.0);
        assert_eq!(rows.len(), 5);
        assert_eq!(rows[0].0, 0);
        assert_eq!(rows[4].0, 4);
        assert!((rows[4].1.max.y - area.max.y).abs() < 0.01);
        // A row that needs more than the whole height is left out: the log
        // shows nothing rather than half a row.
        assert!(log_rows(area, 0, 8, |_| 60.0).is_empty());
        // From a first row further down, the rows after it are the ones that
        // fit, and nothing before it is painted.
        let later = log_rows(area, 6, 8, |_| 10.0);
        assert_eq!(
            later.iter().map(|(index, _)| *index).collect::<Vec<_>>(),
            vec![6, 7]
        );
        // A first row at or past the end of the log paints nothing.
        assert!(log_rows(area, 8, 8, |_| 10.0).is_empty());
        assert!(log_rows(area, 99, 8, |_| 10.0).is_empty());
        // A height that is not a number is not painted either.
        assert!(log_rows(area, 0, 8, |_| f32::NAN).is_empty());
    }

    #[test]
    fn a_following_log_shows_the_newest_rows_that_fit_whole() {
        // Rows of 10 px in a room of 50 px: the last five fit whole, so the
        // first row the log shows is row 3 of 8.
        assert_eq!(tail_first(8, 50.0, |_| 10.0), 3);
        // The newest row is on the screen whenever it fits at all.
        assert_eq!(tail_first(1, 50.0, |_| 10.0), 0);
        // A row that needs more than the room is not shown at all, and the log
        // stays on the newest row rather than on part of an older one.
        assert_eq!(tail_first(8, 50.0, |_| 60.0), 7);
        // A room of nothing shows nothing, and an empty log has no first row.
        assert_eq!(tail_first(8, 0.0, |_| 10.0), 7);
        assert_eq!(tail_first(0, 50.0, |_| 10.0), 0);
    }

    #[test]
    fn the_wheel_moves_the_log_by_whole_rows_and_never_off_either_end() {
        // A positive delta is the content moving down, which is the user
        // scrolling up: the log shows earlier rows, and it moves by whole
        // rows — two rows of 17 px for a wheel that turned 34 px.
        assert_eq!(scrolled_first(10, 34.0, 17.0, 40, 0.0), (8, 0.0));
        assert_eq!(scrolled_first(10, -34.0, 17.0, 40, 0.0), (12, 0.0));
        // A wheel that turned less than half a row moves nothing yet, and the
        // part of a row it turned is owed rather than lost.
        assert_eq!(scrolled_first(10, 4.0, 17.0, 40, 0.0), (10, 4.0));
        assert_eq!(scrolled_first(10, 4.0, 17.0, 40, 4.0), (10, 8.0));
        // Eight points owed and four more is over half a row: one row moves
        // and five points are owed back.
        assert_eq!(scrolled_first(10, 4.0, 17.0, 40, 8.0), (9, -5.0));
        // The log never shows a row before its first one and never a row past
        // the one that follows the newest line, and nothing is owed at either
        // end: a wheel that cannot move the log must not save up a debt.
        assert_eq!(scrolled_first(2, 340.0, 17.0, 40, 0.0), (0, 0.0));
        assert_eq!(scrolled_first(38, -340.0, 17.0, 40, 0.0), (40, 0.0));
        assert_eq!(scrolled_first(10, 1.0e9, 17.0, 40, 0.0), (0, 0.0));
        assert_eq!(scrolled_first(10, -1.0e9, 17.0, 40, 0.0), (40, 0.0));
        // A delta that is not a number, or a row of no height, leaves the log
        // where it was instead of dividing by nothing, and owes nothing.
        assert_eq!(scrolled_first(10, f32::NAN, 17.0, 40, 0.0), (10, 0.0));
        assert_eq!(scrolled_first(10, f32::INFINITY, 17.0, 40, 0.0), (10, 0.0));
        assert_eq!(scrolled_first(10, 34.0, 0.0, 40, 0.0), (10, 0.0));
        assert_eq!(scrolled_first(10, 34.0, f32::NAN, 40, 0.0), (10, 0.0));
        assert_eq!(scrolled_first(10, 34.0, 17.0, 40, f32::NAN), (10, 0.0));
        // A first row past the newest is brought back to it.
        assert_eq!(scrolled_first(99, 0.0, 17.0, 40, 0.0), (40, 0.0));
    }

    #[test]
    fn a_wheel_spread_over_frames_still_moves_the_log_by_all_it_turned() {
        // A notched wheel is spread over many frames, and one frame may carry
        // less than half a row. What is owed is kept, so the log moves by the
        // whole of the wheel and never by part of a row.
        let mut first = 40usize;
        let mut owed = 0.0f32;
        for _ in 0..20 {
            let (moved, rest) = scrolled_first(first, 2.55, 17.0, 40, owed);
            first = moved;
            owed = rest;
        }
        // Twenty frames of 2.55 points is 51 points: three rows of 17 px.
        assert_eq!(first, 37);
    }
}
