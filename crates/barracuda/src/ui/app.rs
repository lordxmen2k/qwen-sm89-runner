//! The eframe application: one window, one tab per trace.
//!
//! The application never touches the model, the engine or the card. A load
//! and a call are commands to the runtime, and the result of both arrives as
//! trace events, so the interface thread is never blocked by a load or by a
//! call.
//!
//! Every load has a trace of its own, and every trace has a tab of its own:
//! no trace shares a tab with another. Two tabs are not traces: the tab of
//! the endpoints of the product, and the tab of the client that talks to that
//! endpoint the way any other client would.
//!
//! The window has three parts: a top bar that names the product, the model
//! that is ready, the state of the session and the URL of the endpoint; a
//! narrow sidebar that lists the traces; and the area of the tabs.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use eframe::egui;
use model::OsReserve;
use trace::{Event, TraceId};

use crate::branding;
use crate::chat;
use crate::choices::{self, Choice, Facts};
use crate::dialog;
use crate::endpoint_client;
use crate::hardware::Hardware;
use crate::library::{self, Entry};
use crate::persist::{Settings, WindowGeometry};
use crate::recovery::{Retries, Supervisor, Tick};
use crate::resources::{ResourceSample, ResourceWatcher};
use crate::runtime::{
    CallDefaults, CallEvent, CallParams, Closed, LoadOptions, Runtime, RuntimeError, SessionReport,
    StopReason,
};
use crate::server::{self, Server};
use crate::tuning::BackendChoice;
use crate::ui::about;
use crate::ui::run_tab::{self, RunView};
use crate::ui::theme::{self, ThemeChoice};
use crate::ui::trace_tab::{self, Action};
use crate::ui::view_model::{self, LiveCall, TraceDetail, TraceState, TraceSummary};

/// How often the machine is measured for the resources of the stats panel.
///
/// A probe starts a process and opens a CUDA context, so it is never done per
/// frame: twice a second is often enough to watch a model run.
const RESOURCE_INTERVAL: Duration = Duration::from_millis(500);

/// How often the interface looks for work while a load or a call is running.
const BUSY_POLL: Duration = Duration::from_millis(100);

/// How often the interface looks for work while nothing is running.
///
/// A frame every second costs next to nothing and it means the window can
/// never be further behind its own endpoint than that.
const IDLE_POLL: Duration = Duration::from_millis(1000);

/// How many tokens a call of the window may produce.
///
/// The window asks for a budget that fits: the context of the session cuts the
/// reply down when the conversation outgrows it, instead of refusing the turn.
/// A reply that is cut says so, so a short reply is never read as a whole one.
const WINDOW_MAX_TOKENS: usize = 512;

/// The temperatures the dropdown offers. Zero is greedy.
pub(crate) const TEMPERATURE_CHOICES: &[&str] = &["0", "0.2", "0.5", "0.7", "0.9", "1"];

/// The shares of the distribution the dropdown offers for the top-p.
pub(crate) const TOP_P_CHOICES: &[&str] = &["1", "0.95", "0.9", "0.8", "0.7"];

/// The devices a load may be asked to run on. The first is the choice of the
/// tuner, which is the default.
pub(crate) const DEVICE_CHOICES: &[&str] = &["auto", "gpu", "cpu"];

/// The word of the context field that leaves the choice to the tuner.
pub(crate) const DEFAULT_CONTEXT_TEXT: &str = "auto";

/// The text of the temperature field when nothing was asked for: greedy.
pub(crate) const DEFAULT_TEMPERATURE_TEXT: &str = "0";

/// The text of the top-p field when nothing was asked for: the whole
/// distribution.
pub(crate) const DEFAULT_TOP_P_TEXT: &str = "1";

/// The text of the device field when nothing was asked for: the tuner
/// chooses.
pub(crate) const DEFAULT_DEVICE_TEXT: &str = "auto";

/// The parameters of a call the window starts.
///
/// The budget is the one the session was asked for before it was loaded, and
/// the budget of the window when the session was asked for none. The sampling
/// is left to the session, so a session that was asked for a temperature runs
/// its calls of the window at that temperature. The window of the session
/// bounds the budget: a call is never refused for a value, and the runtime
/// says what it really produced.
fn window_params(session_max_tokens: Option<usize>) -> CallParams {
    CallParams {
        max_tokens: Some(session_max_tokens.unwrap_or(WINDOW_MAX_TOKENS)),
        ..CallParams::default()
    }
}

/// The context window a field asks for.
///
/// `auto` and an empty field are the choice of the tuner, which is the
/// default: a field that was emptied is not a mistake. A text that is not a
/// whole number of tokens is not a value either: the tuner chooses, and the
/// note says so. Nothing a field holds ever stops a load.
fn parse_context(text: &str) -> (Option<usize>, Option<String>) {
    let text = text.trim();
    if text.is_empty() || text.eq_ignore_ascii_case(DEFAULT_CONTEXT_TEXT) {
        return (None, None);
    }
    match text.parse::<usize>() {
        Ok(context) => (Some(context), None),
        Err(_) => (
            None,
            Some(format!(
                "the context window {text:?} is not a whole number of tokens, and not \"auto\": \
                 the tuner chooses the window"
            )),
        ),
    }
}

/// The tokens a call may produce that a field asks for.
///
/// The number is a count of tokens, and -1 is the one budget that is not a
/// count: no cap but the context window. An empty field is the budget the
/// product asks for when nothing was asked for. A text that is not a count is
/// not a value: the budget of the product is used, and the note says so.
fn parse_max_tokens(text: &str) -> (Option<usize>, Option<String>) {
    let text = text.trim();
    if text.is_empty() {
        return (Some(choices::DEFAULT_BUDGET as usize), None);
    }
    match text.parse::<i64>() {
        Ok(number) => match crate::runtime::budget_from_number(number) {
            Some(budget) => (Some(budget), None),
            None => (
                Some(crate::runtime::UNTIL_CONTEXT_FULL),
                Some(format!(
                    "the number of tokens {text:?} is not a count of tokens, and -1 is the only \
                     budget that is not a count: a call produces what the context window has \
                     left after its prompt"
                )),
            ),
        },
        Err(_) => (
            Some(choices::DEFAULT_BUDGET as usize),
            Some(format!(
                "the number of tokens {text:?} is not a whole number of tokens: the budget of \
                 the product is used"
            )),
        ),
    }
}

/// The temperature a field asks for. An empty field is greedy, and a text that
/// is not a number is greedy too, with a note that says so.
fn parse_temperature(text: &str) -> (Option<f32>, Option<String>) {
    let text = text.trim();
    if text.is_empty() {
        return (Some(0.0), None);
    }
    match text.parse::<f32>() {
        Ok(temperature) => (Some(temperature), None),
        Err(_) => (
            Some(0.0),
            Some(format!(
                "the temperature {text:?} is not a number: 0 is used, which is greedy"
            )),
        ),
    }
}

/// The top-p a field asks for. An empty field is the whole distribution, and a
/// text that is not a number is the whole distribution too, with a note.
fn parse_top_p(text: &str) -> (Option<f32>, Option<String>) {
    let text = text.trim();
    if text.is_empty() {
        return (Some(1.0), None);
    }
    match text.parse::<f32>() {
        Ok(top_p) => (Some(top_p), None),
        Err(_) => (
            Some(1.0),
            Some(format!(
                "the top-p {text:?} is not a number: the whole distribution is used"
            )),
        ),
    }
}

/// The device a field asks for. `auto` and an empty field are the choice of
/// the tuner, and a text that names no device is left to the tuner as well,
/// with a note that says so.
fn parse_device(text: &str) -> (Option<BackendChoice>, Option<String>) {
    let text = text.trim();
    if text.is_empty() || text.eq_ignore_ascii_case(DEFAULT_DEVICE_TEXT) {
        return (None, None);
    }
    match text.to_ascii_lowercase().as_str() {
        "gpu" => (Some(BackendChoice::Cuda), None),
        "cpu" => (Some(BackendChoice::CpuRef), None),
        other => (
            None,
            Some(format!(
                "the device {other:?} is not a device; the devices are auto, gpu and cpu: the \
                 tuner chooses"
            )),
        ),
    }
}

/// What a field asks for, or what was kept for it.
///
/// A field whose text is not a value keeps what was kept for it: a text that
/// cannot be read is not written over a value that can. A field that is a
/// value is kept as the value it holds.
fn kept_or<T>(read: (Option<T>, Option<String>), kept: Option<T>) -> Option<T> {
    if read.1.is_some() {
        kept
    } else {
        read.0
    }
}

/// A number as a field shows it: what was typed, without trailing zeros.
fn format_number(value: f32) -> String {
    let text = format!("{value:.4}");
    let text = text.trim_end_matches('0').trim_end_matches('.');
    if text.is_empty() || text == "-0" {
        "0".to_string()
    } else {
        text.to_string()
    }
}

/// The width of the sidebar.
pub(crate) const SIDEBAR_WIDTH: f32 = 240.0;

/// The room the button that deletes a session takes in its row.
///
/// The label of a row is given what is left of the row, so a long name wraps
/// beside the button instead of pushing it out of the panel.
const DELETE_WIDTH: f32 = 72.0;

/// The width of the field of a value of the section of a load.
const LOAD_FIELD_WIDTH: f32 = 84.0;

/// The width of the dropdown beside the field of a value.
const LOAD_DROPDOWN_WIDTH: f32 = 24.0;

/// One row of the section of a load: the name of a value, the field it is
/// typed in, and the dropdown of the values that are common.
///
/// The field is always there, so a value that is not on the list can be typed;
/// the dropdown writes one of the common values into the field. The row says
/// whether a value was picked and whether the field is being typed in, so the
/// caller can tell a value that was chosen from one that is still being typed.
fn choice_row(
    ui: &mut egui::Ui,
    id: &str,
    label: &str,
    text: &mut String,
    choices: &[&str],
    palette: theme::Palette,
) -> RowState {
    let mut state = RowState::default();
    ui.label(egui::RichText::new(label).color(palette.dim));
    ui.horizontal(|ui| {
        let response = ui.add(egui::TextEdit::singleline(text).desired_width(LOAD_FIELD_WIDTH));
        state.editing = response.has_focus();
        egui::ComboBox::from_id_salt(id)
            .width(LOAD_DROPDOWN_WIDTH)
            .selected_text("")
            .show_ui(ui, |ui| {
                for choice in choices {
                    if ui
                        .selectable_label(text.trim().eq_ignore_ascii_case(choice), *choice)
                        .clicked()
                    {
                        *text = (*choice).to_string();
                        state.picked = true;
                    }
                }
            });
    });
    ui.end_row();
    state
}

/// What a row of the section did this frame.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct RowState {
    /// A value was picked from the dropdown.
    picked: bool,
    /// The field is being typed in, so its text is not a value yet.
    editing: bool,
}

/// The height of one entry of a ladder: a label and the note beside it.
const LADDER_ROW_HEIGHT: f32 = 32.0;

/// The height a ladder popup needs to show every entry at once.
///
/// A popup that is cut off hides its last entries behind a scroll, and the
/// last entry of the budget ladder is the one that has no cap but the window.
fn ladder_height(entries: usize) -> f32 {
    entries as f32 * LADDER_ROW_HEIGHT + 24.0
}

/// One row of the section whose dropdown is a ladder: every entry carries a
/// label, the value it writes, and what is known about it.
///
/// An entry that cannot be picked is shown with the reason beside it, so a
/// value that is not offered is never a mystery. An entry that writes nothing
/// -- the one that says a value can be typed -- leaves the field as it is.
fn ladder_row(
    ui: &mut egui::Ui,
    id: &str,
    label: &str,
    text: &mut String,
    choices: &[Choice],
    palette: theme::Palette,
) -> RowState {
    let mut state = RowState::default();
    ui.label(egui::RichText::new(label).color(palette.dim));
    ui.horizontal(|ui| {
        let response = ui.add(egui::TextEdit::singleline(text).desired_width(LOAD_FIELD_WIDTH));
        state.editing = response.has_focus();
        egui::ComboBox::from_id_salt(id)
            .width(LOAD_DROPDOWN_WIDTH)
            .height(ladder_height(choices.len()))
            .selected_text("")
            .show_ui(ui, |ui| {
                for choice in choices {
                    let selected = choice
                        .value
                        .as_deref()
                        .is_some_and(|value| text.trim() == value);
                    ui.horizontal(|ui| {
                        let picked = ui.selectable_label(selected, choice.label.as_str());
                        if let Some(note) = &choice.note {
                            ui.label(egui::RichText::new(note).color(palette.dim).small());
                        }
                        if picked.clicked() {
                            if let Some(value) = &choice.value {
                                *text = value.clone();
                                state.picked = true;
                            }
                        }
                    });
                }
            });
    });
    ui.end_row();
    state
}

/// The smallest width of the field a model reference is typed in.
const MIN_MODEL_FIELD_WIDTH: f32 = 160.0;

/// The width of the dropdown of the models.
///
/// The dropdown shows the name of a model, which is shorter than the reference
/// a load is made with, so it is narrower than the field beside it.
const MODEL_DROPDOWN_WIDTH: f32 = 260.0;

/// What the field beside Download shows while it is empty.
///
/// The shapes are the ones the resolver reads: a file of a Hugging Face
/// repository, a repository, or a link to a file.
const DOWNLOAD_HINT: &str = "owner/name:file.gguf or a Hugging Face link";

/// The height of one row of the dropdown of the models.
const LIBRARY_ROW_HEIGHT: f32 = 30.0;

/// The choices of the dropdown of the recovery.
///
/// The numbers are the ones an unattended run asks for: a few tries, and no
/// cap for a run nobody watches.
const RECOVER_CHOICES: [Retries; 6] = [
    Retries::Off,
    Retries::Times(1),
    Retries::Times(2),
    Retries::Times(3),
    Retries::Times(5),
    Retries::Always,
];

/// The width of the dropdown of the recovery.
const RECOVER_WIDTH: f32 = 150.0;

/// The width the window of the options wraps its text at.
///
/// The window is not resizable: a sentence that is not wrapped would make it
/// as wide as the sentence is long.
const OPTIONS_WIDTH: f32 = 340.0;

/// What the dropdown of the recovery shows.
fn recover_label(retries: Retries) -> String {
    format!("Recover: {}", retries.describe())
}

/// How many rows of the dropdown of the models are shown before it scrolls.
///
/// Every model of an ordinary folder is shown at once. A folder of hundreds of
/// models is not an ordinary folder, and there the popup scrolls instead of
/// growing taller than the screen.
const LIBRARY_ROWS_SHOWN: usize = 30;

/// The height the popup of the models needs to show its rows at once.
///
/// A popup that is cut off hides its last rows behind a scroll, and the row
/// that is hidden may be the model the user is looking for.
fn library_height(entries: usize) -> f32 {
    entries.clamp(1, LIBRARY_ROWS_SHOWN) as f32 * LIBRARY_ROW_HEIGHT + 32.0
}

/// The width of the field a model reference is typed in.
///
/// A reference is long — a repository, a file name and a quantisation — so the
/// field is twice the width egui gives a single-line field, and never wider
/// than the row it sits in.
pub fn model_field_width(available: f32, default_width: f32) -> f32 {
    let wanted = default_width * 2.0;
    let room = available.max(0.0);
    wanted.min(room).max(MIN_MODEL_FIELD_WIDTH.min(room))
}

/// What the dropdown of the models shows.
///
/// A model that is picked shows its name. A reference that is not in the list
/// shows as it is, so the dropdown never says "choose a model" while the model
/// a load is made with is a reference the list does not hold.
fn dropdown_label(library: &[Entry], typed: &str) -> String {
    let typed = typed.trim();
    library
        .iter()
        .find(|entry| entry.reference == typed)
        .map(|entry| entry.label.clone())
        .unwrap_or_else(|| {
            if typed.is_empty() {
                "choose a model".to_string()
            } else {
                typed.to_string()
            }
        })
}

/// The dropdown of the models: the reference it picked, and its button.
///
/// The button is [`MODEL_DROPDOWN_WIDTH`] wide whatever the name of the model
/// is. The width a combo box is given is a *minimum* in egui — a name longer
/// than it grows the button — and a button that grows pushes the buttons that
/// follow it out of the window. So the name is cut to what the button holds:
/// the whole name is in the list, and under the pointer.
fn model_dropdown(
    ui: &mut egui::Ui,
    palette: &theme::Palette,
    library: &[Entry],
    current: &str,
) -> (Option<String>, egui::Response) {
    let shown = dropdown_label(library, current);
    ui.allocate_ui_with_layout(
        egui::vec2(MODEL_DROPDOWN_WIDTH, ui.spacing().interact_size.y),
        egui::Layout::left_to_right(egui::Align::Center),
        |ui| {
            let mut picked: Option<String> = None;
            let response = egui::ComboBox::from_id_salt("model")
                .width(MODEL_DROPDOWN_WIDTH)
                .truncate()
                .height(library_height(library.len()))
                .selected_text(shown.clone())
                .show_ui(ui, |ui| {
                    if library.is_empty() {
                        ui.label(
                            egui::RichText::new("no model is in the list yet").color(palette.dim),
                        );
                    }
                    for entry in library {
                        let text = if entry.on_disk {
                            entry.label.clone()
                        } else {
                            format!("{} (not on this machine)", entry.label)
                        };
                        if ui
                            .selectable_label(entry.reference == current, text)
                            .clicked()
                        {
                            picked = Some(entry.reference.clone());
                        }
                    }
                })
                .response;
            (picked, response.on_hover_text(shown))
        },
    )
    .inner
}

/// What the header of the model a reference names says about the two
/// dropdowns, when the model is on this machine.
///
/// Nothing is downloaded and no weight is read: a reference that names a file
/// that is not here has no facts, and the dropdowns then say that the context
/// of the model is not known yet. The folder is the one the models are kept
/// in, so a reference that names a repository file is looked for where the
/// user keeps the models.
fn model_facts(spec: &str, models_dir: &Path) -> Option<Facts> {
    let path = crate::download::destination_for(
        spec,
        crate::download::DestinationPolicy {
            models_dir: models_dir.to_path_buf(),
        },
    )
    .ok()?;
    if !path.is_file() {
        return None;
    }
    Facts::read(&path).ok()
}

/// The size of the window when the product has no size of its own.
pub const DEFAULT_WINDOW: (f32, f32) = (1100.0, 1000.0);
/// The smallest the window may be.
///
/// The size is the smallest one at which the three rows of a trace — the
/// stats, the conversation and the log — still get the smallest heights they
/// need, and at which the stats of a session that has all of them are shown at
/// once. A smaller window would squeeze the conversation until the field a
/// message is typed in leaves the screen, so the product says what it needs
/// instead of showing a window whose chat cannot be reached.
/// `the_smallest_window_leaves_room_for_every_row_of_a_trace` keeps the
/// arithmetic honest, and `the_stats_of_a_full_session_are_shown_all_at_once`
/// measures the height the stats really take — a session with every group, a
/// call that is running and a machine that was measured. The width matters as
/// much as the height: the pairs of the stats share a row when there is room
/// for them, so the panel of a narrow window is taller. At the 760 px this
/// window leaves for the tab the tallest stats take 469 px; the conversation and
/// the log keep 180 px each and the gaps between the rows take 38 px, so of the
/// 880 px of the tab the panel of the stats may take 482 px and the stats of a
/// session never scroll in a window the product opens.
///
/// A monitor that cannot give the window this height — a small laptop, or a
/// display scaled up — gets a window as tall as it can give: there the stats
/// scroll under their title rather than push the conversation or the log off
/// the screen, which is the only case in which anything but the log scrolls.
pub const MIN_WINDOW: (f32, f32) = (1000.0, 980.0);

/// The height the top bar and the margins of the central panel take.
///
/// Measured on the running window: the top bar is three rows of text and a
/// field, and the central panel has a margin of its own.
#[cfg(test)]
pub(crate) const WINDOW_CHROME: f32 = 100.0;

/// The vertical gap egui puts between two widgets of the theme.
#[cfg(test)]
pub(crate) const WINDOW_ITEM_SPACING: f32 = 6.0;

/// The settings the product starts with, and the problem with them.
pub struct Startup {
    /// The settings of the product.
    pub settings: Settings,
    /// Why the settings file could not be read, when it could not be read.
    ///
    /// A file that cannot be read is never discarded and never overwritten
    /// without a word: the product starts with the defaults and leaves the
    /// file as it is.
    pub problem: Option<String>,
}

/// What a tab shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TabKind {
    /// A trace of the local runtime.
    Trace(TraceId),
    /// The endpoints of the product.
    Endpoints,
    /// The client of the endpoint of the product.
    Client,
}

/// One tab, one subject.
struct Tab {
    /// What the tab shows.
    kind: TabKind,
    /// The id of the trace of the tab.
    id: TraceId,
    /// The sequence number of the last event that was read.
    seen: u64,
    /// The events that were read, oldest first.
    events: Vec<Event>,
    /// What the side list shows of the trace.
    summary: TraceSummary,
    /// What the tab shows of the trace.
    detail: TraceDetail,
    /// The conversation of the tab.
    chat: ChatState,
    /// Where the log of the tab stands: whether it follows the newest row and
    /// the first row it shows.
    log: trace_tab::LogScroll,
}

/// The chat of one session.
struct ChatState {
    /// The conversation so far.
    conversation: chat::Conversation,
    /// The text of the input.
    input: String,
    /// The turn that is running.
    turn: Option<Turn>,
    /// The numbers of the call that is running, while one is.
    live: Option<LiveCall>,
    /// What the calls of this session really ran with, when that is not what
    /// was asked for. One sentence each, oldest first.
    notes: Vec<String>,
}

/// The turn that is running.
enum Turn {
    /// A call of the local runtime.
    Local(Receiver<CallEvent>),
    /// A call of the endpoint of the product, made through its client.
    Client(Receiver<ClientTurn>),
}

impl Turn {
    /// The next event of the turn, without waiting for it.
    fn try_next(&mut self) -> Result<TurnEvent, TryRecvError> {
        match self {
            Turn::Local(receiver) => receiver.try_recv().map(TurnEvent::Local),
            Turn::Client(receiver) => receiver.try_recv().map(TurnEvent::Client),
        }
    }
}

/// What a running turn reports.
enum TurnEvent {
    /// An event of a call of the local runtime.
    Local(CallEvent),
    /// An event of a call of the endpoint of the product.
    Client(ClientTurn),
}

/// What a running turn of the endpoint of the product reports.
enum ClientTurn {
    /// A token, as it arrived.
    Token(String),
    /// The turn is over.
    Done(Result<endpoint_client::Reply, endpoint_client::ClientError>),
}

/// The session against the endpoint of the product.
///
/// The address is never one of the window's own: it is the address the
/// endpoint of the product really bound, and there is none when the endpoint
/// could not start.
struct ClientSession {
    /// The address of the endpoint, when the product serves one.
    endpoint: Option<endpoint_client::Endpoint>,
    /// What the endpoint said about itself.
    health: Option<endpoint_client::Health>,
    /// The models the endpoint lists.
    models: Vec<endpoint_client::Model>,
    /// The last problem of the endpoint, or why there is no endpoint at all.
    problem: Option<String>,
    /// The conversation of the session.
    chat: ChatState,
    /// The probe that is running.
    probe: Option<Receiver<ClientProbe>>,
}

/// What a probe of the endpoint of the product found.
enum ClientProbe {
    /// The health and the models of the endpoint.
    Ready(
        Result<endpoint_client::Health, endpoint_client::ClientError>,
        Vec<endpoint_client::Model>,
    ),
}

/// What a line of the notice bar is.
///
/// A line that says what ran is not a line that says something went wrong, and
/// the colour of the bar says which one it is: a reader must never read "the
/// session runs at 12288 tokens" as a failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoticeKind {
    /// Something ran, or was done.
    Success,
    /// Something the user should know: a value that was brought to what this
    /// build or this machine can run, a wait, a session that is busy.
    Warning,
    /// Something went wrong and has to be acted on.
    Error,
}

/// A line of the notice bar, with what it is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Notice {
    /// What the line says.
    pub text: String,
    /// What the line is, which is the colour it is painted in.
    pub kind: NoticeKind,
}

/// The application.
pub struct BarracudaApp {
    /// The runtime every load and every call is sent to.
    runtime: Arc<Runtime>,
    /// The endpoint of the product, when it is running.
    server: Option<Server>,
    /// Why the endpoint could not start, when it could not.
    server_problem: Option<String>,
    /// The session against the endpoint of the product.
    client: ClientSession,
    /// The settings of the product.
    settings: Settings,
    /// What the operating system keeps, as the mode and the sliders say.
    reserve: OsReserve,
    /// What the probe measured of the machine, taken when the Run window is
    /// first opened. Nothing is claimed before a measurement is taken.
    machine: Option<Hardware>,
    /// Whether the Run window is open.
    run_open: bool,
    /// Where the settings are kept.
    settings_path: PathBuf,
    /// Why the settings file could not be read, when it could not be read.
    settings_problem: Option<String>,
    /// The theme the user asked for.
    theme: ThemeChoice,
    /// The index of the selected tab.
    selected: usize,
    /// The tabs, one per subject, in the order they were created.
    tabs: Vec<Tab>,
    /// The model the user picked from the dropdown.
    model_input: String,
    /// The Hugging Face path of a model to download, as it is typed.
    ///
    /// This field is the only place a model that is not on this machine is
    /// named: the dropdown offers what the folder of the models holds, and a
    /// model joins it once the transfer is over.
    download_input: String,
    /// The folder the models are kept in, as it is typed.
    models_dir_input: String,
    /// The endpoint of the product, as it is typed.
    endpoint_input: String,
    /// The models the dropdown offers.
    library: Vec<Entry>,
    /// The paths of the models whose sessions were seen, so the list is read
    /// again when a model that was downloaded appears, and not once a frame.
    loaded_paths: Vec<String>,
    /// The context window of the next load, as it is typed.
    context_input: String,
    /// The tokens a call may produce, as they are typed.
    max_tokens_input: String,
    /// The temperature of the calls of the next load, as it is typed.
    temperature_input: String,
    /// The top-p of the calls of the next load, as it is typed.
    top_p_input: String,
    /// The device of the next load, as it is typed.
    device_input: String,
    /// The text of the five fields of the section as the product last set
    /// them, so a value the user changed is told from a value the product
    /// chose: only the first is written to the settings.
    load_fields_seen: [String; 5],
    /// What the header of the model that is typed says about the two
    /// dropdowns, when the model is on this machine.
    facts: Facts,
    /// The model reference the facts were read for, so the header of a model
    /// is read once and not once a frame.
    facts_for: String,
    /// The values of the calls that were last given to the sessions that are
    /// loaded, so a change of a field is applied once and not once a frame.
    applied_calls: Option<(String, String, String)>,
    /// Whether the model of the settings has been loaded.
    started: bool,
    /// Whether the About window is open.
    about_open: bool,
    /// Whether the window of the options of a run is open.
    ///
    /// The options of a run -- what the window does when it opens, and what
    /// happens when a session fails -- are in a window of their own: the row
    /// of the model is full at the size the window opens with, and a control
    /// there would take the field a model reference is typed in away.
    options_open: bool,
    /// The last thing the window said, shown to the user.
    notice: Option<Notice>,
    /// The size of the window, as it was last painted.
    window: Option<WindowGeometry>,
    /// The thread that measures the machine for the stats panel.
    resources: Option<ResourceWatcher>,
    /// The model file the thread was started for, which is the volume its disk
    /// row is about.
    watched: Option<PathBuf>,
    /// The newest measurement of the machine, when one has arrived.
    sample: Option<ResourceSample>,
    /// Whether the thread that wakes the window for new events was started.
    notifier: bool,
    /// The session whose failure is watched, when the settings ask for the
    /// model to be loaded again.
    recovery: Option<Supervisor>,
    /// The last load the user asked for: the reference, what it was asked for
    /// and the session it started. A change of the number of retries arms the
    /// recovery of that session, and a load of another model replaces it.
    last_load: Option<(String, LoadOptions, TraceId)>,
}

impl BarracudaApp {
    /// Reads the settings of the product.
    ///
    /// A file that is not there gives the defaults. A file that cannot be
    /// read or cannot be parsed is a problem, and it is reported: the file is
    /// never discarded and never overwritten without a word.
    pub fn read_settings(path: &Path) -> Startup {
        match Settings::load(path) {
            Ok(settings) => Startup {
                settings,
                problem: None,
            },
            Err(e) => Startup {
                settings: Settings::default(),
                problem: Some(e.to_string()),
            },
        }
    }

    /// The application, with the settings it starts with.
    pub fn new(
        runtime: Arc<Runtime>,
        server: Option<Server>,
        server_problem: Option<String>,
        settings: Settings,
        settings_path: PathBuf,
        problem: Option<String>,
    ) -> BarracudaApp {
        let theme = ThemeChoice::parse(&settings.theme).unwrap_or(ThemeChoice::Dark);
        let model_input = startup_model(&settings);
        // The fields of the section of a load start with what was asked for
        // of the last load of this model, and with the defaults when the model
        // was never loaded: every field holds a value, so a load never waits
        // for a number.
        let remembered = crate::persist::model_settings(&settings, &model_input);
        // A model that was loaded before shows what it was asked for, and the
        // word of a value that was left to the tuner comes back as it was: a
        // window that asked for nothing is not a window that asked for the
        // default.
        let context_input = match remembered {
            Some(entry) => entry
                .context
                .map(|context| context.to_string())
                .unwrap_or_else(|| DEFAULT_CONTEXT_TEXT.to_string()),
            None => {
                choices::default_context(None, crate::tuning::ATTENTION_POSITION_CAP).to_string()
            }
        };
        let max_tokens_input = remembered
            .and_then(|entry| entry.max_tokens)
            .map(|tokens| crate::runtime::budget_to_number(tokens).to_string())
            .unwrap_or_else(|| choices::default_budget(None, None).to_string());
        let temperature_input = remembered
            .and_then(|entry| entry.temperature)
            .map(format_number)
            .unwrap_or_else(|| DEFAULT_TEMPERATURE_TEXT.to_string());
        let top_p_input = remembered
            .and_then(|entry| entry.top_p)
            .map(format_number)
            .unwrap_or_else(|| DEFAULT_TOP_P_TEXT.to_string());
        let device_input = remembered
            .and_then(|entry| entry.device.clone())
            .unwrap_or_else(|| DEFAULT_DEVICE_TEXT.to_string());
        // The runtime runs in what the settings say from the first frame: a
        // session never reads a reserve that changed under it, and the reserve
        // of the settings is the one the first load is planned with.
        let reserve = crate::persist::reserve_of(&settings);
        runtime.set_reserve(reserve);
        // The folder of the models is a setting like the reserve: it is in
        // force before the first load, so the first load looks for its model
        // where the user keeps the models.
        let models_dir = crate::download::models_dir_of(settings.models_dir.as_deref());
        runtime.set_models_dir(models_dir.clone());
        let models_dir_input = models_dir.to_string_lossy().into_owned();
        // The field of the endpoint shows the endpoint that serves, so the
        // address a client reaches is the address that is in the field.
        let endpoint_input = match &server {
            Some(server) => server.local_addr().to_string(),
            None => settings.endpoint.clone().unwrap_or_default(),
        };
        let library = library::entries(&settings.last_models, &settings.hidden_models, &models_dir);
        // The fields start as the product set them, so the first frame writes
        // nothing for them.
        let load_fields_seen = [
            context_input.trim().to_string(),
            max_tokens_input.trim().to_string(),
            temperature_input.trim().to_string(),
            top_p_input.trim().to_string(),
            device_input.trim().to_string(),
        ];
        // The window holds no address of its own: it talks to the endpoint of
        // the product, at the address that endpoint really bound. When the
        // endpoint could not start there is no address, and the reason it could
        // not start is the reason of the panel.
        let (client_endpoint, client_problem) =
            match &server {
                Some(server) => match endpoint_client::Endpoint::parse(&server.client_base_url()) {
                    Ok(endpoint) => (Some(endpoint), None),
                    Err(e) => (None, Some(e.to_string())),
                },
                None => (
                    None,
                    Some(server_problem.clone().unwrap_or_else(|| {
                        "the endpoint of the product is not running".to_string()
                    })),
                ),
            };
        let mut app = BarracudaApp {
            runtime,
            server,
            server_problem,
            client: ClientSession {
                endpoint: client_endpoint,
                health: None,
                models: Vec::new(),
                problem: client_problem,
                chat: ChatState::new(),
                probe: None,
            },
            settings,
            settings_path,
            settings_problem: problem,
            reserve,
            machine: None,
            run_open: false,
            theme,
            selected: 0,
            tabs: Vec::new(),
            model_input,
            download_input: String::new(),
            models_dir_input,
            endpoint_input,
            library,
            loaded_paths: Vec::new(),
            context_input,
            max_tokens_input,
            temperature_input,
            top_p_input,
            device_input,
            load_fields_seen,
            facts: Facts::unknown(),
            facts_for: String::new(),
            applied_calls: None,
            started: false,
            // The About panel is opened by the button of the top bar: a
            // window that opens on every start covers the work.
            about_open: false,
            options_open: false,
            notice: None,
            window: None,
            resources: None,
            watched: None,
            sample: None,
            notifier: false,
            recovery: None,
            last_load: None,
        };
        app.tabs.push(Tab::new(TabKind::Endpoints, TraceId(0)));
        app.tabs.push(Tab::new(TabKind::Client, TraceId(0)));
        app
    }

    /// Loads a model. Every load has a trace of its own, and therefore a tab
    /// of its own.
    ///
    /// No value of the section stops a load: what was typed is what the
    /// session is asked for, and the values this build cannot run are brought
    /// to the closest values it can. The window says what ran in place of
    /// what was asked for, and the typed values stay in the fields and in the
    /// settings.
    fn load(&mut self, spec: &str) {
        let spec = spec.trim();
        if spec.is_empty() {
            self.say(NoticeKind::Error, "the model reference is empty");
            return;
        }
        let (typed, mut notes) = self.load_options();
        let fitted = typed.fitted();
        notes.extend(fitted.notes.iter().cloned());
        if let Some(text) = fitted.options.budget_note() {
            notes.push(text);
        }
        let options = fitted.options;
        let handle = self.runtime.load_with_options(spec, options);
        self.ensure_tab(handle.id());
        if let Some(index) = self.index_of(handle.id()) {
            self.selected = index;
        }
        // A load the user asked for ends the watch of the session that was
        // loaded before: the user is in charge of what runs now.
        self.recovery = None;
        self.last_load = Some((spec.to_string(), options, handle.id()));
        self.arm_recovery();
        self.remember_model(spec);
        if self.names_a_model(spec) {
            self.remember_load_settings(spec, typed);
        }
        // The session was loaded with the values of the calls, so they are
        // the values that were applied.
        self.applied_calls = Some(self.call_fields());
        // The values are written now and not only when the window closes: a
        // run that ends any other way still starts the next one with them.
        self.save_settings();
        if notes.is_empty() {
            self.notice = None;
        } else {
            // What ran in place of what was typed is not a failure: it is what
            // the session will run at, and the bar says so in the colour of a
            // thing to know and not of a thing that went wrong.
            self.say(NoticeKind::Warning, notes.join("; "));
        }
    }

    /// Downloads a model. A download has a trace of its own, and therefore a
    /// tab of its own, so the progress of the transfer is in a log the user
    /// can read and the last line says that the model can be loaded.
    ///
    /// A model that is already on this machine is never fetched again: the
    /// window says where it is and starts nothing. A download is not a load,
    /// so it does not change the model the product starts with.
    fn download_model(&mut self, spec: &str) {
        let spec = spec.trim();
        if spec.is_empty() {
            self.say(
                NoticeKind::Error,
                format!("the field beside Download is empty: type {DOWNLOAD_HINT}"),
            );
            return;
        }
        let policy = crate::download::DestinationPolicy {
            models_dir: self.runtime.models_dir(),
        };
        if let Ok(path) = crate::download::destination_for(spec, policy) {
            if path.is_file() {
                self.say(
                    NoticeKind::Success,
                    format!(
                        "{} is already on this machine; it can be loaded",
                        path.display()
                    ),
                );
                return;
            }
        }
        let handle = self.runtime.download(spec);
        self.ensure_tab(handle.id());
        if let Some(index) = self.index_of(handle.id()) {
            self.selected = index;
        }
        self.say(NoticeKind::Success, format!("downloading {spec}"));
    }

    /// Downloads what the field beside the Download button holds.
    ///
    /// The dropdown offers the models that are on this machine, so the field
    /// beside Download is where a model that is not here yet is named. The
    /// model the field names joins the dropdown when the transfer is over.
    fn start_download(&mut self) {
        let spec = self.download_input.clone();
        self.download_model(&spec);
    }

    /// Reads the folder of the models again, so a model that was put there by
    /// hand is offered by the dropdown.
    fn refresh_models(&mut self) {
        self.refresh_library();
        self.say(
            NoticeKind::Success,
            format!(
                "the list of models was read again: {} models",
                self.library.len()
            ),
        );
    }

    /// The session that is running a call, newest first.
    ///
    /// The Stop button acts on it: a call is stopped, not a model.
    fn busy_session(&self) -> Option<TraceId> {
        self.runtime
            .reports()
            .into_iter()
            .map(|report| report.id)
            .find(|id| self.runtime.busy(*id))
    }

    /// The session that holds a model in memory and is not answering a call,
    /// newest first.
    ///
    /// The Unload button acts on it: a model that is answering a call is not
    /// taken from under the call.
    fn loaded_session(&self) -> Option<TraceId> {
        self.runtime
            .reports()
            .into_iter()
            .map(|report| report.id)
            .find(|id| {
                self.runtime.report(*id).is_some_and(|report| report.ready)
                    && !self.runtime.busy(*id)
            })
    }

    /// Stops the call that is running.
    ///
    /// The worker ends the call between two tokens and its trace says that the
    /// user stopped it. Nothing is waited for here.
    fn stop_model(&mut self) {
        let Some(id) = self.busy_session() else {
            self.say(NoticeKind::Warning, "no session is running a call");
            return;
        };
        match self.runtime.stop(id) {
            Ok(()) => {
                self.say(NoticeKind::Success, "the call was asked to stop");
            }
            Err(e) => {
                self.say(NoticeKind::Error, e.to_string());
            }
        }
    }

    /// Takes the model out of memory.
    ///
    /// The session ends and what it held is released, so the weights leave the
    /// device; the trace stays, so the log of the session can still be read and
    /// its row can still be deleted.
    fn unload_model(&mut self) {
        // The user took the model out: nothing is loaded again on its own, and
        // a reload that was waiting is dropped.
        let watched = self.recovery.take().is_some();
        self.last_load = None;
        let Some(id) = self.loaded_session() else {
            self.say(
                NoticeKind::Warning,
                if watched {
                    "no model is loaded, and the model will not be loaded again"
                } else {
                    "no model is loaded"
                },
            );
            return;
        };
        match self.runtime.unload(id) {
            Ok(_) => {
                self.say(
                    NoticeKind::Success,
                    "the model was unloaded; its log stays and its row can still be deleted",
                );
            }
            Err(e) => {
                self.say(NoticeKind::Error, e.to_string());
            }
        }
    }

    /// What the fields of the section ask for of the next load, and what was
    /// made of what was typed.
    ///
    /// The values are the values that were typed: a text that is not a value
    /// is left to the tuner or to the default of the product, and the note
    /// says so. Nothing here stops a load.
    fn load_options(&self) -> (LoadOptions, Vec<String>) {
        let (context, context_note) = parse_context(&self.context_input);
        let (max_tokens, max_tokens_note) = parse_max_tokens(&self.max_tokens_input);
        let (temperature, temperature_note) = parse_temperature(&self.temperature_input);
        let (top_p, top_p_note) = parse_top_p(&self.top_p_input);
        let (device, device_note) = parse_device(&self.device_input);
        let notes = [
            context_note,
            max_tokens_note,
            temperature_note,
            top_p_note,
            device_note,
        ]
        .into_iter()
        .flatten()
        .collect();
        (
            LoadOptions {
                context,
                max_tokens,
                temperature,
                top_p,
                device,
            },
            notes,
        )
    }

    /// The values the calls of the sessions that are loaded take when they
    /// name nothing, and what was made of what was typed.
    ///
    /// The budget and the sampling are values of the calls, so they are read
    /// from the fields and not from a load.
    fn call_defaults(&self) -> (CallDefaults, Vec<String>) {
        let (max_tokens, max_tokens_note) = parse_max_tokens(&self.max_tokens_input);
        let (temperature, temperature_note) = parse_temperature(&self.temperature_input);
        let (top_p, top_p_note) = parse_top_p(&self.top_p_input);
        (
            CallDefaults {
                max_tokens,
                temperature,
                top_p,
            },
            [max_tokens_note, temperature_note, top_p_note]
                .into_iter()
                .flatten()
                .collect(),
        )
    }

    /// The three fields of the calls, as they are typed.
    fn call_fields(&self) -> (String, String, String) {
        (
            self.max_tokens_input.trim().to_string(),
            self.temperature_input.trim().to_string(),
            self.top_p_input.trim().to_string(),
        )
    }

    /// Gives the sessions that are loaded the values of the calls.
    ///
    /// A session keeps the context and the device it was loaded with; the
    /// budget and the sampling change at once, from the next call on. What the
    /// fields hold is kept for the next run of the model, so the values are
    /// not typed again. The values are given as they were typed: a budget the
    /// window of a session cannot hold in full is cut by the call, which says
    /// what it really produced.
    fn apply_call_defaults(&mut self) {
        let (defaults, notes) = self.call_defaults();
        for report in self.runtime.reports() {
            if report.ready {
                if let Err(e) = self.runtime.set_call_defaults(report.id, defaults) {
                    self.say(NoticeKind::Error, e.to_string());
                }
            }
        }
        self.applied_calls = Some(self.call_fields());
        let spec = self.model_input.trim().to_string();
        if !spec.is_empty() && self.names_a_model(&spec) {
            let (typed, _) = self.load_options();
            self.remember_load_settings(&spec, typed);
            self.save_settings();
        }
        if !notes.is_empty() {
            self.say(NoticeKind::Warning, notes.join("; "));
        }
    }

    /// Reads the header of the model that is typed, when it is on this
    /// machine and it was not read for this reference before.
    fn refresh_facts(&mut self) {
        let spec = self.model_input.trim().to_string();
        if spec == self.facts_for {
            return;
        }
        self.facts_for = spec.clone();
        let dir = self.runtime.models_dir();
        self.facts = model_facts(&spec, &dir).unwrap_or_else(Facts::unknown);
    }

    /// Reads the list of models again: the references that were saved and the
    /// model files of the folder the models are kept in.
    fn refresh_library(&mut self) {
        let dir = self.runtime.models_dir();
        self.library = library::entries(
            &self.settings.last_models,
            &self.settings.hidden_models,
            &dir,
        );
    }

    /// Takes a model out of the list.
    ///
    /// The file of the model is never touched: a model is expensive to fetch
    /// and the copy on this machine may be the only one. The reference is
    /// remembered as hidden, so the row does not come back the next time the
    /// folder is read; a model that is opened again is in the list again.
    fn delete_model(&mut self, reference: &str) {
        let reference = reference.trim();
        if reference.is_empty() {
            return;
        }
        crate::persist::forget_model(&mut self.settings, reference);
        self.refresh_library();
        self.save_settings();
        self.say(
            NoticeKind::Success,
            "the model was taken out of the list; its file stays on disk",
        );
    }

    /// Makes the endpoint that was typed the endpoint of the product.
    ///
    /// The endpoint that serves is replaced at once, so the address the user
    /// typed is the address a client reaches from the next request on; the
    /// endpoint that was replaced stops listening. A text that is not an
    /// endpoint, and a port that cannot be bound, leave the endpoint that
    /// serves alone and say why.
    pub fn apply_endpoint(&mut self, text: &str) {
        let endpoint = match server::Endpoint::parse(text) {
            Ok(endpoint) => endpoint,
            Err(e) => {
                self.say(NoticeKind::Error, e.to_string());
                return;
            }
        };
        let started =
            server::Server::start_at(Arc::clone(&self.runtime), endpoint, self.endpoint_file());
        let new = match started {
            Ok(new) => new,
            Err(e) => {
                self.say(NoticeKind::Error, e.to_string());
                return;
            }
        };
        // The endpoint that served is dropped here: it stops listening and it
        // removes the file of the endpoint, which the new one wrote a moment
        // ago. The new one writes it again, so the file names what serves.
        let old = self.server.replace(new);
        drop(old);
        self.server_problem = None;
        if let Some(server) = &self.server {
            if let Err(e) = server.write_file() {
                self.say(NoticeKind::Error, e.to_string());
            }
        }
        self.point_client_at_the_endpoint();
        self.settings.endpoint = Some(text.trim().to_string());
        self.endpoint_input = self
            .server
            .as_ref()
            .map(|server| server.local_addr().to_string())
            .unwrap_or_else(|| text.trim().to_string());
        self.save_settings();
        self.say(
            NoticeKind::Success,
            format!(
                "the endpoint listens at {}",
                self.base_url().unwrap_or_else(|| "no address".to_string())
            ),
        );
    }

    /// Goes back to an endpoint the operating system chooses a port for.
    pub fn use_default_endpoint(&mut self) {
        let endpoint = server::Endpoint {
            bind: server::DEFAULT_BIND.to_string(),
            port: None,
        };
        let started =
            server::Server::start_at(Arc::clone(&self.runtime), endpoint, self.endpoint_file());
        let new = match started {
            Ok(new) => new,
            Err(e) => {
                self.say(NoticeKind::Error, e.to_string());
                return;
            }
        };
        let old = self.server.replace(new);
        drop(old);
        self.server_problem = None;
        if let Some(server) = &self.server {
            if let Err(e) = server.write_file() {
                self.say(NoticeKind::Error, e.to_string());
            }
        }
        self.point_client_at_the_endpoint();
        self.settings.endpoint = None;
        self.endpoint_input = self
            .server
            .as_ref()
            .map(|server| server.local_addr().to_string())
            .unwrap_or_default();
        self.save_settings();
        self.say(
            NoticeKind::Success,
            format!(
                "the endpoint listens at {}",
                self.base_url().unwrap_or_else(|| "no address".to_string())
            ),
        );
    }

    /// The file the base URL of the endpoint is written to.
    ///
    /// An endpoint that replaces another keeps the file of the one it
    /// replaces, so a client that reads that file keeps reading the address of
    /// the endpoint that serves.
    fn endpoint_file(&self) -> PathBuf {
        self.server
            .as_ref()
            .and_then(|server| server.file().map(Path::to_path_buf))
            .unwrap_or_else(crate::persist::default_endpoint_file)
    }

    /// Points the client of the window at the endpoint that serves.
    ///
    /// What the endpoint said about itself was said by the endpoint that is
    /// gone, so it is dropped: the panel asks again.
    fn point_client_at_the_endpoint(&mut self) {
        let (endpoint, problem) = match &self.server {
            Some(server) => match endpoint_client::Endpoint::parse(&server.client_base_url()) {
                Ok(endpoint) => (Some(endpoint), None),
                Err(e) => (None, Some(e.to_string())),
            },
            None => (
                None,
                Some("the endpoint of the product is not running".to_string()),
            ),
        };
        self.client.endpoint = endpoint;
        self.client.problem = problem;
        self.client.health = None;
        self.client.models = Vec::new();
        self.client.probe = None;
    }

    /// Makes the folder that was typed the folder the models are kept in.
    ///
    /// The folder is created when it is not there, so the setting is a folder
    /// that exists before the next download looks for it. A path that cannot
    /// be a folder is refused with the reason and nothing is written.
    fn apply_models_dir(&mut self, text: &str) {
        let text = text.trim();
        if text.is_empty() {
            self.say(NoticeKind::Error, "the model folder is empty");
            return;
        }
        let dir = PathBuf::from(text);
        if let Err(reason) = crate::download::prepare_models_dir(&dir) {
            self.say(NoticeKind::Error, reason);
            return;
        }
        self.set_models_dir(Some(dir));
    }

    /// Goes back to the folder the models are kept in by default.
    fn use_default_models_dir(&mut self) {
        self.set_models_dir(None);
    }

    /// Writes the folder into the settings, gives it to the runtime and reads
    /// the list of models again.
    ///
    /// The models that are already on the machine are not moved: a folder is
    /// where the models are looked for and downloaded, and the window says so
    /// instead of pretending the files followed.
    fn set_models_dir(&mut self, chosen: Option<PathBuf>) {
        let dir = crate::download::models_dir_of(chosen.as_deref());
        self.settings.models_dir = chosen;
        self.runtime.set_models_dir(dir.clone());
        self.models_dir_input = dir.to_string_lossy().into_owned();
        // The facts were read for a model of another folder.
        self.facts_for.clear();
        self.refresh_library();
        self.save_settings();
        self.say(
            NoticeKind::Success,
            format!("the models are kept in {}", dir.display()),
        );
    }

    /// Sets the defaults the facts of a model call for.
    ///
    /// A model that was loaded before keeps what it was asked for; a model
    /// that was not gets the context and the budget of its own file: the
    /// longest option the model was trained for up to 8K, and 8192 tokens when
    /// its vocabulary holds the tokens of a thought and 2048 when it does not.
    /// A value the user typed is never written over by this.
    fn apply_facts(&mut self, facts: Facts, model: &str) {
        self.facts = facts;
        let remembered = crate::persist::model_settings(&self.settings, model);
        if remembered.is_none() {
            let (context, budget) = choices::defaults(
                facts.native_context,
                facts.thinks,
                crate::tuning::ATTENTION_POSITION_CAP,
            );
            self.context_input = context.to_string();
            self.max_tokens_input = budget.to_string();
        }
        self.note_load_fields();
    }

    /// The window the entries of the budget dropdown are measured against.
    ///
    /// The Context field is what the next load asks for, and the budget is
    /// chosen beside it, so the field decides: a window that was picked opens
    /// the budgets that fit it, whatever a session that is already loaded was
    /// built with. When the field leaves the window to the tuner, the window of
    /// a session that is ready is the one that is known.
    fn budget_context(&self) -> Option<usize> {
        let asked = parse_context(&self.context_input).0;
        let running = self
            .runtime
            .reports()
            .into_iter()
            .filter(|report| report.ready)
            .filter_map(|report| report.context)
            .min();
        budget_window(asked, running)
    }

    /// What the device the sessions run on has free, when it was measured.
    ///
    /// The card when the machine has one, the system memory when it does not.
    /// `None` when nothing was measured: an estimate is then shown without a
    /// verdict, never with a guessed one.
    fn room(&self) -> Option<u64> {
        let machine = self.machine.as_ref()?;
        match machine.gpus.first() {
            Some(gpu) => gpu.free_vram_bytes,
            None => machine.host.free_ram_bytes,
        }
    }

    /// What the machine has free in the memory the cache of this model lives
    /// in: the card for a model whose cache is on the device, the system
    /// memory for a model whose cache is kept there.
    fn room_for(&self, facts: &Facts) -> Option<u64> {
        if !facts.cache_in_host {
            return self.room();
        }
        self.machine.as_ref()?.host.free_ram_bytes
    }

    /// Keeps what a load was asked for, so the next run of the model starts
    /// with it and the values are not typed again.
    fn remember_load_settings(&mut self, spec: &str, options: LoadOptions) {
        crate::persist::remember_model_settings(
            &mut self.settings,
            spec,
            options.context,
            options.max_tokens,
            options.temperature,
            options.top_p,
            options.device.map(|device| match device {
                BackendChoice::Cuda => "gpu".to_string(),
                BackendChoice::CpuRef => "cpu".to_string(),
            }),
        );
    }

    /// The text of the five fields of the section, as it is typed.
    fn load_fields(&self) -> [String; 5] {
        [
            self.context_input.trim().to_string(),
            self.max_tokens_input.trim().to_string(),
            self.temperature_input.trim().to_string(),
            self.top_p_input.trim().to_string(),
            self.device_input.trim().to_string(),
        ]
    }

    /// Notes the fields as the product set them, so a value the product chose
    /// is not written to the settings as if the user had typed it.
    fn note_load_fields(&mut self) {
        self.load_fields_seen = self.load_fields();
    }

    /// Whether the text of the model field names a model the next run could
    /// load: a file of this machine, or a reference the network serves.
    ///
    /// What the fields hold is kept for the next run of a model. A text that
    /// names none -- a path typed half way, a name that is nowhere -- is not a
    /// model, and an entry for it would only take the place of one that was
    /// really loaded.
    fn names_a_model(&self, spec: &str) -> bool {
        qwen_sm89_runner::model_ref::names_a_model(spec, &self.runtime.models_dir())
    }

    /// Keeps what the fields of the section hold, so the next run of the
    /// product starts with it.
    ///
    /// A field that is not a value yet keeps what was kept for it: a text that
    /// cannot be read is not written over a value that can. Every value is
    /// kept as it was typed -- the fields are the user's, and what a load
    /// really runs with is said by the load.
    fn remember_load_fields(&mut self) {
        let spec = self.model_input.trim().to_string();
        if spec.is_empty() || !self.names_a_model(&spec) {
            return;
        }
        let kept = crate::persist::model_settings(&self.settings, &spec).cloned();
        let context = kept_or(
            parse_context(&self.context_input),
            kept.as_ref().and_then(|entry| entry.context),
        );
        let max_tokens = kept_or(
            parse_max_tokens(&self.max_tokens_input),
            kept.as_ref().and_then(|entry| entry.max_tokens),
        );
        let temperature = kept_or(
            parse_temperature(&self.temperature_input),
            kept.as_ref().and_then(|entry| entry.temperature),
        );
        let top_p = kept_or(
            parse_top_p(&self.top_p_input),
            kept.as_ref().and_then(|entry| entry.top_p),
        );
        // The device is kept as the word the settings hold, so a text that
        // names no device keeps the word that was kept for it.
        let (device, device_note) = parse_device(&self.device_input);
        let device = if device_note.is_some() {
            kept.as_ref().and_then(|entry| entry.device.clone())
        } else {
            device.map(|device| match device {
                crate::tuning::BackendChoice::Cuda => "gpu".to_string(),
                crate::tuning::BackendChoice::CpuRef => "cpu".to_string(),
            })
        };
        crate::persist::remember_model_settings(
            &mut self.settings,
            &spec,
            context,
            max_tokens,
            temperature,
            top_p,
            device,
        );
        self.save_settings();
    }

    /// Shows in the fields what was asked for of the last load of a model, and
    /// the defaults of its own file when the model was never loaded.
    fn fields_of_model(&mut self, model: &str) {
        let remembered = crate::persist::model_settings(&self.settings, model);
        // A model that was loaded before shows what it was asked for, and the
        // word of a value that was left to the tuner comes back as it was.
        self.context_input = match remembered {
            Some(entry) => entry
                .context
                .map(|context| context.to_string())
                .unwrap_or_else(|| DEFAULT_CONTEXT_TEXT.to_string()),
            None => {
                choices::default_context(None, crate::tuning::ATTENTION_POSITION_CAP).to_string()
            }
        };
        self.max_tokens_input = remembered
            .and_then(|entry| entry.max_tokens)
            .map(|tokens| crate::runtime::budget_to_number(tokens).to_string())
            .unwrap_or_else(|| choices::default_budget(None, None).to_string());
        self.temperature_input = remembered
            .and_then(|entry| entry.temperature)
            .map(format_number)
            .unwrap_or_else(|| DEFAULT_TEMPERATURE_TEXT.to_string());
        self.top_p_input = remembered
            .and_then(|entry| entry.top_p)
            .map(format_number)
            .unwrap_or_else(|| DEFAULT_TOP_P_TEXT.to_string());
        self.device_input = remembered
            .and_then(|entry| entry.device.clone())
            .unwrap_or_else(|| DEFAULT_DEVICE_TEXT.to_string());
        // What the file of this model says shapes the defaults, and the
        // budget is brought below the context whatever the fields hold.
        self.facts_for = model.to_string();
        let dir = self.runtime.models_dir();
        let facts = model_facts(model, &dir).unwrap_or_else(Facts::unknown);
        self.apply_facts(facts, model);
    }

    /// Starts the thread that wakes the window when a trace has new events.
    ///
    /// A call that the endpoint of the product serves produces events while
    /// nothing in the window moves, and a window that is not asked to paint
    /// never reads them. The thread holds a handle of the context and asks for
    /// a frame for every notification; the slow poll of the window is the net
    /// under it.
    fn wake_on_new_events(&mut self, ctx: &egui::Context) {
        if self.notifier {
            return;
        }
        self.notifier = true;
        let updates = self.runtime.registry().subscribe();
        let context = ctx.clone();
        let _ = std::thread::Builder::new()
            .name("barracuda-notify".to_string())
            .spawn(move || {
                // The thread ends when the registry is dropped, which is when
                // the product shuts down.
                while updates.recv().is_ok() {
                    context.request_repaint();
                }
            });
    }

    /// The first frame starts the model the settings name only when the
    /// settings ask for a run on start.
    ///
    /// Without that choice the window loads nothing: the user loads the model,
    /// so every value of the section of a load can be changed before it runs.
    /// With it, the model that ran last is loaded with the settings that were
    /// saved for it, which is what an unattended run needs.
    fn start(&mut self) {
        self.started = true;
        if !self.settings.run_on_start {
            return;
        }
        let spec = crate::persist::model_to_run(&self.settings);
        if spec != self.model_input {
            self.model_input = spec.clone();
            self.fields_of_model(&spec);
        }
        self.load(&spec);
    }

    /// Whether the window loads a model the moment it opens.
    ///
    /// The choice is written at once, so a window that is closed -- or that
    /// ends any other way -- starts the next run the way the user left it.
    fn set_run_on_start(&mut self, on: bool) {
        self.settings.run_on_start = on;
        self.save_settings();
    }

    /// How many times a model may be loaded again when its session fails.
    fn recover_retries(&self) -> Retries {
        crate::persist::retries_of(&self.settings)
    }

    /// Sets how many times a model may be loaded again when its session fails.
    ///
    /// The choice is written at once and it takes effect at once: a session
    /// that is watched keeps its attempts and gets the new budget, and a
    /// session that was not watched is watched from now on.
    fn set_recover_retries(&mut self, retries: Retries) {
        self.settings.recover_retries = retries.to_number();
        self.save_settings();
        self.arm_recovery();
    }

    /// Watches the session of the last load, with the budget the settings
    /// hold.
    ///
    /// Nothing is watched when the settings ask for no recovery, and nothing
    /// is watched when no load was asked for. A session that is watched keeps
    /// its count of attempts: only the budget changes.
    fn arm_recovery(&mut self) {
        let retries = self.recover_retries();
        if retries == Retries::Off {
            self.recovery = None;
            return;
        }
        if let Some(supervisor) = &mut self.recovery {
            supervisor.set_retries(retries);
            return;
        }
        let Some((spec, options, id)) = self.last_load.clone() else {
            return;
        };
        if self.runtime.report(id).is_none() {
            return;
        }
        self.recovery = Some(Supervisor::new(spec, options, retries, id));
    }

    /// Looks at the session that is watched and loads its model again when it
    /// failed.
    fn tick_recovery(&mut self) {
        self.tick_recovery_at(std::time::Instant::now());
    }

    /// The tick of the recovery, at a moment the caller names.
    fn tick_recovery_at(&mut self, now: std::time::Instant) {
        let tick = match &mut self.recovery {
            Some(supervisor) => supervisor.tick_at(&self.runtime, now),
            None => return,
        };
        match tick {
            Tick::Idle => {}
            Tick::Reloaded { attempt, session } => {
                self.ensure_tab(session);
                self.say(
                    NoticeKind::Warning,
                    format!("the session failed, so the model was loaded again (attempt {attempt})"),
                );
            }
            Tick::Stopped(stop) => {
                // A session that ended on purpose is not a failure; one that
                // was refused, or that failed every attempt, is.
                let kind = match stop {
                    crate::recovery::Stop::Ended => NoticeKind::Success,
                    _ => NoticeKind::Error,
                };
                self.say(kind, stop.reason());
                self.recovery = None;
            }
        }
    }

    /// Keeps the model that is ready as the model that ran last, so a run that
    /// starts on its own starts with it.
    fn note_running_model(&mut self) {
        let Some(report) = self.runtime.ready_report() else {
            return;
        };
        if self.settings.last_running_model.as_deref() == Some(report.model_ref.as_str()) {
            return;
        }
        crate::persist::remember_running_model(&mut self.settings, &report.model_ref);
        self.save_settings();
    }

    /// Keeps the model in the settings, so the next run starts with it.
    fn remember_model(&mut self, spec: &str) {
        crate::persist::remember_model(&mut self.settings, spec);
        // A model that was just downloaded is in the folder now, so the list
        // offers it.
        self.refresh_library();
    }

    /// The tab of a trace, created when the trace is new.
    fn ensure_tab(&mut self, id: TraceId) {
        if self.tabs.iter().any(|tab| tab.kind == TabKind::Trace(id)) {
            return;
        }
        // The ids of the traces grow with every trace, so the tab of a new
        // trace goes where it belongs: after the tabs that came before it.
        let index = self
            .tabs
            .partition_point(|tab| matches!(tab.kind, TabKind::Trace(other) if other < id));
        self.tabs.insert(index, Tab::new(TabKind::Trace(id), id));
    }

    /// The place of a trace in the tab bar.
    fn index_of(&self, id: TraceId) -> Option<usize> {
        self.tabs
            .iter()
            .position(|tab| tab.kind == TabKind::Trace(id))
    }

    /// Deletes a session: its worker stops, what it held is released and its
    /// row and its tab go away.
    ///
    /// A session that is answering a call is refused by the runtime, and the
    /// window says so instead of removing a row the runtime still holds.
    fn delete_session(&mut self, id: TraceId) {
        let outcome = self.runtime.close(id);
        self.after_delete(id, outcome);
    }

    /// What the window does with what closing a session said.
    fn after_delete(&mut self, id: TraceId, outcome: Result<Closed, RuntimeError>) {
        match outcome {
            Ok(closed) => {
                self.drop_tab(id);
                self.say(
                    NoticeKind::Success,
                    match closed {
                        Closed::Stopped => "the session was deleted".to_string(),
                        Closed::Detached => "the session was deleted; its load was still running \
                                             and ends on its own"
                            .to_string(),
                    },
                );
            }
            Err(RuntimeError::Busy) => {
                self.say(
                    NoticeKind::Warning,
                    "this session is answering a call; it can be deleted when the call ends",
                );
            }
            Err(e) => self.say(NoticeKind::Error, e.to_string()),
        }
    }

    /// Removes the tab of a trace, and keeps the selection on a tab that is
    /// still there.
    fn drop_tab(&mut self, id: TraceId) {
        let Some(index) = self.index_of(id) else {
            return;
        };
        self.tabs.remove(index);
        if self.selected > index {
            self.selected -= 1;
        }
        if self.selected >= self.tabs.len() {
            self.selected = self.tabs.len().saturating_sub(1);
        }
    }

    /// Reads the events the traces have and the application has not seen.
    ///
    /// The registry holds the events; the application keeps its own copy of
    /// them and reads only the new ones. Nothing here waits for a worker.
    fn poll(&mut self) -> bool {
        let now = SystemTime::now();
        let mut changed = false;
        let live: Vec<TraceId> = self
            .runtime
            .registry()
            .handles()
            .iter()
            .map(|handle| handle.id())
            .collect();
        for id in &live {
            self.ensure_tab(*id);
        }
        // A tab whose trace is gone is a row the window must not show: the
        // registry is what the rows are made of.
        let selected_kind = self.tabs.get(self.selected).map(|tab| tab.kind);
        let before = self.tabs.len();
        self.tabs.retain(|tab| match tab.kind {
            TabKind::Trace(id) => live.contains(&id),
            _ => true,
        });
        if self.tabs.len() != before {
            changed = true;
            self.selected = selected_kind
                .and_then(|kind| self.tabs.iter().position(|tab| tab.kind == kind))
                .unwrap_or_else(|| self.tabs.len().saturating_sub(1));
        }

        for tab in self.tabs.iter_mut() {
            let new = self.runtime.registry().events_since(tab.id, tab.seen);
            if new.is_empty() {
                // The elapsed time of a trace that is running ticks, so the
                // header is refreshed every frame.
                tab.detail.header = view_model::header_at(&tab.events, now);
                continue;
            }
            changed = true;
            if let Some(last) = new.last() {
                tab.seen = last.seq;
            }
            tab.events.extend(new);
            // The log of a trace is bounded, and so is the copy of it.
            let excess = tab.events.len().saturating_sub(trace::TRACE_EVENT_CAPACITY);
            if excess > 0 {
                tab.events.drain(..excess);
            }
            let dropped = self.runtime.registry().dropped(tab.id);
            tab.summary = view_model::summarise(tab.id, &tab.events, dropped);
            tab.detail = view_model::detail_at(&tab.events, now);
        }

        // A model that was downloaded is in the folder now, so the list of
        // models offers it. The paths of the sessions are compared with the
        // ones that were already seen, so the folder is read again only when a
        // model appears and never once a frame.
        let paths: Vec<String> = self
            .runtime
            .reports()
            .into_iter()
            .filter_map(|report| report.path)
            .collect();
        if paths.iter().any(|path| !self.loaded_paths.contains(path)) {
            self.loaded_paths = paths;
            self.refresh_library();
        }

        changed |= self.drain_turns();
        changed |= self.drain_probe();
        changed
    }

    /// Reads the newest measurement of the machine, and says whether a new one
    /// arrived.
    ///
    /// The machine is measured on a thread of its own: a probe starts a
    /// process and opens a CUDA context, which is far too much to do while a
    /// frame is painted. The window takes the newest sample that thread has
    /// delivered and never blocks for one.
    fn poll_resources(&mut self) -> bool {
        self.watch_resources();
        let Some(watcher) = &self.resources else {
            return false;
        };
        match watcher.latest() {
            Some(sample) => {
                self.sample = Some(sample);
                true
            }
            None => false,
        }
    }

    /// Starts the thread that measures the machine, and starts it again when
    /// the model that was opened is another file.
    ///
    /// The disk row of the stats is the volume of the file the model was read
    /// from, so a watcher is bound to the newest session — the one that is
    /// loading, the one that is ready and the one that was refused alike. A
    /// session that failed is still a model on a disk, and the row says what
    /// that disk is. The watcher it replaces is stopped and dropped on a thread
    /// of its own: a probe that is in flight must never hold a frame.
    fn watch_resources(&mut self) {
        let path = watched_path(&self.runtime.reports());
        if self.resources.is_some() && self.watched == path {
            return;
        }
        if let Some(old) = self.resources.take() {
            old.stop();
            let _ = std::thread::Builder::new()
                .name("barracuda-resources-retire".to_string())
                .spawn(move || drop(old));
        }
        self.watched = path.clone();
        self.resources = Some(ResourceWatcher::start(path, RESOURCE_INTERVAL));
        // The sample of the watcher that was replaced is about another model.
        self.sample = None;
    }

    /// Reads what the running turns of the conversations report.
    fn drain_turns(&mut self) -> bool {
        let mut changed = false;
        let mut ended_any = false;
        for tab in self.tabs.iter_mut() {
            let Some(mut turn) = tab.chat.turn.take() else {
                continue;
            };
            let (reported, ended) = drain_one(&mut turn, &mut tab.chat);
            changed |= reported;
            ended_any |= ended;
            if !ended {
                tab.chat.turn = Some(turn);
            }
        }
        // The turn of the endpoint of the product belongs to the session and
        // not to a tab, so it is drained here. Without this the reply of the
        // endpoint would never reach the conversation, and the turn would
        // stay set for ever.
        if let Some(mut turn) = self.client.chat.turn.take() {
            let (reported, ended) = drain_one(&mut turn, &mut self.client.chat);
            changed |= reported;
            ended_any |= ended;
            if !ended {
                self.client.chat.turn = Some(turn);
            }
        }
        if ended_any {
            drop_busy_notice(&mut self.notice);
        }
        // What a call really ran with is said in the bar, the way a load says
        // what it ran with: a note nobody can read is a note that was not
        // worth writing.
        let mut notes: Vec<String> = self
            .tabs
            .iter_mut()
            .flat_map(|tab| std::mem::take(&mut tab.chat.notes))
            .collect();
        notes.extend(std::mem::take(&mut self.client.chat.notes));
        if !notes.is_empty() {
            self.say(NoticeKind::Warning, notes.join("; "));
            changed = true;
        }
        changed
    }

    /// Reads what the probe of the endpoint of the product found.
    fn drain_probe(&mut self) -> bool {
        let Some(receiver) = self.client.probe.as_ref() else {
            return false;
        };
        match receiver.try_recv() {
            Ok(ClientProbe::Ready(health, models)) => {
                match health {
                    Ok(health) => {
                        self.client.health = Some(health);
                        self.client.models = models;
                        self.client.problem = None;
                    }
                    Err(e) => self.client.problem = Some(e.to_string()),
                }
                self.client.probe = None;
                true
            }
            Err(TryRecvError::Empty) => false,
            Err(TryRecvError::Disconnected) => {
                self.client.probe = None;
                true
            }
        }
    }

    /// Whether a load or a call is still running.
    fn busy(&self) -> bool {
        let running = self.tabs.iter().any(|tab| {
            // The tabs that are not traces — the endpoints and the client of
            // the endpoint — have no trace of their own, so they have no state
            // that could be running.
            if !matches!(tab.kind, TabKind::Trace(_)) {
                return false;
            }
            if !matches!(tab.summary.state, TraceState::Ready | TraceState::Failed) {
                return true;
            }
            tab.detail
                .calls
                .iter()
                .any(|call| !call.finished && call.error.is_none())
        });
        running
            || self.tabs.iter().any(|tab| tab.chat.turn.is_some())
            || self.client.chat.turn.is_some()
            || self.client.probe.is_some()
    }

    /// The size of the window, as it is now.
    fn remember_window(&mut self, ctx: &egui::Context) {
        let size = ctx.input(|input| input.viewport().inner_rect.map(|rect| rect.size()));
        if let Some(size) = size {
            if size.x > 1.0 && size.y > 1.0 {
                self.window = Some(WindowGeometry {
                    width: size.x,
                    height: size.y,
                });
            }
        }
    }

    /// The settings, saved.
    ///
    /// A settings file that could not be read is not written over: it is
    /// reported and left as it is.
    fn save_settings(&mut self) {
        if self.settings_problem.is_some() {
            return;
        }
        self.settings.theme = self.theme.name().to_string();
        self.settings.window = self.window.clone();
        if let Err(e) = self.settings.save(&self.settings_path) {
            eprintln!("barracuda: cannot save the settings: {e}");
        }
    }

    /// The reserve of the sessions that start from now on.
    ///
    /// The window, the runtime and the settings are told at once, so the three
    /// can never disagree about what the system keeps. A session that is
    /// already loading keeps the reserve it started with.
    fn set_reserve(&mut self, reserve: OsReserve) {
        self.reserve = reserve;
        self.runtime.set_reserve(reserve);
        crate::persist::set_reserve(&mut self.settings, reserve);
    }

    /// The URL of the endpoint of the product, when it is running.
    pub fn base_url(&self) -> Option<String> {
        self.server.as_ref().map(|server| server.base_url())
    }

    /// The settings of the product, as they are kept.
    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    /// The address the client of the window talks to, when the product serves
    /// an endpoint.
    pub fn client_endpoint(&self) -> Option<&endpoint_client::Endpoint> {
        self.client.endpoint.as_ref()
    }

    /// Why the client of the window has no endpoint, when it has none.
    pub fn client_problem(&self) -> Option<&str> {
        self.client.problem.as_deref()
    }

    /// The last thing the window said, when it said something.
    pub fn notice(&self) -> Option<&str> {
        self.notice.as_ref().map(|notice| notice.text.as_str())
    }

    /// What the last thing the window said is: a line that ran, a line to
    /// know, or a line that went wrong.
    pub fn notice_kind(&self) -> Option<NoticeKind> {
        self.notice.as_ref().map(|notice| notice.kind)
    }

    /// Says something in the notice bar, with what it is.
    fn say(&mut self, kind: NoticeKind, text: impl Into<String>) {
        self.notice = Some(Notice {
            text: text.into(),
            kind,
        });
    }

    /// The state of the session that is ready, as the pill of the top bar
    /// shows it.
    fn state_pill(&self) -> (&'static str, egui::Color32) {
        let palette = theme::palette(self.theme);
        let reports = self.runtime.reports();
        if reports.iter().any(|report| report.ready) {
            ("Ready", palette.accent)
        } else if reports.iter().any(|report| report.failure.is_some()) {
            ("Failed", palette.error)
        } else if reports.iter().any(|report| !report.acquired) {
            ("Loading", palette.warn)
        } else if reports.iter().any(|report| report.acquired) {
            // Nothing is loaded and nothing failed: what is left is a model
            // that was fetched and is waiting to be loaded.
            ("Downloaded", palette.accent)
        } else {
            ("No model", palette.dim)
        }
    }

    /// The top bar: the product, the model that is ready, the state and the
    /// URL of the endpoint.
    fn top_panel(&mut self, ctx: &egui::Context) {
        let mut load: Option<String> = None;
        let mut download = false;
        let mut stop = false;
        let mut unload = false;
        let mut refresh = false;
        let mut remove: Option<String> = None;
        let mut theme = self.theme;
        let mut about_open = self.about_open;
        let mut options_open = self.options_open;
        let mut run_open = self.run_open;
        let palette = theme::palette(self.theme);
        let (state, state_colour) = self.state_pill();
        let model = self
            .runtime
            .ready_report()
            .map(|report| report.model_id())
            .unwrap_or_else(|| "no model is loaded".to_string());
        let base_url = self.base_url();
        let problem = self.server_problem.clone();

        egui::TopBottomPanel::top("top").show(ctx, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new(branding::PRODUCT_NAME).strong());
                ui.add_space(10.0);
                // The status of the session, as a pill. The dot is painted
                // and not written: the font of the product carries no bullet
                // of that size, and a glyph it does not carry shows as a box.
                let (dot, _) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                ui.painter().circle_filled(dot.center(), 4.0, state_colour);
                ui.add_space(2.0);
                ui.label(egui::RichText::new(state).color(state_colour));
                ui.add_space(10.0);
                // The model that is ready: it is named once, here.
                ui.label(egui::RichText::new(model).strong());
            });
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Endpoint").color(palette.dim));
                match &base_url {
                    Some(url) => {
                        ui.label(egui::RichText::new(url).monospace().color(palette.accent));
                    }
                    None => {
                        let reason = problem.unwrap_or_else(|| "not running".to_string());
                        ui.colored_label(palette.error, reason);
                    }
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("About").clicked() {
                        about_open = true;
                    }
                    if ui.button("Run").clicked() {
                        run_open = true;
                    }
                    // The options of a run are in a window of their own: the
                    // row of the model is full at the size the window opens
                    // with, and a control there would take the field a model
                    // reference is typed in away.
                    if ui
                        .button("Options")
                        .on_hover_text(
                            "What the window does when it opens, and what happens when a session \
                             fails",
                        )
                        .clicked()
                    {
                        options_open = true;
                    }
                    egui::ComboBox::from_id_salt("theme")
                        .selected_text(theme.name())
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut theme, ThemeChoice::Dark, "Dark");
                            ui.selectable_value(&mut theme, ThemeChoice::Light, "Light");
                            ui.selectable_value(&mut theme, ThemeChoice::System, "System");
                        });
                });
            });
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Model").color(palette.dim));
                // The models that are on this machine are picked from a
                // dropdown, and a row shows the name of a model: the file it is
                // made from is not spelled out a second time.
                let current = self.model_input.trim().to_string();
                let (picked, _dropdown) = model_dropdown(ui, &palette, &self.library, &current);
                if let Some(reference) = picked {
                    self.model_input = reference;
                    // A model that was loaded before shows what its last load
                    // was asked for, so its values are not typed again.
                    let typed = self.model_input.clone();
                    self.fields_of_model(&typed);
                }
                if ui.button("Load").clicked() {
                    load = Some(self.model_input.clone());
                }
                // A call that is running is stopped, and a model that is in
                // memory is taken out of it. The two buttons are enabled by
                // what the sessions really are, so a button that would do
                // nothing is never offered.
                let busy = self.busy_session();
                let loaded = self.loaded_session();
                ui.add_enabled_ui(busy.is_some(), |ui| {
                    if ui
                        .button("Stop")
                        .on_hover_text("Stop the call that is running")
                        .clicked()
                    {
                        stop = true;
                    }
                });
                ui.add_enabled_ui(loaded.is_some(), |ui| {
                    if ui
                        .button("Unload")
                        .on_hover_text("Take the model out of memory; its log stays")
                        .clicked()
                    {
                        unload = true;
                    }
                });
                // A model that is not on this machine is named in the field
                // beside Download: the button fetches what that field holds,
                // the log of the download says how it goes, and the model
                // joins the dropdown once the transfer is over.
                let room = ui.available_width()
                    - trace_tab::buttons_width(ui, &["Download", "Refresh", "Delete"]);
                let width = model_field_width(room, ui.spacing().text_edit_width);
                ui.add(
                    egui::TextEdit::singleline(&mut self.download_input)
                        .desired_width(width)
                        .hint_text(DOWNLOAD_HINT),
                );
                if ui
                    .button("Download")
                    .on_hover_text("Fetch the model named in the field beside this button")
                    .clicked()
                {
                    download = true;
                }
                // A model that was put into the folder by hand is offered once
                // the folder is read again.
                if ui
                    .button("Refresh")
                    .on_hover_text("Read the folder of the models again")
                    .clicked()
                {
                    refresh = true;
                }
                // A model is taken out of the list, never off the disk: the
                // file is the copy the user paid for and it may be the only
                // one there is.
                let in_list = self
                    .library
                    .iter()
                    .any(|entry| entry.reference == self.model_input.trim());
                let mut delete = false;
                ui.add_enabled_ui(in_list, |ui| {
                    delete = ui
                        .button("Delete")
                        .on_hover_text("Take this model out of the list; the file stays on disk")
                        .clicked();
                });
                if delete {
                    remove = Some(self.model_input.trim().to_string());
                }
            });
            if let Some(problem) = &self.settings_problem {
                // The settings file could not be read, and it is not written
                // over either.
                ui.colored_label(palette.error, problem.as_str());
            }
            ui.add_space(4.0);
        });

        self.theme = theme;
        self.about_open = about_open;
        self.options_open = options_open;
        self.run_open = run_open;

        // The load is issued outside the panel, so that the runtime is not
        // touched while the interface is borrowed.
        if let Some(spec) = load {
            self.load(&spec);
        }
        if download {
            self.start_download();
        }
        if stop {
            self.stop_model();
        }
        if unload {
            self.unload_model();
        }
        if refresh {
            self.refresh_models();
        }
        if let Some(reference) = remove {
            self.delete_model(&reference);
        }
    }

    /// The window of the options of a run: what the window does when it opens
    /// and what happens when a session fails.
    ///
    /// The two choices are written the moment they change, so a window that is
    /// closed -- or that ends any other way -- starts the next run the way the
    /// user left it. They are in a window of their own because the row of the
    /// model is full at the size the window opens with.
    fn options_window(&mut self, ctx: &egui::Context) {
        if !self.options_open {
            return;
        }
        let palette = theme::palette(self.theme);
        let mut open = self.options_open;

        egui::Window::new("Options")
            .open(&mut open)
            .resizable(false)
            .show(ctx, |ui| {
                ui.set_max_width(OPTIONS_WIDTH);
                ui.label(egui::RichText::new("Start").strong());
                let mut run_on_start = self.settings.run_on_start;
                if ui
                    .checkbox(&mut run_on_start, "Run on start")
                    .on_hover_text(
                        "Load the model that ran last, with its saved settings, when the window \
                         opens",
                    )
                    .changed()
                {
                    self.set_run_on_start(run_on_start);
                }
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(
                            "Load the model that ran last, with the settings that were saved for \
                             it, when the window opens. With it off the window loads nothing and \
                             the model is loaded by hand.",
                        )
                        .color(palette.dim),
                    )
                    .wrap(),
                );
                ui.add_space(10.0);
                ui.label(egui::RichText::new("Recovery").strong());
                let mut retries = self.recover_retries();
                let before = retries;
                egui::ComboBox::from_id_salt("recover")
                    .width(RECOVER_WIDTH)
                    .selected_text(recover_label(retries))
                    .show_ui(ui, |ui| {
                        for choice in RECOVER_CHOICES {
                            ui.selectable_value(&mut retries, choice, recover_label(choice));
                        }
                    });
                if retries != before {
                    self.set_recover_retries(retries);
                }
                ui.add(
                    egui::Label::new(
                        egui::RichText::new(
                            "Load the model again when its session fails, after a wait that \
                             doubles from two seconds to a minute. A model or a setting that was \
                             refused is never loaded again, and taking the model out ends it.",
                        )
                        .color(palette.dim),
                    )
                    .wrap(),
                );
            });

        self.options_open = open;
    }

    /// The Run window: the mode and what the operating system keeps.
    ///
    /// The window itself is painted by the run tab, which decides everything
    /// outside a widget; the application measures the machine, hands the
    /// window what it measured and applies what the user asked for.
    fn run_window(&mut self, ctx: &egui::Context) {
        if !self.run_open {
            return;
        }
        // The machine is measured the first time the window is opened, and
        // never before: the window shows no number it did not measure.
        if self.machine.is_none() {
            self.machine = Some(Hardware::probe());
        }

        let palette = theme::palette(self.theme);
        let machine = self.machine.as_ref();
        let view = RunView {
            reserve: self.reserve,
            vram_total_bytes: machine
                .and_then(|machine| machine.gpus.first())
                .and_then(|gpu| gpu.total_vram_bytes),
            ram_total_bytes: machine.and_then(|machine| machine.host.total_ram_bytes),
        };
        let mut open = self.run_open;
        let mut asked: Option<OsReserve> = None;

        egui::Window::new("Run")
            .open(&mut open)
            .resizable(true)
            .show(ctx, |ui| {
                asked = run_tab::paint(ui, &palette, view);
            });

        // The reserve is applied outside the window, so the runtime is not
        // touched while the interface is borrowed.
        if let Some(reserve) = asked {
            self.set_reserve(reserve);
        }

        // The settings are written when the window is closed, so a drag does
        // not write the file once a frame.
        if self.run_open && !open {
            self.save_settings();
        }
        self.run_open = open;
    }

    /// The side panel: the list of the traces, newest first, and the section
    /// of the values the next load is made with.
    fn side_panel(&mut self, ctx: &egui::Context) {
        let rows: Vec<(usize, String, Option<TraceId>)> = self
            .tabs
            .iter()
            .enumerate()
            .rev()
            .map(|(index, tab)| {
                let id = match tab.kind {
                    TabKind::Trace(id) => Some(id),
                    _ => None,
                };
                (index, side_row(tab), id)
            })
            .collect();
        let selected = self.selected;
        let palette = theme::palette(self.theme);
        let mut reload: Option<String> = None;
        let mut delete: Option<TraceId> = None;

        egui::SidePanel::left("side")
            .exact_width(SIDEBAR_WIDTH)
            .show(ctx, |ui| {
                ui.label(egui::RichText::new("Traces").strong());
                ui.separator();
                egui::ScrollArea::vertical()
                    .id_salt("side-traces")
                    .show(ui, |ui| {
                        for (index, text, id) in &rows {
                            ui.horizontal(|ui| {
                                // The label is given a width of its own, so
                                // it wraps beside the button instead of
                                // taking the whole row and pushing the button
                                // out of the panel.
                                let reserved = if id.is_some() { DELETE_WIDTH } else { 0.0 };
                                let width = (ui.available_width() - reserved).max(60.0);
                                ui.vertical(|ui| {
                                    ui.set_max_width(width);
                                    if ui
                                        .selectable_label(*index == selected, text.as_str())
                                        .clicked()
                                    {
                                        self.selected = *index;
                                    }
                                });
                                // Only a session can be deleted: the two
                                // rows that are not traces belong to the
                                // window itself.
                                if let Some(id) = id {
                                    if ui
                                        .small_button("Delete")
                                        .on_hover_text(
                                            "Stop this session and remove it from the list",
                                        )
                                        .clicked()
                                    {
                                        delete = Some(*id);
                                    }
                                }
                            });
                        }
                    });
                reload = self.load_settings_section(ui, palette);
                self.settings_section(ui, palette);
            });
        if let Some(id) = delete {
            self.delete_session(id);
        }
        if let Some(spec) = reload {
            self.load(&spec);
        }
    }

    /// The settings of the product: where the models are kept.
    ///
    /// The folder is where a model is looked for and where one that is missing
    /// is downloaded. A model that is already on the machine is never fetched
    /// again, so a folder that holds the models the user has is a folder the
    /// product must be told about. Changing the folder does not move a file:
    /// the window says where the models are kept, and a model that is not in
    /// that folder is simply not found there.
    fn settings_section(&mut self, ui: &mut egui::Ui, palette: theme::Palette) {
        ui.add_space(10.0);
        ui.separator();
        ui.label(egui::RichText::new("Settings").strong());
        ui.label(
            egui::RichText::new(
                "Models are downloaded into this folder. Changing it does not move the models \
                 that are already on this machine.",
            )
            .color(palette.dim)
            .small(),
        );
        ui.label(egui::RichText::new("Model folder").color(palette.dim));
        let width = ui.available_width();
        ui.add(egui::TextEdit::singleline(&mut self.models_dir_input).desired_width(width));
        let mut apply: Option<String> = None;
        let mut default = false;
        ui.horizontal(|ui| {
            if ui
                .button("Use this folder")
                .on_hover_text("Keep the models in the folder that is typed")
                .clicked()
            {
                apply = Some(self.models_dir_input.clone());
            }
            if ui
                .button("Default")
                .on_hover_text("Keep the models where this product keeps them by default")
                .clicked()
            {
                default = true;
            }
        });
        if let Some(text) = apply {
            self.apply_models_dir(&text);
        }
        if default {
            self.use_default_models_dir();
        }

        ui.add_space(8.0);
        ui.label(egui::RichText::new("Endpoint").color(palette.dim));
        ui.label(
            egui::RichText::new(
                "Where the product listens. An address and a port, such as 127.0.0.1:8080, \
                 stays the same on every run; a port alone is a port on this machine.",
            )
            .color(palette.dim)
            .small(),
        );
        let width = ui.available_width();
        ui.add(egui::TextEdit::singleline(&mut self.endpoint_input).desired_width(width));
        let mut apply_endpoint: Option<String> = None;
        let mut free_port = false;
        // The two labels do not fit on one line of the sidebar, so the row
        // wraps and the second button keeps its whole label.
        ui.horizontal_wrapped(|ui| {
            if ui
                .button("Use this endpoint")
                .on_hover_text("Listen at the address that is typed, from now on")
                .clicked()
            {
                apply_endpoint = Some(self.endpoint_input.clone());
            }
            if ui
                .button("Free port")
                .on_hover_text("Let the system choose the port on every run")
                .clicked()
            {
                free_port = true;
            }
        });
        if let Some(text) = apply_endpoint {
            self.apply_endpoint(&text);
        }
        if free_port {
            self.use_default_endpoint();
        }
    }

    /// The section of the values the next load is made with.
    ///
    /// Every field holds a value: the default when nothing was asked for, and
    /// what was asked for of the last load of the model that is typed. A
    /// value is picked from the dropdown or typed, so a length that is not on
    /// the list is still available.
    ///
    /// The two kinds of value do not behave the same, and the section says so.
    /// The context window and the device shape the load itself, so a session
    /// that is running keeps what it was loaded with and the section offers to
    /// reload it. The budget and the sampling are values of the calls, so a
    /// value that was picked, or typed and left, is given to the sessions that
    /// are loaded and takes effect from the next call on.
    ///
    /// The model that is ready is returned when the section asks for it to be
    /// loaded again.
    fn load_settings_section(
        &mut self,
        ui: &mut egui::Ui,
        palette: theme::Palette,
    ) -> Option<String> {
        ui.add_space(10.0);
        ui.separator();
        ui.label(egui::RichText::new("Before loading").strong());
        ui.label(
            egui::RichText::new(
                "The context and the device shape the next load. The budget and the sampling \
                 take effect now.",
            )
            .color(palette.dim)
            .small(),
        );
        let facts = self.facts;
        let room = self.room_for(&facts);
        // The ceiling of the dropdown belongs to the attention path of the
        // model that is selected: a model whose attention runs outside the
        // CUDA attention kernel is offered every length as it is.
        let cap = facts.attention_position_cap.unwrap_or(usize::MAX);
        let context_choices = choices::context_choices(&facts, room, cap);
        let budget_choices = choices::budget_choices(self.budget_context());
        let mut context_picked = false;
        let mut calls_picked = false;
        let mut calls_editing = false;

        egui::Grid::new("load-settings")
            .num_columns(2)
            .spacing([8.0, 6.0])
            .show(ui, |ui| {
                context_picked = ladder_row(
                    ui,
                    "load-context",
                    "Context",
                    &mut self.context_input,
                    &context_choices,
                    palette,
                )
                .picked;
                let row = ladder_row(
                    ui,
                    "load-max-tokens",
                    "Max tokens",
                    &mut self.max_tokens_input,
                    &budget_choices,
                    palette,
                );
                calls_picked |= row.picked;
                calls_editing |= row.editing;
                let row = choice_row(
                    ui,
                    "load-temperature",
                    "Temperature",
                    &mut self.temperature_input,
                    TEMPERATURE_CHOICES,
                    palette,
                );
                calls_picked |= row.picked;
                calls_editing |= row.editing;
                let row = choice_row(
                    ui,
                    "load-top-p",
                    "Top-p",
                    &mut self.top_p_input,
                    TOP_P_CHOICES,
                    palette,
                );
                calls_picked |= row.picked;
                calls_editing |= row.editing;
                choice_row(
                    ui,
                    "load-device",
                    "Device",
                    &mut self.device_input,
                    DEVICE_CHOICES,
                    palette,
                );
            });

        if facts.native_context.is_none() {
            ui.label(
                egui::RichText::new(
                    "The context this model was trained for is not known until the model is \
                     fetched, so the whole ladder is offered.",
                )
                .color(palette.dim)
                .small(),
            );
        }
        if context_picked {
            // A window that was picked never rewrites the budget beside it:
            // the fields are the user's, and a call that cannot produce the
            // whole budget says what it produced.
            self.note_load_fields();
        }

        // What the fields hold is kept the moment it changes, so a window that
        // is closed -- or that ends any other way -- starts the next run with
        // it. A value the product set in a field is not a change of the user,
        // so it is not written.
        let fields = self.load_fields();
        if fields != self.load_fields_seen {
            self.remember_load_fields();
            self.load_fields_seen = fields;
        }

        // A value of a call that was picked, or that was typed and left, is
        // given to the sessions that are loaded. A field that is still being
        // typed in is not a value yet.
        let fields = self.call_fields();
        if calls_picked || (!calls_editing && self.applied_calls.as_ref() != Some(&fields)) {
            self.apply_call_defaults();
        }

        // The context of a session that is ready is the context it was loaded
        // with, so a different one is a reload away.
        let ready = self.runtime.ready_report();
        let asked = parse_context(&self.context_input).0;
        if let Some(report) = &ready {
            if asked != report.context {
                let running = report
                    .context
                    .map(|context| context.to_string())
                    .unwrap_or_else(|| "unknown".to_string());
                let text = match asked {
                    Some(asked) => format!(
                        "The session that is ready runs at {running} tokens. Reload it to run at \
                         {asked}."
                    ),
                    None => format!(
                        "The session that is ready runs at {running} tokens. Reload it to leave \
                         the context to the tuner."
                    ),
                };
                ui.label(egui::RichText::new(text).color(palette.dim).small());
                if ui.button("Reload").clicked() {
                    return Some(self.model_input.trim().to_string());
                }
            }
        }
        None
    }

    /// The central panel: the tab of the selected subject.
    fn central_panel(&mut self, ctx: &egui::Context) {
        let palette = theme::palette(self.theme);
        let notice = self.notice.clone();
        let selected = self.selected;
        let kind = self.tabs.get(selected).map(|tab| tab.kind);

        if let Some(notice) = notice {
            egui::TopBottomPanel::bottom("notice").show(ctx, |ui| {
                ui.colored_label(notice_colour(notice.kind, palette), notice.text);
            });
        }

        match kind {
            Some(TabKind::Endpoints) => self.endpoints_panel(ctx, palette),
            Some(TabKind::Client) => self.client_panel(ctx, palette),
            Some(TabKind::Trace(id)) => self.trace_panel(ctx, palette, id),
            None => {
                egui::CentralPanel::default().show(ctx, |ui| {
                    ui.heading("No trace yet");
                    ui.label("Load a model to start one. Every load has a tab of its own.");
                });
            }
        }
    }

    /// The tab of a trace.
    fn trace_panel(&mut self, ctx: &egui::Context, palette: theme::Palette, id: TraceId) {
        let Some(index) = self.index_of(id) else {
            return;
        };
        let summary = self.tabs[index].summary.clone();
        let detail = self.tabs[index].detail.clone();
        let report = self.runtime.report(id);
        // The call that is running. The one the window started carries the
        // tokens of its prompt; a call the endpoint of the product serves for
        // another client is watched through the events of the trace, which do
        // not say how many tokens the prompt had. Either way the moment the
        // call started is the one the trace recorded, not the one the window
        // happened to read the event at.
        let mut live = self.tabs[index].chat.live;
        if let Some(from_events) = view_model::running_call(&self.tabs[index].events) {
            match live.as_mut() {
                Some(live) => live.started = from_events.started,
                None => live = Some(from_events),
            }
        }
        let extras = trace_tab::StatsExtras {
            live: live.as_ref(),
            resources: self.sample.as_ref(),
            now: SystemTime::now(),
        };
        let tab = &mut self.tabs[index];
        let chat = &mut tab.chat;
        let log = &mut tab.log;
        let mut action: Option<Action> = None;

        egui::CentralPanel::default().show(ctx, |ui| {
            action = trace_tab::paint(
                ui,
                &palette,
                &summary,
                &detail,
                report.as_ref(),
                extras,
                &mut chat.conversation,
                &mut chat.input,
                log,
                id,
            );
        });

        if let Some(action) = action {
            self.apply(action, id);
        }
    }

    /// The tab of the endpoints of the product.
    fn endpoints_panel(&mut self, ctx: &egui::Context, palette: theme::Palette) {
        let base_url = self.base_url();
        let problem = self.server_problem.clone();
        let origin = self.server.as_ref().map(|server| server.origin());

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.label(egui::RichText::new("Endpoints").strong());
            ui.add_space(4.0);
            match (&base_url, &origin) {
                (Some(url), Some(origin)) => {
                    ui.label(
                        egui::RichText::new("The endpoint serves the model that is ready.")
                            .color(palette.dim),
                    );
                    ui.add_space(4.0);
                    theme::panel(ui.style(), &palette)
                        .inner_margin(egui::Margin::symmetric(10.0, 8.0))
                        .show(ui, |ui| {
                            ui.label(egui::RichText::new("Base URL").color(palette.dim));
                            ui.label(egui::RichText::new(url).monospace().color(palette.accent));
                            ui.add_space(6.0);
                            for (path, description) in server::ENDPOINTS {
                                ui.horizontal(|ui| {
                                    let url = format!("{origin}{path}");
                                    ui.monospace(url.as_str());
                                    ui.label(egui::RichText::new(description).color(palette.dim));
                                    if ui.button("Copy").clicked() {
                                        ui.ctx().copy_text(url);
                                    }
                                });
                            }
                        });
                }
                _ => {
                    ui.colored_label(palette.error, "the endpoint of the product is not running");
                    if let Some(problem) = problem {
                        ui.colored_label(palette.error, problem);
                    }
                    ui.label(
                        egui::RichText::new(
                            "The endpoint starts with the window. Its address is the one the \
                             listener bound, and it is written to the endpoint file of the \
                             product.",
                        )
                        .color(palette.dim),
                    );
                }
            }
        });
    }

    /// The tab of the client of the endpoint of the product.
    ///
    /// The window talks to the endpoint of the product over HTTP, the way any
    /// other client would, so what the panel shows is what that endpoint
    /// answered. When the endpoint could not start there is no address, and
    /// the panel says so instead of naming one.
    fn client_panel(&mut self, ctx: &egui::Context, palette: theme::Palette) {
        let endpoint = self.client.endpoint.clone();
        let health = self.client.health.clone();
        let models: Vec<String> = self
            .client
            .models
            .iter()
            .map(|model| model.id.clone())
            .collect();
        let problem = self.client.problem.clone();
        let probing = self.client.probe.is_some();
        let conversation = &self.client.chat.conversation;
        let input = &mut self.client.chat.input;
        let mut action: Option<Action> = None;

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.label(egui::RichText::new("Endpoint client").strong());
            ui.add_space(4.0);
            ui.label(
                egui::RichText::new(
                    "This panel asks the endpoint of the product over HTTP, the way any other \
                     client would. What it shows is what that endpoint answered.",
                )
                .color(palette.dim),
            );
            ui.add_space(4.0);
            match &endpoint {
                Some(endpoint) => {
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("Address").color(palette.dim));
                        ui.monospace(endpoint.base.as_str());
                        if ui.button("Connect").clicked() {
                            action = Some(Action::ClientConnect);
                        }
                        if probing {
                            ui.colored_label(palette.dim, "connecting…");
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label(egui::RichText::new("State").color(palette.dim));
                        match (&health, &problem) {
                            (Some(health), _) => {
                                let ready = match health.ready {
                                    Some(ready) => ready,
                                    None => false,
                                };
                                ui.colored_label(
                                    if ready { palette.accent } else { palette.warn },
                                    health.status.clone().unwrap_or_else(|| "ok".to_string()),
                                );
                                if let Some(model) = &health.model {
                                    ui.label(egui::RichText::new(model).strong());
                                }
                            }
                            (None, Some(problem)) => {
                                ui.colored_label(palette.error, problem.as_str());
                            }
                            (None, None) => {
                                ui.colored_label(palette.dim, "not connected");
                            }
                        }
                        if !models.is_empty() {
                            ui.label(egui::RichText::new("Models").color(palette.dim));
                            ui.label(models.join(", "));
                        }
                    });
                }
                None => {
                    ui.colored_label(palette.error, "the endpoint of the product is not running");
                    if let Some(problem) = &problem {
                        ui.colored_label(palette.error, problem.as_str());
                    }
                    ui.label(
                        egui::RichText::new(
                            "The endpoint starts with the window. There is nothing to talk to \
                             until it does, and the panel never names an address of its own.",
                        )
                        .color(palette.dim),
                    );
                }
            }
            ui.add_space(6.0);

            if let Some(sent) =
                trace_tab::paint_chat(ui, &palette, conversation, input, "endpoint-client-chat")
            {
                action = Some(sent);
            }
        });

        if let Some(action) = action {
            self.apply_client(action);
        }
    }

    /// What the application does with an action of the tab of a trace.
    fn apply(&mut self, action: Action, id: TraceId) {
        match action {
            Action::Chat(message) => self.send_chat(id, &message),
            Action::ClearChat => {
                if let Some(index) = self.index_of(id) {
                    self.tabs[index].chat.conversation.clear();
                }
            }
            Action::Follow => {
                if let Some(index) = self.index_of(id) {
                    self.tabs[index].log.follow = true;
                }
            }
            Action::ExportLog => self.export_log(id),
            Action::ClientConnect => self.probe_client(),
        }
    }

    /// Saves what happened in a session to a file the user chooses.
    ///
    /// The events written are the ones the registry still holds: a log that
    /// was full dropped its oldest rows, and the export is of what is there,
    /// never of rows the product no longer has. A dialog that is cancelled
    /// saves nothing and says nothing; a file that cannot be written says why.
    fn export_log(&mut self, id: TraceId) {
        let Some(handle) = self.runtime.registry().handle(id) else {
            self.say(NoticeKind::Error, "there is no trace to export");
            return;
        };
        let events = handle.events();
        let now = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map(|since| since.as_secs())
            .unwrap_or(0);
        let offered = dialog::default_file_name(id.0, now);
        let Some(path) = dialog::save_file("Export log", &offered) else {
            return;
        };
        match write_log(&path, &events) {
            Ok(()) => self.notice = None,
            Err(e) => self.say(
                NoticeKind::Error,
                format!("cannot save the log to {}: {e}", path.display()),
            ),
        }
    }

    /// What the application does with an action of the tab of the client of
    /// the endpoint of the product.
    fn apply_client(&mut self, action: Action) {
        match action {
            Action::Chat(message) => self.send_client(&message),
            Action::ClearChat => self.client.chat.conversation.clear(),
            Action::ClientConnect => self.probe_client(),
            Action::Follow => {}
            // The panel of the client paints no stats, so it has no button
            // that asks for a log to be saved: the session it talks to is the
            // endpoint of the product, whose trace has a tab of its own.
            Action::ExportLog => {}
        }
    }

    /// Sends a message of the conversation of a trace.
    fn send_chat(&mut self, id: TraceId, message: &str) {
        let Some(index) = self.index_of(id) else {
            return;
        };
        if self.tabs[index].chat.turn.is_some() {
            self.say(NoticeKind::Warning, "the model is still answering");
            return;
        }
        let prompt = self.tabs[index].chat.conversation.push_user(message);
        let (sender, receiver) = channel();
        let session_max_tokens = self.runtime.report(id).and_then(|report| report.max_tokens);
        match self
            .runtime
            .call_streaming(id, &prompt, window_params(session_max_tokens), sender)
        {
            Ok(()) => {
                self.tabs[index].chat.turn = Some(Turn::Local(receiver));
                // The message was sent, so the field it was typed in is empty
                // again. A message that was refused stays where it was typed.
                self.tabs[index].chat.input.clear();
                self.notice = None;
            }
            Err(e) => {
                // The turn never ran, so the message that was just added is
                // taken back: it is still in the field, and sending it again
                // must send it once.
                self.tabs[index].chat.conversation.retract_user();
                self.tabs[index].chat.conversation.fail(&e.to_string());
                self.say(NoticeKind::Error, e.to_string());
            }
        }
    }

    /// Sends a message of the conversation of the endpoint of the product.
    ///
    /// A message that cannot be sent — because the product serves no endpoint
    /// — never joins the conversation: it stays where it was typed, so sending
    /// it again sends it once.
    fn send_client(&mut self, message: &str) {
        if self.client.chat.turn.is_some() {
            self.say(NoticeKind::Warning, "the endpoint is still answering");
            return;
        }
        let Some(endpoint) = self.client.endpoint.clone() else {
            self.say(
                NoticeKind::Error,
                "the endpoint of the product is not running",
            );
            return;
        };
        let model = self.client.models.first().map(|model| model.id.clone());
        let request = client_request(&mut self.client.chat.conversation, message, model);
        let (sender, receiver) = channel();
        let tokens = sender.clone();
        // The call runs on a thread of its own: the window never waits for
        // the network.
        let _ = std::thread::Builder::new()
            .name("barracuda-endpoint-client".to_string())
            .spawn(move || {
                let result = endpoint_client::chat_stream(&endpoint, &request, |token| {
                    let _ = tokens.send(ClientTurn::Token(token.to_string()));
                });
                let _ = sender.send(ClientTurn::Done(result));
            });
        self.client.chat.turn = Some(Turn::Client(receiver));
        // The message was sent, so the field it was typed in is empty again.
        self.client.chat.input.clear();
        self.notice = None;
    }

    /// Asks the endpoint of the product about itself, on a thread of its own.
    fn probe_client(&mut self) {
        if self.client.probe.is_some() {
            return;
        }
        let Some(endpoint) = self.client.endpoint.clone() else {
            self.say(
                NoticeKind::Error,
                "the endpoint of the product is not running",
            );
            return;
        };
        let (sender, receiver) = channel();
        let _ = std::thread::Builder::new()
            .name("barracuda-endpoint-probe".to_string())
            .spawn(move || {
                let health = endpoint_client::health(&endpoint);
                let models = match &health {
                    Ok(_) => endpoint_client::models(&endpoint).unwrap_or_default(),
                    Err(_) => Vec::new(),
                };
                let _ = sender.send(ClientProbe::Ready(health, models));
            });
        self.client.probe = Some(receiver);
    }
}

/// How many tokens a reply of the endpoint of the product may hold.
const CLIENT_MAX_TOKENS: usize = 256;

/// The request of one turn of the endpoint of the product.
///
/// The message of the user joins the history *before* the request is built, so
/// the endpoint is asked the question that was just typed. A request built
/// from the history alone would carry every turn but the newest one, and the
/// first message of a conversation would send no message at all.
fn client_request(
    conversation: &mut chat::Conversation,
    message: &str,
    model: Option<String>,
) -> endpoint_client::ChatRequest {
    conversation.push_user(message);
    endpoint_client::ChatRequest {
        model,
        messages: conversation.messages().to_vec(),
        max_tokens: Some(CLIENT_MAX_TOKENS),
        temperature: None,
        top_p: None,
        seed: None,
        stream: true,
    }
}

/// The model file the disk row of the stats is about.
///
/// The reports come newest first, so this is the file of the session that was
/// started last — the one that is loading, the one that is ready or the one
/// that was refused. A session that has no file yet has no disk row.
fn watched_path(reports: &[SessionReport]) -> Option<PathBuf> {
    reports
        .first()
        .and_then(|report| report.path.clone())
        .map(PathBuf::from)
}

/// Drops the line that says a turn is still running, when the turn has ended.
///
/// A message sent while the model was answering is refused with that line. The
/// answer has arrived by the time the turn ends, so the line that said to wait
/// would only be wrong from then on — and a red line under a finished answer
/// reads as a failure that never happened. A line about anything else is left
/// where it is.
fn drop_busy_notice(notice: &mut Option<Notice>) {
    if matches!(
        notice.as_ref().map(|notice| notice.text.as_str()),
        Some("the model is still answering") | Some("the endpoint is still answering")
    ) {
        *notice = None;
    }
}

/// The colour a line of the notice bar is painted in.
///
/// What ran is green, what the user should know is the colour of a warning,
/// and what went wrong is red. A line that says "the session runs at 12288
/// tokens" is painted as a thing to know and never as a failure.
fn notice_colour(kind: NoticeKind, palette: theme::Palette) -> egui::Color32 {
    match kind {
        NoticeKind::Success => palette.ok,
        NoticeKind::Warning => palette.warn,
        NoticeKind::Error => palette.error,
    }
}

/// Writes the events of a trace to a file, as JSON Lines.
///
/// One event is one line, so the file can be read by anything that reads JSON
/// and compared with another export of the same trace. A path that cannot be
/// written is an error the caller reports; nothing here panics.
fn write_log(path: &Path, events: &[Event]) -> std::io::Result<()> {
    std::fs::write(path, trace::to_jsonl(events))
}

impl Tab {
    /// A tab of a subject.
    fn new(kind: TabKind, id: TraceId) -> Tab {
        Tab {
            kind,
            id,
            seen: 0,
            events: Vec::new(),
            summary: view_model::summarise(id, &[], 0),
            detail: view_model::detail(&[]),
            chat: ChatState::new(),
            log: trace_tab::LogScroll::default(),
        }
    }
}

impl ChatState {
    /// A chat with no turns.
    fn new() -> ChatState {
        ChatState {
            conversation: chat::Conversation::new(),
            input: String::new(),
            turn: None,
            live: None,
            notes: Vec::new(),
        }
    }
}

/// What a call of the local runtime reports, applied to a chat.
///
/// The answer says whether the event ended the turn. A turn that already
/// reported its end is never failed afterwards.
///
/// The live numbers of the call are kept beside the conversation: the tokens
/// of the prompt the runtime counted, the tokens produced so far and the
/// moment the call began. They are there while the call runs and gone when it
/// ends, so the stats never show a call that is not running.
fn apply_local(chat: &mut ChatState, event: CallEvent) -> bool {
    match event {
        CallEvent::Started { prompt_tokens } => {
            chat.live = Some(LiveCall {
                prompt_tokens: Some(prompt_tokens),
                tokens: 0,
                started: SystemTime::now(),
            });
            false
        }
        CallEvent::Note { text } => {
            // A note says what the call really ran with; it is shown with the
            // conversation, and it never ends the turn.
            chat.notes.push(text);
            false
        }
        CallEvent::Token { text, .. } => {
            chat.conversation.push_token(&text);
            if let Some(live) = chat.live.as_mut() {
                live.tokens = live.tokens.saturating_add(1);
            }
            false
        }
        CallEvent::Finished { timings, stop, .. } => {
            chat.conversation
                .finish(chat::Timings::measured(&timings), Some(stop));
            chat.live = None;
            true
        }
        CallEvent::Refused(reason) | CallEvent::Failed(reason) => {
            chat.conversation.fail(&reason);
            chat.live = None;
            true
        }
    }
}

/// What a turn of the endpoint of the product reports, applied to a chat.
///
/// The answer says whether the event ended the turn.
fn apply_client_turn(chat: &mut ChatState, event: ClientTurn) -> bool {
    match event {
        ClientTurn::Token(text) => {
            chat.conversation.push_token(&text);
            false
        }
        ClientTurn::Done(Ok(reply)) => {
            // The reason is the one the endpoint reported, and a reason the
            // product does not know stays unknown.
            let stop = reply.finish_reason.as_deref().and_then(StopReason::parse);
            chat.conversation.finish(reply.timings(), stop);
            true
        }
        ClientTurn::Done(Err(e)) => {
            chat.conversation.fail(&e.to_string());
            true
        }
    }
}

/// Reads what one running turn reports, and says whether the turn is over.
///
/// The turn is over when it reported its own end — a finished call, a refusal
/// or a failure — or when its sender is gone without a word. A turn that
/// already reported its end is never failed by the sender going away: the
/// sender of a finished call is dropped as soon as the call is over, and that
/// is not a failure. Only a turn that ended without saying anything is failed.
fn drain_one(turn: &mut Turn, chat: &mut ChatState) -> (bool, bool) {
    let mut changed = false;
    let mut ended = false;
    loop {
        match turn.try_next() {
            Ok(TurnEvent::Local(event)) => {
                changed = true;
                ended |= apply_local(chat, event);
            }
            Ok(TurnEvent::Client(event)) => {
                changed = true;
                ended |= apply_client_turn(chat, event);
            }
            Err(TryRecvError::Empty) => return (changed, ended),
            Err(TryRecvError::Disconnected) => {
                if !ended {
                    chat.conversation.fail("the turn ended without an answer");
                    chat.live = None;
                    changed = true;
                }
                return (changed, true);
            }
        }
    }
}

/// The row of a trace in the side list: its label, its state and its elapsed
/// time.
///
/// The tabs that are not traces — the endpoints and the client of the
/// endpoint — have no trace of their own, so they are named and nothing else:
/// a state that belongs to no trace would be a word without a meaning.
fn side_row(tab: &Tab) -> String {
    if !matches!(tab.kind, TabKind::Trace(_)) {
        return summary_title(tab);
    }
    let mut row = format!(
        "{}  [{}]",
        trace_tab::short_label(&summary_title(tab)),
        tab.summary.state.label()
    );
    // The elapsed time is in the header of the trace, which the view model
    // built.
    if let Some((_, elapsed)) = tab
        .detail
        .header
        .iter()
        .find(|(label, _)| label == "Elapsed")
    {
        row.push_str(&format!("  {elapsed}"));
    }
    row
}

/// The title of a trace, as the side list shows it.
fn summary_title(tab: &Tab) -> String {
    if let TabKind::Endpoints = tab.kind {
        return "Endpoints".to_string();
    }
    if let TabKind::Client = tab.kind {
        return "Endpoint client".to_string();
    }
    tab.summary.title.clone()
}

impl eframe::App for BarracudaApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        theme::apply(ctx, self.theme);
        self.remember_window(ctx);
        self.wake_on_new_events(ctx);
        // The header of the model that is typed is read once, when the window
        // paints, and never in the constructor: a window that is built does
        // not touch the disk.
        let known = self.facts;
        self.refresh_facts();
        if self.facts != known {
            let facts = self.facts;
            let model = self.model_input.trim().to_string();
            self.apply_facts(facts, &model);
        }

        let changed = self.poll();
        // A worker that ended without a word leaves a session that reads as a
        // load that is still running for ever: it is marked here, so the
        // window shows the failure whether or not the model is loaded again.
        self.runtime.note_dead_workers();
        self.tick_recovery();
        // The machine is measured for the stats panel, whether or not a trace
        // has anything new: what the model uses must be visible at all times.
        let measured = self.poll_resources();
        if !self.started {
            self.start();
        }
        self.note_running_model();

        self.top_panel(ctx);
        self.side_panel(ctx);
        self.central_panel(ctx);
        self.run_window(ctx);
        self.options_window(ctx);
        let base_url = self.base_url();
        let mut about_open = self.about_open;
        about::window(ctx, &mut about_open, base_url);
        self.about_open = about_open;

        if changed || measured {
            // Something happened, so the next frame comes at once.
            ctx.request_repaint();
        }
        if self.busy() {
            // A load or a call is running, so the interface keeps looking.
            ctx.request_repaint_after(BUSY_POLL);
        }
        // A window that shows the work of an endpoint must never fall behind
        // it: the endpoint serves calls while nothing in the window moves, and
        // a frame that is never asked for would never show them. The notifier
        // wakes the window for every new event; this is the net under it, for
        // a notification that was dropped or a thread that could not start.
        ctx.request_repaint_after(IDLE_POLL);
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.save_settings();
        self.runtime.shutdown();
    }
}

/// The model the product starts with: the one the settings name, or the
/// built-in default.
fn startup_model(settings: &Settings) -> String {
    crate::persist::startup_model(settings)
}

/// The window the entries of the budget dropdown are measured against.
///
/// The window the Context field asks for is the one that decides: a length that
/// was picked is the window the next load asks for, and the budget is chosen
/// beside it. The shortest window a session that is ready runs at is the answer
/// only when the field leaves the window to the tuner, because then that window
/// is the one that is known.
fn budget_window(asked: Option<usize>, running: Option<usize>) -> Option<usize> {
    asked.or(running)
}

#[cfg(test)]
mod tests {
    use super::{
        budget_window, client_request, drain_one, drop_busy_notice, dropdown_label, library_height,
        model_dropdown, model_field_width, notice_colour, parse_context, parse_device,
        parse_max_tokens, parse_temperature, parse_top_p, startup_model, watched_path,
        window_params, write_log, BarracudaApp, ChatState, ClientTurn, Entry, Notice, NoticeKind,
        ThemeChoice, Turn, DEFAULT_WINDOW, DEVICE_CHOICES, LIBRARY_ROW_HEIGHT, MIN_WINDOW,
        MODEL_DROPDOWN_WIDTH, SIDEBAR_WIDTH, TEMPERATURE_CHOICES, TOP_P_CHOICES, WINDOW_CHROME,
        WINDOW_ITEM_SPACING,
    };
    use crate::chat;
    use crate::choices::{self, Facts};
    use crate::endpoint_client;
    use crate::persist::Settings;
    use crate::recovery::Retries;
    use crate::runtime::{
        CallEvent, CallParams, LoadOptions, Runtime, SessionReport, StopReason, UNTIL_CONTEXT_FULL,
    };
    use crate::tuning::BackendChoice;
    use crate::ui::theme;
    use crate::ui::trace_tab;
    use model::{OsReserve, RunMode};
    use std::path::PathBuf;
    use std::sync::mpsc::channel;
    use std::sync::Arc;
    use trace::TraceId;

    #[test]
    fn the_smallest_window_leaves_room_for_every_row_of_a_trace() {
        // The rows of a trace are the facts, the conversation and the log, and
        // each keeps a smallest height of its own, with the gaps between them.
        // What is left of the height of the window goes to the top bar and to
        // the margins of the central panel.
        let rows = trace_tab::min_tab_height(WINDOW_ITEM_SPACING);
        assert!(
            MIN_WINDOW.1 - WINDOW_CHROME >= rows,
            "the smallest window leaves {} px for rows that need {rows} px",
            MIN_WINDOW.1 - WINDOW_CHROME
        );
        assert!(DEFAULT_WINDOW.0 >= MIN_WINDOW.0);
        assert!(DEFAULT_WINDOW.1 >= MIN_WINDOW.1);
    }

    #[test]
    fn the_model_field_is_twice_the_default_width_when_there_is_room() {
        // A reference is long: a repository, a file name and a quantisation.
        assert_eq!(model_field_width(900.0, 280.0), 560.0);
    }

    #[test]
    fn the_model_field_never_takes_more_than_the_row_has() {
        assert_eq!(model_field_width(300.0, 280.0), 300.0);
        assert_eq!(model_field_width(0.0, 280.0), 0.0);
    }

    /// Lays a row of the window out the way the window does, and gives back
    /// what the row measured.
    fn measure(f: impl FnOnce(&mut egui::Ui) -> egui::Response) -> egui::Rect {
        let ctx = egui::Context::default();
        // The harness of egui empties the fonts, and a row measured without
        // fonts is a row whose text takes no room at all.
        ctx.set_fonts(egui::FontDefinitions::default());
        // A frame may be laid out more than once, and the row is measured by
        // the first pass: what a row measures does not change between passes.
        let mut once = Some(f);
        let mut rect = egui::Rect::NOTHING;
        let _ = ctx.run(egui::RawInput::default(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                if let Some(f) = once.take() {
                    rect = f(ui).rect;
                }
            });
        });
        rect
    }

    /// The name of a model of a folder of its own, which is the longest kind.
    const LONG_MODEL: &str = "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002";

    #[test]
    fn the_dropdown_of_the_models_is_as_wide_as_it_is_told_to_be() {
        // The buttons that follow the dropdown stand in the row of the model,
        // and a dropdown wider than it was given pushes the last of them out
        // of the window.
        let palette = theme::palette(ThemeChoice::Dark);
        let library = vec![Entry {
            reference: LONG_MODEL.to_string(),
            label: LONG_MODEL.to_string(),
            origin: crate::library::Origin::InFolder,
            on_disk: true,
        }];
        let rect = measure(|ui| {
            let (_picked, response) = model_dropdown(ui, &palette, &library, LONG_MODEL);
            response
        });
        assert!(
            rect.width() <= MODEL_DROPDOWN_WIDTH + 0.5,
            "the dropdown is {} px wide and was given {MODEL_DROPDOWN_WIDTH} px",
            rect.width()
        );
    }

    #[test]
    fn a_combo_box_grows_past_the_width_it_is_given() {
        // What the dropdown above is built against: egui reads the width of a
        // combo box as a minimum, so a name longer than it widens the button.
        let rect = measure(|ui| {
            egui::ComboBox::from_id_salt("probe")
                .width(MODEL_DROPDOWN_WIDTH)
                .selected_text(LONG_MODEL)
                .show_ui(ui, |ui| {
                    ui.label("a row");
                })
                .response
        });
        assert!(
            rect.width() > MODEL_DROPDOWN_WIDTH + 1.0,
            "the button is {} px wide and was given {MODEL_DROPDOWN_WIDTH} px",
            rect.width()
        );
    }

    #[test]
    fn a_short_name_still_fills_the_dropdown() {
        // A name that fits is not cut, and the button keeps the width it was
        // given rather than shrinking to the name.
        let palette = theme::palette(ThemeChoice::Dark);
        let library = vec![Entry {
            reference: "Qwen3-0.6B-IQ4_XS".to_string(),
            label: "Qwen3-0.6B-IQ4_XS".to_string(),
            origin: crate::library::Origin::InFolder,
            on_disk: true,
        }];
        let rect = measure(|ui| {
            let (_picked, response) = model_dropdown(ui, &palette, &library, "Qwen3-0.6B-IQ4_XS");
            response
        });
        assert!(
            rect.width() <= MODEL_DROPDOWN_WIDTH + 0.5,
            "the dropdown is {} px wide",
            rect.width()
        );
        assert!(
            rect.width() > MODEL_DROPDOWN_WIDTH - 40.0,
            "the dropdown shrank to {} px",
            rect.width()
        );
    }

    #[test]
    fn a_finished_call_is_not_failed_when_its_sender_goes_away() {
        let mut state = ChatState::new();
        state.conversation.push_user("hello");
        let (sender, receiver) = channel();
        sender
            .send(CallEvent::Token {
                index: 0,
                text: "hi".to_string(),
            })
            .unwrap();
        sender
            .send(CallEvent::Finished {
                tokens: 1,
                timings: trace::CallTimings::default(),
                stop: crate::runtime::StopReason::EndOfText,
            })
            .unwrap();
        // The worker drops the sink as soon as the call is over.
        drop(sender);
        let mut turn = Turn::Local(receiver);
        let (changed, ended) = drain_one(&mut turn, &mut state);
        assert!(changed);
        assert!(ended);
        assert_eq!(
            state.conversation.error(),
            None,
            "a finished call is not a failure"
        );
        assert_eq!(state.conversation.messages().len(), 2);
        assert_eq!(state.conversation.messages()[1].content, "hi");
    }

    #[test]
    fn a_turn_that_ends_without_a_word_is_a_failure() {
        let mut state = ChatState::new();
        state.conversation.push_user("hello");
        let (sender, receiver) = channel::<CallEvent>();
        drop(sender);
        let mut turn = Turn::Local(receiver);
        let (changed, ended) = drain_one(&mut turn, &mut state);
        assert!(changed);
        assert!(ended);
        assert_eq!(
            state.conversation.error(),
            Some("the turn ended without an answer")
        );
    }

    #[test]
    fn the_reply_of_the_endpoint_of_the_product_reaches_the_conversation() {
        let mut state = ChatState::new();
        state.conversation.push_user("hello");
        let (sender, receiver) = channel();
        sender.send(ClientTurn::Token("hi".to_string())).unwrap();
        sender
            .send(ClientTurn::Done(Ok(endpoint_client::Reply::default())))
            .unwrap();
        drop(sender);
        let mut turn = Turn::Client(receiver);
        let (changed, ended) = drain_one(&mut turn, &mut state);
        assert!(changed);
        assert!(ended);
        assert_eq!(state.conversation.error(), None);
        assert_eq!(state.conversation.messages().len(), 2);
        assert_eq!(state.conversation.messages()[1].content, "hi");
    }

    #[test]
    fn the_refusal_of_the_endpoint_of_the_product_reaches_the_conversation() {
        let mut state = ChatState::new();
        state.conversation.push_user("hello");
        let (sender, receiver) = channel();
        sender
            .send(ClientTurn::Done(Err(
                endpoint_client::ClientError::Configuration(
                    "the endpoint is not there".to_string(),
                ),
            )))
            .unwrap();
        drop(sender);
        let mut turn = Turn::Client(receiver);
        let (_, ended) = drain_one(&mut turn, &mut state);
        assert!(ended);
        assert_eq!(
            state.conversation.error(),
            Some("the endpoint is not there")
        );
    }

    #[test]
    fn the_turn_of_the_client_session_is_drained_by_the_window() {
        let mut app = BarracudaApp::new(
            Arc::new(Runtime::new()),
            None,
            None,
            Settings::default(),
            PathBuf::from("settings.json"),
            None,
        );
        app.client.chat.conversation.push_user("hello");
        let (sender, receiver) = channel();
        sender.send(ClientTurn::Token("hi".to_string())).unwrap();
        sender
            .send(ClientTurn::Done(Ok(endpoint_client::Reply::default())))
            .unwrap();
        drop(sender);
        app.client.chat.turn = Some(Turn::Client(receiver));
        assert!(
            app.busy(),
            "a turn of the endpoint of the product is work in flight"
        );

        assert!(app.poll());

        assert!(
            app.client.chat.turn.is_none(),
            "the turn reported its end, so it is not kept"
        );
        assert_eq!(app.client.chat.conversation.messages().len(), 2);
        assert_eq!(app.client.chat.conversation.messages()[1].content, "hi");
        assert_eq!(app.client.chat.conversation.error(), None);
        assert!(!app.busy());
    }

    #[test]
    fn the_window_is_not_busy_when_only_the_endpoints_and_the_client_tabs_exist() {
        let app = BarracudaApp::new(
            Arc::new(Runtime::new()),
            None,
            None,
            Settings::default(),
            PathBuf::from("settings.json"),
            None,
        );
        assert!(
            !app.busy(),
            "the tabs that are not traces must not keep the window repainting"
        );
    }

    #[test]
    fn the_request_of_the_endpoint_carries_the_message_just_typed() {
        let mut conversation = chat::Conversation::new();
        let request = client_request(&mut conversation, "what is a tensor?", None);
        assert_eq!(request.messages.len(), 1);
        assert_eq!(request.messages[0].role, chat::Role::User);
        assert_eq!(request.messages[0].content, "what is a tensor?");
    }

    #[test]
    fn the_second_turn_of_the_endpoint_carries_the_whole_history() {
        let mut conversation = chat::Conversation::new();
        conversation.push_user("first");
        conversation.push_token("answer");
        conversation.finish(chat::Timings::default(), Some(StopReason::EndOfText));
        let request = client_request(&mut conversation, "second", None);
        assert_eq!(request.messages.len(), 3);
        assert_eq!(request.messages[0].content, "first");
        assert_eq!(request.messages[1].role, chat::Role::Assistant);
        assert_eq!(request.messages[2].content, "second");
    }

    #[test]
    fn a_request_of_the_endpoint_asks_for_a_stream() {
        let mut conversation = chat::Conversation::new();
        let request = client_request(&mut conversation, "hello", Some("a-model".to_string()));
        assert!(request.stream);
        assert_eq!(request.model.as_deref(), Some("a-model"));
    }

    #[test]
    fn the_product_starts_with_the_model_the_settings_name() {
        let mut settings = Settings::default();
        settings.last_models.push("first".to_string());
        settings.last_models.push("second".to_string());
        assert_eq!(startup_model(&settings), "second");
    }

    #[test]
    fn the_product_starts_with_the_built_in_default() {
        assert_eq!(
            startup_model(&Settings::default()),
            qwen_sm89_runner::model_ref::DEFAULT_MODEL
        );
    }

    #[test]
    fn the_client_of_the_window_talks_to_the_endpoint_of_the_product() {
        // The window never holds an address of its own: the address it talks
        // to is the one the endpoint of the product really bound.
        let dir = tempfile::tempdir().expect("the directory is there");
        let runtime = Arc::new(Runtime::new());
        let server = crate::server::Server::start_at(
            Arc::clone(&runtime),
            crate::server::Endpoint {
                bind: "127.0.0.1".to_string(),
                port: None,
            },
            dir.path().join("endpoint.txt"),
        )
        .expect("the endpoint of the product starts");
        let expected = server.client_base_url();

        let app = BarracudaApp::new(
            runtime,
            Some(server),
            None,
            Settings::default(),
            PathBuf::from("settings.json"),
            None,
        );

        let endpoint = app
            .client
            .endpoint
            .as_ref()
            .expect("the window holds a client of the endpoint of the product");
        assert_eq!(endpoint.base, expected);
        assert_eq!(app.client.problem, None);
    }

    #[test]
    fn the_window_has_no_client_when_the_endpoint_of_the_product_is_not_running() {
        let app = BarracudaApp::new(
            Arc::new(Runtime::new()),
            None,
            Some("cannot bind 127.0.0.1:8080: the address is in use".to_string()),
            Settings::default(),
            PathBuf::from("settings.json"),
            None,
        );
        assert!(
            app.client.endpoint.is_none(),
            "there is no address to talk to when the product serves nothing"
        );
        assert_eq!(
            app.client.problem.as_deref(),
            Some("cannot bind 127.0.0.1:8080: the address is in use"),
            "the reason the endpoint could not start is the reason of the panel"
        );
    }

    #[test]
    fn a_message_is_refused_when_the_endpoint_of_the_product_is_not_running() {
        let mut app = BarracudaApp::new(
            Arc::new(Runtime::new()),
            None,
            None,
            Settings::default(),
            PathBuf::from("settings.json"),
            None,
        );
        app.send_client("hello");
        assert!(app.client.chat.turn.is_none(), "no turn is started");
        assert_eq!(
            app.notice(),
            Some("the endpoint of the product is not running")
        );
        assert!(
            app.client.chat.conversation.messages().is_empty(),
            "a message that cannot be sent is not added to the conversation"
        );
    }

    /// A window of its own, with no endpoint and the default settings.
    fn window() -> (Arc<Runtime>, BarracudaApp) {
        let runtime = Arc::new(Runtime::new());
        let app = BarracudaApp::new(
            Arc::clone(&runtime),
            None,
            None,
            Settings::default(),
            PathBuf::from("settings.json"),
            None,
        );
        (runtime, app)
    }

    #[test]
    fn the_window_takes_the_reserve_of_the_settings() {
        let settings = Settings {
            run_mode: "performance".to_string(),
            os_vram_reserve_bytes: Some(0),
            ..Settings::default()
        };
        let runtime = Arc::new(Runtime::new());
        let app = BarracudaApp::new(
            Arc::clone(&runtime),
            None,
            None,
            settings,
            PathBuf::from("settings.json"),
            None,
        );

        let expected = OsReserve::for_mode(RunMode::Performance).with_vram_bytes(0);
        assert_eq!(app.reserve, expected);
        assert_eq!(
            runtime.reserve(),
            expected,
            "the runtime runs in what the settings say"
        );
    }

    #[test]
    fn a_reserve_the_window_sets_reaches_the_runtime_and_the_settings() {
        let (runtime, mut app) = window();
        let asked = OsReserve::for_mode(RunMode::Normal).with_ram_bytes(6 << 30);
        app.set_reserve(asked);

        assert_eq!(app.reserve, asked);
        assert_eq!(runtime.reserve(), asked);
        assert_eq!(app.settings.run_mode, "normal");
        assert_eq!(app.settings.os_ram_reserve_bytes, Some(6 << 30));
        assert_eq!(
            app.settings.os_vram_reserve_bytes, None,
            "choosing a mode forgets what was asked for the card"
        );
    }

    /// The window holds no measurement of the machine until it takes one, so
    /// it can never show a number it did not measure.
    #[test]
    fn the_window_holds_no_measurement_of_the_machine_until_it_takes_one() {
        let (_runtime, app) = window();
        assert!(app.machine.is_none());
    }

    /// The window measures the machine for the stats panel, on a thread of its
    /// own, so the panel can show what is used at all times.
    #[test]
    fn the_window_measures_the_machine_for_the_stats_panel() {
        let (_runtime, mut app) = window();
        let started = std::time::Instant::now();
        while app.sample.is_none() && started.elapsed() < std::time::Duration::from_secs(20) {
            app.poll_resources();
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(
            app.sample.is_some(),
            "the window measures the machine for the stats panel"
        );
    }

    /// A call the window started has live numbers while it runs: the tokens of
    /// the prompt it counted and the tokens it has produced so far.
    #[test]
    fn a_call_of_the_window_counts_the_tokens_it_reports() {
        let (runtime, mut app) = window();
        // The tab of a session the registry really holds: a tab whose trace
        // is not in the registry does not survive a frame.
        let id = runtime.registry().start_trace("a session").id();
        app.poll();
        let index = app.index_of(id).expect("the tab is there");
        let (sender, receiver) = channel();
        sender
            .send(CallEvent::Started { prompt_tokens: 7 })
            .unwrap();
        sender
            .send(CallEvent::Token {
                index: 0,
                text: "a".to_string(),
            })
            .unwrap();
        sender
            .send(CallEvent::Token {
                index: 1,
                text: "b".to_string(),
            })
            .unwrap();
        app.tabs[index].chat.turn = Some(Turn::Local(receiver));

        assert!(app.poll());

        let live = app.tabs[index]
            .chat
            .live
            .expect("the call that is running has live numbers");
        assert_eq!(live.prompt_tokens, Some(7));
        assert_eq!(live.tokens, 2, "two tokens have been produced so far");
    }

    /// A call that ended has no live numbers: the panel shows what the call
    /// measured, and that is in the stats of the session.
    #[test]
    fn a_call_that_ended_has_no_live_numbers() {
        let (_runtime, mut app) = window();
        app.ensure_tab(trace::TraceId(1));
        let index = app.index_of(trace::TraceId(1)).expect("the tab is there");
        let (sender, receiver) = channel();
        sender
            .send(CallEvent::Started { prompt_tokens: 7 })
            .unwrap();
        sender
            .send(CallEvent::Token {
                index: 0,
                text: "a".to_string(),
            })
            .unwrap();
        sender
            .send(CallEvent::Finished {
                tokens: 1,
                timings: trace::CallTimings::default(),
                stop: StopReason::EndOfText,
            })
            .unwrap();
        app.tabs[index].chat.turn = Some(Turn::Local(receiver));

        assert!(app.poll());

        assert!(
            app.tabs[index].chat.live.is_none(),
            "the call ended, so there is nothing live to show"
        );
    }

    /// A turn that never reported its start has no live numbers: the window
    /// never shows a number it did not receive.
    #[test]
    fn a_turn_that_reported_no_start_has_no_live_numbers() {
        let (_runtime, mut app) = window();
        app.ensure_tab(trace::TraceId(1));
        let index = app.index_of(trace::TraceId(1)).expect("the tab is there");
        let (sender, receiver) = channel();
        sender
            .send(CallEvent::Token {
                index: 0,
                text: "a".to_string(),
            })
            .unwrap();
        app.tabs[index].chat.turn = Some(Turn::Local(receiver));

        assert!(app.poll());

        assert!(app.tabs[index].chat.live.is_none());
    }

    /// What the export writes is the trace, as JSON Lines: one event is one
    /// line, and the file ends with a newline.
    #[test]
    fn the_export_writes_the_events_of_a_trace_as_json_lines() {
        let events = vec![
            trace::Event {
                seq: 1,
                at: std::time::SystemTime::UNIX_EPOCH,
                level: trace::Level::Info,
                kind: trace::EventKind::TraceStarted {
                    model_ref: "owner/name:file.gguf".to_string(),
                },
            },
            trace::Event {
                seq: 2,
                at: std::time::SystemTime::UNIX_EPOCH,
                level: trace::Level::Error,
                kind: trace::EventKind::CallFailed {
                    call_id: 1,
                    reason: "out of memory".to_string(),
                },
            },
        ];
        let dir = tempfile::tempdir().expect("the directory is there");
        let path = dir.path().join("log.jsonl");

        write_log(&path, &events).expect("the log is written");

        let text = std::fs::read_to_string(&path).expect("the log is readable");
        assert_eq!(text, trace::to_jsonl(&events));
        assert_eq!(text.lines().count(), 2, "one event is one line");
        assert!(text.ends_with('\n'), "the last line ends like every other");
        assert!(
            text.contains("out of memory"),
            "the reason is kept verbatim"
        );
    }

    /// An export that cannot be written is reported and never panics.
    #[test]
    fn an_export_that_cannot_be_written_is_an_error() {
        let dir = tempfile::tempdir().expect("the directory is there");
        // A directory is not a file: writing to it fails whatever the events.
        let path = dir.path().join("a-directory");
        std::fs::create_dir(&path).expect("the directory is made");

        let written = write_log(&path, &[]);

        assert!(
            written.is_err(),
            "a path that is not a file cannot be written"
        );
    }

    /// The banner that says a turn is still running goes when the turn ends,
    /// and a banner about anything else stays.
    #[test]
    fn the_line_that_says_to_wait_goes_when_the_answer_arrives() {
        let mut notice = Some(Notice {
            text: "the model is still answering".to_string(),
            kind: NoticeKind::Warning,
        });
        drop_busy_notice(&mut notice);
        assert_eq!(notice, None, "the answer has arrived");

        let mut notice = Some(Notice {
            text: "the endpoint is still answering".to_string(),
            kind: NoticeKind::Warning,
        });
        drop_busy_notice(&mut notice);
        assert_eq!(notice, None, "the answer has arrived");

        let mut notice = Some(Notice {
            text: "cannot save the log to C:\\x.jsonl".to_string(),
            kind: NoticeKind::Error,
        });
        drop_busy_notice(&mut notice);
        assert_eq!(
            notice.as_ref().map(|notice| notice.text.as_str()),
            Some("cannot save the log to C:\\x.jsonl"),
            "a line about something else is not dropped"
        );

        let mut notice: Option<Notice> = None;
        drop_busy_notice(&mut notice);
        assert_eq!(notice, None);
    }

    /// The colour of the notice bar says what the line is: what ran is green,
    /// what the user should know is the colour of a warning, and what went
    /// wrong is red. A line that says what ran is never painted as a failure.
    #[test]
    fn the_notice_bar_is_painted_by_what_the_line_is() {
        for choice in [theme::ThemeChoice::Dark, theme::ThemeChoice::Light] {
            let palette = theme::palette(choice);
            assert_eq!(notice_colour(NoticeKind::Success, palette), palette.ok);
            assert_eq!(notice_colour(NoticeKind::Warning, palette), palette.warn);
            assert_eq!(notice_colour(NoticeKind::Error, palette), palette.error);
            assert_ne!(palette.ok, palette.error, "{choice:?}");
            assert_ne!(palette.warn, palette.error, "{choice:?}");
            assert_ne!(palette.ok, palette.warn, "{choice:?}");
        }
    }

    /// What the window says carries what it is: something that ran, something
    /// to know, or something to act on.
    #[test]
    fn every_line_of_the_notice_bar_says_what_it_is() {
        let (_runtime, mut app) = window();

        // Nothing to stop and nothing loaded are things to know, not failures.
        app.stop_model();
        assert_eq!(app.notice(), Some("no session is running a call"));
        assert_eq!(app.notice_kind(), Some(NoticeKind::Warning));

        app.unload_model();
        assert_eq!(app.notice(), Some("no model is loaded"));
        assert_eq!(app.notice_kind(), Some(NoticeKind::Warning));

        // Something that ran.
        app.refresh_models();
        assert_eq!(app.notice_kind(), Some(NoticeKind::Success));

        // Something the user has to act on.
        app.load("");
        assert_eq!(app.notice(), Some("the model reference is empty"));
        assert_eq!(app.notice_kind(), Some(NoticeKind::Error));

        app.apply_models_dir("   ");
        assert_eq!(app.notice(), Some("the model folder is empty"));
        assert_eq!(app.notice_kind(), Some(NoticeKind::Error));
    }

    /// A report of a session, for the file the disk row is about.
    fn report_of(id: u64, path: Option<&str>, ready: bool) -> SessionReport {
        SessionReport {
            id: trace::TraceId(id),
            model_ref: "owner/name:file.gguf".to_string(),
            path: path.map(|path| path.to_string()),
            architecture: None,
            quantisation: None,
            backend: None,
            context: None,
            max_tokens: None,
            device_bytes: None,
            ready,
            failure: None,
            acquired: false,
            started_at: None,
            ready_at: None,
            calibration: None,
            calls: 0,
            prompt_tokens: 0,
            generated_tokens: 0,
            last_call: None,
            last_stop: None,
            engine_failures: 0,
            detection: None,
        }
    }

    /// The disk row is about the model that was opened, whatever became of it:
    /// a session that was refused is still a file on a disk.
    #[test]
    fn the_disk_row_follows_the_model_that_was_opened() {
        let refused = report_of(2, Some(r"G:\models\Qwen4-35B-A3B-UD-IQ4_XS.gguf"), false);
        let ready = report_of(1, Some(r"G:\models\Qwen3-0.6B-Q4_K_M.gguf"), true);

        // The reports come newest first, so the refused session is the one the
        // row is about: it is the model the user is looking at.
        assert_eq!(
            watched_path(&[refused.clone(), ready.clone()]),
            Some(PathBuf::from(r"G:\models\Qwen4-35B-A3B-UD-IQ4_XS.gguf"))
        );
        // A session that has no file yet has no disk row.
        assert_eq!(watched_path(&[report_of(3, None, false)]), None);
        assert_eq!(watched_path(&[]), None);
    }

    // -----------------------------------------------------------------
    // What a load is made with.
    // -----------------------------------------------------------------

    /// Every field of the section holds a value when the window opens: a
    /// default is always set, so a load never waits for a number.
    #[test]
    fn every_field_of_the_section_has_a_default() {
        let (_runtime, app) = window();
        assert_eq!(app.context_input, "8192");
        assert_eq!(app.max_tokens_input, "2048");
        assert_eq!(app.temperature_input, "0");
        assert_eq!(app.top_p_input, "1");
        assert_eq!(app.device_input, "auto");
    }

    /// The values a field falls back to when nothing is known about the model:
    /// 8K of context and a budget of 2048 tokens.
    #[test]
    fn the_defaults_of_the_fields_are_the_ones_the_ladders_name() {
        let params = window_params(None);
        assert_eq!(params.max_tokens, Some(512));
        assert_eq!(
            params.temperature, None,
            "greedy is the default of the runtime"
        );
        assert_eq!(params.top_p, None);
        assert_eq!(params.ctx, None);
        assert_eq!(parse_context("auto").0, None);
        assert_eq!(parse_max_tokens("2048").0, Some(2048));
        assert_eq!(parse_temperature("0").0, Some(0.0));
        assert_eq!(parse_top_p("1").0, Some(1.0));
        assert_eq!(parse_device("auto").0, None);
    }

    /// A field the user emptied falls back to its default instead of failing:
    /// a default is always set.
    #[test]
    fn a_field_that_is_emptied_falls_back_to_its_default() {
        assert_eq!(parse_context("").0, None);
        assert_eq!(parse_max_tokens("").0, Some(2048));
        assert_eq!(parse_temperature("").0, Some(0.0));
        assert_eq!(parse_top_p("").0, Some(1.0));
        assert_eq!(parse_device("").0, None);
        // The word for the choice of the tuner is read in any case.
        assert_eq!(parse_context("AUTO").0, None);
        assert_eq!(parse_device("Auto").0, None);
    }

    /// The last entry of the budget dropdown is -1: no cap but the window.
    #[test]
    fn a_budget_of_minus_one_is_no_cap_but_the_context_window() {
        assert_eq!(
            parse_max_tokens("-1").0,
            Some(crate::runtime::UNTIL_CONTEXT_FULL)
        );
        assert_eq!(
            parse_max_tokens(" -1 ").0,
            Some(crate::runtime::UNTIL_CONTEXT_FULL)
        );
        // A number that is not a count is read as no cap but the window, and
        // the note says so: nothing the user types is refused.
        let (budget, note) = parse_max_tokens("-2");
        assert_eq!(budget, Some(crate::runtime::UNTIL_CONTEXT_FULL));
        let note = note.expect("the note says what was typed");
        assert!(note.contains("-2"), "{note}");
    }

    /// A model whose header says what it was trained for and what a token of
    /// its cache costs sets the defaults of the fields.
    #[test]
    fn the_facts_of_a_model_set_the_defaults_of_its_fields() {
        let (_runtime, mut app) = window();
        let model = app.model_input.clone();
        app.apply_facts(
            Facts {
                native_context: Some(4096),
                kv_bytes_per_token: Some(4096),
                thinks: Some(true),
                attention_position_cap: Some(crate::tuning::ATTENTION_POSITION_CAP),
                cache_in_host: false,
            },
            &model,
        );
        // 8K is longer than the model was trained for, so the longest option
        // below it is the default.
        assert_eq!(app.context_input, "4096");
        // A model that thinks wants 8192 tokens, and they do not fit beside a
        // prompt in 4096.
        assert_eq!(app.max_tokens_input, "2048");
    }

    #[test]
    fn a_model_that_thinks_gets_the_longer_budget_this_build_can_hold() {
        let (_runtime, mut app) = window();
        let model = app.model_input.clone();
        app.apply_facts(
            Facts {
                native_context: Some(32_768),
                kv_bytes_per_token: None,
                thinks: Some(true),
                attention_position_cap: Some(crate::tuning::ATTENTION_POSITION_CAP),
                cache_in_host: false,
            },
            &model,
        );
        // The budget of a model that thinks is 8192 tokens, and the window
        // that holds them beside a prompt is 16K — which is above the
        // positions this build supports. The window stays where this build
        // can load it and the budget is brought below it, so the pair the
        // fields start with is one that loads.
        assert_eq!(app.context_input, "8192");
        assert_eq!(app.max_tokens_input, "4096");
        assert!(
            parse_context(&app.context_input)
                .0
                .is_some_and(|context| context <= crate::tuning::ATTENTION_POSITION_CAP),
            "the default window is one this build can load"
        );
    }

    /// What was asked for of the last load of a model is not replaced by the
    /// defaults of the file.
    #[test]
    fn the_facts_of_a_model_leave_what_was_asked_for_alone() {
        let (_runtime, mut app) = window();
        let model = app.model_input.clone();
        crate::persist::remember_model_settings(
            &mut app.settings,
            &model,
            Some(2048),
            Some(512),
            None,
            None,
            None,
        );
        // The fields show what was asked for of the last load of the model.
        app.fields_of_model(&model);
        app.apply_facts(
            Facts {
                native_context: Some(32_768),
                kv_bytes_per_token: None,
                thinks: Some(true),
                attention_position_cap: Some(crate::tuning::ATTENTION_POSITION_CAP),
                cache_in_host: false,
            },
            &model,
        );
        assert_eq!(app.context_input, "2048");
        assert_eq!(app.max_tokens_input, "512");
    }

    /// The prompt and the reply share the window, so a budget that is not
    /// below the context is never rewritten in the field: the fields are the
    /// user's, and the call says what it really produced.
    #[test]
    fn a_budget_that_is_not_below_the_context_is_never_rewritten() {
        let (_runtime, mut app) = window();
        app.context_input = "4096".to_string();
        app.max_tokens_input = "8192".to_string();

        // The window picks a budget at once, and the field keeps what it
        // held.
        app.note_load_fields();
        assert_eq!(app.max_tokens_input, "8192");
        let (options, notes) = app.load_options();
        assert!(notes.is_empty(), "{notes:?}");
        assert_eq!(options.max_tokens, Some(8192));
        assert!(
            options
                .budget_note()
                .is_some_and(|note| note.contains("8192") && note.contains("4096")),
            "what a call produces is said"
        );

        // No cap but the window stays what it is, and a budget that fits is
        // left alone.
        app.max_tokens_input = "-1".to_string();
        assert_eq!(
            parse_max_tokens(&app.max_tokens_input).0,
            Some(UNTIL_CONTEXT_FULL)
        );
        app.max_tokens_input = "512".to_string();
        assert_eq!(parse_max_tokens(&app.max_tokens_input).0, Some(512));
    }

    /// What the fields of the section hold is written the moment it changes,
    /// so a window that is closed -- or that ends any other way -- starts the
    /// next run of the product with it.
    #[test]
    fn what_the_fields_hold_is_kept_for_the_next_run() {
        let dir = tempfile::tempdir().unwrap();
        let (_runtime, mut app) = window_in(dir.path(), Settings::default());
        app.context_input = "12288".to_string();
        app.max_tokens_input = "4096".to_string();
        app.temperature_input = "0.7".to_string();
        app.top_p_input = "0.9".to_string();
        app.device_input = "cpu".to_string();

        app.remember_load_fields();

        // The next run of the product reads the file this one wrote.
        let settings = Settings::load(&app.settings_path).expect("the settings are read");
        let reopened = BarracudaApp::new(
            Arc::new(Runtime::new()),
            None,
            None,
            settings,
            app.settings_path.clone(),
            None,
        );
        assert_eq!(reopened.context_input, "12288");
        assert_eq!(reopened.max_tokens_input, "4096");
        assert_eq!(reopened.temperature_input, "0.7");
        assert_eq!(reopened.top_p_input, "0.9");
        assert_eq!(reopened.device_input, "cpu");
    }

    /// A value this build cannot run is kept all the same: the fields are the
    /// user's, and what ran in its place belongs to the load, which says so.
    #[test]
    fn a_value_this_build_cannot_run_is_kept_all_the_same() {
        let dir = tempfile::tempdir().unwrap();
        let (_runtime, mut app) = window_in(dir.path(), Settings::default());
        app.context_input = "32768".to_string();
        app.max_tokens_input = "16384".to_string();

        app.remember_load_fields();

        let settings = Settings::load(&app.settings_path).expect("the settings are read");
        let entry = crate::persist::model_settings(&settings, &app.model_input)
            .expect("the model has an entry");
        assert_eq!(entry.context, Some(32_768));
        assert_eq!(entry.max_tokens, Some(16_384));
        let (typed, notes) = app.load_options();
        assert!(notes.is_empty(), "{notes:?}");
        assert_eq!(
            typed.context,
            Some(32_768),
            "the typed value is what is asked for"
        );
        assert_eq!(
            typed.fitted().options.context,
            Some(32_768),
            "the window does not decide the ceiling: the attention path of the model does, and \
             it is known only once the file is opened"
        );
    }

    /// A field that leaves the choice to the tuner comes back as it was: the
    /// word is kept, and not a number the product would have chosen for it.
    #[test]
    fn a_field_that_leaves_the_choice_to_the_tuner_comes_back_as_it_was() {
        let dir = tempfile::tempdir().unwrap();
        let (_runtime, mut app) = window_in(dir.path(), Settings::default());
        app.context_input = "auto".to_string();
        app.device_input = "auto".to_string();

        app.remember_load_fields();

        let settings = Settings::load(&app.settings_path).expect("the settings are read");
        let reopened = BarracudaApp::new(
            Arc::new(Runtime::new()),
            None,
            None,
            settings,
            app.settings_path.clone(),
            None,
        );
        assert_eq!(reopened.context_input, "auto");
        assert_eq!(reopened.device_input, "auto");
    }

    /// A field that is not a value keeps what was kept for it: a text that
    /// cannot be read is not written over a value that can.
    #[test]
    fn a_field_that_is_not_a_value_keeps_what_was_kept_for_it() {
        let dir = tempfile::tempdir().unwrap();
        let (_runtime, mut app) = window_in(dir.path(), Settings::default());
        app.context_input = "4096".to_string();
        app.temperature_input = "0.3".to_string();
        app.remember_load_fields();

        app.context_input = "not a number".to_string();
        app.temperature_input = "hot".to_string();
        app.remember_load_fields();

        let settings = Settings::load(&app.settings_path).expect("the settings are read");
        let entry = crate::persist::model_settings(&settings, &app.model_input)
            .expect("the model has an entry");
        assert_eq!(entry.context, Some(4096));
        assert_eq!(entry.temperature, Some(0.3));
    }

    /// A text that names no model is not a model. What the fields hold is kept
    /// for the next run of a model, and a path to a file that is not there --
    /// a reference typed and left half way -- would only take the place of a
    /// model that was really loaded.
    #[test]
    fn a_field_change_is_not_kept_for_a_reference_that_names_no_model() {
        let dir = tempfile::tempdir().unwrap();
        let (_runtime, mut app) = window_in(dir.path(), Settings::default());
        app.model_input = dir.path().join("model.ggu").to_string_lossy().into_owned();
        app.context_input = "8192".to_string();

        app.remember_load_fields();

        assert!(
            crate::persist::model_settings(&app.settings, &app.model_input).is_none(),
            "a reference that names no model holds no settings"
        );
    }

    /// The same for the values of the calls: they are kept for the model of
    /// the fields, and a text that names none keeps nothing.
    #[test]
    fn a_change_of_the_calls_is_not_kept_for_a_reference_that_names_no_model() {
        let dir = tempfile::tempdir().unwrap();
        let (_runtime, mut app) = window_in(dir.path(), Settings::default());
        app.model_input = dir.path().join("model.ggu").to_string_lossy().into_owned();
        app.max_tokens_input = "512".to_string();

        app.apply_call_defaults();

        assert!(
            crate::persist::model_settings(&app.settings, &app.model_input).is_none(),
            "a reference that names no model holds no settings"
        );
    }

    /// A load that was asked for of a text that names no model cannot run, so
    /// it leaves nothing behind for a model that does not exist.
    #[test]
    fn a_load_of_a_reference_that_names_no_model_keeps_no_settings() {
        let dir = tempfile::tempdir().unwrap();
        let (_runtime, mut app) = window_in(dir.path(), Settings::default());
        let spec = dir.path().join("model.ggu").to_string_lossy().into_owned();
        app.model_input = spec.clone();

        app.load(&spec);

        assert!(
            crate::persist::model_settings(&app.settings, &spec).is_none(),
            "a load of a reference that names no model keeps no settings"
        );
    }

    /// A model that is on this machine is a model, whatever the folder of the
    /// models is: what the fields hold is kept for it.
    #[test]
    fn a_field_change_is_kept_for_a_model_that_is_on_this_machine() {
        let dir = tempfile::tempdir().unwrap();
        let model = folder_with_a_model(&dir.path().join("elsewhere"));
        let (_runtime, mut app) = window_in(dir.path(), Settings::default());
        app.model_input = model.to_string_lossy().into_owned();
        app.context_input = "8192".to_string();

        app.remember_load_fields();

        let entry = crate::persist::model_settings(&app.settings, &app.model_input)
            .expect("the model has an entry");
        assert_eq!(entry.context, Some(8192));
    }

    /// A bare name the folder of the models holds is a model too: it is the
    /// name the load finds the file by.
    #[test]
    fn a_field_change_is_kept_for_a_bare_name_the_folder_of_the_models_holds() {
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().join("models");
        folder_with_a_model(&folder);
        let settings = Settings {
            models_dir: Some(folder),
            ..Settings::default()
        };
        let (_runtime, mut app) = window_in(dir.path(), settings);
        app.model_input = "tiny.gguf".to_string();
        app.context_input = "8192".to_string();

        app.remember_load_fields();

        let entry = crate::persist::model_settings(&app.settings, &app.model_input)
            .expect("the model has an entry");
        assert_eq!(entry.context, Some(8192));
    }

    /// A value the product sets in a field is not a value the user typed: the
    /// fields are noted wherever the product sets them, so only a change the
    /// user made is written to the settings.
    #[test]
    fn a_value_the_product_sets_is_not_a_change_of_the_user() {
        let (_runtime, mut app) = window();
        app.note_load_fields();
        assert_eq!(
            app.load_fields_seen,
            app.load_fields(),
            "the fields start as the product set them"
        );

        crate::persist::remember_model_settings(
            &mut app.settings,
            "owner/other:model.gguf",
            Some(2048),
            Some(64),
            Some(0.5),
            Some(0.8),
            Some("cpu".to_string()),
        );
        app.fields_of_model("owner/other:model.gguf");
        assert_eq!(
            app.load_fields_seen,
            app.load_fields(),
            "the fields of a model the product chose are noted"
        );

        app.apply_facts(
            Facts {
                native_context: Some(4096),
                kv_bytes_per_token: None,
                thinks: Some(false),
                attention_position_cap: Some(crate::tuning::ATTENTION_POSITION_CAP),
                cache_in_host: false,
            },
            "owner/third:model.gguf",
        );
        assert_eq!(
            app.load_fields_seen,
            app.load_fields(),
            "the defaults of the file of a model are noted"
        );
    }

    /// The section writes a field the user changed, so the value is in the
    /// settings before the window can be closed.
    #[test]
    fn the_section_writes_a_field_the_user_changed() {
        let dir = tempfile::tempdir().unwrap();
        let (_runtime, mut app) = window_in(dir.path(), Settings::default());
        let palette = crate::ui::theme::palette(app.theme);
        let ctx = egui::Context::default();
        crate::ui::theme::apply(&ctx, app.theme);
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1280.0, 1024.0));

        let _ = ctx.run(
            egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            },
            |ctx| {
                egui::SidePanel::left("side")
                    .exact_width(SIDEBAR_WIDTH)
                    .show(ctx, |ui| {
                        app.load_settings_section(ui, palette);
                    });
            },
        );

        // The user types a window of 12288 tokens and leaves the field.
        app.context_input = "12288".to_string();
        let _ = ctx.run(
            egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            },
            |ctx| {
                egui::SidePanel::left("side")
                    .exact_width(SIDEBAR_WIDTH)
                    .show(ctx, |ui| {
                        app.load_settings_section(ui, palette);
                    });
            },
        );

        let settings = Settings::load(&app.settings_path).expect("the settings are read");
        let entry = crate::persist::model_settings(&settings, &app.model_input)
            .expect("the model has an entry");
        assert_eq!(entry.context, Some(12_288));
    }

    /// The window loads nothing when it opens unless the settings asked it to
    /// run on start: the user loads the model, and the settings can be changed
    /// before it runs.
    #[test]
    fn a_window_loads_nothing_when_it_was_not_asked_to_run_on_start() {
        // A directory of its own, so a run of this test that does start a
        // load never writes a settings file into the crate.
        let dir = tempfile::tempdir().unwrap();
        let (runtime, mut app) = window_in(dir.path(), Settings::default());
        assert!(!app.settings.run_on_start);

        app.start();

        assert!(
            runtime.reports().is_empty(),
            "no session was started: the user loads the model"
        );
        assert!(
            app.notice.is_none(),
            "nothing went wrong: the window simply waits"
        );
    }

    /// A window that was asked to run on start loads the model that ran last,
    /// with the settings that were saved for it.
    #[test]
    fn a_window_that_was_asked_to_run_on_start_loads_the_model_that_ran_last() {
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().join("models");
        let model = folder_with_a_model(&folder);
        let reference = model.to_string_lossy().into_owned();
        let settings = Settings {
            models_dir: Some(folder.clone()),
            run_on_start: true,
            last_running_model: Some(reference.clone()),
            ..Settings::default()
        };
        let (runtime, mut app) = window_in(dir.path(), settings);

        app.start();

        let reports = runtime.reports();
        assert_eq!(reports.len(), 1, "one session was started");
        assert_eq!(reports[0].model_ref, reference);
        assert_eq!(
            app.model_input, reference,
            "the field shows what was loaded"
        );
    }

    /// The model that ran last is kept, so the next run that starts on its own
    /// starts with it.
    #[test]
    fn the_model_that_ran_last_is_kept() {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("tiny.gguf");
        std::fs::write(&model, testutil::qwen3_fixture_seeded_with_tokenizer(7)).unwrap();
        let settings = Settings {
            models_dir: Some(dir.path().to_path_buf()),
            ..Settings::default()
        };
        let (runtime, mut app) = window_in(dir.path(), settings);
        let id = runtime.load(&model.to_string_lossy()).id();
        for _ in 0..600 {
            if runtime.report(id).is_some_and(|report| report.ready) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        assert!(
            runtime.report(id).is_some_and(|report| report.ready),
            "the tiny fixture must load"
        );

        app.poll();
        app.note_running_model();

        let expected = model.to_string_lossy().into_owned();
        assert_eq!(
            app.settings.last_running_model.as_deref(),
            Some(expected.as_str()),
            "the model that is ready is the model that ran last"
        );
        let written = Settings::load(&app.settings_path).expect("the settings are read");
        assert_eq!(
            written.last_running_model.as_deref(),
            Some(expected.as_str()),
            "the settings file holds it too"
        );
    }

    /// The choice of running on start is kept the moment it changes, so a
    /// window that is closed -- or that ends any other way -- starts the next
    /// run the way the user left it.
    #[test]
    fn the_choice_of_running_on_start_is_kept_the_moment_it_changes() {
        let dir = tempfile::tempdir().unwrap();
        let (_runtime, mut app) = window_in(dir.path(), Settings::default());

        app.set_run_on_start(true);

        let settings = Settings::load(&app.settings_path).expect("the settings are read");
        assert!(settings.run_on_start);
    }

    /// The top bar paints, with the choice of running on start beside the
    /// model.
    #[test]
    fn the_top_bar_paints() {
        let (_runtime, mut app) = window();
        let ctx = egui::Context::default();
        crate::ui::theme::apply(&ctx, app.theme);
        let _ = ctx.run(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1280.0, 1024.0),
                )),
                ..Default::default()
            },
            |ctx| app.top_panel(ctx),
        );
    }

    /// The window of the options paints, with the choice of running on start
    /// and the number of retries in it.
    #[test]
    fn the_window_of_the_options_paints() {
        let (_runtime, mut app) = window();
        app.options_open = true;
        let ctx = egui::Context::default();
        crate::ui::theme::apply(&ctx, app.theme);
        let _ = ctx.run(
            egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1280.0, 1024.0),
                )),
                ..Default::default()
            },
            |ctx| app.options_window(ctx),
        );
        // Painting the window changes nothing: the choices are written when
        // they are made, and not by a frame.
        assert!(!app.settings.run_on_start);
        assert_eq!(app.recover_retries(), Retries::Off);
        assert!(app.options_open, "the window stays open");
    }

    /// A model reference that names a file of this machine that is not there.
    /// A load of it fails at once, without a network.
    fn missing_model(dir: &std::path::Path) -> String {
        dir.join("missing-model.gguf")
            .to_string_lossy()
            .into_owned()
    }

    /// A session whose worker ended without a word, watched by the window.
    fn watched_dead_session(runtime: &Arc<Runtime>, app: &mut BarracudaApp, spec: &str) -> TraceId {
        let id = runtime.registry().start_trace(spec).id();
        runtime.session_whose_worker_ended(id, spec, |_| {});
        app.last_load = Some((spec.to_string(), LoadOptions::default(), id));
        app.arm_recovery();
        id
    }

    /// The window watches the session it loads when the settings ask for the
    /// model to be loaded again, and watches nothing when they do not.
    #[test]
    fn a_window_watches_the_session_it_loads_only_when_it_was_asked_to() {
        let dir = tempfile::tempdir().unwrap();
        let spec = missing_model(dir.path());

        let (runtime, mut app) = window_in(dir.path(), Settings::default());
        app.load(&spec);
        assert!(
            app.recovery.is_none(),
            "nothing is watched while the settings ask for no recovery"
        );
        runtime.shutdown();

        let settings = Settings {
            recover_retries: 2,
            ..Settings::default()
        };
        let (runtime, mut app) = window_in(dir.path(), settings);
        app.load(&spec);
        let watched = app
            .recovery
            .as_ref()
            .expect("the session of the load is watched")
            .session();
        assert!(
            runtime.report(watched).is_some(),
            "the session that was loaded is the one that is watched"
        );
        assert_eq!(app.recover_retries(), Retries::Times(2));
        runtime.shutdown();
    }

    /// A session whose worker ended without a word is loaded again by the
    /// window: the new session has a tab of its own and the window says so.
    #[test]
    fn a_window_loads_a_failed_model_again() {
        let dir = tempfile::tempdir().unwrap();
        let settings = Settings {
            recover_retries: 2,
            ..Settings::default()
        };
        let (runtime, mut app) = window_in(dir.path(), settings);
        let spec = missing_model(dir.path());
        let id = watched_dead_session(&runtime, &mut app, &spec);

        let now = std::time::Instant::now();
        app.tick_recovery_at(now);
        assert!(
            app.recovery.as_ref().is_some_and(|s| s.session() == id),
            "nothing is loaded again before the wait is over"
        );

        app.tick_recovery_at(now + std::time::Duration::from_secs(2));

        let watched = app
            .recovery
            .as_ref()
            .expect("the window watches the new session")
            .session();
        assert_ne!(watched, id, "a new session holds the model");
        assert!(
            app.index_of(watched).is_some(),
            "the session that was loaded again has a tab of its own"
        );
        let notice = app.notice().unwrap_or_default();
        assert!(notice.contains("loaded again"), "{notice}");
        assert!(notice.contains("attempt 1"), "{notice}");
        runtime.shutdown();
    }

    /// A model that is not there is refused before anything is opened, so the
    /// window stops instead of loading it again and again.
    #[test]
    fn a_window_stops_when_the_model_cannot_be_loaded_again() {
        let dir = tempfile::tempdir().unwrap();
        let settings = Settings {
            recover_retries: 5,
            ..Settings::default()
        };
        let (runtime, mut app) = window_in(dir.path(), settings);
        let spec = missing_model(dir.path());
        watched_dead_session(&runtime, &mut app, &spec);

        let now = std::time::Instant::now();
        app.tick_recovery_at(now);
        app.tick_recovery_at(now + std::time::Duration::from_secs(2));
        let watched = app
            .recovery
            .as_ref()
            .expect("the window watches the new session")
            .session();

        // The load of a file that is not there fails at once.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while runtime
            .report(watched)
            .and_then(|report| report.failure)
            .is_none()
            && std::time::Instant::now() < deadline
        {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }

        app.tick_recovery_at(std::time::Instant::now());

        assert!(
            app.recovery.is_none(),
            "the window stopped watching: a model that is not there is not loaded again"
        );
        let notice = app.notice().unwrap_or_default();
        assert!(notice.contains("not loaded again"), "{notice}");
        runtime.shutdown();
    }

    /// The number of retries is written the moment it changes, and it takes
    /// effect at once: a session that was not watched is watched, and a
    /// session that was watched is left when the number goes to none.
    #[test]
    fn the_number_of_retries_is_kept_the_moment_it_changes() {
        let dir = tempfile::tempdir().unwrap();
        let spec = missing_model(dir.path());
        let (runtime, mut app) = window_in(dir.path(), Settings::default());
        app.load(&spec);
        assert!(app.recovery.is_none());

        app.set_recover_retries(Retries::Times(3));

        assert!(
            app.recovery.is_some(),
            "the session of the last load is watched from now on"
        );
        let written = Settings::load(&app.settings_path).expect("the settings are read");
        assert_eq!(written.recover_retries, 3);

        app.set_recover_retries(Retries::Off);

        assert!(app.recovery.is_none(), "no recovery, nothing is watched");
        assert_eq!(app.settings.recover_retries, 0);
        runtime.shutdown();
    }

    /// A load the user asks for replaces the watch: the session that is
    /// watched is the one that was loaded last, never the one before it.
    #[test]
    fn a_load_the_user_asks_for_replaces_the_watch() {
        let dir = tempfile::tempdir().unwrap();
        let settings = Settings {
            recover_retries: 2,
            ..Settings::default()
        };
        let (runtime, mut app) = window_in(dir.path(), settings);
        app.load(&missing_model(dir.path()));
        let first = app
            .recovery
            .as_ref()
            .expect("the first load is watched")
            .session();

        let second_spec = dir
            .path()
            .join("other-missing-model.gguf")
            .to_string_lossy()
            .into_owned();
        app.load(&second_spec);

        let second = app
            .recovery
            .as_ref()
            .expect("the second load is watched")
            .session();
        assert_ne!(
            second, first,
            "the session of the first load is not watched"
        );
        assert_eq!(
            second,
            app.last_load.as_ref().map(|load| load.2).unwrap(),
            "the session of the last load is the one that is watched"
        );
        runtime.shutdown();
    }

    /// The user taking the model out ends the recovery: nothing is loaded
    /// again on its own, and a reload that was waiting is dropped.
    #[test]
    fn taking_the_model_out_ends_the_recovery() {
        let dir = tempfile::tempdir().unwrap();
        let settings = Settings {
            recover_retries: 2,
            ..Settings::default()
        };
        let (runtime, mut app) = window_in(dir.path(), settings);
        let spec = missing_model(dir.path());
        watched_dead_session(&runtime, &mut app, &spec);
        assert!(app.recovery.is_some());

        app.unload_model();

        assert!(app.recovery.is_none(), "the user ended it");
        assert!(app.last_load.is_none());
        let notice = app.notice().unwrap_or_default();
        assert!(notice.contains("not be loaded again"), "{notice}");
        runtime.shutdown();
    }

    /// A pair the fields hold that this build cannot run is never refused: the
    /// values are kept, and what a call produces is said.
    #[test]
    fn a_budget_that_is_not_below_its_context_is_kept_and_says_what_a_call_produces() {
        let (_runtime, mut app) = window();
        app.context_input = "4096".to_string();
        app.max_tokens_input = "8192".to_string();
        let (options, notes) = app.load_options();
        assert!(notes.is_empty(), "{notes:?}");
        let reason = options.budget_note().expect("what a call produces is said");
        assert!(reason.contains("8192"), "{reason}");
        assert!(reason.contains("4096"), "{reason}");
    }

    /// The values of the calls are read from the fields, so they can be given
    /// to a session that is already loaded.
    #[test]
    fn the_values_of_the_calls_are_read_from_the_fields() {
        let (_runtime, mut app) = window();
        app.max_tokens_input = "-1".to_string();
        app.temperature_input = "0.7".to_string();
        app.top_p_input = "0.9".to_string();

        let (defaults, notes) = app.call_defaults();
        assert!(notes.is_empty(), "{notes:?}");
        assert_eq!(
            defaults.max_tokens,
            Some(crate::runtime::UNTIL_CONTEXT_FULL)
        );
        assert_eq!(defaults.temperature, Some(0.7));
        assert_eq!(defaults.top_p, Some(0.9));
    }

    /// A field that is not a number is not a value: the product falls back to
    /// what it asks for when nothing was asked for, and says what was typed.
    #[test]
    fn a_field_that_is_not_a_number_falls_back_and_names_what_was_typed() {
        for (text, note) in [
            ("lots", parse_context("lots").1),
            ("many", parse_max_tokens("many").1),
            ("warm", parse_temperature("warm").1),
            ("most", parse_top_p("most").1),
            ("tpu", parse_device("tpu").1),
        ] {
            let note = note.expect("the note says what was typed");
            assert!(note.contains(text), "the note names it: {note}");
        }
        // The fallbacks are the values of the product.
        assert_eq!(parse_context("lots").0, None, "the tuner chooses");
        assert_eq!(
            parse_max_tokens("many").0,
            Some(choices::DEFAULT_BUDGET as usize)
        );
        assert_eq!(parse_temperature("warm").0, Some(0.0));
        assert_eq!(parse_top_p("most").0, Some(1.0));
        assert_eq!(parse_device("tpu").0, None);
    }

    /// Every entry of a dropdown can be picked, and every value it writes is
    /// the value the session is built at: nothing about the context is decided
    /// before the model is opened, and nothing is brought down after it. An
    /// entry above what the attention kernel of this build holds says what
    /// will happen, and is still offered. Nothing is ever refused.
    #[test]
    fn every_value_a_dropdown_offers_can_be_picked_and_runs() {
        let facts = Facts::unknown();
        let cap = crate::tuning::ATTENTION_POSITION_CAP;
        let mut above = 0;
        for choice in choices::context_choices(&facts, None, cap) {
            let Some(value) = choice.value.as_deref() else {
                continue;
            };
            let (context, note) = parse_context(value);
            assert!(note.is_none(), "{choice:?} is not a value: {note:?}");
            let asked = LoadOptions {
                context,
                ..LoadOptions::default()
            };
            // The window the user set is the window the session is built at:
            // nothing this build decides brings it down.
            let kept = asked.fitted();
            assert_eq!(kept.options, asked, "{choice:?}");
            assert!(kept.notes.is_empty(), "{choice:?}: {:?}", kept.notes);
            let beside = choice.note.clone().unwrap_or_default();
            match context {
                Some(context) if context > cap => {
                    above += 1;
                    assert!(
                        beside.contains(&format!("holds {cap} positions")),
                        "{choice:?} does not say what the kernel holds: {beside}"
                    );
                    assert!(
                        beside.contains("attempted and fails"),
                        "{choice:?} does not say what will happen: {beside}"
                    );
                }
                _ => assert!(
                    !beside.contains("holds"),
                    "{choice:?} is at or below what the kernel holds: {beside}"
                ),
            }
        }
        assert!(
            above > 0,
            "the ladder reaches above what the kernel holds, so nothing was said about it"
        );
        // A model whose attention runs outside that kernel is offered every
        // length as it is: nothing this build decides bounds it.
        let unbounded = Facts {
            attention_position_cap: None,
            ..Facts::unknown()
        };
        for choice in choices::context_choices(&unbounded, None, usize::MAX) {
            let beside = choice.note.clone().unwrap_or_default();
            assert!(
                !beside.contains("holds"),
                "{choice:?} has no ceiling of this build: {beside}"
            );
        }
        for choice in choices::budget_choices(None) {
            // The last entry writes nothing: a budget the ladder does not hold
            // is typed, and the field is left as it is.
            let Some(value) = choice.value.as_deref() else {
                continue;
            };
            let (max_tokens, note) = parse_max_tokens(value);
            assert!(note.is_none(), "{choice:?}: {note:?}");
            let fitted = LoadOptions {
                max_tokens,
                ..LoadOptions::default()
            }
            .fitted();
            assert!(fitted.notes.is_empty(), "{choice:?}: {:?}", fitted.notes);
        }
        for choice in TEMPERATURE_CHOICES {
            let (temperature, note) = parse_temperature(choice);
            assert!(note.is_none(), "{choice:?}: {note:?}");
            let fitted = LoadOptions {
                temperature,
                ..LoadOptions::default()
            }
            .fitted();
            assert!(fitted.notes.is_empty(), "{choice:?}: {:?}", fitted.notes);
        }
        for choice in TOP_P_CHOICES {
            let (top_p, note) = parse_top_p(choice);
            assert!(note.is_none(), "{choice:?}: {note:?}");
            let fitted = LoadOptions {
                top_p,
                ..LoadOptions::default()
            }
            .fitted();
            assert!(fitted.notes.is_empty(), "{choice:?}: {:?}", fitted.notes);
        }
        for choice in DEVICE_CHOICES {
            let (_, note) = parse_device(choice);
            assert!(note.is_none(), "{choice:?}: {note:?}");
        }
        // A value the user types is honoured the same way.
        let typed = LoadOptions {
            context: parse_context("3000").0,
            max_tokens: parse_max_tokens("17").0,
            temperature: parse_temperature("0.35").0,
            top_p: parse_top_p("0.85").0,
            device: parse_device("gpu").0,
        };
        assert!(typed.fitted().notes.is_empty(), "a typed value is honoured");
    }

    #[test]
    fn the_values_of_a_load_are_read_from_the_fields() {
        let (_runtime, mut app) = window();
        app.context_input = "4096".to_string();
        app.max_tokens_input = "128".to_string();
        app.temperature_input = "0.7".to_string();
        app.top_p_input = "0.9".to_string();
        app.device_input = "CPU".to_string();

        let (options, notes) = app.load_options();
        assert!(notes.is_empty(), "{notes:?}");
        assert_eq!(options.context, Some(4096));
        assert_eq!(options.max_tokens, Some(128));
        assert_eq!(options.temperature, Some(0.7));
        assert_eq!(options.top_p, Some(0.9));
        assert_eq!(options.device, Some(BackendChoice::CpuRef));
    }

    /// A value the build cannot run never stops a load: the session is
    /// started, and the typed value stays in the field and in the settings.
    /// The window decides nothing about the ceiling of the context, because
    /// the ceiling belongs to the attention path of the model, which is known
    /// only once its file is opened: the session says what ran.
    #[test]
    fn a_load_with_a_value_the_build_cannot_run_is_started_and_says_what_ran() {
        // The load saves the settings, so the window of this test keeps its
        // settings in a directory of its own and never writes over the
        // settings of the product.
        let dir = tempfile::tempdir().expect("the directory is there");
        let (runtime, mut app) = window_in(dir.path(), Settings::default());
        app.context_input = "999999".to_string();
        app.load("owner/name:file.gguf");

        assert_eq!(
            runtime.reports().len(),
            1,
            "the load was started all the same"
        );
        assert_eq!(
            app.context_input, "999999",
            "the typed value stays in the field"
        );
        if let Some(notice) = app.notice() {
            assert!(
                !notice.contains(&crate::tuning::ATTENTION_POSITION_CAP.to_string()),
                "the window does not decide the ceiling of the context: {notice}"
            );
        }
        let entry = crate::persist::model_settings(&app.settings, "owner/name:file.gguf")
            .expect("the load is remembered");
        assert_eq!(
            entry.context,
            Some(999_999),
            "the typed value stays in the settings"
        );
    }

    #[test]
    fn the_values_of_the_last_load_of_a_model_are_kept_for_the_next_run() {
        let (runtime, mut app) = window();
        app.context_input = "4096".to_string();
        app.max_tokens_input = "128".to_string();
        app.temperature_input = "0.7".to_string();
        app.top_p_input = "0.9".to_string();
        app.device_input = "gpu".to_string();
        let (options, _) = app.load_options();
        // A load keeps the model and what it was asked for.
        app.remember_model("owner/name:file.gguf");
        app.remember_load_settings("owner/name:file.gguf", options);

        let entry = crate::persist::model_settings(&app.settings, "owner/name:file.gguf")
            .expect("the load is remembered");
        assert_eq!(entry.context, Some(4096));
        assert_eq!(entry.max_tokens, Some(128));
        assert_eq!(entry.temperature, Some(0.7));
        assert_eq!(entry.top_p, Some(0.9));
        assert_eq!(entry.device.as_deref(), Some("gpu"));

        // A window that starts from those settings shows them again, so the
        // values are not typed a second time.
        let again = BarracudaApp::new(
            Arc::clone(&runtime),
            None,
            None,
            app.settings.clone(),
            PathBuf::from("settings.json"),
            None,
        );
        assert_eq!(again.model_input, "owner/name:file.gguf");
        assert_eq!(again.context_input, "4096");
        assert_eq!(again.max_tokens_input, "128");
        assert_eq!(again.temperature_input, "0.7");
        assert_eq!(again.top_p_input, "0.9");
        assert_eq!(again.device_input, "gpu");
    }

    #[test]
    fn the_fields_show_what_was_last_asked_for_of_the_model_that_is_typed() {
        let (_runtime, mut app) = window();
        let mut settings = app.settings.clone();
        crate::persist::remember_model_settings(
            &mut settings,
            "m",
            Some(2048),
            Some(64),
            Some(0.5),
            Some(0.8),
            Some("cpu".to_string()),
        );
        app.settings = settings;

        app.fields_of_model("m");
        assert_eq!(app.context_input, "2048");
        assert_eq!(app.max_tokens_input, "64");
        assert_eq!(app.temperature_input, "0.5");
        assert_eq!(app.top_p_input, "0.8");
        assert_eq!(app.device_input, "cpu");

        // A model that was never loaded shows the defaults.
        app.fields_of_model("other");
        assert_eq!(app.context_input, "8192");
        assert_eq!(app.max_tokens_input, "2048");
        assert_eq!(app.temperature_input, "0");
        assert_eq!(app.top_p_input, "1");
        assert_eq!(app.device_input, "auto");
    }

    /// A call of the window uses the budget of its session when the session
    /// was given one, and the budget of the window when it was not.
    #[test]
    fn a_call_of_the_window_uses_the_budget_of_its_session() {
        assert_eq!(window_params(Some(3)).max_tokens, Some(3));
        assert_eq!(window_params(None).max_tokens, Some(512));
    }

    /// Deleting a session takes its row and its tab away, and what the
    /// window shows is a tab that is still there.
    #[test]
    fn deleting_a_session_removes_its_tab() {
        let (runtime, mut app) = window();
        let handle = runtime.registry().start_trace("a session");
        let id = handle.id();
        app.poll();
        let index = app.index_of(id).expect("the trace has a tab");
        app.selected = index;
        assert!(app.tabs.len() > 2, "the session has a tab of its own");

        app.delete_session(id);

        assert!(app.index_of(id).is_none(), "the tab of the session is gone");
        assert!(
            app.selected < app.tabs.len(),
            "the window shows a tab that is still there"
        );
        assert!(
            runtime.registry().handle(id).is_none(),
            "the trace is gone, so no row comes back"
        );
        assert_eq!(
            app.notice(),
            Some("the session was deleted"),
            "the window says what it did"
        );
    }

    /// A session that is answering is never deleted under the call: the row
    /// stays and the window says why.
    #[test]
    fn a_session_that_is_answering_is_not_deleted() {
        let (runtime, mut app) = window();
        let handle = runtime.registry().start_trace("a session");
        let id = handle.id();
        app.poll();

        // The runtime refuses a session that is running a call; the window
        // must then keep the tab and say why, never remove a row the runtime
        // still holds.
        let before = app.tabs.len();
        app.notice = None;
        app.after_delete(id, Err(crate::runtime::RuntimeError::Busy));

        assert_eq!(app.tabs.len(), before, "the tab stays");
        assert!(app.index_of(id).is_some());
        assert!(runtime.registry().handle(id).is_some());
        assert_eq!(
            app.notice(),
            Some("this session is answering a call; it can be deleted when the call ends")
        );
    }

    /// A tab whose trace is gone is not kept: a row that the registry no
    /// longer holds is a row the window must not show.
    #[test]
    fn a_tab_whose_trace_is_gone_does_not_stay() {
        let (runtime, mut app) = window();
        let handle = runtime.registry().start_trace("a session");
        let id = handle.id();
        app.poll();
        assert!(app.index_of(id).is_some());
        assert!(runtime.registry().remove(id), "the trace goes away");

        app.poll();

        assert!(
            app.index_of(id).is_none(),
            "the window dropped the tab of a trace that is gone"
        );
        assert!(app.selected < app.tabs.len());
    }

    /// A window whose settings file is a file of a directory of its own, so a
    /// test never writes over the settings of the product.
    fn window_in(dir: &std::path::Path, settings: Settings) -> (Arc<Runtime>, BarracudaApp) {
        let runtime = Arc::new(Runtime::new());
        let app = BarracudaApp::new(
            Arc::clone(&runtime),
            None,
            None,
            settings,
            dir.join("settings.json"),
            None,
        );
        (runtime, app)
    }

    /// A folder with one model in it.
    fn folder_with_a_model(dir: &std::path::Path) -> std::path::PathBuf {
        std::fs::create_dir_all(dir).unwrap();
        let model = dir.join("tiny.gguf");
        std::fs::write(&model, b"not really a model").unwrap();
        model
    }

    #[test]
    fn the_window_gives_the_folder_of_the_settings_to_the_runtime() {
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().join("models");
        folder_with_a_model(&folder);
        let settings = Settings {
            models_dir: Some(folder.clone()),
            ..Settings::default()
        };

        let (runtime, app) = window_in(dir.path(), settings);

        assert_eq!(
            runtime.models_dir(),
            folder,
            "a load must look for its model where the settings say"
        );
        assert_eq!(app.models_dir_input, folder.to_string_lossy());
        assert_eq!(
            app.library.len(),
            1,
            "the model of the folder is offered: {:?}",
            app.library
        );
        assert_eq!(app.library[0].label, "tiny");
    }

    #[test]
    fn the_folder_that_is_typed_becomes_the_folder_of_the_models() {
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().join("typed");
        let model = folder_with_a_model(&folder);
        let (runtime, mut app) = window_in(dir.path(), Settings::default());
        let before = runtime.models_dir();

        app.apply_models_dir(&folder.to_string_lossy());

        assert_eq!(runtime.models_dir(), folder, "the runtime was told");
        assert_eq!(app.settings.models_dir.as_deref(), Some(folder.as_path()));
        assert_eq!(app.models_dir_input, folder.to_string_lossy());
        assert!(
            app.library
                .iter()
                .any(|entry| entry.reference == model.to_string_lossy()),
            "the model of the new folder is offered: {:?}",
            app.library
        );
        assert_ne!(before, folder);
    }

    #[test]
    fn a_folder_that_is_not_there_is_created_when_it_is_typed() {
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().join("not-there-yet");
        let (runtime, mut app) = window_in(dir.path(), Settings::default());

        app.apply_models_dir(&folder.to_string_lossy());

        assert!(folder.is_dir(), "the folder the user typed exists now");
        assert_eq!(runtime.models_dir(), folder);
    }

    #[test]
    fn a_path_that_cannot_be_a_folder_is_refused_and_nothing_changes() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("models.txt");
        std::fs::write(&file, b"not a folder").unwrap();
        let (runtime, mut app) = window_in(dir.path(), Settings::default());
        let before = runtime.models_dir();

        app.apply_models_dir(&file.to_string_lossy());

        assert_eq!(runtime.models_dir(), before, "the folder did not change");
        assert!(app.settings.models_dir.is_none(), "nothing was written");
        assert!(
            app.notice()
                .is_some_and(|notice| notice.contains("models.txt")),
            "the window says why: {:?}",
            app.notice
        );
    }

    #[test]
    fn going_back_to_the_default_folder_forgets_the_chosen_one() {
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().join("chosen");
        folder_with_a_model(&folder);
        let (runtime, mut app) = window_in(dir.path(), Settings::default());
        app.apply_models_dir(&folder.to_string_lossy());

        app.use_default_models_dir();

        assert!(app.settings.models_dir.is_none());
        assert_eq!(runtime.models_dir(), crate::download::default_models_dir());
        assert_eq!(
            app.models_dir_input,
            crate::download::default_models_dir().to_string_lossy()
        );
    }

    #[test]
    fn a_model_that_is_deleted_leaves_the_list_and_keeps_its_file() {
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().join("models");
        let model = folder_with_a_model(&folder);
        let settings = Settings {
            models_dir: Some(folder.clone()),
            ..Settings::default()
        };
        let (_runtime, mut app) = window_in(dir.path(), settings);
        let reference = model.to_string_lossy().into_owned();
        assert!(app.library.iter().any(|entry| entry.reference == reference));

        app.delete_model(&reference);

        assert!(
            !app.library.iter().any(|entry| entry.reference == reference),
            "the row is gone: {:?}",
            app.library
        );
        assert!(model.is_file(), "the file of the model stays on disk");
        assert_eq!(app.settings.hidden_models, vec![reference]);
        assert_eq!(
            app.notice(),
            Some("the model was taken out of the list; its file stays on disk")
        );
    }

    #[test]
    fn a_model_that_was_deleted_does_not_come_back_when_the_list_is_read_again() {
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().join("models");
        let model = folder_with_a_model(&folder);
        let settings = Settings {
            models_dir: Some(folder.clone()),
            ..Settings::default()
        };
        let (_runtime, mut app) = window_in(dir.path(), settings);
        app.delete_model(&model.to_string_lossy());

        app.refresh_library();

        assert!(app.library.is_empty(), "{:?}", app.library);
    }

    #[test]
    fn a_model_that_is_opened_again_comes_back_to_the_list() {
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().join("models");
        let model = folder_with_a_model(&folder);
        let settings = Settings {
            models_dir: Some(folder.clone()),
            ..Settings::default()
        };
        let (_runtime, mut app) = window_in(dir.path(), settings);
        let reference = model.to_string_lossy().into_owned();
        app.delete_model(&reference);

        app.remember_model(&reference);

        assert!(app.library.iter().any(|entry| entry.reference == reference));
        assert!(app.settings.hidden_models.is_empty());
    }

    #[test]
    fn a_model_that_is_not_in_the_list_cannot_be_deleted_from_it() {
        let dir = tempfile::tempdir().unwrap();
        let (_runtime, mut app) = window_in(dir.path(), Settings::default());
        let before = app.settings.hidden_models.clone();

        app.delete_model("   ");

        assert_eq!(app.settings.hidden_models, before, "nothing was written");
    }

    /// A popup that is cut off hides its last rows behind a scroll, and the
    /// row that is hidden may be the model the user is looking for.
    #[test]
    fn the_popup_of_the_models_shows_every_model_at_once() {
        assert!(
            library_height(15) >= 15.0 * LIBRARY_ROW_HEIGHT,
            "fifteen models are fifteen rows"
        );
        assert!(library_height(1) >= LIBRARY_ROW_HEIGHT);
        assert!(
            library_height(0) >= LIBRARY_ROW_HEIGHT,
            "the note of an empty list is shown too"
        );
        assert!(
            library_height(10_000) <= library_height(30) + 1.0,
            "a library of a thousand models scrolls instead of growing without end"
        );
    }

    /// A control that reaches past the side of the sidebar is cut off, and a
    /// label that is cut off is a control the user cannot read.
    #[test]
    fn the_settings_section_stays_inside_the_sidebar() {
        let (_runtime, mut app) = window();
        let palette = crate::ui::theme::palette(app.theme);
        let ctx = egui::Context::default();
        crate::ui::theme::apply(&ctx, app.theme);
        let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1280.0, 1024.0));

        let mut room = 0.0_f32;
        let mut used = egui::Rect::NOTHING;
        let _ = ctx.run(
            egui::RawInput {
                screen_rect: Some(screen),
                ..Default::default()
            },
            |ctx| {
                egui::SidePanel::left("side")
                    .exact_width(SIDEBAR_WIDTH)
                    .show(ctx, |ui| {
                        room = ui.max_rect().right();
                        app.settings_section(ui, palette);
                        used = ui.min_rect();
                    });
            },
        );

        assert!(
            used.right() <= room + 1.0,
            "the settings reach x = {} and the sidebar ends at x = {}",
            used.right(),
            room
        );
    }

    /// The Download button: a model that is already on this machine is never
    /// fetched again, and the window says so.
    #[test]
    fn a_model_that_is_already_on_this_machine_is_not_downloaded_again() {
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().join("models");
        let model = folder_with_a_model(&folder);
        let settings = Settings {
            models_dir: Some(folder.clone()),
            ..Settings::default()
        };
        let (runtime, mut app) = window_in(dir.path(), settings);

        app.download_model("owner/name:tiny.gguf");

        assert!(
            runtime.registry().handles().is_empty(),
            "nothing is fetched for a model that is already here"
        );
        let notice = app.notice().unwrap_or_default();
        assert!(
            notice.contains("already on this machine"),
            "the window says the model is here: {notice}"
        );
        assert!(model.is_file(), "the file is untouched");
    }

    /// A reference that is not on this machine starts a job of its own, with a
    /// trace of its own, and the job opens nothing.
    #[test]
    fn a_reference_that_is_not_on_this_machine_starts_a_download_of_its_own() {
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().join("models");
        std::fs::create_dir_all(&folder).unwrap();
        let settings = Settings {
            models_dir: Some(folder.clone()),
            ..Settings::default()
        };
        let (runtime, mut app) = window_in(dir.path(), settings);
        let missing = folder.join("missing.gguf");

        app.download_model(&missing.to_string_lossy());

        let handles = runtime.registry().handles();
        assert_eq!(handles.len(), 1, "a download of its own is started");
        let id = handles[0].id();
        assert!(
            app.index_of(id).is_some(),
            "the download has a tab of its own, so its progress is in a log"
        );
        let mut events = Vec::new();
        for _ in 0..600 {
            events = runtime.registry().events_since(id, 0);
            if events
                .iter()
                .any(|x| matches!(x.kind, trace::EventKind::ResolveRefused { .. }))
            {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        assert!(
            events
                .iter()
                .any(|x| matches!(x.kind, trace::EventKind::ResolveRefused { .. })),
            "a file that is not there is refused in the trace: {events:?}"
        );
        assert!(
            !events
                .iter()
                .any(|x| matches!(x.kind, trace::EventKind::OpenStarted { .. })),
            "a download opens nothing: {events:?}"
        );
        runtime.close(id).ok();
    }

    /// The dropdown shows the name of the model that is picked, and the
    /// reference itself when the list does not hold it, so the dropdown never
    /// says "choose a model" while a model is named.
    #[test]
    fn the_dropdown_shows_the_model_that_is_picked() {
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().join("models");
        folder_with_a_model(&folder);
        let settings = Settings {
            models_dir: Some(folder.clone()),
            ..Settings::default()
        };
        let (_runtime, app) = window_in(dir.path(), settings);

        assert_eq!(dropdown_label(&app.library, ""), "choose a model");
        assert_eq!(dropdown_label(&app.library, "   "), "choose a model");
        assert_eq!(
            dropdown_label(&app.library, &app.library[0].reference),
            "tiny",
            "a model that is picked shows its name"
        );
        let typed = "unsloth/Qwen3-0.6B-GGUF:Qwen3-0.6B-IQ4_XS.gguf";
        assert_eq!(
            dropdown_label(&app.library, typed),
            typed,
            "a reference the list does not hold shows as it is"
        );
    }

    /// The Download button fetches what the field beside it holds, and never
    /// the model the dropdown shows: a download is not a load.
    #[test]
    fn the_download_button_fetches_what_the_field_beside_it_holds() {
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().join("models");
        let model = folder_with_a_model(&folder);
        let settings = Settings {
            models_dir: Some(folder.clone()),
            ..Settings::default()
        };
        let (runtime, mut app) = window_in(dir.path(), settings);
        // The dropdown holds a model that is on this machine, and the field
        // beside Download names one that is not.
        app.model_input = app.library[0].reference.clone();
        let missing = folder.join("missing.gguf");
        app.download_input = missing.to_string_lossy().into_owned();

        app.start_download();

        let handles = runtime.registry().handles();
        assert_eq!(
            handles.len(),
            1,
            "the field beside Download starts the download"
        );
        let id = handles[0].id();
        assert!(
            app.index_of(id).is_some(),
            "the download has a tab of its own, so its progress is in a log"
        );
        let notice = app.notice().unwrap_or_default();
        assert!(
            notice.contains(&app.download_input),
            "the window says what it fetches: {notice}"
        );
        assert!(model.is_file(), "the model of the dropdown is untouched");
        for _ in 0..600 {
            if runtime
                .registry()
                .events_since(id, 0)
                .iter()
                .any(|x| matches!(x.kind, trace::EventKind::ResolveRefused { .. }))
            {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        runtime.close(id).ok();
    }

    /// A model that a download put in the folder is offered by the dropdown
    /// once the transfer is over.
    #[test]
    fn a_model_that_was_downloaded_joins_the_dropdown() {
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().join("models");
        std::fs::create_dir_all(&folder).unwrap();
        let settings = Settings {
            models_dir: Some(folder.clone()),
            ..Settings::default()
        };
        let (runtime, mut app) = window_in(dir.path(), settings);
        assert!(
            app.library.is_empty(),
            "the folder holds no model yet: {:?}",
            app.library
        );
        // The file is where a transfer lands it; the job is the acquisition
        // of a file that is already there, which is the end of every download
        // that does not fail.
        let model = folder.join("fetched.gguf");
        std::fs::write(&model, b"not really a model").unwrap();
        let handle = runtime.download(&model.to_string_lossy());

        for _ in 0..600 {
            app.poll();
            if app
                .library
                .iter()
                .any(|entry| entry.reference.ends_with("fetched.gguf"))
            {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }

        assert!(
            app.library
                .iter()
                .any(|entry| entry.reference.ends_with("fetched.gguf")),
            "the model the download finished is offered by the dropdown: {:?}",
            app.library
        );
        runtime.close(handle.id()).ok();
    }

    /// The Stop button ends the call that is running, and the Unload button
    /// takes the model out of memory while its log stays.
    #[test]
    fn the_stop_button_ends_the_call_and_the_unload_button_frees_the_model() {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("tiny.gguf");
        std::fs::write(&model, testutil::qwen3_fixture_seeded_with_tokenizer(7)).unwrap();
        let settings = Settings {
            models_dir: Some(dir.path().to_path_buf()),
            ..Settings::default()
        };
        let (runtime, mut app) = window_in(dir.path(), settings);
        let id = runtime.load(&model.to_string_lossy()).id();
        for _ in 0..600 {
            if runtime.report(id).is_some_and(|report| report.ready) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        assert!(
            runtime.report(id).is_some_and(|report| report.ready),
            "the tiny fixture must load"
        );
        assert!(
            app.loaded_session().is_some(),
            "a model that is loaded can be unloaded"
        );
        assert!(
            app.busy_session().is_none(),
            "nothing is running before a call is made"
        );

        runtime
            .call(
                id,
                "hello",
                CallParams {
                    max_tokens: Some(UNTIL_CONTEXT_FULL),
                    ..CallParams::default()
                },
            )
            .unwrap();
        assert_eq!(
            app.busy_session(),
            Some(id),
            "the call that is running is the one the Stop button acts on"
        );
        app.stop_model();
        for _ in 0..600 {
            if runtime
                .registry()
                .events_since(id, 0)
                .iter()
                .any(|x| matches!(x.kind, trace::EventKind::CallFinished { .. }))
            {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        let stop = runtime
            .registry()
            .events_since(id, 0)
            .iter()
            .find_map(|x| match &x.kind {
                trace::EventKind::CallFinished { stop, .. } => Some(*stop),
                _ => None,
            })
            .expect("the call ended");
        assert_eq!(
            stop,
            StopReason::Stopped,
            "the call ended because it was stopped"
        );

        app.unload_model();
        assert!(
            runtime.report(id).is_none(),
            "the model is out of memory: {notice}",
            notice = app.notice().unwrap_or_default()
        );
        assert!(
            runtime.registry().handle(id).is_some(),
            "the log of the session stays"
        );
        runtime.close(id).ok();
    }

    #[test]
    fn an_empty_field_beside_download_downloads_nothing() {
        let (runtime, mut app) = window();
        app.model_input = "unsloth/Qwen3-0.6B-GGUF:Qwen3-0.6B-IQ4_XS.gguf".to_string();

        app.start_download();

        assert!(
            runtime.registry().handles().is_empty(),
            "nothing is started for an empty field, whatever the dropdown holds"
        );
        let notice = app.notice().unwrap_or_default();
        assert!(
            notice.contains("empty") && notice.contains("owner/name:file.gguf"),
            "the window says what to type: {notice}"
        );
    }

    /// The Refresh button: a model that was dropped into the folder by hand is
    /// offered once the list is read again.
    #[test]
    fn the_list_of_models_is_read_again_when_it_is_asked_for() {
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().join("models");
        std::fs::create_dir_all(&folder).unwrap();
        let settings = Settings {
            models_dir: Some(folder.clone()),
            ..Settings::default()
        };
        let (_runtime, mut app) = window_in(dir.path(), settings);
        assert!(
            app.library.is_empty(),
            "the folder holds no model yet: {:?}",
            app.library
        );

        std::fs::write(folder.join("dropped.gguf"), b"not really a model").unwrap();
        app.refresh_models();

        assert!(
            app.library
                .iter()
                .any(|entry| entry.reference.ends_with("dropped.gguf")),
            "the model that was dropped in is offered: {:?}",
            app.library
        );
        let notice = app.notice().unwrap_or_default();
        assert!(
            notice.contains("read again"),
            "the window says what it did: {notice}"
        );
    }

    #[test]
    fn the_budget_dropdown_follows_the_context_field_and_not_the_session_that_is_ready() {
        // A session that is ready runs at 8K and the Context field now asks for
        // 32K: the budgets that fit 32K are the ones that are offered, so the
        // field the user changed is the one that decides.
        assert_eq!(budget_window(Some(32_768), Some(8_192)), Some(32_768));
        // A window that was picked below the one a session runs at is kept.
        assert_eq!(budget_window(Some(4_096), Some(8_192)), Some(4_096));
        // The field leaves the window to the tuner, so the window that is known
        // -- the one the session runs at -- is the one that is used.
        assert_eq!(budget_window(None, Some(8_192)), Some(8_192));
        // Nothing is known about either, so every budget is offered.
        assert_eq!(budget_window(None, None), None);
    }

    #[test]
    fn the_window_of_the_budget_dropdown_is_the_one_the_field_asks_for() {
        let mut app = BarracudaApp::new(
            Arc::new(Runtime::new()),
            None,
            None,
            Settings::default(),
            PathBuf::from("settings.json"),
            None,
        );
        app.context_input = "32768".to_string();
        assert_eq!(app.budget_context(), Some(32_768));
        app.context_input = "auto".to_string();
        assert_eq!(app.budget_context(), None);
    }

    #[test]
    fn a_session_that_is_ready_is_given_the_budget_the_fields_hold() {
        // The fields ask for 16K of budget beside a window of 32K, and the
        // session that is ready runs at 8K: it is given the budget that was
        // asked for, and a call of it produces what its own window has left
        // and says so. Nothing is refused and nothing is rewritten.
        let fit = crate::runtime::fit_call(
            &CallParams {
                max_tokens: Some(16_384),
                ..CallParams::default()
            },
            8_192,
            &LoadOptions::default(),
            vec![1, 2, 3],
        )
        .expect("a call");
        assert_eq!(fit.budget, 8_189);
        assert!(!fit.notes.is_empty(), "{:?}", fit.notes);
        // A budget that fits the window of the session is kept.
        let fit = crate::runtime::fit_call(
            &CallParams {
                max_tokens: Some(2_048),
                ..CallParams::default()
            },
            8_192,
            &LoadOptions::default(),
            vec![1, 2, 3],
        )
        .expect("a call");
        assert_eq!(fit.budget, 2_048);
        assert!(fit.notes.is_empty(), "{:?}", fit.notes);
        // A budget with no cap but the window stays what it is.
        let fit = crate::runtime::fit_call(
            &CallParams {
                max_tokens: Some(UNTIL_CONTEXT_FULL),
                ..CallParams::default()
            },
            8_192,
            &LoadOptions::default(),
            vec![1, 2, 3],
        )
        .expect("a call");
        assert_eq!(fit.budget, 8_189);
        assert!(fit.notes.is_empty(), "{:?}", fit.notes);
    }

    /// The window the fields ask for may be longer than the window of a session
    /// that is already loaded, and the budget the fields hold may be above that
    /// session. The session is given the budget that was asked for.
    #[test]
    fn a_session_that_is_ready_is_given_the_budget_that_was_asked_for() {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("tiny.gguf");
        std::fs::write(&model, testutil::qwen3_fixture_seeded_with_tokenizer(7)).unwrap();
        let settings = Settings {
            models_dir: Some(dir.path().to_path_buf()),
            ..Settings::default()
        };
        let (runtime, mut app) = window_in(dir.path(), settings);
        let id = runtime.load(&model.to_string_lossy()).id();
        for _ in 0..600 {
            if runtime.report(id).is_some_and(|report| report.ready) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        let context = runtime
            .report(id)
            .and_then(|report| report.context)
            .expect("a session that is ready has a window");

        // The fields ask for a budget above the window the session runs at,
        // beside a window that would hold it.
        app.context_input = (context * 8).to_string();
        app.max_tokens_input = "16384".to_string();
        app.apply_call_defaults();

        let mut applied = None;
        for _ in 0..600 {
            applied = runtime.report(id).and_then(|report| report.max_tokens);
            if applied.is_some() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let applied = applied.expect("the session was given a budget");
        assert_eq!(
            applied, 16_384,
            "the session is given the budget the fields hold; a call cuts it to what its \
             window has left"
        );
        runtime.close(id).ok();
    }
}
