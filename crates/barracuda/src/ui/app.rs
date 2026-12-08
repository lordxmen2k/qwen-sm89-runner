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
use crate::endpoint_client;
use crate::hardware::Hardware;
use crate::persist::{Settings, WindowGeometry};
use crate::runtime::{CallEvent, CallParams, Runtime, StopReason};
use crate::server::{self, Server};
use crate::ui::about;
use crate::ui::run_tab::{self, RunView};
use crate::ui::theme::{self, ThemeChoice};
use crate::ui::trace_tab::{self, Action};
use crate::ui::view_model::{self, TraceDetail, TraceState, TraceSummary};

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

/// The parameters of a call the window starts.
fn window_params() -> CallParams {
    CallParams {
        max_tokens: WINDOW_MAX_TOKENS,
        fit_to_context: true,
        ..CallParams::default()
    }
}

/// The width of the sidebar.
pub(crate) const SIDEBAR_WIDTH: f32 = 240.0;

/// The smallest width of the field a model reference is typed in.
const MIN_MODEL_FIELD_WIDTH: f32 = 160.0;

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

/// The size of the window when the product has no size of its own.
pub const DEFAULT_WINDOW: (f32, f32) = (1100.0, 820.0);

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
/// measures the height the stats really take: at this width they need 394 px,
/// and with the conversation, the floor of the log and the gaps the tab needs
/// 678 px, which the 800 px of this window leave.
///
/// A monitor that cannot give the window this height — a small laptop, or a
/// display scaled up — gets a window as tall as it can give: there the stats
/// scroll rather than push the conversation off the screen, which is the only
/// case in which anything but the log scrolls.
pub const MIN_WINDOW: (f32, f32) = (900.0, 800.0);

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
    /// The model reference the user types.
    model_input: String,
    /// Whether the model of the settings has been loaded.
    started: bool,
    /// Whether the About window is open.
    about_open: bool,
    /// The last thing that went wrong, shown to the user.
    notice: Option<String>,
    /// The size of the window, as it was last painted.
    window: Option<WindowGeometry>,
    /// Whether the thread that wakes the window for new events was started.
    notifier: bool,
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
        // The runtime runs in what the settings say from the first frame: a
        // session never reads a reserve that changed under it, and the reserve
        // of the settings is the one the first load is planned with.
        let reserve = crate::persist::reserve_of(&settings);
        runtime.set_reserve(reserve);
        // The window holds no address of its own: it talks to the endpoint of
        // the product, at the address that endpoint really bound. When the
        // endpoint could not start there is no address, and the reason it could
        // not start is the reason of the panel.
        let (client_endpoint, client_problem) = match &server {
            Some(server) => match endpoint_client::Endpoint::parse(&server.client_base_url()) {
                Ok(endpoint) => (Some(endpoint), None),
                Err(e) => (None, Some(e.to_string())),
            },
            None => (
                None,
                Some(
                    server_problem
                        .clone()
                        .unwrap_or_else(|| "the endpoint of the product is not running".to_string()),
                ),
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
            started: false,
            // The About panel is opened by the button of the top bar: a
            // window that opens on every start covers the work.
            about_open: false,
            notice: None,
            window: None,
            notifier: false,
        };
        app.tabs.push(Tab::new(TabKind::Endpoints, TraceId(0)));
        app.tabs.push(Tab::new(TabKind::Client, TraceId(0)));
        app
    }

    /// Loads a model. Every load has a trace of its own, and therefore a tab
    /// of its own.
    fn load(&mut self, spec: &str) {
        let spec = spec.trim();
        if spec.is_empty() {
            self.notice = Some("the model reference is empty".to_string());
            return;
        }
        let handle = self.runtime.load(spec);
        self.ensure_tab(handle.id());
        if let Some(index) = self.index_of(handle.id()) {
            self.selected = index;
        }
        self.remember_model(spec);
        self.notice = None;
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

    /// The first frame loads the model of the settings, or the built-in
    /// default.
    ///
    /// The acquisition never downloads a model that is already on the
    /// machine, so the model is there and not fetched again.
    fn start(&mut self) {
        self.started = true;
        let spec = self.model_input.clone();
        self.load(&spec);
    }

    /// Keeps the model in the settings, so the next run starts with it.
    fn remember_model(&mut self, spec: &str) {
        let spec = spec.to_string();
        self.settings.last_models.retain(|model| model != &spec);
        self.settings.last_models.push(spec);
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
        self.tabs.insert(
            index,
            Tab::new(TabKind::Trace(id), id),
        );
    }

    /// The place of a trace in the tab bar.
    fn index_of(&self, id: TraceId) -> Option<usize> {
        self.tabs
            .iter()
            .position(|tab| tab.kind == TabKind::Trace(id))
    }

    /// Reads the events the traces have and the application has not seen.
    ///
    /// The registry holds the events; the application keeps its own copy of
    /// them and reads only the new ones. Nothing here waits for a worker.
    fn poll(&mut self) -> bool {
        let now = SystemTime::now();
        let mut changed = false;
        for handle in self.runtime.registry().handles() {
            self.ensure_tab(handle.id());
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

        changed |= self.drain_turns();
        changed |= self.drain_probe();
        changed
    }

    /// Reads what the running turns of the conversations report.
    fn drain_turns(&mut self) -> bool {
        let mut changed = false;
        for tab in self.tabs.iter_mut() {
            let Some(mut turn) = tab.chat.turn.take() else {
                continue;
            };
            let (reported, ended) = drain_one(&mut turn, &mut tab.chat.conversation);
            changed |= reported;
            if !ended {
                tab.chat.turn = Some(turn);
            }
        }
        // The turn of the endpoint of the product belongs to the session and
        // not to a tab, so it is drained here. Without this the reply of the
        // endpoint would never reach the conversation, and the turn would
        // stay set for ever.
        if let Some(mut turn) = self.client.chat.turn.take() {
            let (reported, ended) = drain_one(&mut turn, &mut self.client.chat.conversation);
            changed |= reported;
            if !ended {
                self.client.chat.turn = Some(turn);
            }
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
    fn base_url(&self) -> Option<String> {
        self.server.as_ref().map(|server| server.base_url())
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
        } else if !reports.is_empty() {
            ("Loading", palette.warn)
        } else {
            ("No model", palette.dim)
        }
    }

    /// The top bar: the product, the model that is ready, the state and the
    /// URL of the endpoint.
    fn top_panel(&mut self, ctx: &egui::Context) {
        let mut load: Option<String> = None;
        let mut theme = self.theme;
        let mut about_open = self.about_open;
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
                let (dot, _) =
                    ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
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
                let width = model_field_width(
                    trace_tab::field_width(ui, "Load"),
                    ui.spacing().text_edit_width,
                );
                ui.add(egui::TextEdit::singleline(&mut self.model_input).desired_width(width));
                if ui.button("Load").clicked() {
                    load = Some(self.model_input.clone());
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
        self.run_open = run_open;

        // The load is issued outside the panel, so that the runtime is not
        // touched while the interface is borrowed.
        if let Some(spec) = load {
            self.load(&spec);
        }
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


    /// The side panel: the list of the traces, newest first.
    fn side_panel(&mut self, ctx: &egui::Context) {
        let rows: Vec<(usize, String)> = self
            .tabs
            .iter()
            .enumerate()
            .rev()
            .map(|(index, tab)| (index, side_row(tab)))
            .collect();
        let selected = self.selected;

        egui::SidePanel::left("side")
            .exact_width(SIDEBAR_WIDTH)
            .show(ctx, |ui| {
                ui.label(egui::RichText::new("Traces").strong());
                ui.separator();
                egui::ScrollArea::vertical()
                    .id_salt("side-traces")
                    .show(ui, |ui| {
                    for (index, text) in &rows {
                        if ui
                            .selectable_label(*index == selected, text.as_str())
                            .clicked()
                        {
                            self.selected = *index;
                        }
                    }
                });
            });
    }

    /// The central panel: the tab of the selected subject.
    fn central_panel(&mut self, ctx: &egui::Context) {
        let palette = theme::palette(self.theme);
        let notice = self.notice.clone();
        let selected = self.selected;
        let kind = self.tabs.get(selected).map(|tab| tab.kind);

        if let Some(notice) = notice {
            egui::TopBottomPanel::bottom("notice").show(ctx, |ui| {
                ui.colored_label(palette.error, notice);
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
                                    ui.label(
                                        egui::RichText::new(description).color(palette.dim),
                                    );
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
                    ui.colored_label(
                        palette.error,
                        "the endpoint of the product is not running",
                    );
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
            Action::ClientConnect => self.probe_client(),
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
        }
    }

    /// Sends a message of the conversation of a trace.
    fn send_chat(&mut self, id: TraceId, message: &str) {
        let Some(index) = self.index_of(id) else {
            return;
        };
        if self.tabs[index].chat.turn.is_some() {
            self.notice = Some("the model is still answering".to_string());
            return;
        }
        let prompt = self.tabs[index].chat.conversation.push_user(message);
        let (sender, receiver) = channel();
        match self
            .runtime
            .call_streaming(id, &prompt, window_params(), sender)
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
                self.notice = Some(e.to_string());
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
            self.notice = Some("the endpoint is still answering".to_string());
            return;
        }
        let Some(endpoint) = self.client.endpoint.clone() else {
            self.notice = Some("the endpoint of the product is not running".to_string());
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
            self.notice = Some("the endpoint of the product is not running".to_string());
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
        }
    }
}

/// What a call of the local runtime reports, applied to a conversation.
///
/// The answer says whether the event ended the turn. A turn that already
/// reported its end is never failed afterwards.
fn apply_local(conversation: &mut chat::Conversation, event: CallEvent) -> bool {
    match event {
        CallEvent::Started { .. } => false,
        CallEvent::Token { text, .. } => {
            conversation.push_token(&text);
            false
        }
        CallEvent::Finished { timings, stop, .. } => {
            conversation.finish(chat::Timings::measured(&timings), Some(stop));
            true
        }
        CallEvent::Refused(reason) | CallEvent::Failed(reason) => {
            conversation.fail(&reason);
            true
        }
    }
}

/// What a turn of the endpoint of the product reports, applied to a
/// conversation.
///
/// The answer says whether the event ended the turn.
fn apply_client_turn(conversation: &mut chat::Conversation, event: ClientTurn) -> bool {
    match event {
        ClientTurn::Token(text) => {
            conversation.push_token(&text);
            false
        }
        ClientTurn::Done(Ok(reply)) => {
            // The reason is the one the endpoint reported, and a reason the
            // product does not know stays unknown.
            let stop = reply
                .finish_reason
                .as_deref()
                .and_then(StopReason::parse);
            conversation.finish(reply.timings(), stop);
            true
        }
        ClientTurn::Done(Err(e)) => {
            conversation.fail(&e.to_string());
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
fn drain_one(turn: &mut Turn, conversation: &mut chat::Conversation) -> (bool, bool) {
    let mut changed = false;
    let mut ended = false;
    loop {
        match turn.try_next() {
            Ok(TurnEvent::Local(event)) => {
                changed = true;
                ended |= apply_local(conversation, event);
            }
            Ok(TurnEvent::Client(event)) => {
                changed = true;
                ended |= apply_client_turn(conversation, event);
            }
            Err(TryRecvError::Empty) => return (changed, ended),
            Err(TryRecvError::Disconnected) => {
                if !ended {
                    conversation.fail("the turn ended without an answer");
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

        let changed = self.poll();
        if !self.started {
            self.start();
        }

        self.top_panel(ctx);
        self.side_panel(ctx);
        self.central_panel(ctx);
        self.run_window(ctx);
        let base_url = self.base_url();
        let mut about_open = self.about_open;
        about::window(ctx, &mut about_open, base_url);
        self.about_open = about_open;

        if changed {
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

#[cfg(test)]
mod tests {
    use super::{
        client_request, drain_one, model_field_width, startup_model, BarracudaApp, ClientTurn, Turn,
        DEFAULT_WINDOW, MIN_WINDOW, WINDOW_CHROME, WINDOW_ITEM_SPACING,
    };
    use crate::chat;
    use crate::endpoint_client;
    use crate::persist::Settings;
    use crate::runtime::{CallEvent, Runtime, StopReason};
    use crate::ui::trace_tab;
    use model::{OsReserve, RunMode};
    use std::path::PathBuf;
    use std::sync::mpsc::channel;
    use std::sync::Arc;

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

    #[test]
    fn a_finished_call_is_not_failed_when_its_sender_goes_away() {
        let mut conversation = chat::Conversation::new();
        conversation.push_user("hello");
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
        let (changed, ended) = drain_one(&mut turn, &mut conversation);
        assert!(changed);
        assert!(ended);
        assert_eq!(conversation.error(), None, "a finished call is not a failure");
        assert_eq!(conversation.messages().len(), 2);
        assert_eq!(conversation.messages()[1].content, "hi");
    }

    #[test]
    fn a_turn_that_ends_without_a_word_is_a_failure() {
        let mut conversation = chat::Conversation::new();
        conversation.push_user("hello");
        let (sender, receiver) = channel::<CallEvent>();
        drop(sender);
        let mut turn = Turn::Local(receiver);
        let (changed, ended) = drain_one(&mut turn, &mut conversation);
        assert!(changed);
        assert!(ended);
        assert_eq!(
            conversation.error(),
            Some("the turn ended without an answer")
        );
    }

    #[test]
    fn the_reply_of_the_endpoint_of_the_product_reaches_the_conversation() {
        let mut conversation = chat::Conversation::new();
        conversation.push_user("hello");
        let (sender, receiver) = channel();
        sender.send(ClientTurn::Token("hi".to_string())).unwrap();
        sender
            .send(ClientTurn::Done(Ok(endpoint_client::Reply::default())))
            .unwrap();
        drop(sender);
        let mut turn = Turn::Client(receiver);
        let (changed, ended) = drain_one(&mut turn, &mut conversation);
        assert!(changed);
        assert!(ended);
        assert_eq!(conversation.error(), None);
        assert_eq!(conversation.messages().len(), 2);
        assert_eq!(conversation.messages()[1].content, "hi");
    }

    #[test]
    fn the_refusal_of_the_endpoint_of_the_product_reaches_the_conversation() {
        let mut conversation = chat::Conversation::new();
        conversation.push_user("hello");
        let (sender, receiver) = channel();
        sender
            .send(ClientTurn::Done(Err(endpoint_client::ClientError::Configuration(
                "the endpoint is not there".to_string(),
            ))))
            .unwrap();
        drop(sender);
        let mut turn = Turn::Client(receiver);
        let (_, ended) = drain_one(&mut turn, &mut conversation);
        assert!(ended);
        assert_eq!(conversation.error(), Some("the endpoint is not there"));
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
            app.notice.as_deref(),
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
}
