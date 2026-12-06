//! The eframe application: one window, one tab per trace.
//!
//! The application never touches the model, the engine or the card. A load
//! and a call are commands to the runtime, and the result of both arrives as
//! trace events, so the interface thread is never blocked by a load or by a
//! call.
//!
//! Every load has a trace of its own, and every trace has a tab of its own:
//! no trace shares a tab with another.

use std::path::{Path, PathBuf};
use std::time::Duration;

use eframe::egui;
use trace::{Event, TraceId};

use crate::branding;
use crate::persist::{Settings, WindowGeometry};
use crate::runtime::{CallParams, Runtime};
use crate::ui::about;
use crate::ui::theme::{self, ThemeChoice};
use crate::ui::trace_tab::{self, Action};
use crate::ui::view_model::{self, TraceDetail, TraceState, TraceSummary};

/// How often the interface looks for work while a load or a call is running.
const BUSY_POLL: Duration = Duration::from_millis(100);

/// The size of the window when the product has no size of its own.
pub const DEFAULT_WINDOW: (f32, f32) = (1100.0, 720.0);

/// The smallest the window may be.
pub const MIN_WINDOW: (f32, f32) = (640.0, 480.0);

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

/// One trace, one tab.
struct Tab {
    /// The id of the trace.
    id: TraceId,
    /// The sequence number of the last event that was read.
    seen: u64,
    /// The events that were read, oldest first.
    events: Vec<Event>,
    /// What the side list shows of the trace.
    summary: TraceSummary,
    /// What the tab shows of the trace.
    detail: TraceDetail,
}

/// The application.
pub struct BarracudaApp {
    /// The runtime every load and every call is sent to.
    runtime: Runtime,
    /// The settings of the product.
    settings: Settings,
    /// Where the settings are kept.
    settings_path: PathBuf,
    /// Why the settings file could not be read, when it could not be read.
    settings_problem: Option<String>,
    /// The theme the user asked for.
    theme: ThemeChoice,
    /// The index of the selected tab.
    selected: usize,
    /// The tabs, one per trace, in the order the traces were created.
    tabs: Vec<Tab>,
    /// The model reference the user types.
    model_input: String,
    /// The prompt the user types.
    prompt: String,
    /// Whether the model of the settings has been loaded.
    started: bool,
    /// Whether the About window is open.
    about_open: bool,
    /// The last thing that went wrong, shown to the user.
    notice: Option<String>,
    /// The size of the window, as it was last painted.
    window: Option<WindowGeometry>,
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
        settings: Settings,
        settings_path: PathBuf,
        problem: Option<String>,
    ) -> BarracudaApp {
        let theme = ThemeChoice::parse(&settings.theme).unwrap_or(ThemeChoice::Dark);
        let model_input = startup_model(&settings);
        BarracudaApp {
            runtime: Runtime::new(),
            settings,
            settings_path,
            settings_problem: problem,
            theme,
            selected: 0,
            tabs: Vec::new(),
            model_input,
            prompt: String::new(),
            started: false,
            about_open: true,
            notice: None,
            window: None,
        }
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
        if self.tabs.iter().any(|tab| tab.id == id) {
            return;
        }
        // The ids of the traces grow with every trace, so the tab of a new
        // trace goes where it belongs: after the tabs that came before it.
        let index = self.tabs.partition_point(|tab| tab.id < id);
        self.tabs.insert(
            index,
            Tab {
                id,
                seen: 0,
                events: Vec::new(),
                summary: view_model::summarise(id, &[], 0),
                detail: view_model::detail(&[]),
            },
        );
    }

    /// The place of a trace in the tab bar.
    fn index_of(&self, id: TraceId) -> Option<usize> {
        self.tabs.iter().position(|tab| tab.id == id)
    }

    /// Reads the events the traces have and the application has not seen.
    ///
    /// The registry holds the events; the application keeps its own copy of
    /// them and reads only the new ones. Nothing here waits for a worker.
    fn poll(&mut self) -> bool {
        let mut changed = false;
        for handle in self.runtime.registry().handles() {
            self.ensure_tab(handle.id());
        }

        for tab in self.tabs.iter_mut() {
            let new = self.runtime.registry().events_since(tab.id, tab.seen);
            if new.is_empty() {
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
            tab.detail = view_model::detail(&tab.events);
        }

        if self.selected >= self.tabs.len() {
            self.selected = self.tabs.len().saturating_sub(1);
        }
        changed
    }

    /// Whether a load or a call is still running.
    fn busy(&self) -> bool {
        self.tabs.iter().any(|tab| {
            if !matches!(tab.summary.state, TraceState::Ready | TraceState::Failed) {
                return true;
            }
            tab.detail
                .calls
                .iter()
                .any(|call| !call.finished && call.error.is_none())
        })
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

    /// The top panel: the title of the window, the model, the tab bar.
    fn top_panel(&mut self, ctx: &egui::Context) {
        let mut load: Option<String> = None;

        egui::TopBottomPanel::top("top").show(ctx, |ui| {
            ui.horizontal(|ui| {
                // The title of the window carries no version string: the
                // version line lives in the About panel.
                ui.label(egui::RichText::new(branding::PRODUCT_NAME).strong());
                ui.add_space(16.0);

                ui.label("Theme");
                egui::ComboBox::from_id_salt("theme")
                    .selected_text(self.theme.name())
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut self.theme,
                            ThemeChoice::Dark,
                            ThemeChoice::Dark.name(),
                        );
                        ui.selectable_value(
                            &mut self.theme,
                            ThemeChoice::Light,
                            ThemeChoice::Light.name(),
                        );
                        ui.selectable_value(
                            &mut self.theme,
                            ThemeChoice::System,
                            ThemeChoice::System.name(),
                        );
                    });

                ui.add_space(16.0);
                if ui.button("About").clicked() {
                    self.about_open = true;
                }
            });

            ui.horizontal(|ui| {
                ui.label("Model");
                ui.text_edit_singleline(&mut self.model_input);
                if ui.button("Load").clicked() {
                    load = Some(self.model_input.clone());
                }
            });

            if let Some(problem) = &self.settings_problem {
                // The settings file could not be read, and it is not written
                // over either.
                ui.colored_label(theme::palette(self.theme).error, problem.as_str());
            }

            // The tab bar: one tab per trace, in the order the traces were
            // created.
            let labels: Vec<(usize, String)> = self
                .tabs
                .iter()
                .enumerate()
                .map(|(index, tab)| (index, trace_tab::short_label(&tab.summary.title)))
                .collect();
            let selected = self.selected;
            ui.horizontal_wrapped(|ui| {
                for (index, label) in &labels {
                    if ui
                        .selectable_label(*index == selected, label.as_str())
                        .clicked()
                    {
                        self.selected = *index;
                    }
                }
            });
        });

        // The load is issued outside the panel, so that the runtime is not
        // touched while the interface is borrowed.
        if let Some(spec) = load {
            self.load(&spec);
        }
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

        egui::SidePanel::left("side").show(ctx, |ui| {
            ui.heading("Traces");
            egui::ScrollArea::vertical().show(ui, |ui| {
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

    /// The central panel: the tab of the selected trace.
    fn central_panel(&mut self, ctx: &egui::Context) {
        let palette = theme::palette(self.theme);
        let selection = self.selection();
        let notice = self.notice.clone();

        egui::CentralPanel::default().show(ctx, |ui| {
            if let Some(notice) = notice.as_deref() {
                ui.colored_label(palette.error, notice);
            }

            let Some((id, summary, detail)) = selection.as_ref() else {
                ui.heading("No trace yet");
                ui.label("Load a model to start one. Every load has a tab of its own.");
                return;
            };

            match trace_tab::paint(ui, &palette, summary, detail, &mut self.prompt) {
                Some(Action::Call(prompt)) => {
                    match self.runtime.call(*id, &prompt, CallParams::default()) {
                        Ok(()) => self.notice = None,
                        Err(e) => self.notice = Some(e.to_string()),
                    }
                }
                None => {}
            }
        });
    }

    /// The trace of the selected tab, as the view model sees it.
    fn selection(&self) -> Option<(TraceId, TraceSummary, TraceDetail)> {
        let tab = self.tabs.get(self.selected)?;
        Some((tab.id, tab.summary.clone(), tab.detail.clone()))
    }
}

impl eframe::App for BarracudaApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        theme::apply(ctx, self.theme);
        self.remember_window(ctx);

        let changed = self.poll();
        if !self.started {
            self.start();
        }

        self.top_panel(ctx);
        self.side_panel(ctx);
        self.central_panel(ctx);
        about::window(ctx, &mut self.about_open);

        if changed {
            // Something happened, so the next frame comes at once.
            ctx.request_repaint();
        }
        if self.busy() {
            // A load or a call is running, so the interface keeps looking.
            ctx.request_repaint_after(BUSY_POLL);
        }
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.save_settings();
        self.runtime.shutdown();
    }
}

/// The row of a trace in the side list: its label, its state and its elapsed
/// time.
fn side_row(tab: &Tab) -> String {
    let mut row = format!(
        "{}  [{}]",
        trace_tab::short_label(&tab.summary.title),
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

/// The model the product starts with: the one the settings name, or the
/// built-in default.
fn startup_model(settings: &Settings) -> String {
    settings
        .last_models
        .last()
        .cloned()
        .unwrap_or_else(|| qwen_sm89_runner::model_ref::DEFAULT_MODEL.to_string())
}

#[cfg(test)]
mod tests {
    use super::startup_model;
    use crate::persist::Settings;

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
}
