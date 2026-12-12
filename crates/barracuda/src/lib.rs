//! Barracuda AI Systems Accelerator.
//!
//! The product crate: the hardware probe, the tuning policy, the runtime that
//! runs a model on a worker thread and records every step as a trace, and the
//! model acquisition that feeds the runtime.
//!
//! The functions at the bottom are the modes of the binary: the desktop
//! application and the headless modes that print what the product knows.

pub mod branding;
pub mod chat;
pub mod choices;
pub mod dialog;
pub mod download;
pub mod endpoint_client;
pub mod error;
pub mod hardware;
pub mod library;
pub mod persist;
pub mod recovery;
pub mod resources;
pub mod runtime;
pub mod server;
pub mod tuning;
pub mod ui;

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use crate::error::BarracudaError;
use crate::recovery::{Retries, Supervisor, Tick};

/// How often the endpoint looks at the session it serves.
///
/// The wait before a reload is counted in seconds, so a quarter of a second is
/// often enough to start one on time and it costs nothing.
const SERVE_TICK: Duration = Duration::from_millis(250);

/// Opens the desktop application.
///
/// The window holds one tab per trace, and the title of the window is the
/// name of the product. The title carries no version string: the version line
/// lives in the About panel, so there is one place where it can be wrong and
/// one place where it is checked.
pub fn run_gui() -> Result<(), BarracudaError> {
    let settings_path = persist::default_settings_path();
    let startup = ui::app::BarracudaApp::read_settings(&settings_path);
    let saved = startup
        .settings
        .window
        .as_ref()
        .map(|window| (window.width, window.height))
        .unwrap_or(ui::app::DEFAULT_WINDOW);
    // A size that was saved by an earlier build, or typed into the settings by
    // hand, is raised to the smallest size the layout can honour.
    let size = (
        saved.0.max(ui::app::MIN_WINDOW.0),
        saved.1.max(ui::app::MIN_WINDOW.1),
    );

    // The endpoint of the product starts with the window, on a thread of its
    // own: the window never waits for it. The endpoint the settings keep wins
    // over the environment, so the address a client was given keeps working
    // from one run to the next.
    let runtime = Arc::new(runtime::Runtime::new());
    let endpoint = server::endpoint_of(startup.settings.endpoint.as_deref());
    let (server, server_problem) = match endpoint {
        Ok(endpoint) => match server::Server::start(Arc::clone(&runtime), endpoint) {
            Ok(server) => (Some(server), None),
            Err(e) => (None, Some(e.to_string())),
        },
        Err(e) => (None, Some(e.to_string())),
    };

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
                    runtime,
                    server,
                    server_problem,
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

/// Serves the endpoint of the product until the process is interrupted.
///
/// The model the settings name is loaded — or the built-in default — and the
/// endpoint serves it. The base URL is the first line of the output, so a
/// script finds the port of the endpoint without reading the window.
///
/// The endpoint takes no flag: it uses the configuration the tuner of the
/// product chose. The only thing an operator can say is where it listens, and
/// that is the environment variable `BARRACUDA_PORT`.
///
/// The settings the user saved for the model are what the load is made with:
/// the window, the budget, the sampling and the device. Nothing the settings
/// hold stops the endpoint: a value this build cannot run is brought to the
/// closest value it can, and what ran in its place is printed.
///
/// The session is watched the way the window watches one: a worker that ends
/// without a word is marked as a failed session, and a session that failed is
/// loaded again when the settings ask for it, with the same waits and the same
/// refusals. The endpoint keeps serving whatever it has; a reload is printed.
pub fn run_serve() -> Result<(), BarracudaError> {
    let settings_path = persist::default_settings_path();
    let (settings, problem) = match persist::Settings::load(&settings_path) {
        Ok(settings) => (settings, None),
        Err(e) => (persist::Settings::default(), Some(e.to_string())),
    };
    if let Some(problem) = problem {
        eprintln!("barracuda: {problem}");
    }

    let model = persist::model_to_run(&settings);
    let fitted = persist::load_options(&settings, &model);
    for note in &fitted.notes {
        eprintln!("barracuda: {note}");
    }
    if let Some(text) = fitted.options.budget_note() {
        eprintln!("barracuda: {text}");
    }
    let options = fitted.options;
    // The endpoint takes no flag: it runs in the mode the settings name, and
    // with what the user asked the system to keep.
    let runtime = Arc::new(runtime::Runtime::with_reserve(
        runtime::BackendPolicy::Measured,
        persist::reserve_of(&settings),
    ));
    // The folder of the models is a setting like the reserve: a model is
    // looked for where the user keeps the models, and one that is missing is
    // downloaded there.
    runtime.set_models_dir(download::models_dir_of(settings.models_dir.as_deref()));
    let session = runtime.load_with_options(&model, options).id();

    let endpoint = server::endpoint_of(settings.endpoint.as_deref())
        .map_err(|e| BarracudaError::Message(e.to_string()))?;
    let server = server::Server::start(Arc::clone(&runtime), endpoint)
        .map_err(|e| BarracudaError::Message(e.to_string()))?;

    // A file that named an address nothing served was removed by the start of
    // the endpoint: saying so tells a reader why their script lost its URL.
    if let Some(stale) = server.stale_endpoint_removed() {
        eprintln!("barracuda: removed endpoint.txt, which named {stale} and nothing served it");
    }

    // The first line is the URL the endpoint really bound.
    println!("{}", server.base_url());
    println!("barracuda: serving {model} at {}", server.base_url());

    // The endpoint runs until the process is interrupted, and the session it
    // serves is watched the whole time.
    let retries = persist::retries_of(&settings);
    let mut supervisor = match retries {
        Retries::Off => None,
        _ => Some(Supervisor::new(model.clone(), options, retries, session)),
    };
    // The notes the worker writes after the model is opened -- what ran in
    // place of what was asked for, once the architecture of the model is
    // known -- are printed as they arrive, the way the notes of the settings
    // are printed before the load.
    let mut read: std::collections::HashMap<trace::TraceId, NotesRead> =
        std::collections::HashMap::new();
    loop {
        std::thread::sleep(SERVE_TICK);
        // A worker that ended without a word leaves a session that reads as a
        // load that is still running for ever: it is marked here, so the trace
        // says why the endpoint has no model.
        runtime.note_dead_workers();
        for report in runtime.reports() {
            let seen = read.entry(report.id).or_default();
            for note in worker_notes(runtime.registry(), report.id, seen) {
                eprintln!("barracuda: {note}");
            }
        }
        if let Some(line) = serve_tick(&mut supervisor, &runtime, &model) {
            println!("{line}");
        }
    }
}

/// What the endpoint has already read of the trace of a session.
#[derive(Debug, Default)]
struct NotesRead {
    /// The sequence of the last event that was read.
    cursor: u64,
    /// Whether the model of the session was opened.
    ///
    /// The notes the settings were fitted with are printed before the load, so
    /// a note the worker writes before the model is opened says nothing new;
    /// the notes written once the architecture of the model is known do.
    opened: bool,
}

/// The notes the worker of a session wrote since the last look, in order.
fn worker_notes(
    registry: &trace::TraceRegistry,
    id: trace::TraceId,
    read: &mut NotesRead,
) -> Vec<String> {
    let mut out = Vec::new();
    for event in registry.events_since(id, read.cursor) {
        read.cursor = event.seq;
        match &event.kind {
            trace::EventKind::OpenFinished { .. } => read.opened = true,
            trace::EventKind::Note { text } if read.opened => out.push(text.clone()),
            _ => {}
        }
    }
    out
}

/// One look at the session the endpoint serves.
///
/// It returns the line the endpoint prints, when it prints one: a reload is
/// announced, and so is the end of the recovery. A supervisor that stopped is
/// dropped: nothing is loaded again on its own any more.
fn serve_tick(
    supervisor: &mut Option<Supervisor>,
    runtime: &runtime::Runtime,
    model: &str,
) -> Option<String> {
    let tick = match supervisor {
        Some(supervisor) => supervisor.tick(runtime),
        None => return None,
    };
    match tick {
        Tick::Idle => None,
        Tick::Reloaded { attempt, .. } => Some(format!(
            "barracuda: the session failed, so {model} was loaded again (attempt {attempt})"
        )),
        Tick::Stopped(stop) => {
            *supervisor = None;
            Some(format!("barracuda: {}", stop.reason()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{serve_tick, worker_notes, NotesRead, Retries, Supervisor};
    use crate::runtime::{LoadOptions, Runtime};

    /// The notes the worker writes once the model is opened are printed, and
    /// the notes the settings were already fitted with are not printed twice.
    #[test]
    fn the_notes_of_the_worker_are_read_once_the_model_is_opened() {
        let runtime = Runtime::new();
        let handle = runtime.registry().start_trace("owner/name:model.gguf");
        let id = handle.id();
        handle.emit(trace::EventKind::Note {
            text: "what the settings were fitted with".to_string(),
        });
        handle.emit(trace::EventKind::OpenFinished {
            arch: "qwen4exp".to_string(),
            layers: 41,
            quantisation: "IQ4_XS".to_string(),
            bytes: 1,
        });
        handle.emit(trace::EventKind::Note {
            text: "the session runs at 262144 tokens".to_string(),
        });

        let mut read = NotesRead::default();
        assert_eq!(
            worker_notes(runtime.registry(), id, &mut read),
            vec!["the session runs at 262144 tokens".to_string()],
            "only what the settings could not say is read"
        );
        assert!(
            worker_notes(runtime.registry(), id, &mut read).is_empty(),
            "a note is read once"
        );

        handle.emit(trace::EventKind::Note {
            text: "a note that arrives later".to_string(),
        });
        assert_eq!(
            worker_notes(runtime.registry(), id, &mut read),
            vec!["a note that arrives later".to_string()]
        );
    }

    /// A model reference that names a file of this machine that is not there:
    /// a load of it fails at once, without a network.
    fn missing_model() -> String {
        std::env::temp_dir()
            .join("barracuda-serve-recovery-missing-model.gguf")
            .to_string_lossy()
            .into_owned()
    }

    /// The endpoint loads a failed model again and says so, and it says why
    /// when it stops.
    #[test]
    fn the_endpoint_loads_a_failed_model_again_and_says_when_it_stops() {
        let runtime = Runtime::new();
        let model = missing_model();
        let id = runtime.registry().start_trace(&model).id();
        runtime.session_whose_worker_ended(id, &model, |_| {});
        let mut supervisor = Some(Supervisor::new(
            model.clone(),
            LoadOptions::default(),
            Retries::Times(1),
            id,
        ));

        // The wait of the first attempt is not over: nothing is said.
        assert_eq!(serve_tick(&mut supervisor, &runtime, &model), None);

        // The wait is over: the model is loaded again, and the endpoint says
        // it. The reload of a file that is not there fails at once, so the
        // next look is the end of the recovery.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        let mut said = Vec::new();
        while std::time::Instant::now() < deadline {
            if let Some(line) = serve_tick(&mut supervisor, &runtime, &model) {
                said.push(line);
                if supervisor.is_none() {
                    break;
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }

        assert_eq!(said.len(), 2, "one reload and one end: {said:?}");
        assert!(said[0].contains("loaded again"), "{}", said[0]);
        assert!(said[0].contains("attempt 1"), "{}", said[0]);
        assert!(said[1].contains("not loaded again"), "{}", said[1]);
        assert!(supervisor.is_none(), "nothing is watched any more");
        runtime.shutdown();
    }

    /// An endpoint whose settings ask for no recovery watches nothing and
    /// says nothing.
    #[test]
    fn an_endpoint_that_was_not_asked_to_recover_says_nothing() {
        let runtime = Runtime::new();
        let mut supervisor: Option<Supervisor> = None;

        assert_eq!(serve_tick(&mut supervisor, &runtime, "a model"), None);
    }
}
