//! The settings file and the trace files.
//!
//! The settings are small, plain and hand-editable: one JSON object with one
//! key per line. A missing file gives the defaults; a malformed file is an
//! error, because a file that is silently discarded is a file that is
//! silently overwritten on the next run.
//!
//! The trace files are the JSON Lines of the trace crate, read back into
//! events. Nothing secret is stored here: there is no credential field and
//! no token support.

use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use model::{OsReserve, RunMode};
use qwen_sm89_runner::json::{self, JsonValue};
use thiserror::Error;
use trace::{CallTimings, Event, EventKind, Level, SourceKind, StopReason, TuneCandidate};

use crate::runtime::LoadOptions;
use crate::tuning::BackendChoice;

/// The settings of the product.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// The name of the theme: `Dark`, `Light` or `System`.
    pub theme: String,
    /// The model references the user opened last, newest last.
    pub last_models: Vec<String>,
    /// The model references the user took out of the list.
    ///
    /// A model that is taken out of the list keeps its file: the reference is
    /// remembered here so the row does not come back the next time the folder
    /// is read, and it comes back only when the user opens that model again.
    pub hidden_models: Vec<String>,
    /// Where the models are kept, when the user chose a directory.
    pub models_dir: Option<PathBuf>,
    /// The endpoint the product listens on, when the user chose one.
    ///
    /// It is the address and the port the user typed, such as
    /// `127.0.0.1:8080`. Without it the environment is read, and without that
    /// the operating system chooses a free port on every run.
    pub endpoint: Option<String>,
    /// The size of the window, when the product remembers it.
    pub window: Option<WindowGeometry>,
    /// The last calibration, when the product measured one.
    pub calibration: Option<CalibrationRecord>,
    /// The name of the run mode: `normal`, `balanced` or `performance`.
    pub run_mode: String,
    /// What the user asked the system to keep of the card, in bytes.
    pub os_vram_reserve_bytes: Option<u64>,
    /// What the user asked the system to keep of the system memory, in bytes.
    pub os_ram_reserve_bytes: Option<u64>,
    /// What was asked for of the last load of each model, oldest first.
    pub model_settings: Vec<ModelSettings>,
    /// Whether the window loads a model the moment it opens.
    ///
    /// The user loads the model by hand when this is off, so every value of
    /// the section of a load can be changed before the model runs.
    pub run_on_start: bool,
    /// The model that ran last, so a run that starts on its own starts with
    /// the model the user was really running.
    pub last_running_model: Option<String>,
    /// How many times a model may be loaded again when its session fails.
    ///
    /// It is written the way a budget is: `0` is no recovery at all, `-1` is
    /// no cap, and any other number is that many retries. A number that is
    /// not a number of retries is read as `0`, and the window shows what is
    /// in force.
    pub recover_retries: i64,
}

/// How many models keep the settings of their last load.
///
/// The list is bounded so a settings file cannot grow without end: the
/// oldest entry is dropped when a model beyond this many is loaded.
pub const MODEL_SETTINGS_KEPT: usize = 64;

/// How many model references each list of the settings keeps.
///
/// Both lists are bounded so a settings file cannot grow without end: the
/// oldest reference is dropped when a reference beyond this many is kept.
pub const LAST_MODELS_KEPT: usize = 64;

/// The devices a load may be asked to run on. A device that is not one of
/// these is a mistake in the file, and a file that is silently discarded is a
/// file that is silently overwritten.
pub const MODEL_DEVICES: [&str; 2] = ["gpu", "cpu"];

/// What was asked for of the last load of one model.
///
/// Every value is optional: a value that was not asked for is the value the
/// product chose for itself, and the next load of the model asks for nothing
/// and gets the same thing.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelSettings {
    /// The model reference these settings belong to.
    pub model: String,
    /// The context window that was asked for.
    pub context: Option<usize>,
    /// The tokens a call may produce that were asked for.
    pub max_tokens: Option<usize>,
    /// The temperature that was asked for.
    pub temperature: Option<f32>,
    /// The top-p that was asked for.
    pub top_p: Option<f32>,
    /// The device that was asked for: `gpu` or `cpu`.
    pub device: Option<String>,
}

impl Default for Settings {
    /// The dark theme, no model, no window, no calibration and the balanced
    /// mode with nothing asked for on top of it.
    fn default() -> Settings {
        Settings {
            theme: "Dark".to_string(),
            last_models: Vec::new(),
            hidden_models: Vec::new(),
            models_dir: None,
            endpoint: None,
            window: None,
            calibration: None,
            run_mode: RunMode::Balanced.as_str().to_string(),
            os_vram_reserve_bytes: None,
            os_ram_reserve_bytes: None,
            model_settings: Vec::new(),
            run_on_start: false,
            last_running_model: None,
            recover_retries: 0,
        }
    }
}

/// What was asked for of the last load of a model, when it is remembered.
pub fn model_settings<'a>(settings: &'a Settings, model: &str) -> Option<&'a ModelSettings> {
    settings
        .model_settings
        .iter()
        .find(|entry| entry.model == model)
}

/// Keeps the model that ran last, so a run that starts on its own starts with
/// the model the user was really running.
pub fn remember_running_model(settings: &mut Settings, model: &str) {
    settings.last_running_model = Some(model.to_string());
}

/// The model a run that starts on its own loads: the one that ran last, or
/// the one the settings name, or the built-in default.
pub fn model_to_run(settings: &Settings) -> String {
    settings
        .last_running_model
        .clone()
        .unwrap_or_else(|| startup_model(settings))
}

/// How many times a model may be loaded again when its session fails.
///
/// A number the settings hold that is not a number of retries is read as no
/// recovery at all: the product never guesses a budget the user did not write.
pub fn retries_of(settings: &Settings) -> crate::recovery::Retries {
    crate::recovery::Retries::from_number(settings.recover_retries)
        .unwrap_or(crate::recovery::Retries::Off)
}

/// What the settings ask of the load of a model, brought to what this build
/// can run.
///
/// The settings of the user are what every load of the model is made with,
/// whatever starts it: the window, the budget, the sampling and the device. A
/// model the settings say nothing about is loaded with nothing asked for,
/// which leaves the choice to the tuner.
///
/// Nothing the settings hold stops a load. A value this build cannot run is
/// brought to the closest value it can, and every change is a note: the caller
/// is told what ran instead of being told what it may ask for.
pub fn load_options(settings: &Settings, model: &str) -> crate::runtime::Fitted {
    let Some(entry) = model_settings(settings, model) else {
        return LoadOptions::default().fitted();
    };
    let (device, device_note) = match entry.device.as_deref() {
        None => (None, None),
        Some("gpu") => (Some(BackendChoice::Cuda), None),
        Some("cpu") => (Some(BackendChoice::CpuRef), None),
        Some(other) => (
            None,
            Some(format!(
                "the device {other:?} the settings name for {model} is not a device; the devices \
                 are {}: the tuner chooses",
                MODEL_DEVICES.join(", ")
            )),
        ),
    };
    let mut fitted = LoadOptions {
        context: entry.context,
        max_tokens: entry.max_tokens,
        temperature: entry.temperature,
        top_p: entry.top_p,
        device,
    }
    .fitted();
    if let Some(note) = device_note {
        fitted.notes.insert(0, note);
    }
    fitted
}

/// Keeps what was asked for of a load, so the next run of the model starts
/// with it and the values are not typed again.
///
/// One model has one entry: what was asked for last is what the next load
/// starts with. The oldest entry is dropped when the list grows past
/// [`MODEL_SETTINGS_KEPT`].
pub fn remember_model_settings(
    settings: &mut Settings,
    model: &str,
    context: Option<usize>,
    max_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    device: Option<String>,
) {
    settings.model_settings.retain(|entry| entry.model != model);
    settings.model_settings.push(ModelSettings {
        model: model.to_string(),
        context,
        max_tokens,
        temperature,
        top_p,
        device,
    });
    if settings.model_settings.len() > MODEL_SETTINGS_KEPT {
        let excess = settings.model_settings.len() - MODEL_SETTINGS_KEPT;
        settings.model_settings.drain(..excess);
    }
}

/// Keeps a model in the list, so the next run starts with it and the
/// dropdown offers it.
///
/// One model is one reference: what was opened last is the newest of the list,
/// and a model that was taken out of the list is in the list again. The
/// oldest reference is dropped when the list grows past [`LAST_MODELS_KEPT`].
pub fn remember_model(settings: &mut Settings, model: &str) {
    settings.last_models.retain(|entry| entry != model);
    settings.last_models.push(model.to_string());
    while settings.last_models.len() > LAST_MODELS_KEPT {
        settings.last_models.remove(0);
    }
    settings.hidden_models.retain(|entry| entry != model);
}

/// Takes a model out of the list.
///
/// The file of the model is never touched: a model is expensive to fetch and
/// the file on this machine may be the only copy there is. The reference is
/// kept as hidden, so the row does not come back the next time the folder of
/// the models is read; a model that is opened again is in the list again.
pub fn forget_model(settings: &mut Settings, model: &str) {
    settings.last_models.retain(|entry| entry != model);
    if !settings.hidden_models.iter().any(|entry| entry == model) {
        settings.hidden_models.push(model.to_string());
    }
    while settings.hidden_models.len() > LAST_MODELS_KEPT {
        settings.hidden_models.remove(0);
    }
}

/// The reserve the settings describe.
///
/// A mode name that is not a mode cannot come out of a file that loaded, so
/// the balanced mode is the fallback of a name that is not one.
pub fn reserve_of(settings: &Settings) -> OsReserve {
    let mode = RunMode::parse(&settings.run_mode).unwrap_or(RunMode::Balanced);
    let mut reserve = OsReserve::for_mode(mode);
    if let Some(bytes) = settings.os_vram_reserve_bytes {
        reserve = reserve.with_vram_bytes(bytes);
    }
    if let Some(bytes) = settings.os_ram_reserve_bytes {
        reserve = reserve.with_ram_bytes(bytes);
    }
    reserve
}

/// Writes a reserve into the settings.
///
/// Only what the user asked for is stored as a number; a reserve that is the
/// policy of its mode is written as the mode alone, so a machine whose totals
/// change is not pinned to a number that was computed for another machine.
pub fn set_reserve(settings: &mut Settings, reserve: OsReserve) {
    settings.run_mode = reserve.mode().as_str().to_string();
    settings.os_vram_reserve_bytes = None;
    settings.os_ram_reserve_bytes = None;
    if reserve.vram_chosen_by_user() {
        settings.os_vram_reserve_bytes = Some(reserve.vram_bytes(None));
    }
    if reserve.ram_chosen_by_user() {
        settings.os_ram_reserve_bytes = Some(reserve.ram_bytes(None));
    }
}

/// The size of the window.
#[derive(Debug, Clone, PartialEq)]
pub struct WindowGeometry {
    pub width: f32,
    pub height: f32,
}

/// One calibration run and what it measured.
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationRecord {
    /// When it was measured, in seconds since the Unix epoch.
    pub at_unix: u64,
    /// The candidates that were measured.
    pub candidates: Vec<CalibrationEntry>,
}

/// One measured candidate of a calibration.
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationEntry {
    /// The name of the configuration.
    pub name: String,
    /// The measured rate, in tokens per second.
    pub tokens_per_second: f64,
    /// Whether it was the one that was chosen.
    pub chosen: bool,
}

/// Why a file could not be read or written.
#[derive(Debug, Clone, PartialEq, Error)]
#[error("{message}")]
pub struct PersistError {
    /// What went wrong, in plain words.
    pub message: String,
}

impl PersistError {
    /// A refusal with a message.
    fn new(message: impl Into<String>) -> PersistError {
        PersistError {
            message: message.into(),
        }
    }
}

impl Settings {
    /// Read the settings from a file.
    ///
    /// A file that is not there gives the defaults. A file that cannot be
    /// read, or that cannot be parsed, is an error: it is never discarded
    /// and never overwritten without a word.
    pub fn load(path: &Path) -> Result<Settings, PersistError> {
        let text = match std::fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Settings::default()),
            Err(e) => return Err(PersistError::new(format!("{}: {e}", path.display()))),
        };
        let value = json::parse(&text)
            .map_err(|e| PersistError::new(format!("{}: {e}", path.display())))?;
        Settings::from_json(&value, path)
    }

    /// Write the settings to a file.
    ///
    /// The write is atomic: the file is written beside the target and then
    /// renamed over it, so a reader never sees half a file.
    pub fn save(&self, path: &Path) -> Result<(), PersistError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| PersistError::new(format!("{}: {e}", parent.display())))?;
            }
        }
        let text = self.to_json().write_pretty();
        let temporary = temporary_path(path);
        std::fs::write(&temporary, text.as_bytes())
            .map_err(|e| PersistError::new(format!("{}: {e}", temporary.display())))?;
        if let Err(e) = std::fs::rename(&temporary, path) {
            // The temporary file is left behind only when the rename failed;
            // it is removed so that a later run does not find a stale copy.
            let _ = std::fs::remove_file(&temporary);
            return Err(PersistError::new(format!("{}: {e}", path.display())));
        }
        Ok(())
    }

    /// The settings as a JSON object.
    fn to_json(&self) -> JsonValue {
        let window = match &self.window {
            Some(window) => JsonValue::Object(vec![
                (
                    "width".to_string(),
                    JsonValue::Number(f64::from(window.width)),
                ),
                (
                    "height".to_string(),
                    JsonValue::Number(f64::from(window.height)),
                ),
            ]),
            None => JsonValue::Null,
        };
        let calibration = match &self.calibration {
            Some(record) => JsonValue::Object(vec![
                (
                    "at_unix".to_string(),
                    JsonValue::Number(record.at_unix as f64),
                ),
                (
                    "candidates".to_string(),
                    JsonValue::Array(
                        record
                            .candidates
                            .iter()
                            .map(|entry| {
                                JsonValue::Object(vec![
                                    ("name".to_string(), JsonValue::String(entry.name.clone())),
                                    (
                                        "tokens_per_second".to_string(),
                                        JsonValue::Number(entry.tokens_per_second),
                                    ),
                                    ("chosen".to_string(), JsonValue::Bool(entry.chosen)),
                                ])
                            })
                            .collect(),
                    ),
                ),
            ]),
            None => JsonValue::Null,
        };
        JsonValue::Object(vec![
            ("theme".to_string(), JsonValue::String(self.theme.clone())),
            (
                "last_models".to_string(),
                JsonValue::Array(
                    self.last_models
                        .iter()
                        .map(|model| JsonValue::String(model.clone()))
                        .collect(),
                ),
            ),
            (
                "hidden_models".to_string(),
                JsonValue::Array(
                    self.hidden_models
                        .iter()
                        .map(|model| JsonValue::String(model.clone()))
                        .collect(),
                ),
            ),
            (
                "models_dir".to_string(),
                match &self.models_dir {
                    Some(dir) => JsonValue::String(dir.to_string_lossy().into_owned()),
                    None => JsonValue::Null,
                },
            ),
            (
                "endpoint".to_string(),
                match &self.endpoint {
                    Some(endpoint) => JsonValue::String(endpoint.clone()),
                    None => JsonValue::Null,
                },
            ),
            ("window".to_string(), window),
            ("calibration".to_string(), calibration),
            (
                "run_mode".to_string(),
                JsonValue::String(self.run_mode.clone()),
            ),
            (
                "os_vram_reserve_bytes".to_string(),
                match self.os_vram_reserve_bytes {
                    Some(bytes) => JsonValue::Number(bytes as f64),
                    None => JsonValue::Null,
                },
            ),
            (
                "os_ram_reserve_bytes".to_string(),
                match self.os_ram_reserve_bytes {
                    Some(bytes) => JsonValue::Number(bytes as f64),
                    None => JsonValue::Null,
                },
            ),
            (
                "model_settings".to_string(),
                JsonValue::Array(
                    self.model_settings
                        .iter()
                        .map(|entry| {
                            JsonValue::Object(vec![
                                ("model".to_string(), JsonValue::String(entry.model.clone())),
                                (
                                    "context".to_string(),
                                    match entry.context {
                                        Some(context) => JsonValue::Number(context as f64),
                                        None => JsonValue::Null,
                                    },
                                ),
                                (
                                    "max_tokens".to_string(),
                                    match entry.max_tokens {
                                        Some(tokens) => {
                                            JsonValue::Number(crate::runtime::budget_to_number(
                                                tokens,
                                            ) as f64)
                                        }
                                        None => JsonValue::Null,
                                    },
                                ),
                                (
                                    "temperature".to_string(),
                                    match entry.temperature {
                                        Some(temperature) => {
                                            JsonValue::Number(f64::from(temperature))
                                        }
                                        None => JsonValue::Null,
                                    },
                                ),
                                (
                                    "top_p".to_string(),
                                    match entry.top_p {
                                        Some(top_p) => JsonValue::Number(f64::from(top_p)),
                                        None => JsonValue::Null,
                                    },
                                ),
                                (
                                    "device".to_string(),
                                    match &entry.device {
                                        Some(device) => JsonValue::String(device.clone()),
                                        None => JsonValue::Null,
                                    },
                                ),
                            ])
                        })
                        .collect(),
                ),
            ),
            (
                "run_on_start".to_string(),
                JsonValue::Bool(self.run_on_start),
            ),
            (
                "last_running_model".to_string(),
                match &self.last_running_model {
                    Some(model) => JsonValue::String(model.clone()),
                    None => JsonValue::Null,
                },
            ),
            (
                "recover_retries".to_string(),
                JsonValue::Number(self.recover_retries as f64),
            ),
        ])
    }

    /// The settings as they are read from a JSON object.
    fn from_json(value: &JsonValue, path: &Path) -> Result<Settings, PersistError> {
        let theme = optional_string(value, "theme")?.unwrap_or_else(|| "Dark".to_string());
        let last_models = string_list(value, "last_models", path)?;
        let hidden_models = string_list(value, "hidden_models", path)?;
        let models_dir = match optional_string(value, "models_dir")? {
            Some(text) => Some(PathBuf::from(text)),
            None => None,
        };
        let endpoint = optional_string(value, "endpoint")?;
        let window = match optional_member(value, "window")? {
            Some(JsonValue::Object(_)) => {
                let members = value.get("window").unwrap_or(&JsonValue::Null);
                let width = optional_number(members, "width")?.unwrap_or(0.0) as f32;
                let height = optional_number(members, "height")?.unwrap_or(0.0) as f32;
                Some(WindowGeometry { width, height })
            }
            Some(_) => {
                return Err(PersistError::new(format!(
                    "{}: the setting \"window\" is not an object",
                    path.display()
                )))
            }
            None => None,
        };
        let calibration = match optional_member(value, "calibration")? {
            Some(JsonValue::Object(_)) => {
                let members = value.get("calibration").unwrap_or(&JsonValue::Null);
                let at_unix = optional_number(members, "at_unix")?.unwrap_or(0.0) as u64;
                let candidates = match optional_member(members, "candidates")? {
                    Some(JsonValue::Array(items)) => {
                        let mut entries = Vec::with_capacity(items.len());
                        for item in items {
                            let name = optional_string(item, "name")?.unwrap_or_default();
                            let tokens_per_second =
                                optional_number(item, "tokens_per_second")?.unwrap_or(0.0);
                            let chosen = optional_bool(item, "chosen")?.unwrap_or(false);
                            entries.push(CalibrationEntry {
                                name,
                                tokens_per_second,
                                chosen,
                            });
                        }
                        entries
                    }
                    Some(_) => {
                        return Err(PersistError::new(format!(
                            "{}: the calibration holds a list that is not a list",
                            path.display()
                        )))
                    }
                    None => Vec::new(),
                };
                Some(CalibrationRecord {
                    at_unix,
                    candidates,
                })
            }
            Some(_) => {
                return Err(PersistError::new(format!(
                    "{}: the setting \"calibration\" is not an object",
                    path.display()
                )))
            }
            None => None,
        };

        let run_mode = match optional_string(value, "run_mode")? {
            Some(name) => {
                if RunMode::parse(&name).is_none() {
                    let modes: Vec<&str> = RunMode::ALL.iter().map(|mode| mode.as_str()).collect();
                    return Err(PersistError::new(format!(
                        "{}: the run mode {name:?} is not a mode; the modes are {}",
                        path.display(),
                        modes.join(", ")
                    )));
                }
                name
            }
            None => RunMode::Balanced.as_str().to_string(),
        };
        let os_vram_reserve_bytes = optional_bytes(value, "os_vram_reserve_bytes", path)?;
        let os_ram_reserve_bytes = optional_bytes(value, "os_ram_reserve_bytes", path)?;
        let model_settings = model_settings_from_json(value, path)?;
        let run_on_start = optional_bool(value, "run_on_start")?.unwrap_or(false);
        let last_running_model = optional_string(value, "last_running_model")?;
        let recover_retries = optional_whole(value, "recover_retries", path)?.unwrap_or(0);

        Ok(Settings {
            theme,
            last_models,
            hidden_models,
            models_dir,
            endpoint,
            window,
            calibration,
            run_mode,
            os_vram_reserve_bytes,
            os_ram_reserve_bytes,
            model_settings,
            run_on_start,
            last_running_model,
            recover_retries,
        })
    }
}

/// What was asked for of the last load of each model, as it is read from a
/// JSON object.
///
/// A file of an earlier build has no such key, and it holds no load settings.
fn model_settings_from_json(
    value: &JsonValue,
    path: &Path,
) -> Result<Vec<ModelSettings>, PersistError> {
    let items = match optional_member(value, "model_settings")? {
        Some(JsonValue::Array(items)) => items,
        Some(_) => {
            return Err(PersistError::new(format!(
                "{}: the setting \"model_settings\" is not a list",
                path.display()
            )))
        }
        None => return Ok(Vec::new()),
    };
    let mut entries = Vec::with_capacity(items.len());
    for item in items {
        if !matches!(item, JsonValue::Object(_)) {
            return Err(PersistError::new(format!(
                "{}: the setting \"model_settings\" holds something that is not a model",
                path.display()
            )));
        }
        let model = optional_string(item, "model")?.unwrap_or_default();
        let context = optional_count(item, "context", path)?;
        let max_tokens = optional_budget(item, "max_tokens", path)?;
        let temperature = optional_float(item, "temperature", path)?;
        let top_p = optional_float(item, "top_p", path)?;
        let device = match optional_string(item, "device")? {
            Some(name) => {
                if !MODEL_DEVICES.contains(&name.as_str()) {
                    return Err(PersistError::new(format!(
                        "{}: the device {name:?} is not a device; the devices are {}",
                        path.display(),
                        MODEL_DEVICES.join(", ")
                    )));
                }
                Some(name)
            }
            None => None,
        };
        entries.push(ModelSettings {
            model,
            context,
            max_tokens,
            temperature,
            top_p,
            device,
        });
    }
    Ok(entries)
}

/// A member that is a budget of tokens, when it is there.
///
/// A whole number is a budget; -1 is no cap but the context window, as
/// llama.cpp writes it. Anything else is a mistake in the file, and a file
/// that is silently discarded is a file that is silently overwritten.
fn optional_budget(
    value: &JsonValue,
    key: &str,
    path: &Path,
) -> Result<Option<usize>, PersistError> {
    let Some(number) = optional_number(value, key)? else {
        return Ok(None);
    };
    if !number.is_finite() || number.fract() != 0.0 {
        return Err(PersistError::new(format!(
            "{}: the setting {key:?} is not a whole number of tokens",
            path.display()
        )));
    }
    if number > usize::MAX as f64 {
        return Err(PersistError::new(format!(
            "{}: the setting {key:?} is more tokens than this machine can count",
            path.display()
        )));
    }
    crate::runtime::budget_from_number(number as i64)
        .map(Some)
        .ok_or_else(|| {
            PersistError::new(format!(
                "{}: the setting {key:?} is not a budget of tokens: -1 is the only budget that \
                 is not a count",
                path.display()
            ))
        })
}

/// A member that is a whole number of tokens, when it is there.
fn optional_count(
    value: &JsonValue,
    key: &str,
    path: &Path,
) -> Result<Option<usize>, PersistError> {
    let Some(number) = optional_number(value, key)? else {
        return Ok(None);
    };
    if !number.is_finite() || number < 0.0 || number.fract() != 0.0 {
        return Err(PersistError::new(format!(
            "{}: the setting {key:?} is not a whole number of tokens",
            path.display()
        )));
    }
    if number > usize::MAX as f64 {
        return Err(PersistError::new(format!(
            "{}: the setting {key:?} is more tokens than this machine can count",
            path.display()
        )));
    }
    Ok(Some(number as usize))
}

/// A member that is a number, when it is there.
fn optional_float(value: &JsonValue, key: &str, path: &Path) -> Result<Option<f32>, PersistError> {
    let Some(number) = optional_number(value, key)? else {
        return Ok(None);
    };
    if !number.is_finite() || number.abs() > f64::from(f32::MAX) {
        return Err(PersistError::new(format!(
            "{}: the setting {key:?} is not a number this product can hold",
            path.display()
        )));
    }
    Ok(Some(number as f32))
}

/// A member that is a whole number, negative or not, when it is there.
///
/// A number that is not whole, or that this product cannot hold, is refused:
/// a setting that says something else is never quietly turned into another.
fn optional_whole(value: &JsonValue, key: &str, path: &Path) -> Result<Option<i64>, PersistError> {
    let Some(number) = optional_number(value, key)? else {
        return Ok(None);
    };
    // Every whole number a double holds exactly.
    const LARGEST: f64 = 9_007_199_254_740_992.0;
    if !number.is_finite() || number.fract() != 0.0 || number.abs() > LARGEST {
        return Err(PersistError::new(format!(
            "{}: the setting {key:?} is not a whole number",
            path.display()
        )));
    }
    Ok(Some(number as i64))
}

/// A member that is a whole number of bytes, when it is there.
fn optional_bytes(value: &JsonValue, key: &str, path: &Path) -> Result<Option<u64>, PersistError> {
    let Some(number) = optional_number(value, key)? else {
        return Ok(None);
    };
    if !number.is_finite() || number < 0.0 || number.fract() != 0.0 {
        return Err(PersistError::new(format!(
            "{}: the setting {key:?} is not a whole number of bytes",
            path.display()
        )));
    }
    Ok(Some(number as u64))
}

/// The model the product starts with: the one the settings name, or the
/// built-in default.
pub fn startup_model(settings: &Settings) -> String {
    settings
        .last_models
        .last()
        .cloned()
        .unwrap_or_else(|| qwen_sm89_runner::model_ref::DEFAULT_MODEL.to_string())
}

/// The path of the settings file: `%APPDATA%\Barracuda\settings.json`.
pub fn default_settings_path() -> PathBuf {
    base_directory("APPDATA")
        .join("Barracuda")
        .join("settings.json")
}

/// The directory the trace files are kept in: `%LOCALAPPDATA%\Barracuda\traces`.
pub fn default_traces_dir() -> PathBuf {
    base_directory("LOCALAPPDATA")
        .join("Barracuda")
        .join("traces")
}

/// The file the base URL of the endpoint is written to:
/// `%LOCALAPPDATA%\Barracuda\endpoint.txt`.
///
/// The file holds the URL the endpoint really bound, so a script finds the
/// port of the endpoint without reading the window.
pub fn default_endpoint_file() -> PathBuf {
    base_directory("LOCALAPPDATA")
        .join("Barracuda")
        .join("endpoint.txt")
}

/// Writes the base URL of the endpoint to a file.
///
/// The file is written whole: a reader sees the URL or nothing.
pub fn write_endpoint_file(path: &Path, base_url: &str) -> Result<(), PersistError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| PersistError::new(format!("{}: {e}", parent.display())))?;
        }
    }
    std::fs::write(path, format!("{base_url}\n").as_bytes())
        .map_err(|e| PersistError::new(format!("{}: {e}", path.display())))
}

/// Reads the base URL of the endpoint from a file.
///
/// A file that is not there, or that is empty, holds no URL.
pub fn read_endpoint_file(path: &Path) -> Option<String> {
    let text = std::fs::read_to_string(path).ok()?;
    let text = text.trim().to_string();
    if text.is_empty() {
        return None;
    }
    Some(text)
}

/// Removes an endpoint file that names an address nothing serves.
///
/// A process that is killed cannot remove the file it wrote, so the file can
/// outlive the endpoint it names and leave a script with an address that
/// refuses the connection. An endpoint that starts sweeps such a file away
/// before it writes its own, so a file that is there is a file that answers.
///
/// A file whose address answers is left alone: an endpoint that is running
/// keeps the address its clients read. A file that holds no address, or one
/// this build cannot read as one, is left alone too — it may not be ours, and
/// a file that is not understood is never deleted.
///
/// The address that was removed is given back, so a caller can say what it
/// removed; `None` means nothing was removed.
pub fn remove_stale_endpoint_file(path: &Path) -> Option<String> {
    let url = read_endpoint_file(path)?;
    let address = address_of(&url)?;
    if answers(&address) {
        return None;
    }
    std::fs::remove_file(path).ok()?;
    Some(url)
}

/// The `host:port` of a base URL, or `None` when the text is not one.
///
/// A URL without a port names no address this build can ask anything of, and
/// a port that is not a number is not a port.
fn address_of(base_url: &str) -> Option<String> {
    let rest = base_url
        .strip_prefix("http://")
        .or_else(|| base_url.strip_prefix("https://"))?;
    let authority = rest.split(['/', '?', '#']).next()?;
    let port = authority.rsplit(':').next()?;
    let port: u16 = port.parse().ok()?;
    if port == 0 {
        return None;
    }
    let host = authority.strip_suffix(&format!(":{port}"))?;
    if host.is_empty() {
        return None;
    }
    Some(format!("{host}:{port}"))
}

/// Whether something accepts a connection at `address`.
///
/// The wait is short and bounded: an address that nothing serves must not
/// hold the start of an endpoint for longer than a reader would wait for it.
fn answers(address: &str) -> bool {
    use std::net::{TcpStream, ToSocketAddrs};
    use std::time::Duration;

    let Ok(mut addrs) = address.to_socket_addrs() else {
        return false;
    };
    addrs.any(|addr| TcpStream::connect_timeout(&addr, Duration::from_millis(250)).is_ok())
}

/// A directory of the environment, or the working directory when the
/// environment does not name one.
fn base_directory(variable: &str) -> PathBuf {
    match std::env::var(variable) {
        Ok(dir) if !dir.trim().is_empty() => PathBuf::from(dir),
        _ => PathBuf::from("."),
    }
}

/// The path the settings are written to before they are renamed over the
/// target.
fn temporary_path(path: &Path) -> PathBuf {
    let mut name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "settings.json".to_string());
    name.push_str(".tmp");
    path.with_file_name(name)
}

/// Write a trace as JSON Lines and return the path of the file.
///
/// The directory is created when it does not exist. The file is named after
/// the trace, so one trace is one file.
pub fn write_trace_jsonl(dir: &Path, id: u64, events: &[Event]) -> Result<PathBuf, PersistError> {
    std::fs::create_dir_all(dir)
        .map_err(|e| PersistError::new(format!("{}: {e}", dir.display())))?;
    let path = dir.join(format!("trace-{id}.jsonl"));
    let text = trace::to_jsonl(events);
    std::fs::write(&path, text.as_bytes())
        .map_err(|e| PersistError::new(format!("{}: {e}", path.display())))?;
    Ok(path)
}

/// Read a trace file back into events.
///
/// A line that cannot be read is an error, with the line it failed on: a
/// trace that is half read is worse than one that is refused.
pub fn read_trace_jsonl(path: &Path) -> Result<Vec<Event>, PersistError> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| PersistError::new(format!("{}: {e}", path.display())))?;
    let mut events = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let value = json::parse(line)
            .map_err(|e| PersistError::new(format!("{}:{}: {e}", path.display(), index + 1)))?;
        let event = event_from_json(&value).map_err(|e| {
            PersistError::new(format!("{}:{}: {}", path.display(), index + 1, e.message))
        })?;
        events.push(event);
    }
    Ok(events)
}

/// One event as it is read from a JSON Lines object.
fn event_from_json(value: &JsonValue) -> Result<Event, PersistError> {
    let seq = required_number(value, "seq")? as u64;
    let at = required_string(value, "at")?;
    let at = parse_rfc3339(&at)?;
    let level = match required_string(value, "level")?.as_str() {
        "debug" => Level::Debug,
        "info" => Level::Info,
        "warn" => Level::Warn,
        "error" => Level::Error,
        other => {
            return Err(PersistError::new(format!(
                "the level {other:?} is not known"
            )))
        }
    };
    let kind = kind_from_json(value)?;
    Ok(Event {
        seq,
        at,
        level,
        kind,
    })
}

/// The kind of an event, as it is read from a JSON Lines object.
fn kind_from_json(value: &JsonValue) -> Result<EventKind, PersistError> {
    let tag = required_string(value, "kind")?;
    let kind = match tag.as_str() {
        "trace_started" => EventKind::TraceStarted {
            model_ref: required_string(value, "model_ref")?,
        },
        "resolve_started" => EventKind::ResolveStarted {
            model_ref: required_string(value, "model_ref")?,
        },
        "resolve_chosen" => EventKind::ResolveChosen {
            source: source_from_json(&required_string(value, "source")?)?,
            file: required_string(value, "file")?,
            how: required_string(value, "how")?,
        },
        "resolve_refused" => EventKind::ResolveRefused {
            reason: required_string(value, "reason")?,
        },
        "download_started" => EventKind::DownloadStarted {
            url: required_string(value, "url")?,
            total_bytes: optional_number(value, "total_bytes")?.map(|v| v as u64),
        },
        "download_progress" => EventKind::DownloadProgress {
            received_bytes: required_number(value, "received_bytes")? as u64,
            total_bytes: optional_number(value, "total_bytes")?.map(|v| v as u64),
        },
        "download_finished" => EventKind::DownloadFinished {
            path: required_string(value, "path")?,
            bytes: required_number(value, "bytes")? as u64,
            digest_checked: required_bool(value, "digest_checked")?,
        },
        "acquisition_finished" => EventKind::AcquisitionFinished {
            path: required_string(value, "path")?,
            bytes: required_number(value, "bytes")? as u64,
            transferred: required_bool(value, "transferred")?,
            digest_checked: required_bool(value, "digest_checked")?,
        },
        "session_unloaded" => EventKind::SessionUnloaded {
            path: optional_string(value, "path")?,
            device_bytes: optional_number(value, "device_bytes")?.map(|v| v as u64),
        },
        "open_started" => EventKind::OpenStarted {
            path: required_string(value, "path")?,
        },
        "model_detected" => EventKind::ModelDetected {
            architecture: optional_string(value, "architecture")?,
            model_kind: required_string(value, "model_kind")?,
            can_run: required_bool(value, "can_run")?,
            reason: optional_string(value, "reason")?,
        },
        "open_refused" => EventKind::OpenRefused {
            reason: required_string(value, "reason")?,
        },
        "open_finished" => EventKind::OpenFinished {
            arch: required_string(value, "arch")?,
            layers: required_number(value, "layers")? as u32,
            quantisation: required_string(value, "quantisation")?,
            bytes: required_number(value, "bytes")? as u64,
        },
        "plan_computed" => EventKind::PlanComputed {
            total_bytes: required_number(value, "total_bytes")? as u64,
            fits: required_bool(value, "fits")?,
            max_ctx: optional_number(value, "max_ctx")?.map(|v| v as usize),
        },
        "probe_finished" => EventKind::ProbeFinished {
            summary: required_string(value, "summary")?,
        },
        "tune_selected" => EventKind::TuneSelected {
            candidates: candidates_from_json(value)?,
            chosen: required_string(value, "chosen")?,
            reason: required_string(value, "reason")?,
        },
        "backend_chosen" => EventKind::BackendChosen {
            backend: required_string(value, "backend")?,
        },
        "engine_ready" => EventKind::EngineReady {
            ctx: required_number(value, "ctx")? as usize,
            device_bytes: required_number(value, "device_bytes")? as u64,
        },
        "call_started" => EventKind::CallStarted {
            call_id: required_number(value, "call_id")? as u64,
            prompt: required_string(value, "prompt")?,
            params: required_string(value, "params")?,
        },
        "call_prompted" => EventKind::CallPrompted {
            call_id: required_number(value, "call_id")? as u64,
            prompt_tokens: required_number(value, "prompt_tokens")? as u32,
        },
        "token" => EventKind::Token {
            call_id: required_number(value, "call_id")? as u64,
            index: required_number(value, "index")? as u32,
            token_id: required_number(value, "token_id")? as u32,
            text: required_string(value, "text")?,
        },
        "call_finished" => EventKind::CallFinished {
            call_id: required_number(value, "call_id")? as u64,
            tokens: required_number(value, "tokens")? as u32,
            elapsed_ms: required_number(value, "elapsed_ms")? as u64,
            tokens_per_second: optional_number(value, "tokens_per_second")?,
            // The reason has to be there and has to be one the product
            // knows: a line that cannot say why the call ended is not read
            // back as a call that ended on its own.
            stop: required_stop(value)?,
        },
        "call_timed" => EventKind::CallTimed {
            call_id: required_number(value, "call_id")? as u64,
            timings: CallTimings {
                prompt_tokens: required_number(value, "prompt_tokens")? as u32,
                prefill_ms: required_number(value, "prefill_ms")?,
                prefill_tokens_per_second: optional_number(value, "prefill_tokens_per_second")?,
                decode_tokens: required_number(value, "decode_tokens")? as u32,
                decode_ms: required_number(value, "decode_ms")?,
                decode_tokens_per_second: optional_number(value, "decode_tokens_per_second")?,
                total_ms: required_number(value, "total_ms")?,
            },
        },
        "call_failed" => EventKind::CallFailed {
            call_id: required_number(value, "call_id")? as u64,
            reason: required_string(value, "reason")?,
        },
        "note" => EventKind::Note {
            text: required_string(value, "text")?,
        },
        other => {
            return Err(PersistError::new(format!(
                "the kind {other:?} is not known"
            )))
        }
    };
    Ok(kind)
}

/// The source of a resolution, as it is read from a JSON Lines object.
fn source_from_json(tag: &str) -> Result<SourceKind, PersistError> {
    match tag {
        "local_path" => Ok(SourceKind::LocalPath),
        "hugging_face_file" => Ok(SourceKind::HuggingFaceFile),
        "hugging_face_repository_listing" => Ok(SourceKind::HuggingFaceRepositoryListing),
        "url" => Ok(SourceKind::Url),
        other => Err(PersistError::new(format!(
            "the source {other:?} is not known"
        ))),
    }
}

/// The candidates of a tuning decision, as they are read from a JSON Lines
/// object.
fn candidates_from_json(value: &JsonValue) -> Result<Vec<TuneCandidate>, PersistError> {
    let Some(JsonValue::Array(items)) = value.get("candidates") else {
        return Err(PersistError::new(
            "the tuning decision holds no list of candidates".to_string(),
        ));
    };
    let mut candidates = Vec::with_capacity(items.len());
    for item in items {
        candidates.push(TuneCandidate {
            name: required_string(item, "name")?,
            tokens_per_second: optional_number(item, "tokens_per_second")?,
            fits: required_bool(item, "fits")?,
            chosen: required_bool(item, "chosen")?,
        });
    }
    Ok(candidates)
}

/// A list of strings in the settings.
///
/// A list that holds something that is not a string is a mistake in the file,
/// and a file that is silently discarded is a file that is silently
/// overwritten, so it is reported.
fn string_list(value: &JsonValue, key: &str, path: &Path) -> Result<Vec<String>, PersistError> {
    match optional_member(value, key)? {
        Some(JsonValue::Array(items)) => {
            let mut list = Vec::with_capacity(items.len());
            for item in items {
                match item.as_str() {
                    Some(text) => list.push(text.to_string()),
                    None => {
                        return Err(PersistError::new(format!(
                            "{}: the setting {key:?} holds something that is not a string",
                            path.display()
                        )))
                    }
                }
            }
            Ok(list)
        }
        Some(_) => Err(PersistError::new(format!(
            "{}: the setting {key:?} is not a list",
            path.display()
        ))),
        None => Ok(Vec::new()),
    }
}

/// A member of an object, when it is there and is not null.
fn optional_member<'a>(
    value: &'a JsonValue,
    key: &str,
) -> Result<Option<&'a JsonValue>, PersistError> {
    match value.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(member) => Ok(Some(member)),
    }
}

/// A string member of an object.
fn optional_string(value: &JsonValue, key: &str) -> Result<Option<String>, PersistError> {
    match optional_member(value, key)? {
        Some(JsonValue::String(text)) => Ok(Some(text.clone())),
        Some(_) => Err(PersistError::new(format!(
            "the setting {key:?} is not a string"
        ))),
        None => Ok(None),
    }
}

/// A number member of an object.
fn optional_number(value: &JsonValue, key: &str) -> Result<Option<f64>, PersistError> {
    match optional_member(value, key)? {
        Some(JsonValue::Number(number)) => Ok(Some(*number)),
        Some(_) => Err(PersistError::new(format!(
            "the setting {key:?} is not a number"
        ))),
        None => Ok(None),
    }
}

/// A boolean member of an object.
fn optional_bool(value: &JsonValue, key: &str) -> Result<Option<bool>, PersistError> {
    match optional_member(value, key)? {
        Some(JsonValue::Bool(flag)) => Ok(Some(*flag)),
        Some(_) => Err(PersistError::new(format!(
            "the setting {key:?} is not a boolean"
        ))),
        None => Ok(None),
    }
}

/// A string member of an object that has to be there.
fn required_string(value: &JsonValue, key: &str) -> Result<String, PersistError> {
    optional_string(value, key)?
        .ok_or_else(|| PersistError::new(format!("the member {key:?} is missing")))
}

/// The reason a call ended, read back from a line of a trace.
fn required_stop(value: &JsonValue) -> Result<StopReason, PersistError> {
    let name = required_string(value, "stop")?;
    StopReason::parse(&name).ok_or_else(|| {
        PersistError::new(format!(
            "the member \"stop\" holds {name:?}, which is not a reason this product knows"
        ))
    })
}

/// A number member of an object that has to be there.
fn required_number(value: &JsonValue, key: &str) -> Result<f64, PersistError> {
    optional_number(value, key)?
        .ok_or_else(|| PersistError::new(format!("the member {key:?} is missing")))
}

/// A boolean member of an object that has to be there.
fn required_bool(value: &JsonValue, key: &str) -> Result<bool, PersistError> {
    optional_bool(value, key)?
        .ok_or_else(|| PersistError::new(format!("the member {key:?} is missing")))
}

/// A timestamp as RFC 3339 in UTC, as the trace crate writes it.
fn parse_rfc3339(text: &str) -> Result<SystemTime, PersistError> {
    let bytes = text.as_bytes();
    let shaped = bytes.len() == 20
        && bytes[4] == b'-'
        && bytes[7] == b'-'
        && bytes[10] == b'T'
        && bytes[13] == b':'
        && bytes[16] == b':'
        && bytes[19] == b'Z';
    if !shaped {
        return Err(PersistError::new(format!(
            "the timestamp {text:?} is not RFC 3339 in UTC"
        )));
    }
    let year = number_at(text, 0, 4)? as i64;
    let month = number_at(text, 5, 7)? as u32;
    let day = number_at(text, 8, 10)? as u32;
    let hour = number_at(text, 11, 13)? as u64;
    let minute = number_at(text, 14, 16)? as u64;
    let second = number_at(text, 17, 19)? as u64;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return Err(PersistError::new(format!(
            "the timestamp {text:?} is not a date"
        )));
    }
    if hour > 23 || minute > 59 || second > 59 {
        return Err(PersistError::new(format!(
            "the timestamp {text:?} is not a time"
        )));
    }
    let days = days_from_civil(year, month, day);
    let seconds = days * 86_400 + (hour * 3600 + minute * 60 + second) as i64;
    let seconds = if seconds < 0 { 0 } else { seconds as u64 };
    Ok(UNIX_EPOCH + Duration::from_secs(seconds))
}

/// The number between two places of a string.
fn number_at(text: &str, from: usize, to: usize) -> Result<i64, PersistError> {
    text.get(from..to)
        .ok_or_else(|| PersistError::new(format!("the timestamp {text:?} is too short")))?
        .parse::<i64>()
        .map_err(|_| PersistError::new(format!("the timestamp {text:?} is not a number")))
}

/// The count of days since 1970-01-01 of a civil date.
///
/// This is the standard days-to-civil conversion, the other way round.
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = if year >= 0 { year } else { year - 399 } / 400;
    let year_of_era = year - era * 400;
    let month_prime = if month > 2 { month - 3 } else { month + 9 } as i64;
    let day_of_year = (153 * month_prime + 2) / 5 + day as i64 - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the settings of a model ask for is what its load is asked for:
    /// the window, the budget, the sampling and the device.
    #[test]
    fn the_settings_of_a_model_are_what_its_load_is_asked_for() {
        let mut settings = Settings::default();
        remember_model_settings(
            &mut settings,
            "owner/name:model.gguf",
            Some(8192),
            Some(2048),
            Some(0.7),
            Some(0.9),
            Some("gpu".to_string()),
        );

        let fitted = load_options(&settings, "owner/name:model.gguf");
        assert!(fitted.notes.is_empty(), "{:?}", fitted.notes);
        let options = fitted.options;
        assert_eq!(options.context, Some(8192));
        assert_eq!(options.max_tokens, Some(2048));
        assert_eq!(options.temperature, Some(0.7));
        assert_eq!(options.top_p, Some(0.9));
        assert_eq!(options.device, Some(crate::tuning::BackendChoice::Cuda));

        // The other device is the CPU reference.
        remember_model_settings(
            &mut settings,
            "owner/name:model.gguf",
            None,
            None,
            None,
            None,
            Some("cpu".to_string()),
        );
        let options = load_options(&settings, "owner/name:model.gguf").options;
        assert_eq!(options.device, Some(crate::tuning::BackendChoice::CpuRef));
        assert_eq!(
            options.context, None,
            "a value that was not asked for is not asked for"
        );
    }

    /// A model the settings say nothing about is loaded with nothing asked
    /// for: the tuner chooses, which is what a load that asks for nothing is.
    #[test]
    fn a_model_the_settings_say_nothing_about_is_loaded_with_nothing_asked_for() {
        let settings = Settings::default();
        let fitted = load_options(&settings, "owner/name:model.gguf");
        assert_eq!(fitted.options, crate::runtime::LoadOptions::default());
        assert!(fitted.notes.is_empty(), "{:?}", fitted.notes);
    }

    /// Settings this build cannot run are never refused: the load runs with
    /// the closest values it can, and every change is a note.
    #[test]
    fn settings_this_build_cannot_run_are_brought_to_what_it_can_and_say_so() {
        let mut settings = Settings::default();
        // A window above the positions the CUDA attention kernel holds, and a
        // reply that is not below the window it shares with the prompt.
        remember_model_settings(
            &mut settings,
            "owner/name:model.gguf",
            Some(32_768),
            Some(16_384),
            None,
            None,
            None,
        );
        let fitted = load_options(&settings, "owner/name:model.gguf");
        assert_eq!(
            fitted.options.context,
            Some(32_768),
            "the context is kept: the ceiling belongs to the attention path of the model, \
             which is known only once its file is opened"
        );
        assert_eq!(
            fitted.options.max_tokens,
            Some(16_384),
            "the budget the user asked for is kept"
        );
        assert!(
            fitted.notes.is_empty(),
            "nothing is changed before the model is opened: {:?}",
            fitted.notes
        );

        // A reply that is not below the window is kept, and the note says what
        // a call produces.
        remember_model_settings(
            &mut settings,
            "owner/name:model.gguf",
            Some(4096),
            Some(8192),
            None,
            None,
            None,
        );
        let fitted = load_options(&settings, "owner/name:model.gguf");
        assert_eq!(fitted.options.max_tokens, Some(8192));
        assert!(fitted.notes.is_empty(), "{:?}", fitted.notes);
        let note = fitted
            .options
            .budget_note()
            .expect("what a call produces is said");
        assert!(note.contains("8192"), "{note}");
        assert!(note.contains("4096"), "{note}");
    }

    /// A device the settings name that is not a device is not a refusal: the
    /// tuner chooses, and the note says so.
    #[test]
    fn a_device_that_is_not_a_device_is_left_to_the_tuner_and_says_so() {
        let mut settings = Settings::default();
        remember_model_settings(
            &mut settings,
            "owner/name:model.gguf",
            None,
            None,
            None,
            None,
            Some("tpu".to_string()),
        );
        let fitted = load_options(&settings, "owner/name:model.gguf");
        assert_eq!(fitted.options.device, None);
        let note = fitted.notes.join(" ");
        assert!(note.contains("tpu"), "{note}");
    }

    /// The window loads nothing when it opens unless the settings ask it to,
    /// and the model it loads then is the last one that really ran.
    #[test]
    fn the_model_a_run_starts_with_is_the_last_one_that_ran() {
        let mut settings = Settings::default();
        assert!(
            !settings.run_on_start,
            "a window loads nothing unless it was asked to"
        );
        assert_eq!(
            model_to_run(&settings),
            qwen_sm89_runner::model_ref::DEFAULT_MODEL,
            "nothing was opened and nothing ran, so the default is the model"
        );

        remember_model(&mut settings, "owner/first:model.gguf");
        assert_eq!(model_to_run(&settings), "owner/first:model.gguf");

        remember_running_model(&mut settings, "owner/second:model.gguf");
        assert_eq!(
            model_to_run(&settings),
            "owner/second:model.gguf",
            "the model that ran last is the one a run starts with"
        );
    }

    /// What the settings hold about starting a run is written and read back.
    #[test]
    fn the_choice_of_starting_a_run_is_written_and_read_back() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("settings.json");
        let settings = Settings {
            run_on_start: true,
            last_running_model: Some("owner/name:model.gguf".to_string()),
            ..Settings::default()
        };

        settings.save(&path).expect("the settings are written");

        let read = Settings::load(&path).expect("the settings are read");
        assert!(read.run_on_start);
        assert_eq!(
            read.last_running_model.as_deref(),
            Some("owner/name:model.gguf")
        );
    }

    /// A file of an earlier build says nothing about starting a run, and it
    /// reads as a window that loads nothing.
    #[test]
    fn a_file_without_the_keys_reads_as_a_window_that_loads_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("settings.json");
        std::fs::write(&path, "{\n  \"theme\": \"Dark\"\n}").unwrap();

        let read = Settings::load(&path).expect("the settings are read");

        assert!(!read.run_on_start);
        assert_eq!(read.last_running_model, None);
        assert_eq!(read.recover_retries, 0, "no recovery is the default");
    }

    /// The number of retries is written and read back, and it is read as the
    /// policy the product knows.
    #[test]
    fn the_number_of_retries_is_written_and_read_back() {
        use crate::recovery::Retries;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("settings.json");
        let settings = Settings {
            recover_retries: 3,
            ..Settings::default()
        };

        settings.save(&path).expect("the settings are written");

        let read = Settings::load(&path).expect("the settings are read");
        assert_eq!(read.recover_retries, 3);
        assert_eq!(retries_of(&read), Retries::Times(3));

        // The two ends of the range: nothing at all, and no cap.
        assert_eq!(retries_of(&Settings::default()), Retries::Off);
        assert_eq!(
            retries_of(&Settings {
                recover_retries: -1,
                ..Settings::default()
            }),
            Retries::Always
        );
        // A number that is not a number of retries is read as no recovery.
        assert_eq!(
            retries_of(&Settings {
                recover_retries: -7,
                ..Settings::default()
            }),
            Retries::Off
        );
    }

    /// A number of retries that is not a whole number is refused: the file is
    /// reported, not quietly read as something the user did not write.
    #[test]
    fn a_number_of_retries_that_is_not_whole_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("settings.json");
        std::fs::write(&path, "{\n  \"recover_retries\": 2.5\n}").unwrap();

        let reason = Settings::load(&path)
            .expect_err("the file is not read")
            .to_string();

        assert!(reason.contains("recover_retries"), "{reason}");
        assert!(reason.contains("whole number"), "{reason}");
    }

    #[test]
    fn the_defaults_are_the_dark_theme_and_nothing_else() {
        let settings = Settings::default();
        assert_eq!(settings.theme, "Dark");
        assert!(settings.last_models.is_empty());
        assert!(settings.models_dir.is_none());
        assert!(settings.window.is_none());
        assert!(settings.calibration.is_none());
    }

    #[test]
    fn the_epoch_is_read_back() {
        let at = parse_rfc3339("1970-01-01T00:00:00Z").unwrap();
        assert_eq!(at, UNIX_EPOCH);
    }

    #[test]
    fn a_timestamp_is_read_back_to_the_second() {
        let text = "2026-12-06T22:35:07Z";
        let at = parse_rfc3339(text).unwrap();
        let back = at.duration_since(UNIX_EPOCH).unwrap().as_secs();
        assert_eq!(
            days_from_civil(2026, 12, 6) * 86_400 + 22 * 3600 + 35 * 60 + 7,
            back as i64
        );
    }

    #[test]
    fn a_malformed_timestamp_is_refused() {
        for bad in [
            "not a time",
            "2026-12-06",
            "2026-13-06T00:00:00Z",
            "2026-12-06T99:00:00Z",
        ] {
            assert!(parse_rfc3339(bad).is_err(), "must refuse {bad:?}");
        }
    }

    #[test]
    fn the_default_paths_are_the_per_user_directories() {
        let settings = default_settings_path();
        assert!(settings.ends_with("settings.json"));
        assert_eq!(
            settings.parent().and_then(|parent| parent.file_name()),
            Some(std::ffi::OsStr::new("Barracuda")),
            "the settings live in the per-user directory of the product"
        );
        let traces = default_traces_dir();
        assert!(traces.ends_with("traces"));
        assert_eq!(
            traces.parent().and_then(|parent| parent.file_name()),
            Some(std::ffi::OsStr::new("Barracuda")),
            "the traces live in the per-user directory of the product"
        );
    }
}
