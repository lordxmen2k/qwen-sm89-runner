//! The runtime: one worker thread per session, the trace wiring and the calls.
//!
//! The interface thread never touches the model, the engine or the backend.
//! It sends a command to the worker of a session and reads the trace; the
//! worker does the work and reports every step of it as an event.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Instant, SystemTime};

use engine::{sample_greedy, sample_top_k_top_p, Engine, EngineError, Rng};
use engine::qwen4exp_model::Qwen4ExpEngine;
use gguf::GgufModel;
use kernels::{Backend, CpuRefBackend, CudaBackend};
use model::detect::{detect_model, detect_path, Detection};
use model::{
    overage_note, plan, plan_qwen4exp, reserve_note, validate, validate_qwen4exp, ArchConfig,
    LayerMap, MachineMemory, MemoryPlan, ModelError, OsReserve, Qwen4ExpConfig, Qwen4ExpMap,
    RunMode,
};
use quant::GgmlType;
use qwen_sm89_runner::model_ref::NullSink;
use thiserror::Error;
use tokenizer::Tokenizer;
use trace::{CallTimings, EventKind, TraceHandle, TraceId, TraceRegistry, TuneCandidate};

use crate::download::{self, DestinationPolicy};
use crate::hardware::{self, Hardware};
use crate::tuning::{self, BackendChoice};

/// The prompt the calibration decodes. It is fixed, so every measurement is
/// taken on the same work.
const CALIBRATION_PROMPT: &str = "Hello, world.";

/// How many tokens a call may produce when neither the call nor its session
/// names a budget.
pub const DEFAULT_MAX_TOKENS: usize = 64;

/// The budget that has no cap but the context window.
///
/// A call that asks for it produces every token the window has left after its
/// prompt. It is written as `-1` in a field, in the settings file and in a
/// request, as llama.cpp writes it: [`budget_to_number`] and
/// [`budget_from_number`] are the two ends of that.
pub const UNTIL_CONTEXT_FULL: usize = usize::MAX;

/// The number a budget is written as: -1 when it has no cap but the window.
pub fn budget_to_number(tokens: usize) -> i64 {
    if tokens == UNTIL_CONTEXT_FULL {
        -1
    } else {
        i64::try_from(tokens).unwrap_or(i64::MAX)
    }
}

/// The budget a number names.
///
/// `None` when the number is negative and is not -1: only -1 is a budget that
/// is not a count.
pub fn budget_from_number(value: i64) -> Option<usize> {
    if value == -1 {
        return Some(UNTIL_CONTEXT_FULL);
    }
    usize::try_from(value).ok()
}

/// The values of the calls of a session that is already loaded.
///
/// The context window and the device are values of the load, and a session
/// keeps what it was loaded with. The budget and the sampling are values of
/// the calls, so they change at once, without a load: a caller that names
/// nothing takes these from the next call on.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CallDefaults {
    /// The tokens a call may produce when the call names none.
    pub max_tokens: Option<usize>,
    /// The temperature a call runs at when the call names none.
    pub temperature: Option<f32>,
    /// The top-p a call samples with when the call names none.
    pub top_p: Option<f32>,
}

/// The temperature a call runs at when neither the call nor its session names
/// one. Zero is greedy.
pub const DEFAULT_TEMPERATURE: f32 = 0.0;

/// The top-k of the sampler when neither the call nor its session names one.
/// Zero leaves the whole distribution.
pub const DEFAULT_TOP_K: u32 = 0;

/// The top-p of the sampler when neither the call nor its session names one.
pub const DEFAULT_TOP_P: f32 = 1.0;

/// What a caller asks for of a load, before the model is loaded.
///
/// Every value is optional: a load that was asked for nothing is the load the
/// product always made, with the context and the device chosen by the tuner
/// and the defaults of the runtime for the calls.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct LoadOptions {
    /// The context window the session runs at. The tuner chooses when this is
    /// `None`.
    pub context: Option<usize>,
    /// The tokens a call may produce when the call names none.
    pub max_tokens: Option<usize>,
    /// The temperature a call runs at when the call names none.
    pub temperature: Option<f32>,
    /// The top-p a call samples with when the call names none.
    pub top_p: Option<f32>,
    /// The device the session runs on. The fastest backend that fits is
    /// chosen when this is `None`.
    pub device: Option<BackendChoice>,
}

/// What a load really runs with, and what was changed to get there.
///
/// Nothing a caller sends is ever refused. A value this build cannot run is
/// brought to the closest value it can run, and every change is a note: the
/// caller is told what ran instead of being told what it may send.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Fitted {
    /// The values the session runs with.
    pub options: LoadOptions,
    /// What was changed, one sentence each. Empty when nothing was.
    pub notes: Vec<String>,
}

impl LoadOptions {
    /// The values a session can really run with.
    ///
    /// The context is never brought down: the window the user set is the
    /// window the session is built at, and a window the machine or the
    /// attention kernel cannot hold fails when it is reached. A window of no
    /// token cannot hold a token, so it runs at one token. Every other value
    /// that cannot run is brought to the closest value that can, and the note
    /// says what ran in its place: a budget of zero to one token, a
    /// temperature that cannot be sampled to greedy, and a top-p that is not a
    /// share of the distribution to the nearest share there is.
    ///
    /// Fitting is done once: options that were fitted are fitted again to
    /// themselves, with no note, so a caller that fits for its own report and
    /// a worker that fits again say the same thing once.
    pub fn fitted(&self) -> Fitted {
        let mut options = *self;
        let mut notes: Vec<String> = Vec::new();

        if options.context == Some(0) {
            options.context = Some(1);
            notes.push(
                "the context window of 0 tokens cannot hold a token: the session runs at 1 \
                 token"
                    .to_string(),
            );
        }
        if options.max_tokens == Some(0) {
            options.max_tokens = Some(1);
            notes.push(
                "a reply of 0 tokens is not a reply: a call of this session may produce 1 token"
                    .to_string(),
            );
        }
        if let Some(temperature) = options.temperature {
            if !temperature.is_finite() || temperature < 0.0 {
                options.temperature = Some(0.0);
                notes.push(format!(
                    "the temperature {temperature} cannot be sampled: the session samples at 0, \
                     which is greedy"
                ));
            }
        }
        if let Some(top_p) = options.top_p {
            if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
                let used = if top_p.is_nan() {
                    1.0
                } else {
                    top_p.clamp(f32::MIN_POSITIVE, 1.0)
                };
                options.top_p = Some(used);
                notes.push(format!(
                    "the top-p {top_p} is not a share of the distribution: the session samples \
                     with {used}"
                ));
            }
        }
        Fitted { options, notes }
    }

    /// What a call of a session loaded with these values really produces, when
    /// that is not the budget that was asked for.
    ///
    /// The prompt and the reply share the window, so a budget that is not
    /// below it can never be produced in full. The budget is kept as it was
    /// asked for, and this says what a call will do with it.
    pub fn budget_note(&self) -> Option<String> {
        let (Some(context), Some(tokens)) = (self.context, self.max_tokens) else {
            return None;
        };
        if tokens == UNTIL_CONTEXT_FULL || tokens < context {
            return None;
        }
        Some(format!(
            "a reply of {} is not below the context window of {}: the prompt and the reply \
             share the window, so a call produces what the window has left after its prompt",
            token_count(tokens),
            token_count(context)
        ))
    }
}

/// A count of tokens, as a sentence reads it.
fn token_count(count: usize) -> String {
    if count == 1 {
        "1 token".to_string()
    } else {
        format!("{count} tokens")
    }
}

/// What a call really runs with, once the window of its session has had its
/// say.
#[derive(Debug, Clone, PartialEq)]
pub struct FittedCall {
    /// The values the call runs with.
    pub resolved: ResolvedParams,
    /// The tokens of the prompt the call reads.
    pub ids: Vec<u32>,
    /// How many tokens the call may produce.
    pub budget: usize,
    /// What was changed, one sentence each. Empty when nothing was.
    pub notes: Vec<String>,
}

/// The values a call can really run with, or `None` when the prompt produced
/// no token and there is nothing to run.
///
/// Nothing a caller sends is refused. A window a call names is brought into
/// the window its session was built at, a prompt longer than the window is cut
/// in the middle so that its first and its last tokens are both still there,
/// a budget above what the window has left is cut to what is left, and
/// sampling that cannot be sampled is brought to values that can. A window of
/// one token reads the last token of the prompt and leaves no room for a
/// reply. Every change is a note.
pub fn fit_call(
    params: &CallParams,
    session_ctx: usize,
    options: &LoadOptions,
    ids: Vec<u32>,
) -> Option<FittedCall> {
    if ids.is_empty() {
        return None;
    }
    let mut notes: Vec<String> = Vec::new();
    // A session is never built at a window of zero tokens, and this function
    // is public: a caller that names one gets the smallest window that can
    // hold a token, and the note says so.
    if session_ctx == 0 {
        notes.push(
            "the window of the session is 0 tokens, which cannot hold a token: the call runs at \
             1 token"
                .to_string(),
        );
    }
    let session_ctx = session_ctx.max(1);
    let mut resolved = ResolvedParams::of(params, session_ctx, options);

    if let Some(asked) = params.ctx {
        if asked == 0 {
            notes.push(format!(
                "the context of the call was 0 tokens: it runs at the {session_ctx} tokens of \
                 its session"
            ));
        } else if asked > session_ctx {
            notes.push(format!(
                "the context of {asked} tokens is above the {session_ctx} tokens its session was \
                 built at: the call runs at {session_ctx} tokens"
            ));
        }
    }
    if !resolved.temperature.is_finite() || resolved.temperature < 0.0 {
        notes.push(format!(
            "the temperature {} cannot be sampled: the call samples at 0, which is greedy",
            resolved.temperature
        ));
        resolved.temperature = 0.0;
    }
    if !resolved.top_p.is_finite() || resolved.top_p <= 0.0 || resolved.top_p > 1.0 {
        let used = if resolved.top_p.is_nan() {
            1.0
        } else {
            resolved.top_p.clamp(f32::MIN_POSITIVE, 1.0)
        };
        notes.push(format!(
            "the top-p {} is not a share of the distribution: the call samples with {used}",
            resolved.top_p
        ));
        resolved.top_p = used;
    }

    let ctx = resolved.ctx;
    let mut ids = ids;
    // The prompt and the reply share the window, so one token of the window is
    // left for the reply. A window of one token holds the last token of the
    // prompt and leaves nothing for a reply: a prompt cut to nothing would
    // leave a call that samples from nothing.
    let keep = if ctx > 1 { ctx - 1 } else { 1 };
    if ids.len() > keep {
        let whole = ids.len();
        let dropped = whole - keep;
        let head = keep / 2;
        let tail = keep - head;
        let mut trimmed = Vec::with_capacity(keep);
        trimmed.extend_from_slice(&ids[..head]);
        trimmed.extend_from_slice(&ids[whole - tail..]);
        ids = trimmed;
        let left = ctx - keep;
        let from = if head == 0 { "the start" } else { "the middle" };
        notes.push(format!(
            "the prompt is {} and the context is {}: {} of {from} of the prompt were dropped so \
             that it fits, which leaves {} of the window for the reply",
            token_count(whole),
            token_count(ctx),
            token_count(dropped),
            token_count(left)
        ));
    }

    let remaining = ctx.saturating_sub(ids.len());
    let budget = if resolved.max_tokens == UNTIL_CONTEXT_FULL {
        remaining
    } else {
        resolved.max_tokens.min(remaining)
    };
    let mut said_budget = false;
    if resolved.max_tokens != UNTIL_CONTEXT_FULL && resolved.max_tokens > remaining {
        said_budget = true;
        notes.push(format!(
            "a reply of {} is above the {} the window has left after the prompt: the call may \
             produce {}",
            token_count(resolved.max_tokens),
            token_count(remaining),
            token_count(remaining)
        ));
    }
    if budget == 0 && !said_budget {
        notes.push(format!(
            "the window of {} has no room for a reply after the prompt: the call produces no \
             token",
            token_count(ctx)
        ));
    }

    Some(FittedCall {
        resolved,
        ids,
        budget,
        notes,
    })
}

/// The parameters of one call.
///
/// Every value a call may name is optional: a value the call does not name is
/// the value its session was asked for, and a value the session was not asked
/// for is the default of the runtime. [`ResolvedParams::of`] says what a call
/// really runs with.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CallParams {
    /// The context of the call. The context of the session is used when this
    /// is `None`.
    pub ctx: Option<usize>,
    /// The temperature. Zero means greedy.
    pub temperature: Option<f32>,
    /// The top-k of the sampler. Zero leaves the whole distribution.
    pub top_k: Option<u32>,
    /// The top-p of the sampler.
    pub top_p: Option<f32>,
    /// How many tokens the call may produce.
    pub max_tokens: Option<usize>,
    /// The seed of the sampler. A seed is drawn when this is `None`.
    pub seed: Option<u64>,
}

/// What a call really runs with, once its session and the runtime have had
/// their say.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedParams {
    /// The context the call runs at.
    pub ctx: usize,
    /// The temperature the call samples at. Zero is greedy.
    pub temperature: f32,
    /// The top-k of the sampler.
    pub top_k: u32,
    /// The top-p of the sampler.
    pub top_p: f32,
    /// How many tokens the call may produce.
    pub max_tokens: usize,
}

impl ResolvedParams {
    /// The parameters of a call in a session that was loaded with `options`
    /// and built at `session_ctx`.
    ///
    /// A value the call names wins; a value it does not name is the one its
    /// session was asked for; a value nobody named is the default of the
    /// runtime. A context the call names is brought into the window the
    /// session was built at, because the engine was built at that window and
    /// no other window can run: [`fit_call`] says so in a note.
    pub fn of(params: &CallParams, session_ctx: usize, options: &LoadOptions) -> ResolvedParams {
        ResolvedParams {
            ctx: params
                .ctx
                .filter(|ctx| *ctx > 0 && *ctx <= session_ctx)
                .unwrap_or(session_ctx),
            temperature: params
                .temperature
                .or(options.temperature)
                .unwrap_or(DEFAULT_TEMPERATURE),
            top_k: params.top_k.unwrap_or(DEFAULT_TOP_K),
            top_p: params.top_p.or(options.top_p).unwrap_or(DEFAULT_TOP_P),
            max_tokens: params
                .max_tokens
                .or(options.max_tokens)
                .unwrap_or(DEFAULT_MAX_TOKENS),
        }
    }
}

/// Why a call could not be started.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum RuntimeError {
    /// There is no session with that trace.
    #[error("there is no session with that trace")]
    NoSuchTrace,
    /// The session is already running a call.
    #[error("the session is busy with another call")]
    Busy,
    /// The session is not running a call, so there is nothing to stop.
    #[error("the session is not running a call")]
    NotRunning,
    /// The call cannot be made.
    #[error("{0}")]
    Invalid(String),
}

/// What closing a session did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Closed {
    /// The worker was at rest and was stopped: what the session held is
    /// released now.
    Stopped,
    /// The session was still loading. Its trace is gone and the load ends on
    /// its own, because a load cannot be interrupted; nothing waited for it.
    Detached,
}

/// Whether closing a session may wait for its worker to end.
///
/// A worker that is inside its load is never waited for: the load has no way
/// to be interrupted, and a window that waited for one would freeze for as
/// long as the load takes. A worker that reached the end of its load — ready
/// or refused — is at rest in its command loop, or has already ended, so
/// stopping it takes no time at all.
fn waits_for_the_worker(report: &SessionReport) -> bool {
    report.ready || report.failure.is_some()
}

/// Which backend the runtime may use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendPolicy {
    /// Every candidate is measured and the fastest one that fits is used.
    Measured,
    /// The CPU reference backend is used. It is the oracle, it is always
    /// there, and it needs no card.
    CpuReference,
}

impl BackendPolicy {
    /// Whether a backend may be used under this policy.
    fn allows(self, backend: BackendChoice) -> bool {
        match self {
            BackendPolicy::Measured => true,
            BackendPolicy::CpuReference => backend == BackendChoice::CpuRef,
        }
    }
}

/// What a running call reports to whoever asked for it.
///
/// The tokens are reported as they are produced, so a caller can show them
/// while the call is still running.
#[derive(Debug, Clone, PartialEq)]
pub enum CallEvent {
    /// The call started: the prompt was tokenized and the call will run.
    Started { prompt_tokens: u32 },
    /// Something about the call was brought to what the session can run: the
    /// values the caller sent are never refused, and this says what ran.
    Note { text: String },
    /// A token, as it was produced.
    Token { index: u32, text: String },
    /// The call finished, with the measurements it took.
    Finished {
        tokens: u32,
        timings: CallTimings,
        stop: StopReason,
    },
    /// The call was refused before it ran: there is no prompt to run.
    Refused(String),
    /// The call failed while it ran.
    Failed(String),
}

/// Why a call stopped producing tokens.
///
/// The reason belongs to the trace: a trace that cannot say why a call ended
/// cannot be read back honestly, so the type lives in `trace` and is re-exported
/// here for the callers that build a call.
pub use trace::StopReason;

/// The decision of the tuner, as it was measured.
#[derive(Debug, Clone, PartialEq)]
pub struct Calibration {
    /// The configuration the tuner chose.
    pub chosen: String,
    /// The rate that configuration was measured at, when it was measured.
    pub tokens_per_second: Option<f64>,
    /// The reason the tuner recorded.
    pub reason: String,
}

/// What one session knows about its model and about the work it did.
///
/// Every number here is a measurement the product took. A fact that was not
/// measured is `None`, never a guess and never a zero pretending to be a
/// measurement.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionReport {
    /// The id of the trace of the session.
    pub id: TraceId,
    /// The reference the session was asked to load.
    pub model_ref: String,
    /// The file the model is in.
    pub path: Option<String>,
    /// The architecture of the model.
    pub architecture: Option<String>,
    /// The quantisation of the model.
    pub quantisation: Option<String>,
    /// The backend the tuner chose.
    pub backend: Option<String>,
    /// The context the engine runs at.
    pub context: Option<usize>,
    /// The tokens a call of this session may produce when the call names no
    /// budget, when the session was asked for one.
    pub max_tokens: Option<usize>,
    /// The bytes the engine holds on the device.
    pub device_bytes: Option<u64>,
    /// Whether the model is loaded and the engine is ready.
    pub ready: bool,
    /// Why the load failed, when it failed.
    pub failure: Option<String>,
    /// Whether the session stopped at the acquisition: the model is on this
    /// machine and nothing was opened. A download is such a session, and it is
    /// over when the model is there, so it must not read as a load that is
    /// still running.
    pub acquired: bool,
    /// When the session started.
    pub started_at: Option<SystemTime>,
    /// When the engine became ready.
    pub ready_at: Option<SystemTime>,
    /// The decision of the tuner.
    pub calibration: Option<Calibration>,
    /// How many calls the session ran.
    pub calls: u64,
    /// The prompt tokens of every call, added up.
    pub prompt_tokens: u64,
    /// The tokens every call produced, added up.
    pub generated_tokens: u64,
    /// The measurements of the last call.
    pub last_call: Option<CallTimings>,
    /// Why the last call ended, when it ran.
    pub last_stop: Option<StopReason>,
    /// How many calls of this session ended because the engine failed.
    ///
    /// A call that was refused -- a request that does not fit -- is not one of
    /// them: the session is healthy and the request was the problem.
    pub engine_failures: u64,
    /// What the detector found in the model file: the architecture, the kind
    /// of model, the facts around it, and whether this build can run it.
    pub detection: Option<Detection>,
}

impl SessionReport {
    /// The report of a session that was asked to load a reference.
    fn new(id: TraceId, model_ref: &str) -> SessionReport {
        SessionReport {
            id,
            model_ref: model_ref.to_string(),
            path: None,
            architecture: None,
            quantisation: None,
            backend: None,
            context: None,
            max_tokens: None,
            device_bytes: None,
            ready: false,
            failure: None,
            acquired: false,
            started_at: Some(SystemTime::now()),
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

    /// The id of the model: the name of the file it is in, without its
    /// extension.
    ///
    /// It is the id the endpoint of the product lists and the id a client
    /// names in a request.
    pub fn model_id(&self) -> String {
        let source = self
            .path
            .as_deref()
            .unwrap_or(self.model_ref.as_str())
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or(self.model_ref.as_str())
            .trim();
        match source.strip_suffix(".gguf") {
            Some(stem) if !stem.is_empty() => stem.to_string(),
            _ if source.is_empty() => self.model_ref.clone(),
            _ => source.to_string(),
        }
    }
}

/// The session is free.
const IDLE: u8 = 0;
/// The session has a call in it.
const BUSY: u8 = 1;

/// The runtime. It owns the registry of traces and the workers.
pub struct Runtime {
    registry: TraceRegistry,
    policy: BackendPolicy,
    reserve: Mutex<OsReserve>,
    models_dir: Mutex<PathBuf>,
    sessions: Mutex<HashMap<TraceId, Session>>,
}

/// What the interface holds of a session.
struct Session {
    sender: Sender<Command>,
    state: Arc<AtomicU8>,
    /// Whether the call that is running was asked to stop. The worker reads it
    /// between two tokens, so a call ends as soon as it can.
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    /// What the session knows about its model and its work.
    report: Arc<Mutex<SessionReport>>,
}

/// What the interface asks a worker to do.
enum Command {
    Call {
        prompt: String,
        params: CallParams,
        sink: Option<Sender<CallEvent>>,
    },
    /// The values the calls of the session take from now on.
    SetDefaults(CallDefaults),
    Shutdown,
}

impl Runtime {
    /// A runtime that measures every candidate and uses the fastest one that
    /// fits.
    pub fn new() -> Runtime {
        Runtime::with_policy(BackendPolicy::Measured)
    }

    /// A runtime with a fixed backend policy.
    pub fn with_policy(policy: BackendPolicy) -> Runtime {
        Runtime::with_reserve(policy, OsReserve::for_mode(RunMode::Balanced))
    }

    /// A runtime that leaves the machine the share a mode asks for.
    pub fn with_mode(policy: BackendPolicy, mode: RunMode) -> Runtime {
        Runtime::with_reserve(policy, OsReserve::for_mode(mode))
    }

    /// A runtime that leaves the machine what a reserve says.
    ///
    /// The reserve is what the warning says, what the trace records and what
    /// the budget of a session is taken from.
    pub fn with_reserve(policy: BackendPolicy, reserve: OsReserve) -> Runtime {
        Runtime {
            registry: TraceRegistry::new(),
            policy,
            reserve: Mutex::new(reserve),
            models_dir: Mutex::new(download::default_models_dir()),
            sessions: Mutex::new(HashMap::new()),
        }
    }

    /// The reserve this runtime runs in.
    pub fn reserve(&self) -> OsReserve {
        *self.reserve_lock()
    }

    /// The reserve of the sessions that start from now on.
    ///
    /// A session takes the reserve that was in force when it started, so it
    /// never reads a reserve that changed under it.
    pub fn set_reserve(&self, reserve: OsReserve) {
        *self.reserve_lock() = reserve;
    }

    /// The folder the models are kept in: where a model is looked for and
    /// where one that is missing is downloaded.
    pub fn models_dir(&self) -> PathBuf {
        self.models_dir_lock().clone()
    }

    /// The folder the sessions that start from now on use.
    ///
    /// A session takes the folder that was in force when it started, so a
    /// load that is already running is never pointed at another folder under
    /// its feet.
    pub fn set_models_dir(&self, dir: PathBuf) {
        *self.models_dir_lock() = dir;
    }

    /// The registry every trace of this runtime lives in.
    pub fn registry(&self) -> &TraceRegistry {
        &self.registry
    }

    /// Starts a session for a model reference and returns its trace.
    ///
    /// The worker does the whole load; the caller does not wait for it.
    pub fn load(&self, spec: &str) -> TraceHandle {
        self.load_with_options(spec, LoadOptions::default())
    }

    /// Starts a session for a model reference with what was asked for before
    /// the load, and returns its trace.
    ///
    /// The options are the values the user set before the model was run: the
    /// context window and the device shape the load itself, and the token
    /// budget and the sampling become the defaults of the calls of the
    /// session. The worker does the whole load; the caller does not wait for
    /// it.
    pub fn load_with_options(&self, spec: &str, options: LoadOptions) -> TraceHandle {
        let handle = self.registry.start_trace(spec);
        let (sender, receiver) = channel::<Command>();
        let state = Arc::new(AtomicU8::new(IDLE));
        let stop = Arc::new(AtomicBool::new(false));
        let report = Arc::new(Mutex::new(SessionReport::new(handle.id(), spec)));
        let worker = Worker {
            handle: handle.clone(),
            receiver,
            state: Arc::clone(&state),
            stop: Arc::clone(&stop),
            report: Arc::clone(&report),
            policy: self.policy,
            reserve: self.reserve(),
            models_dir: self.models_dir(),
            spec: spec.to_string(),
            options,
            download_only: false,
        };
        match std::thread::Builder::new()
            .name("barracuda-session".to_string())
            .spawn(move || worker.run())
        {
            Ok(thread) => {
                self.lock().insert(
                    handle.id(),
                    Session {
                        sender,
                        state,
                        stop,
                        thread: Some(thread),
                        report,
                    },
                );
            }
            Err(e) => {
                handle.emit(EventKind::ResolveRefused {
                    reason: format!("cannot start the worker thread: {e}"),
                });
            }
        }
        handle
    }

    /// Asks the worker of a session to run a call.
    ///
    /// The call returns as soon as the command is queued; the trace carries
    /// the result.
    pub fn call(&self, id: TraceId, prompt: &str, params: CallParams) -> Result<(), RuntimeError> {
        self.queue(id, prompt, params, None)
    }

    /// Starts a download of a model reference and returns its trace.
    ///
    /// The worker fetches the model when it is not on this machine and stops
    /// there: nothing is opened, planned or moved onto a device. A model that
    /// is already on this machine is never fetched again, and the trace says
    /// which of the two happened. The caller does not wait for the worker; the
    /// progress of the transfer is in the trace.
    pub fn download(&self, spec: &str) -> TraceHandle {
        let handle = self.registry.start_trace(spec);
        let (sender, receiver) = channel::<Command>();
        let state = Arc::new(AtomicU8::new(IDLE));
        let stop = Arc::new(AtomicBool::new(false));
        let report = Arc::new(Mutex::new(SessionReport::new(handle.id(), spec)));
        let worker = Worker {
            handle: handle.clone(),
            receiver,
            state: Arc::clone(&state),
            stop: Arc::clone(&stop),
            report: Arc::clone(&report),
            policy: self.policy,
            reserve: self.reserve(),
            models_dir: self.models_dir(),
            spec: spec.to_string(),
            options: LoadOptions::default(),
            download_only: true,
        };
        match std::thread::Builder::new()
            .name("barracuda-download".to_string())
            .spawn(move || worker.run())
        {
            Ok(thread) => {
                self.lock().insert(
                    handle.id(),
                    Session {
                        sender,
                        state,
                        stop,
                        thread: Some(thread),
                        report,
                    },
                );
            }
            Err(e) => {
                handle.emit(EventKind::ResolveRefused {
                    reason: format!("cannot start the worker thread: {e}"),
                });
            }
        }
        handle
    }

    /// Asks the worker of a session to run a call and to report what it
    /// produces to the sink.
    ///
    /// The tokens are sent as they are produced, so a caller can show them
    /// while the call is still running. The sink is never blocked on: the
    /// channel it sits on is unbounded.
    pub fn call_streaming(
        &self,
        id: TraceId,
        prompt: &str,
        params: CallParams,
        sink: Sender<CallEvent>,
    ) -> Result<(), RuntimeError> {
        self.queue(id, prompt, params, Some(sink))
    }

    /// Changes the values the calls of a session take when they name nothing.
    ///
    /// The context window and the device are values of the load and stay what
    /// the session was loaded with; the budget and the sampling are values of
    /// the calls, so this takes effect from the next call on, without a load.
    /// The command is queued behind whatever the session is doing, so a call
    /// that is running keeps the values it started with.
    pub fn set_call_defaults(
        &self,
        id: TraceId,
        defaults: CallDefaults,
    ) -> Result<(), RuntimeError> {
        let sessions = self.lock();
        let Some(session) = sessions.get(&id) else {
            return Err(RuntimeError::NoSuchTrace);
        };
        session
            .sender
            .send(Command::SetDefaults(defaults))
            .map_err(|_| {
                RuntimeError::Invalid("the worker of this session is gone".to_string())
            })
    }

    /// Queues a call for the worker of a session.
    fn queue(
        &self,
        id: TraceId,
        prompt: &str,
        params: CallParams,
        sink: Option<Sender<CallEvent>>,
    ) -> Result<(), RuntimeError> {
        let sessions = self.lock();
        let Some(session) = sessions.get(&id) else {
            return Err(RuntimeError::NoSuchTrace);
        };
        if session
            .state
            .compare_exchange(IDLE, BUSY, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return Err(RuntimeError::Busy);
        }
        // A stop that was asked for belongs to the call it was asked for: the
        // next call starts clean.
        session.stop.store(false, Ordering::SeqCst);
        if session
            .sender
            .send(Command::Call {
                prompt: prompt.to_string(),
                params,
                sink,
            })
            .is_err()
        {
            session.state.store(IDLE, Ordering::SeqCst);
            return Err(RuntimeError::Invalid(
                "the worker of this session is gone".to_string(),
            ));
        }
        Ok(())
    }

    /// Asks the session to stop the call it is running.
    ///
    /// The worker reads the request between two tokens, so the call ends as
    /// soon as it can and its trace says that the user stopped it. Nothing is
    /// waited for here: a caller that wants to know the call is over watches
    /// the trace.
    pub fn stop(&self, id: TraceId) -> Result<(), RuntimeError> {
        let sessions = self.lock();
        let Some(session) = sessions.get(&id) else {
            return Err(RuntimeError::NoSuchTrace);
        };
        if session.state.load(Ordering::SeqCst) != BUSY {
            return Err(RuntimeError::NotRunning);
        }
        session.stop.store(true, Ordering::SeqCst);
        Ok(())
    }

    /// Takes the model of a session out of memory and keeps its trace.
    ///
    /// The worker stops and what it held is released, so the weights leave the
    /// device; the trace stays in the registry, so the log of the session can
    /// still be read and its row can still be deleted. The trace says that the
    /// model was unloaded.
    ///
    /// A session that is running a call is refused: a call is never ended by
    /// taking the model from under it. A session that is still loading is not
    /// waited for, because a load cannot be interrupted.
    pub fn unload(&self, id: TraceId) -> Result<Closed, RuntimeError> {
        let mut sessions = self.lock();
        let Some(session) = sessions.get(&id) else {
            return Err(RuntimeError::NoSuchTrace);
        };
        if session.state.load(Ordering::SeqCst) == BUSY {
            return Err(RuntimeError::Busy);
        }
        let report = self.report_of(session);
        let waits = waits_for_the_worker(&report);
        let Some(session) = sessions.remove(&id) else {
            return Err(RuntimeError::NoSuchTrace);
        };
        drop(sessions);

        session.state.store(IDLE, Ordering::SeqCst);
        // The command is queued behind whatever the worker still does, so a
        // worker that is inside its load takes it when the load is over.
        let _ = session.sender.send(Command::Shutdown);
        if waits {
            if let Some(thread) = session.thread {
                let _ = thread.join();
            }
        }
        // The trace says what happened once the worker can no longer write to
        // it: a reader never sees an unload before the last event of the
        // session.
        if let Some(handle) = self.registry.handle(id) {
            handle.emit(EventKind::SessionUnloaded {
                path: report.path.clone(),
                device_bytes: report.device_bytes,
            });
        }
        Ok(if waits {
            Closed::Stopped
        } else {
            Closed::Detached
        })
    }

    /// Ends a session: its worker stops, what the session held is released
    /// and its trace leaves the registry, so nothing adds its row back.
    ///
    /// A session that is running a call is refused, and nothing about it
    /// changes: a call is never stopped under the user. A session that is
    /// still loading is removed at once and its load is left to end on its
    /// own, because a load cannot be interrupted and a caller must never wait
    /// for one.
    ///
    /// A trace that has no session — the worker of which could not be started
    /// — is removed all the same: it is a row in the window like any other.
    pub fn close(&self, id: TraceId) -> Result<Closed, RuntimeError> {
        let mut sessions = self.lock();
        let Some(session) = sessions.get(&id) else {
            // Nothing to stop. The trace may still be there, and a trace with
            // no session is a row that can be deleted.
            drop(sessions);
            return if self.registry.remove(id) {
                Ok(Closed::Stopped)
            } else {
                Err(RuntimeError::NoSuchTrace)
            };
        };
        if session.state.load(Ordering::SeqCst) == BUSY {
            return Err(RuntimeError::Busy);
        }
        let waits = waits_for_the_worker(&self.report_of(session));
        let Some(session) = sessions.remove(&id) else {
            return Err(RuntimeError::NoSuchTrace);
        };
        drop(sessions);

        session.state.store(IDLE, Ordering::SeqCst);
        // The command is queued behind whatever the worker still does, so a
        // worker that is inside its load takes it when the load is over.
        let _ = session.sender.send(Command::Shutdown);
        // The trace goes before the worker is waited for: nothing may read a
        // session that is being closed.
        self.registry.remove(id);
        if !waits {
            return Ok(Closed::Detached);
        }
        if let Some(thread) = session.thread {
            let _ = thread.join();
        }
        Ok(Closed::Stopped)
    }

    /// The report of one session, when the session is known.
    pub fn report(&self, id: TraceId) -> Option<SessionReport> {
        let sessions = self.lock();
        let session = sessions.get(&id)?;
        Some(self.report_of(session))
    }

    /// The report of the newest session that is ready.
    ///
    /// The newest ready session is the one the endpoint of the product
    /// serves: a session that is still loading is not served, and neither is
    /// one that failed.
    pub fn ready_report(&self) -> Option<SessionReport> {
        self.lock()
            .values()
            .filter_map(|session| {
                let report = self.report_of(session);
                report.ready.then_some(report)
            })
            .max_by_key(|report| report.id)
    }

    /// The reports of every session, newest first.
    pub fn reports(&self) -> Vec<SessionReport> {
        let sessions = self.lock();
        let mut reports: Vec<SessionReport> = sessions
            .values()
            .map(|session| self.report_of(session))
            .collect();
        reports.sort_by(|a, b| b.id.cmp(&a.id));
        reports
    }

    /// Whether a session is running a call.
    pub fn busy(&self, id: TraceId) -> bool {
        let sessions = self.lock();
        sessions
            .get(&id)
            .map(|session| session.state.load(Ordering::SeqCst) == BUSY)
            .unwrap_or(false)
    }

    /// The report of a session, read under its own lock.
    fn report_of(&self, session: &Session) -> SessionReport {
        match session.report.lock() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    /// Marks the sessions whose worker ended without saying why.
    ///
    /// A worker that panics takes its thread with it and writes nothing, so
    /// such a session reads as a load that is still running for ever, and the
    /// endpoint answers that no model is loaded. The session is marked failed
    /// with the reason, and its state is set back to idle: a worker that is
    /// gone is not running anything, so the session can be unloaded and what
    /// it held can be released.
    ///
    /// A session that is ready, that already failed, or that stopped at the
    /// acquisition is left alone: those workers ended on purpose.
    ///
    /// The ids that were marked are returned, newest first.
    pub fn note_dead_workers(&self) -> Vec<TraceId> {
        let mut dead: Vec<(TraceId, String)> = Vec::new();
        {
            let sessions = self.lock();
            for (id, session) in sessions.iter() {
                let finished = session
                    .thread
                    .as_ref()
                    .is_some_and(|thread| thread.is_finished());
                if !finished {
                    continue;
                }
                let report = self.report_of(session);
                if report.ready || report.failure.is_some() || report.acquired {
                    continue;
                }
                dead.push((*id, report.model_ref.clone()));
            }
        }
        let mut marked = Vec::with_capacity(dead.len());
        for (id, model_ref) in dead {
            let sessions = self.lock();
            let Some(session) = sessions.get(&id) else {
                continue;
            };
            let reason = "the worker of this session ended without saying why";
            match session.report.lock() {
                Ok(mut report) => {
                    report.failure = Some(reason.to_string());
                }
                Err(poisoned) => {
                    poisoned.into_inner().failure = Some(reason.to_string());
                }
            }
            session.state.store(IDLE, Ordering::SeqCst);
            if let Some(handle) = self.registry.handle(id) {
                handle.emit(EventKind::Note {
                    text: format!("{model_ref}: {reason}"),
                });
            }
            marked.push(id);
        }
        marked.sort_by(|a, b| b.cmp(a));
        marked
    }

    /// Stops every worker and waits for it.
    pub fn shutdown(&self) {
        let taken: Vec<Session> = {
            let mut sessions = self.lock();
            sessions.drain().map(|(_, session)| session).collect()
        };
        for session in taken {
            session.state.store(IDLE, Ordering::SeqCst);
            let _ = session.sender.send(Command::Shutdown);
            if let Some(thread) = session.thread {
                let _ = thread.join();
            }
        }
    }

    /// Lock the session table, taking the poison with it.
    fn lock(&self) -> MutexGuard<'_, HashMap<TraceId, Session>> {
        match self.sessions.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    /// Lock the reserve, taking the poison with it.
    fn reserve_lock(&self) -> MutexGuard<'_, OsReserve> {
        match self.reserve.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    /// Lock the folder of the models, taking the poison with it.
    fn models_dir_lock(&self) -> MutexGuard<'_, PathBuf> {
        match self.models_dir.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }
}

impl Default for Runtime {
    fn default() -> Self {
        Runtime::new()
    }
}

/// The worker of one session. It owns the model, the engine and the backend.
struct Worker {
    handle: TraceHandle,
    receiver: Receiver<Command>,
    state: Arc<AtomicU8>,
    /// Whether the call that is running was asked to stop.
    stop: Arc<AtomicBool>,
    report: Arc<Mutex<SessionReport>>,
    policy: BackendPolicy,
    reserve: OsReserve,
    /// The folder the model of this session is looked for in and downloaded
    /// into. It is the folder that was in force when the session started.
    models_dir: PathBuf,
    spec: String,
    /// What was asked for before the load.
    options: LoadOptions,
    /// Whether this worker only acquires the model. A download opens nothing,
    /// plans nothing and moves nothing onto a device.
    download_only: bool,
}

/// The session a worker keeps alive between the calls.
struct Loaded {
    tok: Tokenizer,
    engine: AnyEngine,
    ctx: usize,
    /// What the session was asked for before it was loaded.
    options: LoadOptions,
}

/// Why a load failed, and whether the trace already carries the reason.
enum LoadFailure {
    /// The reason is not in the trace yet.
    Unreported(String),
    /// The trace already carries the reason.
    Reported(String),
}

/// The result of one call.
struct CallResult {
    tokens: u32,
    elapsed_ms: u64,
    tokens_per_second: Option<f64>,
    timings: CallTimings,
    stop: StopReason,
}

/// Why a call did not produce tokens.
enum CallFailure {
    /// There is no prompt to run: it produced no token.
    Refused(String),
    /// The engine failed while the call ran.
    Failed(String),
}

impl Worker {
    /// Loads the model and then serves the commands of the interface.
    fn run(mut self) {
        if self.download_only {
            self.download();
            self.state.store(IDLE, Ordering::SeqCst);
            return;
        }
        let mut loaded = match self.load() {
            Ok(loaded) => loaded,
            Err(LoadFailure::Unreported(reason)) => {
                self.record(|report| report.failure = Some(reason.clone()));
                self.handle.emit(EventKind::ResolveRefused { reason });
                return;
            }
            Err(LoadFailure::Reported(reason)) => {
                // The acquisition already reported the reason in the trace.
                self.record(|report| report.failure = Some(reason));
                return;
            }
        };

        let mut call_id = 0u64;
        while let Ok(command) = self.receiver.recv() {
            match command {
                Command::Call {
                    prompt,
                    params,
                    sink,
                } => {
                    call_id += 1;
                    self.call(&mut loaded, call_id, &prompt, &params, sink.as_ref());
                    self.state.store(IDLE, Ordering::SeqCst);
                }
                Command::SetDefaults(defaults) => {
                    loaded.options.max_tokens = defaults.max_tokens;
                    loaded.options.temperature = defaults.temperature;
                    loaded.options.top_p = defaults.top_p;
                    self.record(|report| report.max_tokens = defaults.max_tokens);
                    self.handle.emit(EventKind::Note {
                        text: match defaults.max_tokens {
                            Some(tokens) if tokens == UNTIL_CONTEXT_FULL => {
                                "the calls of this session now produce until the context is full"
                                    .to_string()
                            }
                            Some(tokens) => format!(
                                "the calls of this session now produce at most {tokens} tokens"
                            ),
                            None => {
                                "the calls of this session now produce the default of the runtime"
                                    .to_string()
                            }
                        },
                    });
                }
                Command::Shutdown => break,
            }
        }
        self.state.store(IDLE, Ordering::SeqCst);
    }

    /// The acquisition alone: the model is fetched when it is not on this
    /// machine, and nothing is opened.
    ///
    /// The trace carries every step, so the progress of a transfer is in a log
    /// the user can read, and the last event says that the model can be loaded.
    fn download(&mut self) {
        let spec = self.spec.clone();
        self.handle.emit(EventKind::ResolveStarted {
            model_ref: spec.clone(),
        });
        let resolution = match download::describe(&spec) {
            Ok(resolution) => resolution,
            Err(e) => {
                let reason = e.to_string();
                self.handle.emit(EventKind::ResolveRefused {
                    reason: reason.clone(),
                });
                self.record(|report| report.failure = Some(reason));
                return;
            }
        };
        self.handle.emit(EventKind::ResolveChosen {
            source: resolution.source,
            file: resolution.file,
            how: resolution.how,
        });

        // The folder is the one the job started with: a folder that changes
        // under a download is never read by the download.
        let policy = DestinationPolicy {
            models_dir: self.models_dir.clone(),
        };
        match download::acquire(&spec, &policy, &mut NullSink, &self.handle) {
            Ok(acquired) => {
                let path = acquired.path.to_string_lossy().into_owned();
                self.record(|report| {
                    report.path = Some(path.clone());
                    report.acquired = true;
                });
                self.handle.emit(EventKind::AcquisitionFinished {
                    path,
                    bytes: acquired.bytes,
                    transferred: acquired.transferred,
                    digest_checked: acquired.digest_checked,
                });
            }
            Err(e) => {
                // The acquisition already reported the reason in the trace.
                self.record(|report| report.failure = Some(e.to_string()));
            }
        }
    }

    /// The whole load, one event per step.
    fn load(&mut self) -> Result<Loaded, LoadFailure> {
        let spec = self.spec.clone();
        self.handle.emit(EventKind::ResolveStarted {
            model_ref: spec.clone(),
        });

        // What was asked for before the load is what the session is built at,
        // and the few values that cannot run at all are brought to the closest
        // value that can, with a note in the trace. The context is never
        // brought down: a window the machine or the attention kernel cannot
        // hold is attempted at the length that was asked for, and fails when it
        // is reached.
        let fitted = self.options.fitted();
        for note in &fitted.notes {
            self.handle.emit(EventKind::Note { text: note.clone() });
        }
        if let Some(text) = fitted.options.budget_note() {
            self.handle.emit(EventKind::Note { text });
        }
        self.options = fitted.options;

        let resolution =
            download::describe(&spec).map_err(|e| LoadFailure::Unreported(e.to_string()))?;
        self.handle.emit(EventKind::ResolveChosen {
            source: resolution.source,
            file: resolution.file,
            how: resolution.how,
        });

        // The model is acquired here: a file that is on the machine is used as
        // it is, and anything else is downloaded, with its progress in the
        // trace. The folder is the one the session started with.
        let policy = DestinationPolicy {
            models_dir: self.models_dir.clone(),
        };
        let acquired = match download::acquire(&spec, &policy, &mut NullSink, &self.handle) {
            Ok(acquired) => acquired,
            // The acquisition already reported the reason in the trace.
            Err(e) => return Err(LoadFailure::Reported(e.to_string())),
        };
        let path = acquired.path;
        self.record(|report| report.path = Some(path.to_string_lossy().into_owned()));

        self.handle.emit(EventKind::OpenStarted {
            path: path.to_string_lossy().into_owned(),
        });
        let bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);

        // The detector reads the metadata and the tensor names of the file and
        // says what kind of model this is, whether this build can run it, and
        // why not when it cannot. It runs before anything is planned,
        // calibrated or moved onto a device, so a model this build does not run
        // is refused with the true reason instead of failing somewhere in the
        // middle of a load.
        //
        // The detection is taken from the header of the file and not from an
        // opened model: the tensor list of the header is read whatever tensor
        // types the weights use, so a model this build cannot decode is still
        // detected instead of being described from its metadata alone.
        let detection = detect_path(&path).map_err(|e| {
            LoadFailure::Unreported(format!("cannot read the header of {}: {e}", path.display()))
        })?;
        self.handle.emit(EventKind::ModelDetected {
            architecture: detection.architecture.clone(),
            model_kind: detection.kind.phrase(),
            can_run: detection.can_run(),
            reason: detection.refusal_reason(),
        });
        // Everything that limited the detection is part of the record: a
        // reader of the trace must be able to see what the detector could not
        // settle.
        for note in &detection.notes {
            self.handle.emit(EventKind::Note { text: note.clone() });
        }
        for contradiction in &detection.contradictions {
            self.handle.emit(EventKind::Note {
                text: format!(
                    "the metadata and the tensor names disagree about the {}: {} but {}",
                    contradiction.subject, contradiction.metadata, contradiction.tensors
                ),
            });
        }
        self.record(|report| report.detection = Some(detection.clone()));
        if let Some(reason) = detection.refusal_reason() {
            self.handle.emit(EventKind::OpenRefused {
                reason: reason.clone(),
            });
            // The trace already carries the reason, so the worker does not
            // report it a second time.
            return Err(LoadFailure::Reported(reason));
        }

        let model = GgufModel::open(&path)
            .map_err(|e| LoadFailure::Unreported(format!("cannot open {}: {e}", path.display())))?;
        // The detection above read the header of the first shard, because that
        // is all a model needs to be recognised. The gate that decides whether
        // the model runs has to see every shard: a later shard can carry a
        // role the first one does not, and a model is refused for what it
        // holds, not for what its first file happens to show.
        let detection = detect_model(&model);
        if let Some(reason) = detection.refusal_reason() {
            self.handle.emit(EventKind::Note {
                text: "every shard of the model was read, and the model was refused for what \
                       a later shard carries"
                    .to_string(),
            });
            self.handle.emit(EventKind::OpenRefused {
                reason: reason.clone(),
            });
            return Err(LoadFailure::Reported(reason));
        }
        // A qwen4exp model is not described by the configuration of a classic
        // transformer, so it is read through its own; every other architecture
        // this build runs is read through the classic one.
        let arch = if detection.architecture.as_deref() == Some(model::qwen4exp::ARCH) {
            let cfg = Qwen4ExpConfig::from_metadata(model.metadata(), &model)
                .map_err(|e| LoadFailure::Unreported(e.to_string()))?;
            let map = validate_qwen4exp(&model, &cfg)
                .map_err(|e| LoadFailure::Unreported(e.to_string()))?;
            Arch::Qwen4Exp { cfg, map }
        } else {
            let cfg = ArchConfig::from_detected(model.metadata(), &model, &detection)
                .map_err(|e| LoadFailure::Unreported(e.to_string()))?;
            let map = validate(&model, &cfg).map_err(|e| LoadFailure::Unreported(e.to_string()))?;
            Arch::Classic { cfg, map }
        };
        let tok = Tokenizer::from_metadata(model.metadata())
            .map_err(|e| LoadFailure::Unreported(e.to_string()))?;
        let quantisation = dominant_quantisation(&model);
        self.handle.emit(EventKind::OpenFinished {
            arch: arch.name().to_string(),
            layers: arch.blocks(),
            quantisation: quantisation.clone(),
            bytes,
        });
        self.record(|report| {
            report.architecture = Some(arch.name().to_string());
            report.quantisation = Some(quantisation.clone());
        });

        // The probe reads the machine once, and everything below is measured
        // against it: the plan needs the free memory of the device, and the
        // ceiling of the context needs the free memory of the host.
        let hardware = Hardware::probe();
        let reserve = self.reserve;

        // The ceiling of the context belongs to the attention path of the
        // architecture, which is known now: a model whose attention runs in the
        // CUDA attention kernel meets the ceiling of that kernel, and a model
        // whose attention runs outside it meets nothing this build decides.
        // The window is not changed here: what it will meet is said, and the
        // session is built at the length that was asked for.
        let ceiling = tuning::PositionCeiling::of_architecture(detection.architecture.as_deref());
        if let Some(context) = self.options.context {
            if let Some(text) = ceiling.note(context) {
                self.handle.emit(EventKind::Note { text });
            }
        }

        // The memory of the machine is a ceiling as well, for a model whose
        // cache is kept in system memory. A window whose cache the machine
        // cannot hold is built at the length that was asked for, and the note
        // names what it needs and what the machine has for it.
        if let (Some(context), Some(host)) =
            (self.options.context, arch.host_ceiling(&hardware, reserve))
        {
            if let Some(text) = host.note(context) {
                self.handle.emit(EventKind::Note { text });
            }
        }

        // The probe is reported after the plan, in the order of the plan.
        // The device the session is planned against first: the fastest one the
        // policy allows. Every candidate is planned against its own device.
        let preferred = [BackendChoice::Cuda, BackendChoice::CpuRef]
            .into_iter()
            .find(|backend| self.policy.allows(*backend))
            .unwrap_or(BackendChoice::CpuRef);
        let available = tuning::budget(&hardware, preferred, reserve);
        // The plan is taken at the context the session runs at, so the numbers
        // it reports are the numbers of this session and not of a length it
        // will never hold.
        let planned_ctx = self
            .options
            .context
            .unwrap_or(tuning::ATTENTION_POSITION_CAP);
        let memory = arch
            .plan(&model, planned_ctx, available, preferred)
            .map_err(|e| LoadFailure::Unreported(e.to_string()))?;
        self.handle.emit(EventKind::PlanComputed {
            total_bytes: memory.total_bytes as u64,
            fits: memory.fits,
            max_ctx: memory.max_ctx_that_fits,
        });
        // A model that keeps part of itself outside the device says so, so a
        // reader of the trace can tell a small device footprint from a small
        // memory footprint.
        if let Some(text) = arch.memory_note(&model, planned_ctx) {
            self.handle.emit(EventKind::Note { text });
        }
        self.handle.emit(EventKind::ProbeFinished {
            summary: hardware.summary(),
        });

        // Every session says what it left the system, so a run can be
        // explained afterwards.
        let machine = MachineMemory {
            vram_free_bytes: hardware.gpus.first().and_then(|gpu| gpu.free_vram_bytes),
            vram_total_bytes: hardware.gpus.first().and_then(|gpu| gpu.total_vram_bytes),
            ram_free_bytes: hardware.host.free_ram_bytes,
            ram_total_bytes: hardware.host.total_ram_bytes,
            disk_free_bytes: hardware::disk_space(&path).map(|disk| disk.free_bytes),
        };
        self.handle.emit(EventKind::Note {
            text: reserve_note(reserve, &machine),
        });

        // A model that needs more than the machine has is warned about with
        // the numbers the probe really took, and then attempted: asking for a
        // model is the decision to try it. A number that was not measured is
        // printed as `unknown`, never as a number.
        if !memory.fits {
            self.handle.emit(EventKind::Note {
                text: overage_note(memory.total_bytes, &machine, reserve),
            });
        }

        // The candidates, the calibration of each of them and the choice.
        //
        // A device the user asked for that this run or this machine cannot
        // give is not a refusal: the session runs on a device that is there,
        // and the trace says which one and why.
        if let Some(device) = self.options.device {
            let missing = if !self.policy.allows(device) {
                Some(format!(
                    "this run was started with the CPU reference backend only, so the {} cannot \
                     be used",
                    device_name(device)
                ))
            } else if device == BackendChoice::Cuda && hardware.gpus.is_empty() {
                Some("this machine has no NVIDIA card, so the GPU cannot be used".to_string())
            } else {
                None
            };
            if let Some(reason) = missing {
                self.handle.emit(EventKind::Note {
                    text: format!("{reason}: the device the user asked for is not used"),
                });
            }
        }
        if let Some(context) = self.options.context {
            self.handle.emit(EventKind::Note {
                text: format!("the context window was set to {context} tokens before the load"),
            });
        }
        if let Some(device) = self.options.device {
            self.handle.emit(EventKind::Note {
                text: format!(
                    "the device was set to the {} before the load",
                    device_name(device)
                ),
            });
        }
        let plan_for = |backend: BackendChoice, ctx: usize| {
            arch.plan(
                &model,
                ctx,
                tuning::budget(&hardware, backend, reserve),
                backend,
            )
            .ok()
        };
        let mut list = match self.options.context {
            Some(context) => tuning::candidates_at(&hardware, reserve, context, &plan_for),
            None => tuning::candidates(&hardware, reserve, &plan_for),
        };
        list.retain(|candidate| self.policy.allows(candidate.backend));
        if let Some(device) = self.options.device {
            let asked = list
                .iter()
                .filter(|candidate| candidate.backend == device)
                .count();
            if asked > 0 {
                list.retain(|candidate| candidate.backend == device);
            } else {
                self.handle.emit(EventKind::Note {
                    text: format!(
                        "no candidate runs on the {}: the session runs on what this machine \
                         offers",
                        device_name(device)
                    ),
                });
            }
        }
        self.handle.emit(EventKind::Note {
            text: format!("calibrating {} candidates", list.len()),
        });
        // The CUDA candidates are measured first: they are fast, and their
        // measurement decides whether the slow CPU ones are needed at all.
        //
        // When nothing fits there is nothing to calibrate: every measurement
        // would be a build that cannot succeed. The attempt below is the one
        // build that is made, and its failure is reported as a failure.
        let anything_fits = list.iter().any(|candidate| candidate.fits);
        if !anything_fits {
            self.handle.emit(EventKind::Note {
                text: "no candidate fits, so none was calibrated".to_string(),
            });
        }
        for candidate in list
            .iter_mut()
            .filter(|candidate| candidate.backend == BackendChoice::Cuda)
            .filter(|_| anything_fits)
        {
            measure_candidate(candidate, &model, &arch, &tok, &self.handle);
        }

        // The CPU reference candidates are measured only when no CUDA
        // candidate produced a measurement: they are slow, and a calibration
        // of them takes minutes.
        let mut cpu_skipped: Option<String> = None;
        if !anything_fits {
            // No measurement was taken at all, and the note above already says
            // so. Saying why the CPU candidates were skipped would claim a
            // measurement that was never taken.
        } else if tuning::needs_cpu_measurement(&list) {
            for candidate in list
                .iter_mut()
                .filter(|candidate| candidate.backend == BackendChoice::CpuRef)
            {
                measure_candidate(candidate, &model, &arch, &tok, &self.handle);
            }
        } else {
            let reason = tuning::cpu_skipped_reason(&list).unwrap_or_else(|| {
                "no CPU candidate was measured: a CUDA candidate fits and was measured".to_string()
            });
            // The decision is recorded, so the trace says why a measurement
            // was not taken.
            for candidate in list
                .iter()
                .filter(|candidate| candidate.backend == BackendChoice::CpuRef)
            {
                self.handle.emit(EventKind::Note {
                    text: format!("skipped {}: {reason}", candidate.name),
                });
            }
            cpu_skipped = Some(reason);
        }

        // The choice. When nothing fits the model is still attempted: the user
        // asked for it, the warning above said what the machine has, and a
        // failure is reported as a failure.
        let configuration = match tuning::choose(&list) {
            Ok(configuration) => configuration,
            Err(tuning::TuningError::NothingFits { .. }) => {
                let attempt = tuning::attempt_when_nothing_fits(&list).ok_or_else(|| {
                    LoadFailure::Unreported(tuning::TuningError::NoCandidate.to_string())
                })?;
                self.handle.emit(EventKind::Note {
                    text: format!("nothing fits, so {} is attempted anyway", attempt.name),
                });
                attempt
            }
            Err(e) => return Err(LoadFailure::Unreported(e.to_string())),
        };
        let chosen_rate = list
            .iter()
            .find(|candidate| candidate.name == configuration.name)
            .and_then(|candidate| candidate.measured_tps);
        // The reason carries the decision about the candidates that were not
        // measured, so the trace says it in one place.
        let reason = match cpu_skipped {
            Some(skipped) => format!("{}; {skipped}", configuration.reason),
            None => configuration.reason.clone(),
        };
        self.handle.emit(EventKind::TuneSelected {
            candidates: list
                .iter()
                .map(|candidate| TuneCandidate {
                    name: candidate.name.clone(),
                    tokens_per_second: candidate.measured_tps,
                    fits: candidate.fits,
                    chosen: candidate.name == configuration.name,
                })
                .collect(),
            chosen: configuration.name.clone(),
            reason: reason.clone(),
        });
        self.handle.emit(EventKind::BackendChosen {
            backend: configuration.backend.as_str().to_string(),
        });
        self.record(|report| {
            report.backend = Some(configuration.backend.as_str().to_string());
            report.calibration = Some(Calibration {
                chosen: configuration.name.clone(),
                tokens_per_second: chosen_rate,
                reason,
            });
        });

        // What the device may hold of the weights. A model that fits keeps
        // every weight on the device, which is the fastest thing to do. A
        // model that does not fit is streamed: the engine is given what is
        // left of the device after the cache and the activations, and it moves
        // the weights a token needs onto the device while it computes them.
        let chosen_plan = arch
            .plan(
                &model,
                configuration.ctx,
                tuning::budget(&hardware, configuration.backend, reserve),
                configuration.backend,
            )
            .map_err(|e| LoadFailure::Unreported(e.to_string()))?;
        let weight_budget = if chosen_plan.fits {
            None
        } else {
            Some(tuning::weight_budget(
                tuning::budget(&hardware, configuration.backend, reserve),
                &chosen_plan,
            ))
        };

        let engine = build_engine(
            configuration.backend,
            &model,
            &arch,
            configuration.ctx,
            weight_budget,
        )
        .map_err(|e| {
            // A model that does not fit is attempted, so the failure says
            // plainly that it could not be run here, with the reason the
            // device gave.
            LoadFailure::Unreported(format!("this model could not be run on this machine: {e}"))
        })?;
        // The note is written after the engine is built and from the budgets
        // the engine was really given, so it can never describe a split the
        // engine did not make.
        if !chosen_plan.fits {
            self.handle.emit(EventKind::Note {
                text: tuning::weights_note(
                    chosen_plan.weights_bytes,
                    engine.weight_budget(),
                    engine.expert_budget(),
                ),
            });
        }
        let device_bytes = engine.device_bytes();
        self.handle.emit(EventKind::EngineReady {
            ctx: configuration.ctx,
            device_bytes: device_bytes as u64,
        });
        // The report is written before the event, so a caller that waits for
        // the event finds a ready session.
        self.record(|report| {
            report.context = Some(configuration.ctx);
            report.max_tokens = self.options.max_tokens;
            report.device_bytes = Some(device_bytes as u64);
            report.ready = true;
            report.ready_at = Some(SystemTime::now());
        });

        Ok(Loaded {
            tok,
            engine,
            ctx: configuration.ctx,
            options: self.options,
        })
    }

    /// Writes one fact into the report of the session.
    fn record(&self, write: impl FnOnce(&mut SessionReport)) {
        let mut report = match self.report.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        write(&mut report);
    }

    /// One call: the started event, a token per token, and the finish.
    fn call(
        &mut self,
        loaded: &mut Loaded,
        call_id: u64,
        prompt: &str,
        params: &CallParams,
        sink: Option<&Sender<CallEvent>>,
    ) {
        let resolved = ResolvedParams::of(params, loaded.ctx, &loaded.options);
        self.handle.emit(EventKind::CallStarted {
            call_id,
            prompt: prompt.to_string(),
            params: describe(params, &resolved),
        });
        match self.run_call(loaded, call_id, prompt, params, sink) {
            Ok(result) => {
                self.handle.emit(EventKind::CallFinished {
                    call_id,
                    tokens: result.tokens,
                    elapsed_ms: result.elapsed_ms,
                    tokens_per_second: result.tokens_per_second,
                    stop: result.stop,
                });
                // The measurements of the call are reported apart: the prefill
                // and the decode are timed on their own.
                self.handle.emit(EventKind::CallTimed {
                    call_id,
                    timings: result.timings,
                });
                self.record(|report| {
                    report.last_call = Some(result.timings);
                    report.last_stop = Some(result.stop);
                });
                if let Some(sink) = sink {
                    let _ = sink.send(CallEvent::Finished {
                        tokens: result.tokens,
                        timings: result.timings,
                        stop: result.stop,
                    });
                }
            }
            Err(failure) => match &failure {
                CallFailure::Refused(reason) => {
                    self.handle.emit(EventKind::CallFailed {
                        call_id,
                        reason: reason.clone(),
                    });
                    if let Some(sink) = sink {
                        let _ = sink.send(CallEvent::Refused(reason.clone()));
                    }
                }
                CallFailure::Failed(reason) => {
                    self.handle.emit(EventKind::CallFailed {
                        call_id,
                        reason: reason.clone(),
                    });
                    // The engine failed while the call ran: the session may
                    // not be usable any more, and the count is what tells a
                    // reader of the report that it was not the request.
                    self.record(|report| report.engine_failures += 1);
                    if let Some(sink) = sink {
                        let _ = sink.send(CallEvent::Failed(reason.clone()));
                    }
                }
            },
        }
    }

    /// The call itself.
    fn run_call(
        &mut self,
        loaded: &mut Loaded,
        call_id: u64,
        prompt: &str,
        params: &CallParams,
        sink: Option<&Sender<CallEvent>>,
    ) -> Result<CallResult, CallFailure> {
        let ids = loaded
            .tok
            .encode(prompt)
            .map_err(|e| CallFailure::Failed(format!("the prompt could not be tokenized: {e}")))?;
        // Nothing a caller sends is refused: the values of the call are
        // brought to what the session can run, and every change is a note in
        // the trace and in the stream of the call.
        let Some(fit) = fit_call(params, loaded.ctx, &loaded.options, ids) else {
            return Err(CallFailure::Refused(
                "the prompt produced no tokens".to_string(),
            ));
        };
        for note in &fit.notes {
            self.handle.emit(EventKind::Note { text: note.clone() });
            if let Some(sink) = sink {
                let _ = sink.send(CallEvent::Note { text: note.clone() });
            }
        }
        let resolved = fit.resolved;
        let ctx = resolved.ctx;
        let budget = fit.budget;
        let ids = fit.ids;

        // The count of the tokens of the prompt is known from here on, so the
        // trace says it now and not only when the call is over: whatever
        // watches the call — the window, or a reader of the trace — has the
        // number while the call runs.
        self.handle.emit(EventKind::CallPrompted {
            call_id,
            prompt_tokens: ids.len() as u32,
        });
        if let Some(sink) = sink {
            let _ = sink.send(CallEvent::Started {
                prompt_tokens: ids.len() as u32,
            });
        }
        self.record(|report| {
            report.calls += 1;
            report.prompt_tokens += ids.len() as u64;
        });

        // A call is a new sequence. The engine keeps what the tokens of a
        // sequence leave behind -- the states of the linear layers, the window
        // of the n-gram embedding, the pooled keys of the indexer -- and a
        // second call that read them would answer with the memory of the first
        // one instead of with its own prompt.
        loaded.engine.reset();

        // The prefill and the decode are timed apart: the prompt is read once
        // and the tokens are produced one by one, and the two phases do not
        // cost the same.
        let prefill_start = Instant::now();
        let mut logits = Vec::new();
        // A stop that was asked for is read between two tokens of the prompt
        // as well: a long prompt must not keep the model busy after the user
        // asked it to stop. An engine that reads a window of tokens is asked
        // for one window at a time, so the stop is read between two windows.
        let mut stopped = false;
        let window = loaded.engine.prompt_window().max(1);
        let mut pos = 0usize;
        for chunk in ids.chunks(window) {
            if self.stop.load(Ordering::SeqCst) {
                stopped = true;
                break;
            }
            logits = loaded
                .engine
                .forward_prompt(chunk, pos)
                .map_err(|e| CallFailure::Failed(e.to_string()))?;
            pos += chunk.len();
        }
        let prefill = prefill_start.elapsed();
        let prefill_seconds = prefill.as_secs_f64();

        let mut rng = Rng::new(params.seed.unwrap_or_else(draw_seed));
        let eos = loaded.tok.eos();
        let mut generated: Vec<u32> = Vec::with_capacity(budget);
        let mut printed = 0usize;
        let mut pos = ids.len();
        let start = Instant::now();
        // The call is cut off by its budget unless the model ends the reply
        // first, and the endpoint says which of the two happened. A call that
        // was stopped while its prompt was read produced no token at all.
        let mut stop = if stopped {
            StopReason::Stopped
        } else {
            StopReason::Length
        };

        while generated.len() < budget && !stopped {
            if self.stop.load(Ordering::SeqCst) {
                stop = StopReason::Stopped;
                break;
            }
            let next = if resolved.temperature <= 0.0 {
                sample_greedy(&logits)
            } else {
                sample_top_k_top_p(
                    &logits,
                    resolved.top_k as usize,
                    resolved.top_p,
                    resolved.temperature,
                    &mut rng,
                )
            };
            if Some(next) == eos {
                stop = StopReason::EndOfText;
                break;
            }
            generated.push(next);
            let text = token_text(&loaded.tok, &generated, &mut printed);
            self.handle.emit(EventKind::Token {
                call_id,
                index: (generated.len() - 1) as u32,
                token_id: next,
                text: text.clone(),
            });
            if let Some(sink) = sink {
                // The token is reported as it is produced, so the caller sees
                // the reply while the call is still running.
                let _ = sink.send(CallEvent::Token {
                    index: (generated.len() - 1) as u32,
                    text,
                });
            }
            self.record(|report| report.generated_tokens += 1);
            if generated.len() >= budget || pos + 1 >= ctx {
                break;
            }
            logits = loaded
                .engine
                .forward(next, pos)
                .map_err(|e| CallFailure::Failed(e.to_string()))?;
            pos += 1;
        }

        let elapsed = start.elapsed();
        let seconds = elapsed.as_secs_f64();
        let timings = CallTimings {
            prompt_tokens: ids.len() as u32,
            prefill_ms: prefill.as_secs_f64() * 1000.0,
            prefill_tokens_per_second: rate_of(ids.len(), prefill_seconds),
            decode_tokens: generated.len() as u32,
            decode_ms: elapsed.as_secs_f64() * 1000.0,
            decode_tokens_per_second: rate_of(generated.len(), seconds),
            total_ms: (prefill.as_secs_f64() + elapsed.as_secs_f64()) * 1000.0,
        };
        Ok(CallResult {
            tokens: generated.len() as u32,
            elapsed_ms: elapsed.as_millis() as u64,
            // The rate of the whole call is a measurement only when the call
            // produced a token in a time that could be measured. Otherwise it
            // is `None`: never a zero that pretends to be a measurement.
            tokens_per_second: rate_of(generated.len(), seconds),
            timings,
            stop,
        })
    }
}

/// The rate of a phase, when it was measured.
///
/// A phase that took no time at all has no rate: the number would be a guess,
/// so it is `None`.
fn rate_of(tokens: usize, seconds: f64) -> Option<f64> {
    if tokens == 0 || seconds <= 0.0 {
        return None;
    }
    Some(tokens as f64 / seconds)
}

/// What a load read out of a model file: the configuration and the tensor map
/// of the architecture the file holds.
///
/// A qwen4exp model is not described by the configuration of a classic
/// transformer, so the two are kept apart here and everything downstream -- the
/// plan, the calibration and the engine -- reads whichever one the file is.
enum Arch {
    Classic { cfg: ArchConfig, map: LayerMap },
    Qwen4Exp { cfg: Qwen4ExpConfig, map: Qwen4ExpMap },
}

impl Arch {
    /// The architecture, as the file names it.
    fn name(&self) -> &str {
        match self {
            Arch::Classic { cfg, .. } => &cfg.arch,
            Arch::Qwen4Exp { .. } => model::qwen4exp::ARCH,
        }
    }

    /// How many blocks the file declares.
    fn blocks(&self) -> u32 {
        match self {
            Arch::Classic { cfg, .. } => cfg.block_count as u32,
            Arch::Qwen4Exp { cfg, .. } => cfg.block_count as u32,
        }
    }

    /// The memory this model needs at `ctx` on a device with `available` bytes
    /// free, counted in the memory of that device.
    fn plan(
        &self,
        model: &GgufModel,
        ctx: usize,
        available: usize,
        backend: BackendChoice,
    ) -> Result<MemoryPlan, ModelError> {
        match self {
            Arch::Classic { cfg, .. } => plan(model, cfg, ctx, available),
            Arch::Qwen4Exp { cfg, map } => {
                let plan = plan_qwen4exp(model, cfg, map, ctx, available)?;
                Ok(match backend {
                    // The buffers of the CPU reference backend are system
                    // memory, so the cache of the engine sits in the memory
                    // this plan is measured against. A card holds neither.
                    BackendChoice::CpuRef => plan.shared_memory(),
                    BackendChoice::Cuda => plan.device,
                })
            }
        }
    }

    /// What a qwen4exp model keeps outside the device, in words.
    ///
    /// A classic model keeps everything in its device buffers, so it has
    /// nothing to say here.
    fn memory_note(&self, model: &GgufModel, ctx: usize) -> Option<String> {
        let Arch::Qwen4Exp { cfg, map } = self else {
            return None;
        };
        let plan = plan_qwen4exp(model, cfg, map, ctx, 0).ok()?;
        Some(format!(
            "this model keeps {} MiB of raw indexer keys and n-gram window in system memory \
             beside the device, holds {} MiB of keys and values on it, and reads a table of {} MiB \
             row by row out of the file",
            plan.host_bytes / (1024 * 1024),
            plan.device.kv_bytes / (1024 * 1024),
            plan.table_bytes / (1024 * 1024),
        ))
    }

    /// The ceiling the memory of the machine puts on the context of this
    /// model, when its cache is kept in system memory.
    ///
    /// The cache of a qwen4exp engine is linear in the context, so the longest
    /// window the machine can hold is a number. A classic model keeps its cache
    /// on the device, where the plan and the tuner already bound it, so it has
    /// no ceiling here. A machine whose free memory was not measured has none
    /// either: a budget is never a guess.
    fn host_ceiling(&self, hw: &Hardware, reserve: OsReserve) -> Option<tuning::HostCeiling> {
        let Arch::Qwen4Exp { cfg, .. } = self else {
            return None;
        };
        let free = hw.host.free_ram_bytes?;
        let keep = reserve.ram_bytes(hw.host.total_ram_bytes);
        let budget = usize::try_from(free)
            .ok()?
            .saturating_sub(usize::try_from(keep).ok()?);
        Some(tuning::HostCeiling {
            per_token_bytes: model::qwen4exp_host_bytes_per_token(cfg),
            fixed_bytes: model::qwen4exp_host_fixed_bytes(cfg),
            budget_bytes: budget,
        })
    }
}

/// The engine of a session, whichever backend it runs on and whichever
/// architecture it runs.
enum AnyEngine {
    Cpu(Engine<CpuRefBackend>),
    Cuda(Engine<CudaBackend>),
    Qwen4ExpCpu(Qwen4ExpEngine<CpuRefBackend>),
    Qwen4ExpCuda(Qwen4ExpEngine<CudaBackend>),
}

impl AnyEngine {
    /// One forward pass.
    fn forward(&mut self, token: u32, pos: usize) -> Result<Vec<f32>, EngineError> {
        match self {
            AnyEngine::Cpu(engine) => engine.forward(token, pos),
            AnyEngine::Cuda(engine) => engine.forward(token, pos),
            AnyEngine::Qwen4ExpCpu(engine) => engine.forward(token, pos),
            AnyEngine::Qwen4ExpCuda(engine) => engine.forward(token, pos),
        }
    }

    /// How many tokens of a prompt this engine reads at once.
    ///
    /// A dense engine reads a window, so the weights of a layer are read once
    /// for the window instead of once for every token of it. The hybrid reads
    /// a window as well: the state of its linear layers is a recurrence over
    /// tokens and still runs one token at a time, but the mixture of experts
    /// reads every expert of the window once, and the projection of the
    /// vocabulary runs for the last token of the window alone.
    fn prompt_window(&self) -> usize {
        match self {
            AnyEngine::Cpu(_) | AnyEngine::Cuda(_) => kernels::GEMM_MAX_BATCH,
            AnyEngine::Qwen4ExpCpu(engine) => engine.prompt_window(),
            AnyEngine::Qwen4ExpCuda(engine) => engine.prompt_window(),
        }
    }

    /// A prompt, or the part of one that starts at `start`: the logits of the
    /// token after the last one.
    fn forward_prompt(&mut self, tokens: &[u32], start: usize) -> Result<Vec<f32>, EngineError> {
        match self {
            AnyEngine::Cpu(engine) => engine.forward_prompt(tokens, start),
            AnyEngine::Cuda(engine) => engine.forward_prompt(tokens, start),
            AnyEngine::Qwen4ExpCpu(engine) => engine.forward_prompt(tokens, start),
            AnyEngine::Qwen4ExpCuda(engine) => engine.forward_prompt(tokens, start),
        }
    }

    /// The device bytes this engine holds.
    fn device_bytes(&self) -> usize {
        match self {
            AnyEngine::Cpu(engine) => engine.backend().device_bytes(),
            AnyEngine::Cuda(engine) => engine.backend().device_bytes(),
            AnyEngine::Qwen4ExpCpu(engine) => engine.backend().device_bytes(),
            AnyEngine::Qwen4ExpCuda(engine) => engine.backend().device_bytes(),
        }
    }

    /// What the engine may hold of the weights every token uses.
    fn weight_budget(&self) -> Option<usize> {
        match self {
            AnyEngine::Cpu(engine) => engine.weight_budget(),
            AnyEngine::Cuda(engine) => engine.weight_budget(),
            AnyEngine::Qwen4ExpCpu(engine) => engine.weight_budget(),
            AnyEngine::Qwen4ExpCuda(engine) => engine.weight_budget(),
        }
    }

    /// What the engine may hold of the experts between tokens.
    fn expert_budget(&self) -> Option<usize> {
        match self {
            AnyEngine::Cpu(engine) => engine.expert_budget(),
            AnyEngine::Cuda(engine) => engine.expert_budget(),
            AnyEngine::Qwen4ExpCpu(engine) => engine.expert_budget(),
            AnyEngine::Qwen4ExpCuda(engine) => engine.expert_budget(),
        }
    }

    /// Forgets the sequence the engine was reading.
    ///
    /// An architecture that keeps state between the tokens of a sequence -- the
    /// states of its linear layers, the window of its n-gram embedding, the
    /// pooled keys of its indexer -- would otherwise answer the next call with
    /// what the call before it left behind. A call is a new sequence, so it
    /// starts from nothing.
    fn reset(&mut self) {
        match self {
            AnyEngine::Cpu(engine) => engine.reset(),
            AnyEngine::Cuda(engine) => engine.reset(),
            AnyEngine::Qwen4ExpCpu(engine) => engine.reset(),
            AnyEngine::Qwen4ExpCuda(engine) => engine.reset(),
        }
    }
}

/// Builds the engine of a candidate.
///
/// `weight_budget` is how many bytes of weights the device may hold. Without
/// one the engine keeps every weight it touches, which is what a model that
/// fits wants. With one the engine streams: the weights of a layer are moved
/// onto the device while the layer is computed and given back afterwards, so a
/// model larger than the device still runs.
fn build_engine(
    backend: BackendChoice,
    model: &GgufModel,
    arch: &Arch,
    ctx: usize,
    weight_budget: Option<usize>,
) -> Result<AnyEngine, String> {
    match (backend, arch) {
        (BackendChoice::CpuRef, Arch::Classic { cfg, map }) => Ok(AnyEngine::Cpu(
            match weight_budget {
                Some(budget) => {
                    Engine::with_weight_budget(CpuRefBackend::new(), model, cfg, map, ctx, budget)
                }
                None => Engine::new(CpuRefBackend::new(), model, cfg, map, ctx),
            }
            .map_err(|e| e.to_string())?,
        )),
        (BackendChoice::Cuda, Arch::Classic { cfg, map }) => {
            let cuda = CudaBackend::new().map_err(|e| format!("cannot open the card: {e}"))?;
            Ok(AnyEngine::Cuda(
                match weight_budget {
                    Some(budget) => Engine::with_weight_budget(cuda, model, cfg, map, ctx, budget),
                    None => Engine::new(cuda, model, cfg, map, ctx),
                }
                .map_err(|e| e.to_string())?,
            ))
        }
        (BackendChoice::CpuRef, Arch::Qwen4Exp { cfg, map }) => Ok(AnyEngine::Qwen4ExpCpu(
            match weight_budget {
                Some(budget) => Qwen4ExpEngine::with_weight_budget(
                    CpuRefBackend::new(),
                    model,
                    cfg,
                    map,
                    ctx,
                    budget,
                ),
                None => Qwen4ExpEngine::new(CpuRefBackend::new(), model, cfg, map, ctx),
            }
            .map_err(|e| e.to_string())?,
        )),
        (BackendChoice::Cuda, Arch::Qwen4Exp { cfg, map }) => {
            let cuda = CudaBackend::new().map_err(|e| format!("cannot open the card: {e}"))?;
            Ok(AnyEngine::Qwen4ExpCuda(
                match weight_budget {
                    Some(budget) => {
                        Qwen4ExpEngine::with_weight_budget(cuda, model, cfg, map, ctx, budget)
                    }
                    None => Qwen4ExpEngine::new(cuda, model, cfg, map, ctx),
                }
                .map_err(|e| e.to_string())?,
            ))
        }
    }
}

/// Measures one candidate and records the measurement in the trace.
///
/// Every candidate is announced before it is measured, so the trace shows the
/// progress of a calibration that takes minutes instead of going silent. A
/// candidate that cannot be built has no measurement, and it does not fit:
/// a configuration that cannot be built cannot be chosen.
fn measure_candidate(
    candidate: &mut tuning::Candidate,
    model: &GgufModel,
    arch: &Arch,
    tok: &Tokenizer,
    handle: &TraceHandle,
) {
    handle.emit(EventKind::Note {
        text: format!("measuring {} (context {})", candidate.name, candidate.ctx),
    });
    let started = Instant::now();
    candidate.measured_tps = measure(candidate.backend, model, arch, tok, candidate.ctx);
    let took = started.elapsed().as_secs_f64();
    handle.emit(EventKind::Note {
        text: match candidate.measured_tps {
            Some(tps) => format!(
                "measured {}: {tps:.2} tok/s over {} calibration tokens in {took:.1} s ({})",
                candidate.name,
                tuning::CALIBRATION_TOKENS,
                build_profile()
            ),
            None => format!(
                "{} could not be built or measured ({took:.1} s)",
                candidate.name
            ),
        },
    });
    if candidate.measured_tps.is_none() {
        candidate.fits = false;
    }
}

/// The profile the binary was built with.
///
/// A measurement taken by a debug build says nothing about the speed of the
/// product: the same backend measured twenty times slower in a debug build
/// than in a release one. The trace names the profile, so a slow number is
/// never read as a slow backend.
fn build_profile() -> &'static str {
    if cfg!(debug_assertions) {
        "debug build"
    } else {
        "release build"
    }
}

/// The measured decode rate of a candidate, in tokens per second.
///
/// A candidate that cannot be built has no measurement.
fn measure(
    backend: BackendChoice,
    model: &GgufModel,
    arch: &Arch,
    tok: &Tokenizer,
    ctx: usize,
) -> Option<f64> {
    let mut engine = build_engine(backend, model, arch, ctx, None).ok()?;
    let ids = tok.encode(CALIBRATION_PROMPT).ok()?;
    if ids.is_empty() {
        return None;
    }
    let mut logits = Vec::new();
    for (pos, id) in ids.iter().enumerate() {
        logits = engine.forward(*id, pos).ok()?;
    }

    let start = Instant::now();
    let mut produced = 0usize;
    let mut pos = ids.len();
    while produced < tuning::CALIBRATION_TOKENS {
        let next = sample_greedy(&logits);
        produced += 1;
        if pos + 1 >= ctx {
            break;
        }
        logits = engine.forward(next, pos).ok()?;
        pos += 1;
    }
    let seconds = start.elapsed().as_secs_f64();
    if seconds <= 0.0 || produced == 0 {
        return None;
    }
    Some(produced as f64 / seconds)
}

/// The quantisation most of the tensors of a model use.
fn dominant_quantisation(model: &GgufModel) -> String {
    let Ok(tensors) = model.tensors() else {
        return "unknown".to_string();
    };
    let mut counts: HashMap<u32, usize> = HashMap::new();
    for tensor in tensors {
        *counts.entry(tensor.info.ggml_type).or_insert(0) += 1;
    }
    let Some((ty, _)) = counts.into_iter().max_by_key(|(ty, count)| (*count, *ty)) else {
        return "unknown".to_string();
    };
    match GgmlType::from_id(ty) {
        Ok(GgmlType::F32) => "f32".to_string(),
        Ok(GgmlType::F16) => "f16".to_string(),
        Ok(GgmlType::Q4_0) => "q4_0".to_string(),
        Ok(GgmlType::Q4_1) => "q4_1".to_string(),
        Ok(GgmlType::Q5_0) => "q5_0".to_string(),
        Ok(GgmlType::Q5_1) => "q5_1".to_string(),
        Ok(GgmlType::Q8_0) => "q8_0".to_string(),
        Ok(GgmlType::Q2K) => "q2_k".to_string(),
        Ok(GgmlType::Q3K) => "q3_k".to_string(),
        Ok(GgmlType::Q4K) => "q4_k".to_string(),
        Ok(GgmlType::Q5K) => "q5_k".to_string(),
        Ok(GgmlType::Q6K) => "q6_k".to_string(),
        Ok(GgmlType::Iq4Nl) => "iq4_nl".to_string(),
        Ok(GgmlType::Iq4Xs) => "iq4_xs".to_string(),
        Ok(GgmlType::Iq3Xxs) => "iq3_xxs".to_string(),
        Ok(GgmlType::Iq3S) => "iq3_s".to_string(),
        Ok(GgmlType::Bf16) => "bf16".to_string(),
        Err(_) => format!("ggml type {ty}"),
    }
}

/// The text a token added to the output.
///
/// A model can emit a byte that is not a character on its own. The text of
/// such a token stays empty until the characters around it arrive.
fn token_text(tok: &Tokenizer, generated: &[u32], printed: &mut usize) -> String {
    let Ok(text) = tok.decode(generated) else {
        return String::new();
    };
    let Some(suffix) = text.get(*printed..) else {
        return String::new();
    };
    *printed = text.len();
    suffix.to_string()
}

/// The parameters of a call, as the trace shows them.
///
/// The trace shows what the call really runs with — the context, the budget
/// and the sampling after the session and the runtime have had their say — so
/// a reader never has to guess which default a call fell back to.
fn describe(params: &CallParams, resolved: &ResolvedParams) -> String {
    let sampling = if resolved.temperature <= 0.0 {
        "greedy".to_string()
    } else {
        format!(
            "temperature {}, top k {}, top p {}",
            resolved.temperature, resolved.top_k, resolved.top_p
        )
    };
    let budget = if resolved.max_tokens == UNTIL_CONTEXT_FULL {
        "until the context is full".to_string()
    } else {
        format!("{} tokens", resolved.max_tokens)
    };
    format!(
        "ctx {}, {sampling}, {budget}, seed {}",
        resolved.ctx,
        params
            .seed
            .map(|seed| seed.to_string())
            .unwrap_or_else(|| "drawn".to_string()),
    )
}

/// The name of a device in the words of a refusal or a note.
fn device_name(device: BackendChoice) -> &'static str {
    match device {
        BackendChoice::Cuda => "GPU",
        BackendChoice::CpuRef => "CPU",
    }
}

/// A seed for a call that did not ask for one.
fn draw_seed() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|since| since.as_nanos() as u64)
        .unwrap_or(0)
}

/// The seam the tests of the recovery policy build a dead session with.
///
/// It is not part of the product: a session whose worker ended without saying
/// why cannot be made by loading a model, so a test that wants one has to be
/// given one.
#[cfg(test)]
impl Runtime {
    /// A session whose worker has already ended, and that said nothing about
    /// it. The state is the one of a call that was running when the worker
    /// went away, which is the case that matters: such a session could not be
    /// unloaded before.
    pub(crate) fn session_whose_worker_ended(
        &self,
        id: TraceId,
        model_ref: &str,
        shape: impl FnOnce(&mut SessionReport),
    ) {
        let thread = std::thread::spawn(|| {});
        while !thread.is_finished() {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let mut report = SessionReport::new(id, model_ref);
        shape(&mut report);
        let (sender, _receiver) = channel();
        self.lock().insert(
            id,
            Session {
                sender,
                state: Arc::new(AtomicU8::new(BUSY)),
                stop: Arc::new(AtomicBool::new(false)),
                thread: Some(thread),
                report: Arc::new(Mutex::new(report)),
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::{
        budget_from_number, budget_to_number, describe, fit_call, waits_for_the_worker,
        CallDefaults, CallParams, LoadOptions, ResolvedParams, SessionReport, StopReason,
        DEFAULT_MAX_TOKENS, DEFAULT_TEMPERATURE, DEFAULT_TOP_K, DEFAULT_TOP_P, UNTIL_CONTEXT_FULL,
    };
    use super::{EventKind, Runtime, Session, BUSY};
    use crate::tuning;
    use crate::tuning::ATTENTION_POSITION_CAP;
    use std::sync::atomic::{AtomicBool, AtomicU8};
    use std::sync::mpsc::channel;
    use std::sync::{Arc, Mutex};
    use trace::TraceId;

    /// A worker that ends without a word leaves a session that reads as a
    /// load that is still running for ever. It is marked failed, and its state
    /// is idle so what it held can be released.
    #[test]
    fn a_worker_that_ends_without_a_word_is_a_failed_session() {
        let runtime = Runtime::new();
        let handle = runtime.registry().start_trace("owner/name:model.gguf");
        let id = handle.id();
        runtime.session_whose_worker_ended(id, "owner/name:model.gguf", |_| {});

        let marked = runtime.note_dead_workers();

        assert_eq!(marked, vec![id]);
        let report = runtime.report(id).expect("the session is known");
        assert!(
            report.failure.is_some(),
            "the session says why it is not running"
        );
        assert!(
            !runtime.busy(id),
            "a worker that is gone is not running anything"
        );
        let events = runtime.registry().events_since(id, 0);
        assert!(
            events.iter().any(|event| matches!(
                &event.kind,
                EventKind::Note { text } if text.contains("ended without saying why")
            )),
            "the trace says it too: {events:?}"
        );
    }

    /// A session that is ready, that already failed, or that stopped at the
    /// acquisition ended on purpose: it is left alone.
    #[test]
    fn a_session_that_ended_on_purpose_is_left_alone() {
        let runtime = Runtime::new();
        let ready = runtime.registry().start_trace("ready").id();
        runtime.session_whose_worker_ended(ready, "ready", |report| report.ready = true);
        let failed = runtime.registry().start_trace("failed").id();
        runtime.session_whose_worker_ended(failed, "failed", |report| {
            report.failure = Some("the load was refused".to_string())
        });
        let acquired = runtime.registry().start_trace("acquired").id();
        runtime.session_whose_worker_ended(acquired, "acquired", |report| report.acquired = true);

        let marked = runtime.note_dead_workers();

        assert!(marked.is_empty(), "nothing was marked: {marked:?}");
        assert!(runtime.report(ready).expect("ready").failure.is_none());
        assert!(runtime
            .report(acquired)
            .expect("acquired")
            .failure
            .is_none());
    }

    /// A session whose worker is still alive is left alone.
    #[test]
    fn a_session_whose_worker_is_alive_is_left_alone() {
        let runtime = Runtime::new();
        let handle = runtime.registry().start_trace("owner/name:model.gguf");
        let id = handle.id();
        let (sender, receiver) = channel::<super::Command>();
        // A worker that waits for a command and never gets one: it ends when
        // the sender is dropped at the end of the test.
        let thread = std::thread::spawn(move || {
            let _ = receiver.recv();
        });
        runtime.lock().insert(
            id,
            Session {
                sender,
                state: Arc::new(AtomicU8::new(BUSY)),
                stop: Arc::new(AtomicBool::new(false)),
                thread: Some(thread),
                report: Arc::new(Mutex::new(SessionReport::new(id, "owner/name:model.gguf"))),
            },
        );

        let marked = runtime.note_dead_workers();

        assert!(marked.is_empty(), "nothing was marked: {marked:?}");
        assert!(
            runtime
                .report(id)
                .expect("the session is known")
                .failure
                .is_none(),
            "a worker that is alive is not a failure"
        );
    }

    #[test]
    fn the_number_of_a_budget_is_the_one_llama_cpp_writes() {
        assert_eq!(budget_to_number(UNTIL_CONTEXT_FULL), -1);
        assert_eq!(budget_to_number(2048), 2048);
        assert_eq!(budget_from_number(-1), Some(UNTIL_CONTEXT_FULL));
        assert_eq!(budget_from_number(2048), Some(2048));
        // Only -1 is a budget that is not a count.
        assert_eq!(budget_from_number(-2), None);
    }

    #[test]
    fn a_budget_of_until_the_context_is_full_is_described_in_words() {
        let params = CallParams {
            max_tokens: Some(UNTIL_CONTEXT_FULL),
            ..CallParams::default()
        };
        let resolved = ResolvedParams::of(&params, 4096, &LoadOptions::default());
        assert_eq!(
            describe(&params, &resolved),
            "ctx 4096, greedy, until the context is full, seed drawn"
        );
    }

    #[test]
    fn a_session_that_was_asked_for_no_cap_but_the_window_passes_it_on() {
        let options = LoadOptions {
            max_tokens: Some(UNTIL_CONTEXT_FULL),
            ..LoadOptions::default()
        };
        assert!(options.fitted().notes.is_empty());
        let resolved = ResolvedParams::of(&CallParams::default(), 4096, &options);
        assert_eq!(resolved.max_tokens, UNTIL_CONTEXT_FULL);
    }

    #[test]
    fn the_defaults_of_a_call_hold_nothing_until_a_session_says_otherwise() {
        let defaults = CallDefaults::default();
        assert_eq!(defaults.max_tokens, None);
        assert_eq!(defaults.temperature, None);
        assert_eq!(defaults.top_p, None);
    }

    #[test]
    fn a_reason_the_api_names_is_read_back() {
        assert_eq!(StopReason::parse("stop"), Some(StopReason::EndOfText));
        assert_eq!(StopReason::parse("length"), Some(StopReason::Length));
        assert_eq!(StopReason::EndOfText.as_str(), "stop");
        assert_eq!(StopReason::Length.as_str(), "length");
    }

    #[test]
    fn a_reason_the_product_does_not_know_is_not_one_it_knows() {
        assert_eq!(StopReason::parse("content_filter"), None);
        assert_eq!(StopReason::parse(""), None);
        assert_eq!(StopReason::parse("STOP"), None);
    }

    #[test]
    fn a_call_describes_the_values_it_was_asked_for() {
        let params = CallParams {
            max_tokens: Some(512),
            ..CallParams::default()
        };
        let resolved = ResolvedParams::of(&params, 2048, &LoadOptions::default());
        assert_eq!(
            describe(&params, &resolved),
            "ctx 2048, greedy, 512 tokens, seed drawn"
        );
    }

    #[test]
    fn a_call_that_names_no_budget_takes_the_budget_of_its_session() {
        let params = CallParams::default();
        let options = LoadOptions {
            max_tokens: Some(3),
            ..LoadOptions::default()
        };
        let resolved = ResolvedParams::of(&params, 4096, &options);
        assert_eq!(resolved.max_tokens, 3);
        assert_eq!(
            describe(&params, &resolved),
            "ctx 4096, greedy, 3 tokens, seed drawn"
        );
    }

    #[test]
    fn a_session_that_was_asked_for_nothing_takes_the_defaults_of_the_runtime() {
        let resolved = ResolvedParams::of(&CallParams::default(), 512, &LoadOptions::default());
        assert_eq!(resolved.temperature, DEFAULT_TEMPERATURE);
        assert_eq!(resolved.top_k, DEFAULT_TOP_K);
        assert_eq!(resolved.top_p, DEFAULT_TOP_P);
        assert_eq!(resolved.max_tokens, DEFAULT_MAX_TOKENS);
        // The defaults of the runtime are the ones the product documented
        // before a load could be asked for anything.
        assert_eq!(DEFAULT_TEMPERATURE, 0.0);
        assert_eq!(DEFAULT_TOP_K, 0);
        assert_eq!(DEFAULT_TOP_P, 1.0);
        assert_eq!(DEFAULT_MAX_TOKENS, 64);
    }

    #[test]
    fn a_call_that_names_a_value_keeps_it_against_its_session() {
        let params = CallParams {
            ctx: Some(64),
            temperature: Some(0.7),
            top_k: Some(20),
            top_p: Some(0.9),
            max_tokens: Some(1),
            ..CallParams::default()
        };
        let options = LoadOptions {
            context: Some(4096),
            max_tokens: Some(512),
            temperature: Some(0.1),
            top_p: Some(0.5),
            device: None,
        };
        let resolved = ResolvedParams::of(&params, 2048, &options);
        assert_eq!(resolved.ctx, 64);
        assert_eq!(resolved.temperature, 0.7);
        assert_eq!(resolved.top_k, 20);
        assert_eq!(resolved.top_p, 0.9);
        assert_eq!(resolved.max_tokens, 1);
    }

    #[test]
    fn a_call_that_names_no_context_runs_at_the_context_of_its_session() {
        let resolved = ResolvedParams::of(
            &CallParams::default(),
            12288,
            &LoadOptions {
                context: Some(4096),
                ..LoadOptions::default()
            },
        );
        assert_eq!(
            resolved.ctx, 12288,
            "the session runs at the context it was built with"
        );
    }

    /// A window of zero tokens cannot hold a token, so the load runs at one
    /// token and says so. Nothing the user sends is ever refused.
    #[test]
    fn a_context_of_zero_runs_at_one_token_and_says_so() {
        let fitted = LoadOptions {
            context: Some(0),
            ..LoadOptions::default()
        }
        .fitted();
        assert_eq!(fitted.options.context, Some(1));
        let note = fitted.notes.join(" ");
        assert!(note.contains('0'), "{note}");
        assert!(note.contains('1'), "{note}");
    }

    /// A window above what the CUDA attention kernel holds is not brought
    /// down: the session is built at the length that was asked for, and what
    /// the window will meet is said by the ceiling of the architecture.
    #[test]
    fn a_context_above_the_ceiling_is_not_brought_down() {
        let context = ATTENTION_POSITION_CAP + 1;
        let fitted = LoadOptions {
            context: Some(context),
            ..LoadOptions::default()
        }
        .fitted();
        assert_eq!(
            fitted.options.context,
            Some(context),
            "the window the user set is the window the session is built at"
        );
        assert!(fitted.notes.is_empty(), "{:?}", fitted.notes);
        let note = tuning::PositionCeiling::Kernel(ATTENTION_POSITION_CAP)
            .note(context)
            .expect("what the window will meet is said");
        assert!(note.contains(&context.to_string()), "{note}");
        assert!(
            note.contains(&ATTENTION_POSITION_CAP.to_string()),
            "the note names what the kernel holds: {note}"
        );
        assert!(
            note.contains("built at"),
            "the note says the session is built at what was asked: {note}"
        );
    }

    /// Nothing about the context is decided before the model is opened, and
    /// nothing is decided after it either: a window of a million tokens is
    /// kept.
    #[test]
    fn a_window_of_a_million_tokens_is_kept() {
        let asked = LoadOptions {
            context: Some(1_048_576),
            ..LoadOptions::default()
        };
        let fitted = asked.fitted();
        assert_eq!(fitted.options.context, Some(1_048_576));
        assert!(fitted.notes.is_empty(), "{:?}", fitted.notes);
    }

    /// An architecture whose attention does not run in the CUDA attention
    /// kernel has no ceiling of this build: its window is the window that was
    /// asked for, and only the memory of the machine bounds it.
    #[test]
    fn an_architecture_whose_attention_is_not_in_the_kernel_has_no_ceiling() {
        assert_eq!(
            tuning::PositionCeiling::of_architecture(Some(model::qwen4exp::ARCH)),
            tuning::PositionCeiling::Memory
        );
        assert_eq!(
            tuning::PositionCeiling::of_architecture(Some("qwen3")),
            tuning::PositionCeiling::Kernel(ATTENTION_POSITION_CAP)
        );
        assert_eq!(
            tuning::PositionCeiling::of_architecture(None),
            tuning::PositionCeiling::Kernel(ATTENTION_POSITION_CAP),
            "an architecture this build does not name is read through the classic path"
        );

        let asked = LoadOptions {
            context: Some(1_048_576),
            ..LoadOptions::default()
        };
        let fitted = asked.fitted();
        assert_eq!(fitted.options.context, Some(1_048_576));
        assert!(fitted.notes.is_empty(), "{:?}", fitted.notes);
        assert_eq!(
            tuning::PositionCeiling::of_architecture(Some(model::qwen4exp::ARCH))
                .note(1_048_576),
            None,
            "nothing this build decides bounds the window of this architecture"
        );
    }

    /// The memory of the machine bounds the window of a model whose cache is
    /// kept in system memory: the longest window is what the free memory holds
    /// after what the system keeps, a window the machine cannot hold runs at
    /// the longest it can, and a machine whose free memory was not measured
    /// bounds nothing, because a budget is never a guess.
    #[test]
    fn the_memory_of_the_machine_bounds_the_window_of_a_model_whose_cache_is_in_system_memory() {
        let file = tempfile::NamedTempFile::new().expect("a temporary file");
        std::fs::write(file.path(), testutil::qwen4exp_fixture_with_tokenizer(11))
            .expect("the fixture is written");
        let model = gguf::GgufModel::open(file.path()).expect("the fixture opens");
        let cfg = model::qwen4exp::Qwen4ExpConfig::from_metadata(model.metadata(), &model)
            .expect("the configuration of the fixture");
        let map = model::qwen4exp::validate(&model, &cfg).expect("the tensor map");
        let per_token = model::qwen4exp_host_bytes_per_token(&cfg);
        let fixed = model::qwen4exp_host_fixed_bytes(&cfg);
        assert!(per_token > 0, "a token costs something");
        let arch = super::Arch::Qwen4Exp { cfg, map };

        // Nothing is kept for the system here, so the whole free memory is the
        // budget of the cache, and it holds a thousand tokens.
        let reserve = model::OsReserve::for_mode(model::RunMode::Balanced).with_ram_bytes(0);
        let free = (fixed + per_token * 1000) as u64;
        let hw = crate::hardware::Hardware::from_parts(
            Vec::new(),
            crate::hardware::HostInfo {
                logical_cores: Some(4),
                physical_cores: Some(2),
                total_ram_bytes: Some(free * 2),
                free_ram_bytes: Some(free),
            },
        );
        let ceiling = arch
            .host_ceiling(&hw, reserve)
            .expect("the machine bounds the window");
        assert_eq!(ceiling.max_ctx(), 1000);
        assert_eq!(
            ceiling.note(1000),
            None,
            "a window the machine holds says nothing"
        );
        let note = ceiling
            .note(1_048_576)
            .expect("what the window will meet is said");
        assert!(
            note.contains("system memory"),
            "the note names the memory that bounds the window"
        );
        assert!(
            note.contains("built at 1048576 tokens"),
            "the window is not brought down: {note}"
        );

        // A machine whose free memory was not measured bounds nothing.
        let unknown = crate::hardware::Hardware::from_parts(
            Vec::new(),
            crate::hardware::HostInfo {
                logical_cores: None,
                physical_cores: None,
                total_ram_bytes: None,
                free_ram_bytes: None,
            },
        );
        assert!(
            arch.host_ceiling(&unknown, reserve).is_none(),
            "a budget that was not measured is not a budget"
        );
    }

    /// A classic model keeps its cache on the device, where the plan and the
    /// tuner already bound it, so the memory of the host is no ceiling of its
    /// window.
    #[test]
    fn a_classic_model_is_not_bounded_by_the_memory_of_the_host() {
        let file = tempfile::NamedTempFile::new().expect("a temporary file");
        std::fs::write(
            file.path(),
            testutil::qwen3_fixture_seeded_with_tokenizer(7),
        )
        .expect("the fixture is written");
        let model = gguf::GgufModel::open(file.path()).expect("the fixture opens");
        let detection = model::detect::detect_model(&model);
        let cfg = model::ArchConfig::from_detected(model.metadata(), &model, &detection)
            .expect("the configuration of the fixture");
        let map = model::validate(&model, &cfg).expect("the tensor map");
        let arch = super::Arch::Classic { cfg, map };
        let hw = crate::hardware::Hardware::from_parts(
            Vec::new(),
            crate::hardware::HostInfo {
                logical_cores: Some(4),
                physical_cores: Some(2),
                total_ram_bytes: Some(64 << 30),
                free_ram_bytes: Some(1 << 20),
            },
        );
        assert!(
            arch.host_ceiling(&hw, model::OsReserve::for_mode(model::RunMode::Balanced))
                .is_none(),
            "the cache of a classic model is not in the memory of the host"
        );
    }

    #[test]
    fn a_budget_of_zero_runs_at_one_token_and_says_so() {
        let fitted = LoadOptions {
            max_tokens: Some(0),
            ..LoadOptions::default()
        }
        .fitted();
        assert_eq!(fitted.options.max_tokens, Some(1));
        assert!(!fitted.notes.is_empty(), "{:?}", fitted.notes);
    }

    /// The prompt and the reply share the window, so a budget that is not
    /// below it can never be produced in full. The budget the user asked for
    /// is kept, and the note says what a call really produces.
    #[test]
    fn a_reply_that_is_not_below_the_window_is_kept_and_says_what_a_call_produces() {
        let asked = LoadOptions {
            context: Some(4096),
            max_tokens: Some(8192),
            ..LoadOptions::default()
        };
        let fitted = asked.fitted();
        assert_eq!(fitted.options.max_tokens, Some(8192), "the budget is kept");
        assert!(
            fitted.notes.is_empty(),
            "nothing was changed, so nothing is reported as changed: {:?}",
            fitted.notes
        );
        let note = asked.budget_note().expect("what a call produces is said");
        assert!(note.contains("8192"), "{note}");
        assert!(note.contains("4096"), "{note}");

        // A budget that fits says nothing, and neither does the one that has
        // no cap but the window.
        let fits = LoadOptions {
            context: Some(4096),
            max_tokens: Some(2048),
            ..LoadOptions::default()
        };
        assert!(fits.budget_note().is_none());
        let no_cap = LoadOptions {
            context: Some(4096),
            max_tokens: Some(UNTIL_CONTEXT_FULL),
            ..LoadOptions::default()
        };
        assert!(no_cap.budget_note().is_none());
    }

    #[test]
    fn a_temperature_that_cannot_be_sampled_runs_greedy_and_says_so() {
        for temperature in [-0.1, f32::NAN, f32::INFINITY] {
            let fitted = LoadOptions {
                temperature: Some(temperature),
                ..LoadOptions::default()
            }
            .fitted();
            assert_eq!(fitted.options.temperature, Some(0.0), "{temperature}");
            let note = fitted.notes.join(" ");
            assert!(note.contains("temperature"), "{temperature}: {note}");
        }
    }

    #[test]
    fn a_top_p_outside_the_distribution_is_brought_inside_it_and_says_so() {
        for top_p in [0.0, -0.5, 1.5, f32::NAN] {
            let fitted = LoadOptions {
                top_p: Some(top_p),
                ..LoadOptions::default()
            }
            .fitted();
            let used = fitted.options.top_p.expect("a top-p is used");
            assert!(
                used > 0.0 && used <= 1.0,
                "{top_p} became {used}, which is not a share of the distribution"
            );
            let note = fitted.notes.join(" ");
            assert!(note.contains("top-p"), "{top_p}: {note}");
        }
        // The whole distribution stays the whole distribution.
        let whole = LoadOptions {
            top_p: Some(1.0),
            ..LoadOptions::default()
        }
        .fitted();
        assert_eq!(whole.options.top_p, Some(1.0));
        assert!(whole.notes.is_empty(), "{:?}", whole.notes);
    }

    #[test]
    fn the_options_a_run_starts_with_are_kept_as_they_are() {
        let nothing = LoadOptions::default().fitted();
        assert_eq!(nothing.options, LoadOptions::default());
        assert!(nothing.notes.is_empty(), "{:?}", nothing.notes);

        let edges = LoadOptions {
            context: Some(ATTENTION_POSITION_CAP),
            max_tokens: Some(1),
            temperature: Some(0.0),
            top_p: Some(1.0),
            device: None,
        }
        .fitted();
        assert_eq!(
            edges.options.context,
            Some(ATTENTION_POSITION_CAP),
            "the values at the edges are the values that run"
        );
        assert!(edges.notes.is_empty(), "{:?}", edges.notes);
    }

    /// A load that was fitted is fitted again by the worker, so fitting has
    /// to be a thing that is done once: the second pass says nothing.
    #[test]
    fn fitting_twice_says_nothing_the_first_time_did_not() {
        let asked = LoadOptions {
            context: Some(65_536),
            max_tokens: Some(0),
            temperature: Some(-1.0),
            top_p: Some(4.0),
            device: None,
        };
        let once = asked.fitted();
        let twice = once.options.fitted();
        assert_eq!(twice.options, once.options);
        assert!(twice.notes.is_empty(), "{:?}", twice.notes);
    }

    /// A budget above what the window has left after the prompt is cut to
    /// what is left, and the note names both numbers.
    #[test]
    fn a_call_that_asks_for_more_than_the_window_has_left_is_cut_to_what_is_left() {
        let params = CallParams {
            max_tokens: Some(4096),
            ..CallParams::default()
        };
        let fit = fit_call(&params, 512, &LoadOptions::default(), vec![1, 2, 3]).expect("a call");
        assert_eq!(fit.budget, 509);
        assert_eq!(fit.ids, vec![1, 2, 3], "the prompt is not touched");
        let note = fit.notes.join(" ");
        assert!(note.contains("4096"), "{note}");
        assert!(note.contains("509"), "{note}");
    }

    /// A budget that has no cap but the window is the window: it runs and
    /// says nothing, because the window is what was asked for.
    #[test]
    fn a_call_with_no_cap_but_the_window_takes_what_the_window_has_left() {
        let params = CallParams {
            max_tokens: Some(UNTIL_CONTEXT_FULL),
            ..CallParams::default()
        };
        let fit = fit_call(&params, 512, &LoadOptions::default(), vec![1, 2, 3]).expect("a call");
        assert_eq!(fit.budget, 509);
        assert!(fit.notes.is_empty(), "{:?}", fit.notes);
    }

    /// The prompt and the reply share the window at every window this model
    /// can be asked for, and not only at the small ones: what a call reads
    /// plus what it may produce is never above the window, whatever was asked
    /// for. A reply that fits is produced in full; a reply above what the
    /// window has left is cut to what is left, and says so.
    #[test]
    fn the_prompt_and_the_reply_share_the_window_at_every_window_of_this_model() {
        for ctx in [12_288usize, 32_768, 262_144, 1_048_576] {
            for asked in [UNTIL_CONTEXT_FULL, 1, 4096, ctx, ctx.saturating_mul(2)] {
                for prompt in [1usize, ctx / 2, ctx - 1, ctx, ctx + 1, ctx * 2] {
                    let ids: Vec<u32> = (0..prompt as u32).collect();
                    let fit = fit_call(
                        &CallParams {
                            max_tokens: Some(asked),
                            ..CallParams::default()
                        },
                        ctx,
                        &LoadOptions::default(),
                        ids,
                    )
                    .expect("a prompt of at least one token is a call");
                    assert_eq!(fit.resolved.ctx, ctx, "the window of the session is kept");
                    let left = fit.resolved.ctx - fit.ids.len();
                    assert!(
                        fit.ids.len() + fit.budget <= fit.resolved.ctx,
                        "a prompt of {} and a reply of {} are above the window of {}: asked for a \
                         reply of {asked} at a window of {ctx} with a prompt of {prompt}",
                        fit.ids.len(),
                        fit.budget,
                        fit.resolved.ctx
                    );
                    if asked == UNTIL_CONTEXT_FULL {
                        assert_eq!(
                            fit.budget, left,
                            "an uncapped reply is what the window holds"
                        );
                    } else if asked <= left {
                        assert_eq!(fit.budget, asked, "a reply that fits is produced in full");
                        assert!(
                            fit.notes.iter().all(|note| !note.contains("above the")),
                            "a reply that fits is not reported as cut: {:?}",
                            fit.notes
                        );
                    } else {
                        assert_eq!(
                            fit.budget, left,
                            "a reply above the window is cut to what is left"
                        );
                        assert!(
                            fit.notes.iter().any(|note| note.contains("above the")),
                            "a reply that was cut says so: {:?}",
                            fit.notes
                        );
                    }
                }
            }
        }
    }

    /// A prompt longer than the window is cut in the middle, so the start of
    /// the conversation and its last turn are both still there, and the note
    /// says how many tokens were dropped.
    #[test]
    fn a_prompt_longer_than_the_window_is_cut_in_the_middle_and_says_so() {
        let ids: Vec<u32> = (0..600).collect();
        let fit =
            fit_call(&CallParams::default(), 512, &LoadOptions::default(), ids).expect("a call");
        assert_eq!(fit.ids.len(), 511, "one token of the window is left");
        assert_eq!(fit.ids[0], 0, "the start of the prompt is kept");
        assert_eq!(fit.ids[510], 599, "the end of the prompt is kept");
        assert_eq!(fit.budget, 1);
        let note = fit.notes.join(" ");
        assert!(note.contains("600"), "{note}");
        assert!(note.contains("512"), "{note}");
    }

    /// A window of one token cannot hold a prompt and a reply. The call still
    /// runs: the last token of the prompt is read, and the notes say that the
    /// window has no room for a reply. A prompt cut to nothing would leave a
    /// call that samples from nothing.
    #[test]
    fn a_window_of_one_token_reads_the_last_token_of_the_prompt_and_has_no_room_for_a_reply() {
        let ids: Vec<u32> = (0..5).collect();
        let fit = fit_call(
            &CallParams {
                max_tokens: Some(UNTIL_CONTEXT_FULL),
                ..CallParams::default()
            },
            1,
            &LoadOptions::default(),
            ids,
        )
        .expect("a call of a window of one token runs");
        assert_eq!(fit.ids, vec![4], "the last token of the prompt is read");
        assert_eq!(fit.budget, 0, "the window has no room for a reply");
        let note = fit.notes.join(" ");
        assert!(note.contains("5"), "{note}");
        assert!(note.contains("no room"), "{note}");

        // A prompt of one token is the whole window: nothing is dropped, and
        // the note still says why the reply is empty.
        let fit = fit_call(
            &CallParams {
                max_tokens: Some(UNTIL_CONTEXT_FULL),
                ..CallParams::default()
            },
            1,
            &LoadOptions::default(),
            vec![7],
        )
        .expect("a call");
        assert_eq!(fit.ids, vec![7], "the prompt is not touched");
        assert_eq!(fit.budget, 0);
        assert!(
            fit.notes.iter().any(|note| note.contains("no room")),
            "{:?}",
            fit.notes
        );
    }

    /// A session is never built at a window of zero tokens, and this function
    /// is public: a caller that names one gets the smallest window that can
    /// hold a token, with a note. Nothing panics.
    #[test]
    fn a_window_of_zero_tokens_is_brought_to_one_token() {
        let fit = fit_call(
            &CallParams::default(),
            0,
            &LoadOptions::default(),
            vec![1, 2],
        )
        .expect("a call");
        assert_eq!(fit.resolved.ctx, 1);
        assert_eq!(fit.ids, vec![2], "the last token of the prompt is read");
        assert_eq!(fit.budget, 0);
        assert!(
            fit.notes.iter().any(|note| note.contains("0 tokens")),
            "{:?}",
            fit.notes
        );
    }

    /// A context a call names is brought into the window of its session: the
    /// engine was built at that window, so nothing else can run.
    #[test]
    fn a_context_a_call_names_is_brought_into_the_window_of_its_session() {
        let none = fit_call(
            &CallParams::default(),
            2048,
            &LoadOptions::default(),
            vec![1, 2],
        )
        .expect("a call");
        assert_eq!(none.resolved.ctx, 2048);
        assert!(none.notes.is_empty(), "{:?}", none.notes);

        let zero = fit_call(
            &CallParams {
                ctx: Some(0),
                ..CallParams::default()
            },
            2048,
            &LoadOptions::default(),
            vec![1, 2],
        )
        .expect("a call");
        assert_eq!(zero.resolved.ctx, 2048, "a window of zero is the session");
        assert!(!zero.notes.is_empty(), "{:?}", zero.notes);

        let above = fit_call(
            &CallParams {
                ctx: Some(99_999),
                ..CallParams::default()
            },
            2048,
            &LoadOptions::default(),
            vec![1, 2],
        )
        .expect("a call");
        assert_eq!(above.resolved.ctx, 2048);
        let note = above.notes.join(" ");
        assert!(note.contains("99999"), "{note}");
        assert!(note.contains("2048"), "{note}");

        let inside = fit_call(
            &CallParams {
                ctx: Some(64),
                max_tokens: Some(8),
                ..CallParams::default()
            },
            2048,
            &LoadOptions::default(),
            vec![1, 2],
        )
        .expect("a call");
        assert_eq!(
            inside.resolved.ctx, 64,
            "a window inside the session is kept"
        );
        assert!(inside.notes.is_empty(), "{:?}", inside.notes);
    }

    /// The sampling a call names is brought to values the sampler can take.
    #[test]
    fn sampling_a_call_names_that_cannot_be_sampled_is_brought_to_what_can() {
        let params = CallParams {
            temperature: Some(-1.0),
            top_p: Some(2.0),
            ..CallParams::default()
        };
        let fit = fit_call(&params, 512, &LoadOptions::default(), vec![1]).expect("a call");
        assert_eq!(fit.resolved.temperature, 0.0);
        assert_eq!(fit.resolved.top_p, 1.0);
        let note = fit.notes.join(" ");
        assert!(note.contains("temperature"), "{note}");
        assert!(note.contains("top-p"), "{note}");
    }

    /// A prompt that produced no token is not a value: there is nothing to
    /// run, and the call says so instead of answering with nothing.
    #[test]
    fn a_prompt_that_produced_no_token_is_not_a_call() {
        assert!(fit_call(
            &CallParams::default(),
            512,
            &LoadOptions::default(),
            Vec::new()
        )
        .is_none());
    }

    #[test]
    fn only_a_worker_that_is_inside_its_load_is_left_to_end_on_its_own() {
        let mut report = SessionReport::new(TraceId(1), "a-model");
        // A session that was never loaded: the worker is still inside a load
        // that cannot be interrupted, so closing it must not wait for it.
        assert!(!waits_for_the_worker(&report));

        report.ready = true;
        assert!(
            waits_for_the_worker(&report),
            "a worker that is ready is at rest and can be stopped at once"
        );

        let mut failed = SessionReport::new(TraceId(2), "another-model");
        failed.failure = Some("the load was refused".to_string());
        assert!(
            waits_for_the_worker(&failed),
            "a worker whose load was refused has already ended"
        );
    }
}
