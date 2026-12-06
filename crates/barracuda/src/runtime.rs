//! The runtime: one worker thread per session, the trace wiring and the calls.
//!
//! The interface thread never touches the model, the engine or the backend.
//! It sends a command to the worker of a session and reads the trace; the
//! worker does the work and reports every step of it as an event.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::Instant;

use engine::{sample_greedy, sample_top_k_top_p, Engine, EngineError, Rng};
use gguf::GgufModel;
use kernels::{Backend, CpuRefBackend, CudaBackend};
use model::{plan, validate, ArchConfig, LayerMap};
use quant::GgmlType;
use qwen_sm89_runner::model_ref::NullSink;
use thiserror::Error;
use tokenizer::Tokenizer;
use trace::{EventKind, TraceHandle, TraceId, TraceRegistry, TuneCandidate};

use crate::download::{self, DestinationPolicy};
use crate::hardware::Hardware;
use crate::tuning::{self, BackendChoice};

/// The prompt the calibration decodes. It is fixed, so every measurement is
/// taken on the same work.
const CALIBRATION_PROMPT: &str = "Hello, world.";

/// The parameters of one call.
#[derive(Debug, Clone, PartialEq)]
pub struct CallParams {
    /// The context of the call. The context of the configuration is used when
    /// this is `None`.
    pub ctx: Option<usize>,
    /// The temperature. Zero means greedy.
    pub temperature: f32,
    /// The top-k of the sampler. Zero leaves the whole distribution.
    pub top_k: u32,
    /// The top-p of the sampler.
    pub top_p: f32,
    /// How many tokens the call may produce.
    pub max_tokens: usize,
    /// The seed of the sampler. A seed is drawn when this is `None`.
    pub seed: Option<u64>,
}

impl Default for CallParams {
    /// Greedy, 64 tokens, and the context of the configuration.
    fn default() -> Self {
        CallParams {
            ctx: None,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            max_tokens: 64,
            seed: None,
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
    /// The call cannot be made.
    #[error("{0}")]
    Invalid(String),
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

/// The session is free.
const IDLE: u8 = 0;
/// The session has a call in it.
const BUSY: u8 = 1;

/// The runtime. It owns the registry of traces and the workers.
pub struct Runtime {
    registry: TraceRegistry,
    policy: BackendPolicy,
    sessions: Mutex<HashMap<TraceId, Session>>,
}

/// What the interface holds of a session.
struct Session {
    sender: Sender<Command>,
    state: Arc<AtomicU8>,
    thread: Option<JoinHandle<()>>,
}

/// What the interface asks a worker to do.
enum Command {
    Call { prompt: String, params: CallParams },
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
        Runtime {
            registry: TraceRegistry::new(),
            policy,
            sessions: Mutex::new(HashMap::new()),
        }
    }

    /// The registry every trace of this runtime lives in.
    pub fn registry(&self) -> &TraceRegistry {
        &self.registry
    }

    /// Starts a session for a model reference and returns its trace.
    ///
    /// The worker does the whole load; the caller does not wait for it.
    pub fn load(&self, spec: &str) -> TraceHandle {
        let handle = self.registry.start_trace(spec);
        let (sender, receiver) = channel::<Command>();
        let state = Arc::new(AtomicU8::new(IDLE));
        let worker = Worker {
            handle: handle.clone(),
            receiver,
            state: Arc::clone(&state),
            policy: self.policy,
            spec: spec.to_string(),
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
                        thread: Some(thread),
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
        if session
            .sender
            .send(Command::Call {
                prompt: prompt.to_string(),
                params,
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
    policy: BackendPolicy,
    spec: String,
}

/// The session a worker keeps alive between the calls.
struct Loaded {
    tok: Tokenizer,
    engine: AnyEngine,
    ctx: usize,
}

/// Why a load failed, and whether the trace already carries the reason.
enum LoadFailure {
    /// The reason is not in the trace yet.
    Unreported(String),
    /// The trace already carries the reason.
    Reported,
}

/// The result of one call.
struct CallResult {
    tokens: u32,
    elapsed_ms: u64,
    tokens_per_second: f64,
}

impl Worker {
    /// Loads the model and then serves the commands of the interface.
    fn run(mut self) {
        let mut loaded = match self.load() {
            Ok(loaded) => loaded,
            Err(LoadFailure::Unreported(reason)) => {
                self.handle.emit(EventKind::ResolveRefused { reason });
                return;
            }
            Err(LoadFailure::Reported) => return,
        };

        let mut call_id = 0u64;
        while let Ok(command) = self.receiver.recv() {
            match command {
                Command::Call { prompt, params } => {
                    call_id += 1;
                    self.call(&mut loaded, call_id, &prompt, &params);
                    self.state.store(IDLE, Ordering::SeqCst);
                }
                Command::Shutdown => break,
            }
        }
        self.state.store(IDLE, Ordering::SeqCst);
    }

    /// The whole load, one event per step.
    fn load(&mut self) -> Result<Loaded, LoadFailure> {
        let spec = self.spec.clone();
        self.handle
            .emit(EventKind::ResolveStarted { model_ref: spec.clone() });

        let resolution =
            download::describe(&spec).map_err(|e| LoadFailure::Unreported(e.to_string()))?;
        self.handle.emit(EventKind::ResolveChosen {
            source: resolution.source,
            file: resolution.file,
            how: resolution.how,
        });

        // The model is acquired here: a file that is on the machine is used as
        // it is, and anything else is downloaded, with its progress in the
        // trace.
        let policy = DestinationPolicy::default();
        let acquired = match download::acquire(&spec, &policy, &mut NullSink, &self.handle) {
            Ok(acquired) => acquired,
            // The acquisition already reported the reason in the trace.
            Err(_) => return Err(LoadFailure::Reported),
        };
        let path = acquired.path;

        self.handle.emit(EventKind::OpenStarted {
            path: path.to_string_lossy().into_owned(),
        });
        let bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        let model = GgufModel::open(&path)
            .map_err(|e| LoadFailure::Unreported(format!("cannot open {}: {e}", path.display())))?;
        let cfg = ArchConfig::from_metadata(model.metadata(), &model)
            .map_err(|e| LoadFailure::Unreported(e.to_string()))?;
        let map = validate(&model, &cfg).map_err(|e| LoadFailure::Unreported(e.to_string()))?;
        let tok = Tokenizer::from_metadata(model.metadata())
            .map_err(|e| LoadFailure::Unreported(e.to_string()))?;
        let quantisation = dominant_quantisation(&model);
        self.handle.emit(EventKind::OpenFinished {
            arch: cfg.arch.clone(),
            layers: cfg.block_count as u32,
            quantisation,
            bytes,
        });

        // The plan needs the free memory, so the probe runs before it. The
        // probe is reported after the plan, in the order of the plan.
        let hardware = Hardware::probe();
        let available = available_memory(&hardware);
        let memory = plan(&model, &cfg, tuning::ATTENTION_POSITION_CAP, available)
            .map_err(|e| LoadFailure::Unreported(e.to_string()))?;
        self.handle.emit(EventKind::PlanComputed {
            total_bytes: memory.total_bytes as u64,
            fits: memory.fits,
            max_ctx: memory.max_ctx_that_fits,
        });
        self.handle.emit(EventKind::ProbeFinished {
            summary: hardware.summary(),
        });

        // The candidates, the calibration of each of them and the choice.
        let mut list = tuning::candidates(&hardware, &|ctx| {
            plan(&model, &cfg, ctx, available).ok()
        });
        list.retain(|candidate| self.policy.allows(candidate.backend));
        self.handle.emit(EventKind::Note {
            text: format!("calibrating {} candidates", list.len()),
        });
        for candidate in list.iter_mut() {
            // Every candidate is announced before it is measured, so the trace
            // shows the progress of a calibration that takes minutes instead of
            // going silent.
            self.handle.emit(EventKind::Note {
                text: format!(
                    "measuring {} (context {})",
                    candidate.name, candidate.ctx
                ),
            });
            let started = Instant::now();
            candidate.measured_tps = measure(
                candidate.backend,
                &model,
                &cfg,
                &map,
                &tok,
                candidate.ctx,
            );
            let took = started.elapsed().as_secs_f64();
            self.handle.emit(EventKind::Note {
                text: match candidate.measured_tps {
                    Some(tps) => format!(
                        "measured {}: {tps:.2} tok/s over {} calibration tokens in {took:.1} s",
                        candidate.name,
                        tuning::CALIBRATION_TOKENS
                    ),
                    None => format!(
                        "{} could not be built or measured ({took:.1} s)",
                        candidate.name
                    ),
                },
            });
            if candidate.measured_tps.is_none() {
                // A configuration that cannot be built cannot be chosen.
                candidate.fits = false;
            }
        }
        let configuration = tuning::choose(&list).map_err(|e| LoadFailure::Unreported(e.to_string()))?;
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
            reason: configuration.reason.clone(),
        });
        self.handle.emit(EventKind::BackendChosen {
            backend: configuration.backend.as_str().to_string(),
        });

        let engine = build_engine(
            configuration.backend,
            &model,
            &cfg,
            &map,
            configuration.ctx,
        )
        .map_err(LoadFailure::Unreported)?;
        let device_bytes = engine.device_bytes();
        self.handle.emit(EventKind::EngineReady {
            ctx: configuration.ctx,
            device_bytes: device_bytes as u64,
        });

        Ok(Loaded {
            tok,
            engine,
            ctx: configuration.ctx,
        })
    }

    /// One call: the started event, a token per token, and the finish.
    fn call(&mut self, loaded: &mut Loaded, call_id: u64, prompt: &str, params: &CallParams) {
        self.handle.emit(EventKind::CallStarted {
            call_id,
            prompt: prompt.to_string(),
            params: describe(params),
        });
        match self.run_call(loaded, call_id, prompt, params) {
            Ok(result) => {
                self.handle.emit(EventKind::CallFinished {
                    call_id,
                    tokens: result.tokens,
                    elapsed_ms: result.elapsed_ms,
                    tokens_per_second: result.tokens_per_second,
                });
            }
            Err(reason) => {
                self.handle.emit(EventKind::CallFailed { call_id, reason });
            }
        }
    }

    /// The call itself.
    fn run_call(
        &mut self,
        loaded: &mut Loaded,
        call_id: u64,
        prompt: &str,
        params: &CallParams,
    ) -> Result<CallResult, String> {
        let ctx = params.ctx.unwrap_or(loaded.ctx);
        if ctx == 0 {
            return Err("the context length must be at least 1".to_string());
        }
        let ids = loaded.tok.encode(prompt).map_err(|e| e.to_string())?;
        if ids.is_empty() {
            return Err("the prompt produced no tokens".to_string());
        }
        if ids.len() >= ctx {
            return Err(format!(
                "the prompt is {} tokens but the context is {ctx}; raise the context",
                ids.len()
            ));
        }
        let budget = params.max_tokens.min(ctx - ids.len());

        let mut logits = Vec::new();
        for (pos, id) in ids.iter().enumerate() {
            logits = loaded.engine.forward(*id, pos).map_err(|e| e.to_string())?;
        }

        let mut rng = Rng::new(params.seed.unwrap_or_else(draw_seed));
        let eos = loaded.tok.eos();
        let mut generated: Vec<u32> = Vec::with_capacity(budget);
        let mut printed = 0usize;
        let mut pos = ids.len();
        let start = Instant::now();

        while generated.len() < budget {
            let next = if params.temperature <= 0.0 {
                sample_greedy(&logits)
            } else {
                sample_top_k_top_p(
                    &logits,
                    params.top_k as usize,
                    params.top_p,
                    params.temperature,
                    &mut rng,
                )
            };
            if Some(next) == eos {
                break;
            }
            generated.push(next);
            let text = token_text(&loaded.tok, &generated, &mut printed);
            self.handle.emit(EventKind::Token {
                call_id,
                index: (generated.len() - 1) as u32,
                token_id: next,
                text,
            });
            if generated.len() >= budget || pos + 1 >= ctx {
                break;
            }
            logits = loaded.engine.forward(next, pos).map_err(|e| e.to_string())?;
            pos += 1;
        }

        let elapsed = start.elapsed();
        let seconds = elapsed.as_secs_f64();
        Ok(CallResult {
            tokens: generated.len() as u32,
            elapsed_ms: elapsed.as_millis() as u64,
            tokens_per_second: if seconds > 0.0 {
                generated.len() as f64 / seconds
            } else {
                0.0
            },
        })
    }
}

/// The engine of a session, whichever backend it runs on.
enum AnyEngine {
    Cpu(Engine<CpuRefBackend>),
    Cuda(Engine<CudaBackend>),
}

impl AnyEngine {
    /// One forward pass.
    fn forward(&mut self, token: u32, pos: usize) -> Result<Vec<f32>, EngineError> {
        match self {
            AnyEngine::Cpu(engine) => engine.forward(token, pos),
            AnyEngine::Cuda(engine) => engine.forward(token, pos),
        }
    }

    /// The device bytes this engine holds.
    fn device_bytes(&self) -> usize {
        match self {
            AnyEngine::Cpu(engine) => engine.backend().device_bytes(),
            AnyEngine::Cuda(engine) => engine.backend().device_bytes(),
        }
    }
}

/// Builds the engine of a candidate.
fn build_engine(
    backend: BackendChoice,
    model: &GgufModel,
    cfg: &ArchConfig,
    map: &LayerMap,
    ctx: usize,
) -> Result<AnyEngine, String> {
    match backend {
        BackendChoice::CpuRef => Ok(AnyEngine::Cpu(
            Engine::new(CpuRefBackend::new(), model, cfg, map, ctx).map_err(|e| e.to_string())?,
        )),
        BackendChoice::Cuda => {
            let cuda = CudaBackend::new().map_err(|e| format!("cannot open the card: {e}"))?;
            Ok(AnyEngine::Cuda(
                Engine::new(cuda, model, cfg, map, ctx).map_err(|e| e.to_string())?,
            ))
        }
    }
}

/// The measured decode rate of a candidate, in tokens per second.
///
/// A candidate that cannot be built has no measurement.
fn measure(
    backend: BackendChoice,
    model: &GgufModel,
    cfg: &ArchConfig,
    map: &LayerMap,
    tok: &Tokenizer,
    ctx: usize,
) -> Option<f64> {
    let mut engine = build_engine(backend, model, cfg, map, ctx).ok()?;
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

/// The memory the planner is given.
///
/// The card is used when there is one; the host memory is used when there is
/// not.
fn available_memory(hardware: &Hardware) -> usize {
    match hardware.gpus.first().and_then(|gpu| gpu.free_vram_bytes) {
        Some(vram) => vram as usize,
        None => hardware.host.free_ram_bytes.unwrap_or(0) as usize,
    }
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
        Ok(GgmlType::Q4K) => "q4_k".to_string(),
        Ok(GgmlType::Q6K) => "q6_k".to_string(),
        Ok(GgmlType::Iq4Xs) => "iq4_xs".to_string(),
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
fn describe(params: &CallParams) -> String {
    let sampling = if params.temperature <= 0.0 {
        "greedy".to_string()
    } else {
        format!(
            "temperature {}, top k {}, top p {}",
            params.temperature, params.top_k, params.top_p
        )
    };
    format!(
        "ctx {}, {sampling}, {} tokens, seed {}",
        params
            .ctx
            .map(|ctx| ctx.to_string())
            .unwrap_or_else(|| "from the configuration".to_string()),
        params.max_tokens,
        params
            .seed
            .map(|seed| seed.to_string())
            .unwrap_or_else(|| "drawn".to_string()),
    )
}

/// A seed for a call that did not ask for one.
fn draw_seed() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|since| since.as_nanos() as u64)
        .unwrap_or(0)
}
