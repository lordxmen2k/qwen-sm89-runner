/// A trace identifier. Allocated by the registry, never reused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TraceId(pub u64);

/// The severity of an event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    Debug,
    Info,
    Warn,
    Error,
}

/// Where a model reference was resolved from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SourceKind {
    LocalPath,
    HuggingFaceFile,
    HuggingFaceRepositoryListing,
    Url,
}

/// One candidate configuration considered by the tuner.
#[derive(Debug, Clone, PartialEq)]
pub struct TuneCandidate {
    pub name: String,
    pub tokens_per_second: Option<f64>,
    pub fits: bool,
    pub chosen: bool,
}

/// What one call measured.
///
/// The prefill and the decode are timed apart: the prompt is read once and the
/// tokens are produced one by one, and the two phases do not cost the same.
/// A rate that was not measured is `None`, never a guess and never a zero
/// pretending to be a measurement.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CallTimings {
    /// The tokens of the prompt.
    pub prompt_tokens: u32,
    /// The milliseconds the prefill took.
    pub prefill_ms: f64,
    /// The rate of the prefill, when it was measured.
    pub prefill_tokens_per_second: Option<f64>,
    /// The tokens the call produced.
    pub decode_tokens: u32,
    /// The milliseconds the decode took.
    pub decode_ms: f64,
    /// The rate of the decode, when it was measured.
    pub decode_tokens_per_second: Option<f64>,
    /// The milliseconds the whole call took.
    pub total_ms: f64,
}

/// One event in a trace.
#[derive(Debug, Clone, PartialEq)]
pub struct Event {
    pub seq: u64,
    pub at: std::time::SystemTime,
    pub level: Level,
    pub kind: EventKind,
}

/// Everything that can happen inside a trace.
#[derive(Debug, Clone, PartialEq)]
pub enum EventKind {
    TraceStarted { model_ref: String },
    ResolveStarted { model_ref: String },
    ResolveChosen { source: SourceKind, file: String, how: String },
    ResolveRefused { reason: String },
    DownloadStarted { url: String, total_bytes: Option<u64> },
    DownloadProgress { received_bytes: u64, total_bytes: Option<u64> },
    DownloadFinished { path: String, bytes: u64, digest_checked: bool },
    OpenStarted { path: String },
    OpenFinished { arch: String, layers: u32, quantisation: String, bytes: u64 },
    PlanComputed { total_bytes: u64, fits: bool, max_ctx: Option<usize> },
    ProbeFinished { summary: String },
    TuneSelected { candidates: Vec<TuneCandidate>, chosen: String, reason: String },
    BackendChosen { backend: String },
    EngineReady { ctx: usize, device_bytes: u64 },
    CallStarted { call_id: u64, prompt: String, params: String },
    Token { call_id: u64, index: u32, token_id: u32, text: String },
    /// A call ends.
    ///
    /// The rate is `None` when it was not measured: a call that produced no
    /// token, or that took no time at all, has no rate, and the product never
    /// reports a zero that pretends to be a measurement.
    CallFinished {
        call_id: u64,
        tokens: u32,
        elapsed_ms: u64,
        tokens_per_second: Option<f64>,
    },
    CallTimed { call_id: u64, timings: CallTimings },
    CallFailed { call_id: u64, reason: String },
    Note { text: String },
}
