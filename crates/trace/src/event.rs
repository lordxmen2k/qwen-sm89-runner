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

/// Why a call stopped producing tokens.
///
/// The product reports it as the OpenAI API names it: a reader that is told
/// `stop` believes the reply is whole, and a reply that was cut off by the
/// number of tokens it was allowed — or by the end of the context — must say
/// so. It lives here because a trace that cannot say why a call ended cannot
/// be read back honestly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// The model produced the token that ends a reply.
    EndOfText,
    /// The call reached the number of tokens it was allowed to produce, or
    /// the end of the context.
    Length,
    /// The user stopped the call.
    Stopped,
}

impl StopReason {
    /// The reason as the OpenAI API names it.
    ///
    /// A reply the user stopped has no name in that API, and it is not called
    /// `stop`: a reader that is told `stop` believes the reply is whole.
    pub fn as_str(self) -> &'static str {
        match self {
            StopReason::EndOfText => "stop",
            StopReason::Length => "length",
            StopReason::Stopped => "cancelled",
        }
    }

    /// The reason a name stands for, when the name is one the product knows.
    ///
    /// A name the product does not know — the OpenAI API has more than two —
    /// is not read as one of the two: it stays unknown.
    pub fn parse(name: &str) -> Option<StopReason> {
        match name {
            "stop" => Some(StopReason::EndOfText),
            "length" => Some(StopReason::Length),
            "cancelled" => Some(StopReason::Stopped),
            _ => None,
        }
    }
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
    /// The model the trace was asked for is on this machine, and the trace
    /// stops there: no model was opened.
    ///
    /// `transferred` tells a transfer that was made from a file that was
    /// already here, so a reader of a trace never sees a download that did not
    /// happen.
    AcquisitionFinished {
        path: String,
        bytes: u64,
        transferred: bool,
        digest_checked: bool,
    },
    OpenStarted { path: String },
    /// What the detector found in the model file.
    ///
    /// The detection is part of the durable record: a reader of a trace must be
    /// able to see what kind of model was loaded — or refused — without the
    /// model file. A field the detector could not read is `None`, never a
    /// value that was invented.
    ModelDetected {
        /// The `general.architecture` value, when the metadata carries one.
        architecture: Option<String>,
        /// The kind of model, in the words the detector uses.
        ///
        /// The field is not called `kind`: the tag of the event already owns
        /// that name in the JSON Lines export, and a line with two `kind` keys
        /// is not a line a reader can read back.
        model_kind: String,
        /// Whether this build can run it.
        can_run: bool,
        /// Why this build cannot run it, when it cannot.
        reason: Option<String>,
    },
    /// The model file was read far enough to know what it is, and this build
    /// refuses to run it.
    ///
    /// The refusal comes before any weight is planned, calibrated or moved onto
    /// a device, and the reason says what the model is and what this build
    /// runs.
    OpenRefused { reason: String },
    OpenFinished { arch: String, layers: u32, quantisation: String, bytes: u64 },
    PlanComputed { total_bytes: u64, fits: bool, max_ctx: Option<usize> },
    ProbeFinished { summary: String },
    TuneSelected { candidates: Vec<TuneCandidate>, chosen: String, reason: String },
    BackendChosen { backend: String },
    EngineReady { ctx: usize, device_bytes: u64 },
    CallStarted { call_id: u64, prompt: String, params: String },
    /// The prompt of a call was tokenized, and this is how many tokens it is.
    ///
    /// It comes after the call started and before the first token: the count
    /// is not known until the prompt has been tokenized, so it cannot be part
    /// of the event that says the call started. A reader that watches a call
    /// while it runs — the window, or anything else that reads the trace —
    /// has the number from the first moment it exists, and not only when the
    /// call is over.
    CallPrompted { call_id: u64, prompt_tokens: u32 },
    Token { call_id: u64, index: u32, token_id: u32, text: String },
    /// A call ends.
    ///
    /// The rate is `None` when it was not measured: a call that produced no
    /// token, or that took no time at all, has no rate, and the product never
    /// reports a zero that pretends to be a measurement.
    ///
    /// `stop` says why the call ended, so a reply that was cut off is never
    /// read as a whole one.
    CallFinished {
        call_id: u64,
        tokens: u32,
        elapsed_ms: u64,
        tokens_per_second: Option<f64>,
        stop: StopReason,
    },
    CallTimed { call_id: u64, timings: CallTimings },
    CallFailed { call_id: u64, reason: String },
    /// The model of the trace was unloaded: what the session held left memory
    /// and the session ended, while the trace itself stays.
    ///
    /// A field that was never known is `None`: a session that was unloaded
    /// while it was still loading never opened a file and never held bytes on
    /// a device, and the product does not invent either.
    SessionUnloaded {
        path: Option<String>,
        device_bytes: Option<u64>,
    },
    Note { text: String },
}
