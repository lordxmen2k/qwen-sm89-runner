//! The endpoint of the product: an OpenAI-compatible HTTP server.
//!
//! The endpoint serves the session that is ready. It never touches the model,
//! the engine or the card: every answer comes from the runtime, which owns
//! the sessions, and every token reaches the client as it is produced.
//!
//! There is no tuning flag and no option: the endpoint uses the configuration
//! the tuner of the product chose. The only thing an operator can say is
//! where the endpoint listens, and that is an environment variable:
//!
//! - `BARRACUDA_PORT` names the port to bind. It is bound exactly: a port
//!   that is taken is an error, never a silent fall back to another port.
//! - `BARRACUDA_BIND` names the address to bind. Without it the endpoint
//!   listens on the loopback address only.
//!
//! Without `BARRACUDA_PORT` the operating system chooses a free port, so a
//! machine whose usual ports are taken still gets an endpoint. The port the
//! endpoint really bound is in the window, in the file of the product and in
//! the first line the `serve` mode prints.

pub mod http;
pub mod openai;

use std::io::{BufReader, ErrorKind, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use qwen_sm89_runner::json::JsonValue;
use thiserror::Error;

use crate::chat::{self, Timings};
use crate::persist;
use crate::runtime::{CallEvent, CallParams, Runtime, RuntimeError};

/// The address the endpoint binds when nothing says otherwise.
pub const DEFAULT_BIND: &str = "127.0.0.1";

/// The environment variable that names the port to bind.
pub const PORT_VARIABLE: &str = "BARRACUDA_PORT";

/// The environment variable that names the address to bind.
pub const BIND_VARIABLE: &str = "BARRACUDA_BIND";

/// How long a connection may take to send its request.
///
/// A connection that opens and never speaks must not hold a thread of the
/// endpoint for ever.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

/// How long one write to a connection may block.
const WRITE_TIMEOUT: Duration = Duration::from_secs(120);

/// The paths the endpoint serves.
pub const PATHS: [&str; 6] = [    "/health",
    "/v1/models",
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/stats",
    "/stats",
];

/// The paths the endpoint serves, with what they do.
///
/// The window shows them, so that an operator knows what the endpoint is
/// for without reading the source.
pub const ENDPOINTS: [(&str, &str); 6] = [
    ("/health", "is the endpoint alive, and is a model loaded?"),
    ("/v1/models", "the model the endpoint serves"),
    (
        "/v1/chat/completions",
        "a chat completion, as the OpenAI API names it",
    ),
    ("/v1/completions", "a completion of a prompt, as the OpenAI API names it"),
    ("/v1/stats", "the measurements of the model that is running"),
    ("/stats", "the measurements of the model that is running"),
];

/// Why the endpoint could not start.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ServerError {
    /// The address could not be bound.
    #[error("cannot bind {address}: {reason}")]
    Bind { address: String, reason: String },

    /// The environment says something the endpoint cannot use.
    #[error("{0}")]
    Configuration(String),

    /// The file of the endpoint could not be written.
    #[error("cannot write {path}: {reason}")]
    File { path: String, reason: String },
}

/// Where the endpoint listens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Endpoint {
    /// The address to bind.
    pub bind: String,
    /// The port to bind. `None` is a free port the operating system chooses.
    pub port: Option<u16>,
}

impl Default for Endpoint {
    /// The endpoint of the environment.
    ///
    /// The environment is read here, so the default of the type is the
    /// configuration of the machine the product runs on.
    fn default() -> Endpoint {
        Endpoint::from_env().unwrap_or(Endpoint {
            bind: DEFAULT_BIND.to_string(),
            port: None,
        })
    }
}

impl Endpoint {
    /// The configuration of the environment.
    ///
    /// A port that is named but is not a port is a refusal, and a port that is
    /// named is bound exactly.
    pub fn from_env() -> Result<Endpoint, ServerError> {
        let bind = match std::env::var(BIND_VARIABLE) {
            Ok(value) if !value.trim().is_empty() => value.trim().to_string(),
            _ => DEFAULT_BIND.to_string(),
        };
        let port = match std::env::var(PORT_VARIABLE) {
            Ok(value) if !value.trim().is_empty() => {
                let value = value.trim().to_string();
                let port = value.parse::<u16>().map_err(|_| {
                    ServerError::Configuration(format!(
                        "{PORT_VARIABLE} is {value:?}, which is not a port number"
                    ))
                })?;
                if port == 0 {
                    return Err(ServerError::Configuration(format!(
                        "{PORT_VARIABLE} must not be 0"
                    )));
                }
                Some(port)
            }
            _ => None,
        };
        Ok(Endpoint { bind, port })
    }

    /// The endpoint a text names, when it names one.
    ///
    /// `127.0.0.1:8080` is an address and a port, `[::1]:8080` is an IPv6
    /// address and a port, and `8080` alone is a port on the loopback address.
    /// A port of 0 is refused: it is a port the operating system chooses, and
    /// an endpoint that changes on every run is what this setting exists to
    /// stop.
    pub fn parse(text: &str) -> Result<Endpoint, ServerError> {
        let text = text.trim();
        if text.is_empty() {
            return Err(ServerError::Configuration(
                "the endpoint is empty: write an address and a port, such as 127.0.0.1:8080"
                    .to_string(),
            ));
        }

        // A text that is only digits is a port on the loopback address.
        if text.bytes().all(|byte| byte.is_ascii_digit()) {
            return Ok(Endpoint {
                bind: DEFAULT_BIND.to_string(),
                port: Some(port_of(text)?),
            });
        }

        // An IPv6 address is written in brackets, so that the port after it
        // can be told from the colons of the address.
        let (bind, port) = if let Some(rest) = text.strip_prefix('[') {
            let (bind, rest) = rest.split_once(']').ok_or_else(|| {
                ServerError::Configuration(format!(
                    "{text:?} is not an endpoint: an IPv6 address is written in brackets, \
                     as [::1]:8080"
                ))
            })?;
            let port = rest.strip_prefix(':').ok_or_else(|| {
                ServerError::Configuration(format!("{text:?} names no port after the address"))
            })?;
            (bind, port)
        } else {
            text.rsplit_once(':').ok_or_else(|| {
                ServerError::Configuration(format!(
                    "{text:?} names no port: write an address and a port, such as 127.0.0.1:8080"
                ))
            })?
        };

        let address: IpAddr = bind.trim().parse().map_err(|_| {
            ServerError::Configuration(format!("{bind:?} is not an address the endpoint can bind"))
        })?;
        Ok(Endpoint {
            bind: address.to_string(),
            port: Some(port_of(port.trim())?),
        })
    }

    /// The endpoint as it is typed: the address and the port it binds.
    pub fn text(&self) -> String {
        let bind = if self.bind.contains(':') && !self.bind.starts_with('[') {
            format!("[{}]", self.bind)
        } else {
            self.bind.clone()
        };
        match self.port {
            Some(port) => format!("{bind}:{port}"),
            None => bind,
        }
    }
}

/// The port a text names, when it names one that can be bound.
fn port_of(text: &str) -> Result<u16, ServerError> {
    let port: u16 = text.parse().map_err(|_| {
        ServerError::Configuration(format!(
            "{text:?} is not a port number: a port is a whole number from 1 to 65535"
        ))
    })?;
    if port == 0 {
        return Err(ServerError::Configuration(
            "the port 0 is refused: it is a port the operating system chooses, and the \
             endpoint would change on every run"
                .to_string(),
        ));
    }
    Ok(port)
}

/// The endpoint the product listens on.
///
/// The endpoint the settings keep wins: it is what the user chose, and an
/// endpoint that changes on every run is what it exists to stop. Without it
/// the environment is read, and without that the operating system chooses a
/// free port.
pub fn endpoint_of(saved: Option<&str>) -> Result<Endpoint, ServerError> {
    match saved.map(str::trim) {
        Some(text) if !text.is_empty() => Endpoint::parse(text),
        _ => Endpoint::from_env(),
    }
}

/// The endpoint of the product.
///
/// It runs on a thread of its own, so the window never waits for it, and it
/// holds the runtime it serves.
pub struct Server {
    /// The address the endpoint was asked to bind.
    bind: String,
    /// The address the endpoint really bound.
    local: SocketAddr,
    /// The runtime the endpoint serves.
    runtime: Arc<Runtime>,
    /// The file the base URL is written to.
    file: Option<PathBuf>,
    /// The address a stale endpoint file named, which this endpoint removed.
    stale_removed: Option<String>,
    /// Whether the endpoint is still running.
    running: Arc<AtomicBool>,
    /// The thread the endpoint runs on.
    thread: Option<JoinHandle<()>>,
}

impl Server {
    /// Starts the endpoint, and writes its base URL to the file of the
    /// product.
    pub fn start(runtime: Arc<Runtime>, endpoint: Endpoint) -> Result<Server, ServerError> {
        Server::start_at(runtime, endpoint, persist::default_endpoint_file())
    }

    /// Starts the endpoint, and writes its base URL to the given file.
    pub fn start_at(
        runtime: Arc<Runtime>,
        endpoint: Endpoint,
        file: PathBuf,
    ) -> Result<Server, ServerError> {
        // A process that was killed cannot remove the file it wrote, so a file
        // that names an address nothing serves is swept away before anything
        // else: a start that fails must not leave that address behind either.
        let stale_removed = persist::remove_stale_endpoint_file(&file);
        let address = format!("{}:{}", endpoint.bind, endpoint.port.unwrap_or(0));
        let listener = TcpListener::bind(&address).map_err(|e| ServerError::Bind {
            address: address.clone(),
            reason: e.to_string(),
        })?;
        let local = listener.local_addr().map_err(|e| ServerError::Bind {
            address: address.clone(),
            reason: e.to_string(),
        })?;
        let base_url = base_url(&endpoint.bind, local.port());
        persist::write_endpoint_file(&file, &base_url).map_err(|e| ServerError::File {
            path: file.to_string_lossy().into_owned(),
            reason: e.message.clone(),
        })?;

        let running = Arc::new(AtomicBool::new(true));
        let counter = Arc::new(AtomicU64::new(0));
        let thread = {
            let runtime = Arc::clone(&runtime);
            let running = Arc::clone(&running);
            let counter = Arc::clone(&counter);
            std::thread::Builder::new()
                .name("barracuda-http".to_string())
                .spawn(move || accept_loop(runtime, counter, listener, running))
        };
        let thread = match thread {
            Ok(thread) => thread,
            Err(e) => {
                // The file names a port nothing serves, so it is not left
                // behind for a script to find.
                let _ = std::fs::remove_file(&file);
                return Err(ServerError::Bind {
                    address,
                    reason: format!("cannot start the thread of the endpoint: {e}"),
                });
            }
        };

        Ok(Server {
            bind: endpoint.bind,
            local,
            runtime,
            file: Some(file),
            stale_removed,
            running,
            thread: Some(thread),
        })
    }

    /// The address an endpoint file named that nothing served, which this
    /// endpoint removed when it started.
    ///
    /// It is `None` when there was no such file, when the file named an
    /// endpoint that answers, or when the file held nothing this build could
    /// read as an address.
    pub fn stale_endpoint_removed(&self) -> Option<&str> {
        self.stale_removed.as_deref()
    }

    /// The address the endpoint really bound.
    pub fn local_addr(&self) -> SocketAddr {
        self.local
    }

    /// The origin of the endpoint, as the listener bound it.
    ///
    /// It is never a hard-coded string: it is the address the socket holds.
    pub fn origin(&self) -> String {
        origin(&self.bind, self.local.port())
    }

    /// The base URL of the API, as the listener bound it.
    pub fn base_url(&self) -> String {
        base_url(&self.bind, self.local.port())
    }

    /// The base URL a client on this machine uses to reach the endpoint.
    ///
    /// It is the address the listener really bound, with an address that means
    /// "every address" replaced by the loopback address of the same family:
    /// the client of the window runs on this machine, and "every address" is
    /// not an address a client can connect to.
    pub fn client_base_url(&self) -> String {
        format!("{}/v1", client_origin(self.local))
    }

    /// The URL of a path of the endpoint.
    pub fn url_of(&self, path: &str) -> String {
        format!("{}{}", self.origin(), path)
    }

    /// The runtime the endpoint serves.
    pub fn runtime(&self) -> &Arc<Runtime> {
        &self.runtime
    }

    /// The file the base URL of this endpoint is written to, when it writes
    /// one. An endpoint that replaces another keeps the file of the endpoint
    /// it replaces, so a client that reads that file keeps reading the right
    /// address.
    pub fn file(&self) -> Option<&Path> {
        self.file.as_deref()
    }

    /// Writes the base URL of this endpoint to its file again.
    ///
    /// An endpoint that replaces another writes its own file when it starts,
    /// and the one it replaces removes that file when it is dropped. The
    /// endpoint that is running writes it once more, so the file names the
    /// endpoint that serves and never the one that is gone.
    pub fn write_file(&self) -> Result<(), ServerError> {
        let Some(file) = &self.file else {
            return Ok(());
        };
        persist::write_endpoint_file(file, &self.base_url()).map_err(|e| ServerError::File {
            path: file.to_string_lossy().into_owned(),
            reason: e.message.clone(),
        })
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.running.store(false, Ordering::SeqCst);
        // The accept loop is waiting for a connection: one wakes it up.
        let _ = TcpStream::connect(self.local);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
        if let Some(file) = &self.file {
            let _ = std::fs::remove_file(file);
        }
    }
}

/// The origin of an endpoint: the address and the port, without a path.
fn origin(bind: &str, port: u16) -> String {
    if bind.contains(':') && !bind.starts_with('[') {
        // An IPv6 address is written in brackets in a URL.
        return format!("http://[{bind}]:{port}");
    }
    format!("http://{bind}:{port}")
}

/// The base URL of an API: the origin and the path of the OpenAI API.
fn base_url(bind: &str, port: u16) -> String {
    format!("{}/v1", origin(bind, port))
}

/// The origin a client on this machine uses to reach an endpoint that bound
/// this address.
///
/// An address that means "every address" is not an address a client can
/// connect to, so the loopback address of the same family takes its place.
fn client_origin(local: SocketAddr) -> String {
    let ip = if local.ip().is_unspecified() {
        match local {
            SocketAddr::V4(_) => IpAddr::V4(Ipv4Addr::LOCALHOST),
            SocketAddr::V6(_) => IpAddr::V6(Ipv6Addr::LOCALHOST),
        }
    } else {
        local.ip()
    };
    match ip {
        IpAddr::V4(ip) => format!("http://{ip}:{}", local.port()),
        // An IPv6 address is written in brackets in a URL.
        IpAddr::V6(ip) => format!("http://[{ip}]:{}", local.port()),
    }
}

/// The loop that accepts the connections.
fn accept_loop(
    runtime: Arc<Runtime>,
    counter: Arc<AtomicU64>,
    listener: TcpListener,
    running: Arc<AtomicBool>,
) {
    for stream in listener.incoming() {
        if !running.load(Ordering::SeqCst) {
            break;
        }
        let Ok(stream) = stream else {
            continue;
        };
        let runtime = Arc::clone(&runtime);
        let counter = Arc::clone(&counter);
        // Every connection is served on a thread of its own, so a stream that
        // takes a long time does not hold the others up.
        let _ = std::thread::Builder::new()
            .name("barracuda-connection".to_string())
            .spawn(move || {
                let _ = serve_one(&runtime, &counter, stream);
            });
    }
}

/// Serves one connection.
fn serve_one(runtime: &Runtime, counter: &AtomicU64, stream: TcpStream) -> std::io::Result<()> {
    // The timeouts are set before the socket is split, so the reader and the
    // writer share them. A connection that opens and never speaks must not
    // hold a thread of the endpoint for ever.
    stream.set_read_timeout(Some(REQUEST_TIMEOUT))?;
    stream.set_write_timeout(Some(WRITE_TIMEOUT))?;
    let mut writer = stream.try_clone()?;
    let mut reader = BufReader::new(stream);
    let request = match http::read_request(&mut reader) {
        Ok(request) => request,
        Err(http::ReadError::Malformed(reason)) => {
            return http::Response::error(400, "Bad Request", &reason, "invalid_request_error")
                .write_to(&mut writer);
        }
        Err(http::ReadError::Io(e)) => {
            if matches!(e.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) {
                return http::Response::error(
                    408,
                    "Request Timeout",
                    "the request did not arrive in time",
                    "timeout_error",
                )
                .write_to(&mut writer);
            }
            return Err(e);
        }
    };
    match route(runtime, counter, &request) {
        Outcome::Response(response) => response.write_to(&mut writer),
        Outcome::Stream(stream) => stream.run(&mut writer),
    }
}

/// What the endpoint does with a request.
enum Outcome {
    /// An answer that is written at once.
    Response(http::Response),
    /// An answer that is written as it comes.
    Stream(Stream),
}

/// The answer of a request.
fn route(runtime: &Runtime, counter: &AtomicU64, request: &http::Request) -> Outcome {
    match (request.method.as_str(), request.path.as_str()) {
        ("GET", "/health") => Outcome::Response(health(runtime)),
        ("GET", "/v1/models") => Outcome::Response(models(runtime)),
        ("GET", "/v1/stats") | ("GET", "/stats") => Outcome::Response(stats(runtime)),
        ("POST", "/v1/chat/completions") => chat(runtime, counter, &request.body),
        ("POST", "/v1/completions") => completion(runtime, counter, &request.body),
        (method, path) if PATHS.contains(&path) => Outcome::Response(
            http::Response::error(
                405,
                "Method Not Allowed",
                &format!("the path {path} does not take {method}"),
                "method_not_allowed",
            )
            .with_header("Allow", allowed_methods(path)),
        ),
        _ => Outcome::Response(http::Response::error(
            404,
            "Not Found",
            &format!("there is no path {} on this endpoint", request.path),
            "not_found_error",
        )),
    }
}

/// The methods a path takes.
fn allowed_methods(path: &str) -> &'static str {
    match path {
        "/v1/chat/completions" | "/v1/completions" => "POST",
        _ => "GET",
    }
}

/// The answer of the health check.
fn health(runtime: &Runtime) -> http::Response {
    let ready = runtime.ready_report();
    let body = JsonValue::Object(vec![
        ("status".to_string(), JsonValue::String("ok".to_string())),
        (
            "session_ready".to_string(),
            JsonValue::Bool(ready.is_some()),
        ),
        (
            "model".to_string(),
            match ready {
                Some(report) => JsonValue::String(report.model_id()),
                None => JsonValue::Null,
            },
        ),
    ])
    .write();
    http::Response::json(200, "OK", body)
}

/// The answer of the model list.
fn models(runtime: &Runtime) -> http::Response {
    let Some(report) = runtime.ready_report() else {
        return no_session();
    };
    let body = JsonValue::Object(vec![
        (
            "object".to_string(),
            JsonValue::String("list".to_string()),
        ),
        (
            "data".to_string(),
            JsonValue::Array(vec![JsonValue::Object(vec![
                ("id".to_string(), JsonValue::String(report.model_id())),
                (
                    "object".to_string(),
                    JsonValue::String("model".to_string()),
                ),
                (
                    "owned_by".to_string(),
                    JsonValue::String("barracuda".to_string()),
                ),
            ])]),
        ),
    ])
    .write();
    http::Response::json(200, "OK", body)
}

/// The answer of the statistics of the session that is ready.
fn stats(runtime: &Runtime) -> http::Response {
    let Some(report) = runtime.ready_report() else {
        return no_session();
    };
    let busy = runtime.busy(report.id);
    let uptime = report
        .started_at
        .and_then(|at| SystemTime::now().duration_since(at).ok())
        .map(|since| since.as_millis() as u64);

    let model = JsonValue::Object(vec![
        ("id".to_string(), JsonValue::String(report.model_id())),
        (
            "reference".to_string(),
            JsonValue::String(report.model_ref.clone()),
        ),
        ("path".to_string(), text(&report.path)),
        ("architecture".to_string(), text(&report.architecture)),
        ("quantisation".to_string(), text(&report.quantisation)),
        ("backend".to_string(), text(&report.backend)),
        (
            "context".to_string(),
            match report.context {
                Some(context) => JsonValue::Number(context as f64),
                None => JsonValue::Null,
            },
        ),
        (
            "device_bytes".to_string(),
            match report.device_bytes {
                Some(bytes) => JsonValue::Number(bytes as f64),
                None => JsonValue::Null,
            },
        ),
    ]);

    let session = JsonValue::Object(vec![
        ("ready".to_string(), JsonValue::Bool(report.ready)),
        ("busy".to_string(), JsonValue::Bool(busy)),
        ("uptime_ms".to_string(), count64(uptime)),
    ]);

    let totals = JsonValue::Object(vec![
        (
            "calls".to_string(),
            JsonValue::Number(report.calls as f64),
        ),
        (
            "prompt_tokens".to_string(),
            JsonValue::Number(report.prompt_tokens as f64),
        ),
        (
            "generated_tokens".to_string(),
            JsonValue::Number(report.generated_tokens as f64),
        ),
    ]);

    let last_call = match report.last_call {
        Some(timings) => last_call_object(&chat::Timings::measured(&timings)),
        None => JsonValue::Null,
    };

    let calibration = match &report.calibration {
        Some(calibration) => JsonValue::Object(vec![
            (
                "chosen".to_string(),
                JsonValue::String(calibration.chosen.clone()),
            ),
            (
                "tokens_per_second".to_string(),
                measure(calibration.tokens_per_second),
            ),
            (
                "reason".to_string(),
                JsonValue::String(calibration.reason.clone()),
            ),
        ]),
        None => JsonValue::Null,
    };

    let body = JsonValue::Object(vec![
        ("model".to_string(), model),
        ("session".to_string(), session),
        ("totals".to_string(), totals),
        ("last_call".to_string(), last_call),
        ("calibration".to_string(), calibration),
    ])
    .write();
    http::Response::json(200, "OK", body)
}

/// The answer of a chat completion.
fn chat(runtime: &Runtime, counter: &AtomicU64, body: &str) -> Outcome {
    let request = match openai::parse_chat_request(body) {
        Ok(request) => request,
        Err(reason) => return bad_request(&reason),
    };
    let Some(report) = runtime.ready_report() else {
        return Outcome::Response(no_session());
    };
    if let Some(model) = &request.model {
        if !model.is_empty() && *model != report.model_id() {
            return Outcome::Response(http::Response::error(
                404,
                "Not Found",
                &format!(
                    "the model {model:?} is not loaded: the endpoint serves {:?}",
                    report.model_id()
                ),
                "not_found_error",
            ));
        }
    }

    // The prompt is built from the whole conversation, with the chat
    // template of the runner.
    let prompt = chat::prompt_of(&request.messages);
    let params = CallParams {
        ctx: None,
        // A value the request does not name is the value the session was
        // asked for before it was loaded, and the default of the runtime when
        // the session was asked for nothing. A value the request names is
        // never refused: the call runs with the closest value the session can
        // take, and the answer says what ran.
        temperature: request.temperature,
        top_k: request.top_k,
        top_p: request.top_p,
        max_tokens: request.max_tokens,
        seed: request.seed,
    };
    let mut warnings = request.warnings.clone();

    let (sender, receiver) = channel();
    if let Err(e) = runtime.call_streaming(report.id, &prompt, params, sender) {
        return Outcome::Response(runtime_error(e));
    }
    // The first events say what the call will run with, and then that it will
    // run, or why it will not.
    loop {
        match receiver.recv() {
            Ok(CallEvent::Note { text }) => warnings.push(text),
            Ok(CallEvent::Started { .. }) => break,
            Ok(CallEvent::Refused(reason)) => return bad_request(&reason),
            Ok(CallEvent::Failed(reason)) => return failed(&reason),
            Ok(CallEvent::Token { .. }) | Ok(CallEvent::Finished { .. }) => break,
            Err(_) => return failed("the session produced no answer"),
        }
    }

    let (id, created) = answer_id(counter, "chatcmpl");
    let model = report.model_id();
    if request.stream {
        return Outcome::Stream(Stream {
            receiver,
            id,
            created,
            model,
            kind: StreamKind::Chat,
            warnings,
        });
    }

    let mut text = String::new();
    let (timings, stop) = loop {
        match receiver.recv() {
            Ok(CallEvent::Token { text: piece, .. }) => text.push_str(&piece),
            Ok(CallEvent::Note { text: note }) => warnings.push(note),
            Ok(CallEvent::Finished { timings, stop, .. }) => {
                break (chat::Timings::measured(&timings), stop)
            }
            Ok(CallEvent::Refused(reason)) => return bad_request(&reason),
            Ok(CallEvent::Failed(reason)) => return failed(&reason),
            Ok(CallEvent::Started { .. }) => {}
            Err(_) => return failed("the session produced no answer"),
        }
    };
    // The answer is the content and the reasoning is beside it, never inside
    // it: a client that shows the content shows the answer.
    let (reasoning, answer) = chat::split_thinking(&text);
    Outcome::Response(http::Response::json(
        200,
        "OK",
        openai::chat_completion(
            &id,
            created,
            &model,
            answer,
            reasoning,
            stop.as_str(),
            &timings,
            &warnings,
        ),
    ))
}

/// The answer of a completion: the prompt form.
fn completion(runtime: &Runtime, counter: &AtomicU64, body: &str) -> Outcome {
    let request = match openai::parse_completion_request(body) {
        Ok(request) => request,
        Err(reason) => return bad_request(&reason),
    };
    let Some(report) = runtime.ready_report() else {
        return Outcome::Response(no_session());
    };
    if let Some(model) = &request.model {
        if !model.is_empty() && *model != report.model_id() {
            return Outcome::Response(http::Response::error(
                404,
                "Not Found",
                &format!(
                    "the model {model:?} is not loaded: the endpoint serves {:?}",
                    report.model_id()
                ),
                "not_found_error",
            ));
        }
    }

    let params = CallParams {
        ctx: None,
        // A value the request does not name is the value the session was
        // asked for before it was loaded, and the default of the runtime when
        // the session was asked for nothing. A value the request names is
        // never refused: the call runs with the closest value the session can
        // take, and the answer says what ran.
        temperature: request.temperature,
        top_k: request.top_k,
        top_p: request.top_p,
        max_tokens: request.max_tokens,
        seed: request.seed,
    };
    let mut warnings = request.warnings.clone();

    let (sender, receiver) = channel();
    if let Err(e) = runtime.call_streaming(report.id, &request.prompt, params, sender) {
        return Outcome::Response(runtime_error(e));
    }
    loop {
        match receiver.recv() {
            Ok(CallEvent::Note { text }) => warnings.push(text),
            Ok(CallEvent::Started { .. }) => break,
            Ok(CallEvent::Refused(reason)) => return bad_request(&reason),
            Ok(CallEvent::Failed(reason)) => return failed(&reason),
            Ok(CallEvent::Token { .. }) | Ok(CallEvent::Finished { .. }) => break,
            Err(_) => return failed("the session produced no answer"),
        }
    }

    let (id, created) = answer_id(counter, "cmpl");
    let model = report.model_id();
    if request.stream {
        return Outcome::Stream(Stream {
            receiver,
            id,
            created,
            model,
            kind: StreamKind::Completion,
            warnings,
        });
    }

    let mut text = String::new();
    let (timings, stop) = loop {
        match receiver.recv() {
            Ok(CallEvent::Token { text: piece, .. }) => text.push_str(&piece),
            Ok(CallEvent::Note { text: note }) => warnings.push(note),
            Ok(CallEvent::Finished { timings, stop, .. }) => {
                break (chat::Timings::measured(&timings), stop)
            }
            Ok(CallEvent::Refused(reason)) => return bad_request(&reason),
            Ok(CallEvent::Failed(reason)) => return failed(&reason),
            Ok(CallEvent::Started { .. }) => {}
            Err(_) => return failed("the session produced no answer"),
        }
    };
    Outcome::Response(http::Response::json(
        200,
        "OK",
        openai::completion(
            &id,
            created,
            &model,
            &text,
            stop.as_str(),
            &timings,
            &warnings,
        ),
    ))
}

/// The answer that says that no session is ready.
fn no_session() -> http::Response {
    http::Response::error(
        503,
        "Service Unavailable",
        "no session is ready: the endpoint has no model to serve",
        "server_error",
    )
}

/// The answer that refuses the request.
fn bad_request(reason: &str) -> Outcome {
    Outcome::Response(http::Response::error(
        400,
        "Bad Request",
        reason,
        "invalid_request_error",
    ))
}

/// The answer that says that the call failed.
fn failed(reason: &str) -> Outcome {
    Outcome::Response(http::Response::error(
        500,
        "Internal Server Error",
        reason,
        "server_error",
    ))
}

/// The answer that says what the runtime refused.
fn runtime_error(e: RuntimeError) -> http::Response {
    match e {
        RuntimeError::Busy => http::Response::error(
            429,
            "Too Many Requests",
            "the session is busy with another call",
            "rate_limit_error",
        ),
        RuntimeError::NoSuchTrace => no_session(),
        RuntimeError::NotRunning => http::Response::error(
            409,
            "Conflict",
            "the session is not running a call",
            "invalid_request_error",
        ),
        RuntimeError::Invalid(reason) => {
            http::Response::error(400, "Bad Request", &reason, "invalid_request_error")
        }
    }
}

/// The name and the moment of an answer.
fn answer_id(counter: &AtomicU64, prefix: &str) -> (String, u64) {
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|since| since.as_secs())
        .unwrap_or(0);
    let number = counter.fetch_add(1, Ordering::SeqCst);
    (format!("{prefix}-{created}-{number}"), created)
}

/// The kind of a streamed answer.
enum StreamKind {
    /// A chat completion.
    Chat,
    /// A completion: the prompt form.
    Completion,
}

/// An answer that is written as it comes.
struct Stream {
    /// The events of the call.
    receiver: Receiver<CallEvent>,
    /// The name of the answer.
    id: String,
    /// The moment of the answer.
    created: u64,
    /// The model that answers.
    model: String,
    /// The shape of the chunks.
    kind: StreamKind,
    /// What the call really ran with, when that is not what was asked for. It
    /// is written with the last chunk, so a client that reads the whole stream
    /// reads it.
    warnings: Vec<String>,
}

impl Stream {
    /// Writes the answer to the socket, as the events come.
    fn run(&self, out: &mut TcpStream) -> std::io::Result<()> {
        out.write_all(http::stream_header().as_bytes())?;
        // A chat reply is told apart as it comes: what the model reasons and
        // what it answers never share a chunk, the way llama.cpp and vLLM
        // stream `reasoning_content` beside `content`.
        let mut split = chat::ThinkSplit::new();
        let mut warnings = self.warnings.clone();
        loop {
            match self.receiver.recv() {
                Ok(CallEvent::Token { text, .. }) => {
                    let chunk = match self.kind {
                        StreamKind::Chat => {
                            let (reasoning, answer) = split.push(&text);
                            openai::chat_chunk(
                                &self.id,
                                self.created,
                                &self.model,
                                Some(&answer),
                                Some(&reasoning),
                                None,
                                None,
                                &[],
                            )
                        }
                        StreamKind::Completion => openai::completion_chunk(
                            &self.id,
                            self.created,
                            &self.model,
                            Some(&text),
                            None,
                            None,
                            &[],
                        ),
                    };
                    write_event(out, &chunk)?;
                }
                Ok(CallEvent::Note { text }) => warnings.push(text),
                Ok(CallEvent::Finished { timings, stop, .. }) => {
                    let measured = chat::Timings::measured(&timings);
                    let chunk = match self.kind {
                        StreamKind::Chat => {
                            // What the splitter held back — a tail that could
                            // still have become a tag — is written before the
                            // stream ends, so no byte of the reply is lost.
                            let (reasoning, answer) = split.finish();
                            if !reasoning.is_empty() || !answer.is_empty() {
                                let tail = openai::chat_chunk(
                                    &self.id,
                                    self.created,
                                    &self.model,
                                    Some(&answer),
                                    Some(&reasoning),
                                    None,
                                    None,
                                    &[],
                                );
                                write_event(out, &tail)?;
                            }
                            openai::chat_chunk(
                                &self.id,
                                self.created,
                                &self.model,
                                None,
                                None,
                                Some(stop.as_str()),
                                Some(&measured),
                                &warnings,
                            )
                        }
                        StreamKind::Completion => openai::completion_chunk(
                            &self.id,
                            self.created,
                            &self.model,
                            None,
                            Some(stop.as_str()),
                            Some(&measured),
                            &warnings,
                        ),
                    };
                    write_event(out, &chunk)?;
                    write_chunk(out, "data: [DONE]\n\n")?;
                    break;
                }
                Ok(CallEvent::Refused(reason)) => {
                    write_error(out, &reason)?;
                    break;
                }
                Ok(CallEvent::Failed(reason)) => {
                    write_error(out, &reason)?;
                    break;
                }
                Ok(CallEvent::Started { .. }) => {}
                Err(_) => break,
            }
        }
        // The body is closed whatever ended the stream, so the client is
        // never left with a chunked body that stops in the middle.
        write_last_chunk(out)?;
        out.flush()
    }
}

/// Writes one event of a stream.
///
/// Every event is one chunk of the chunked body, so a client reads each event
/// as it arrives and knows that the stream is over when the last chunk comes.
fn write_event(out: &mut TcpStream, data: &str) -> std::io::Result<()> {
    write_chunk(out, &format!("data: {data}\n\n"))
}

/// Writes one chunk of a chunked body.
fn write_chunk(out: &mut TcpStream, data: &str) -> std::io::Result<()> {
    if data.is_empty() {
        return Ok(());
    }
    out.write_all(format!("{:x}\r\n", data.len()).as_bytes())?;
    out.write_all(data.as_bytes())?;
    out.write_all(b"\r\n")
}

/// Writes the last chunk of a chunked body: the stream is over.
///
/// It is written whatever ended the stream — a finished call, a refusal, a
/// failure or a worker that went away — so a client never sees a body that
/// stops in the middle.
fn write_last_chunk(out: &mut TcpStream) -> std::io::Result<()> {
    out.write_all(b"0\r\n\r\n")
}

/// Writes the error of a stream, in the shape the OpenAI API uses.
fn write_error(out: &mut TcpStream, reason: &str) -> std::io::Result<()> {
    let body = JsonValue::Object(vec![(
        "error".to_string(),
        JsonValue::Object(vec![
            ("message".to_string(), JsonValue::String(reason.to_string())),
            (
                "type".to_string(),
                JsonValue::String("server_error".to_string()),
            ),
        ]),
    )])
    .write();
    write_event(out, &body)
}

/// The measurements of the last call, as the statistics show them.
fn last_call_object(timings: &Timings) -> JsonValue {
    JsonValue::Object(vec![
        ("prompt_tokens".to_string(), count(timings.prompt_tokens)),
        ("prefill_ms".to_string(), measure(timings.prefill_ms)),
        (
            "prefill_tokens_per_second".to_string(),
            measure(timings.prefill_tokens_per_second),
        ),
        ("decode_tokens".to_string(), count(timings.completion_tokens)),
        ("decode_ms".to_string(), measure(timings.decode_ms)),
        (
            "decode_tokens_per_second".to_string(),
            measure(timings.decode_tokens_per_second),
        ),
        ("total_ms".to_string(), measure(timings.total_ms)),
    ])
}

/// A text that is there, or `null`.
fn text(value: &Option<String>) -> JsonValue {
    match value {
        Some(value) => JsonValue::String(value.clone()),
        None => JsonValue::Null,
    }
}

/// A count that was measured, or `null`.
fn count(value: Option<u32>) -> JsonValue {
    match value {
        Some(value) => JsonValue::Number(value as f64),
        None => JsonValue::Null,
    }
}

/// A count of bytes that was measured, or `null`.
fn count64(value: Option<u64>) -> JsonValue {
    match value {
        Some(value) => JsonValue::Number(value as f64),
        None => JsonValue::Null,
    }
}

/// A measurement that was taken, or `null`.
fn measure(value: Option<f64>) -> JsonValue {
    match value {
        Some(value) if value.is_finite() => JsonValue::Number(value),
        _ => JsonValue::Null,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_paths_of_the_endpoint_are_the_ones_the_window_shows() {
        assert!(PATHS.contains(&"/health"));
        assert!(PATHS.contains(&"/v1/models"));
        assert!(PATHS.contains(&"/v1/chat/completions"));
        assert!(PATHS.contains(&"/v1/completions"));
        assert!(PATHS.contains(&"/v1/stats"));
        assert!(PATHS.contains(&"/stats"));
        for (path, description) in ENDPOINTS {
            assert!(PATHS.contains(&path), "{path} is not a path of the endpoint");
            assert!(!description.is_empty(), "{path} has no description");
        }
    }

    #[test]
    fn the_base_url_is_the_origin_and_the_path_of_the_api() {
        assert_eq!(
            base_url("127.0.0.1", 8080),
            "http://127.0.0.1:8080/v1"
        );
        assert_eq!(origin("127.0.0.1", 8080), "http://127.0.0.1:8080");
    }

    #[test]
    fn an_ipv6_address_is_written_in_brackets() {
        assert_eq!(origin("::1", 8080), "http://[::1]:8080");
    }

    #[test]
    fn a_client_reaches_the_address_the_endpoint_bound() {
        let local: SocketAddr = "127.0.0.1:8080".parse().expect("the address parses");
        assert_eq!(client_origin(local), "http://127.0.0.1:8080");
    }

    #[test]
    fn a_client_on_this_machine_reaches_an_endpoint_bound_to_every_address() {
        // An endpoint bound to every address is not reached through the
        // address that means "every address": a client on this machine talks
        // to the loopback address of the same family.
        let local: SocketAddr = "0.0.0.0:8080".parse().expect("the address parses");
        assert_eq!(client_origin(local), "http://127.0.0.1:8080");
    }

    #[test]
    fn a_client_on_this_machine_reaches_an_endpoint_bound_to_every_ipv6_address() {
        let local: SocketAddr = "[::]:8080".parse().expect("the address parses");
        assert_eq!(client_origin(local), "http://[::1]:8080");
    }

    #[test]
    fn a_client_reaches_an_ipv6_address_the_endpoint_bound() {
        let local: SocketAddr = "[::1]:8080".parse().expect("the address parses");
        assert_eq!(client_origin(local), "http://[::1]:8080");
    }

    #[test]
    fn a_client_reaches_an_address_of_another_machine() {
        let local: SocketAddr = "192.168.0.2:8080".parse().expect("the address parses");
        assert_eq!(client_origin(local), "http://192.168.0.2:8080");
    }

    #[test]
    fn a_path_that_takes_a_method_says_which_one() {
        assert_eq!(allowed_methods("/v1/chat/completions"), "POST");
        assert_eq!(allowed_methods("/health"), "GET");
    }
}
