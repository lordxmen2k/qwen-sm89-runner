//! The client of the OpenAI-compatible endpoint the product itself serves.
//!
//! The product runs everything: it loads the model, it serves the endpoint and
//! it answers the calls. This module is the window talking to that endpoint
//! over HTTP, the way any other client would, so the endpoint is exercised from
//! inside the product and the numbers the window shows are the numbers the
//! endpoint reported — and only those.
//!
//! The address is never one of this module's own: it is the address the
//! endpoint of the product really bound, and the window hands it over. There is
//! no built-in address and no environment variable here, because there is no
//! server but the one of the product.
//!
//! The client speaks HTTP/1.1 over a plain socket. There is no TLS here: the
//! endpoint of the product runs on the loopback address, and a scheme the
//! client cannot speak is refused with a clear message rather than silently
//! downgraded.
//!
//! A number the endpoint does not report is `None`. It is never a guess and
//! never a zero pretending to be a measurement.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;

use qwen_sm89_runner::json::JsonValue;
use thiserror::Error;

use crate::chat::{Message, Timings};

/// Why a request to the endpoint failed.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ClientError {
    /// The endpoint could not be reached.
    #[error("the endpoint {url} could not be reached: {reason}")]
    Connect { url: String, reason: String },

    /// The endpoint answered with a status that is not a success.
    #[error("the endpoint {url} answered {status}: {reason}")]
    Status {
        url: String,
        status: u16,
        reason: String,
    },

    /// The answer is not the JSON the endpoint promises.
    #[error("the answer of {url} is not what the endpoint promises: {reason}")]
    Malformed { url: String, reason: String },

    /// The stream of the endpoint is malformed.
    #[error("the stream of {url} is malformed: {reason}")]
    Stream { url: String, reason: String },

    /// The address cannot be used.
    #[error("{0}")]
    Configuration(String),
}

/// The address of an endpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Endpoint {
    /// The base URL, as it was written.
    pub base: String,
    /// The host to connect to.
    pub host: String,
    /// The port to connect to.
    pub port: u16,
    /// The path the OpenAI API of the endpoint lives under, such as `/v1`.
    pub prefix: String,
}

impl Endpoint {
    /// The address of a base URL.
    ///
    /// Only `http` is spoken. A scheme the client cannot speak is refused.
    pub fn parse(base: &str) -> Result<Endpoint, ClientError> {
        let base = base.trim();
        let rest = match base.strip_prefix("http://") {
            Some(rest) => rest,
            None => {
                if let Some(rest) = base.strip_prefix("https://") {
                    let _ = rest;
                    return Err(ClientError::Configuration(format!(
                        "the endpoint {base:?} needs TLS, which the client of the product does not speak"
                    )));
                }
                return Err(ClientError::Configuration(format!(
                    "the endpoint {base:?} has no scheme: it must start with http://"
                )));
            }
        };
        let (authority, path) = match rest.find('/') {
            Some(at) => (&rest[..at], rest[at..].trim_end_matches('/').to_string()),
            None => (rest, String::new()),
        };
        let (host, port) = match authority.rsplit_once(':') {
            Some((host, port)) if !host.is_empty() && port.chars().all(|c| c.is_ascii_digit()) => {
                let port = port.parse::<u16>().map_err(|_| {
                    ClientError::Configuration(format!("the port {port:?} of {base:?} is not a port"))
                })?;
                (host.to_string(), port)
            }
            _ => (authority.to_string(), 80),
        };
        // An IPv6 address is written in brackets in a URL, and a socket takes
        // none: the host that is kept is the one a socket can connect to.
        let host = host
            .strip_prefix('[')
            .and_then(|host| host.strip_suffix(']'))
            .map(String::from)
            .unwrap_or(host);
        if host.is_empty() {
            return Err(ClientError::Configuration(format!(
                "the endpoint {base:?} names no host"
            )));
        }
        // An endpoint without a path serves the OpenAI API under `/v1`.
        let prefix = if path.is_empty() {
            "/v1".to_string()
        } else {
            path
        };
        Ok(Endpoint {
            base: base.to_string(),
            host,
            port,
            prefix,
        })
    }

    /// The origin of the endpoint.
    pub fn origin(&self) -> String {
        if self.host.contains(':') {
            // An IPv6 address is written in brackets in a URL.
            return format!("http://[{}]:{}", self.host, self.port);
        }
        format!("http://{}:{}", self.host, self.port)
    }

    /// The URL of a path of the endpoint.
    pub fn url_of(&self, path: &str) -> String {
        format!("{}{}", self.origin(), path)
    }

    /// The URL of the health of the endpoint.
    pub fn health_url(&self) -> String {
        self.url_of("/health")
    }

    /// The URL of the model list.
    pub fn models_url(&self) -> String {
        self.url_of(&format!("{}/models", self.prefix))
    }

    /// The URL of the chat completions.
    pub fn chat_url(&self) -> String {
        self.url_of(&format!("{}/chat/completions", self.prefix))
    }
}

/// What the endpoint says about itself.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Health {
    /// Whether the endpoint says that a model is loaded.
    pub ready: Option<bool>,
    /// The model the endpoint names, when it names one.
    pub model: Option<String>,
    /// The status the endpoint reported.
    pub status: Option<String>,
}

/// One model the endpoint lists.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Model {
    /// The name of the model.
    pub id: String,
}

/// The usage a server reported.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Usage {
    /// The tokens of the prompt.
    pub prompt_tokens: Option<u32>,
    /// The tokens of the reply.
    pub completion_tokens: Option<u32>,
    /// The tokens of the prompt and the reply together.
    pub total_tokens: Option<u32>,
}

/// The measurements a server reported.
///
/// Every number is `None` when the server did not report it.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Measurements {
    /// The milliseconds the prefill took.
    pub prefill_ms: Option<f64>,
    /// The rate of the prefill.
    pub prefill_tokens_per_second: Option<f64>,
    /// The milliseconds the decode took.
    pub decode_ms: Option<f64>,
    /// The rate of the decode.
    pub decode_tokens_per_second: Option<f64>,
    /// The milliseconds the whole reply took.
    pub total_ms: Option<f64>,
}

/// A reply of the endpoint.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Reply {
    /// The text of the reply.
    pub text: String,
    /// Why the reply stopped, when the server said.
    pub finish_reason: Option<String>,
    /// The usage the server reported.
    pub usage: Option<Usage>,
    /// The measurements the server reported.
    pub measurements: Option<Measurements>,
}

impl Reply {
    /// The reply in the shape the window shows.
    ///
    /// A number the server did not report stays `None`.
    pub fn timings(&self) -> Timings {
        let usage = self.usage.unwrap_or_default();
        let measurements = self.measurements.unwrap_or_default();
        Timings {
            prompt_tokens: usage.prompt_tokens,
            completion_tokens: usage.completion_tokens,
            total_tokens: usage.total_tokens,
            prefill_ms: measurements.prefill_ms,
            prefill_tokens_per_second: measurements.prefill_tokens_per_second,
            decode_ms: measurements.decode_ms,
            decode_tokens_per_second: measurements.decode_tokens_per_second,
            total_ms: measurements.total_ms,
        }
    }
}

/// The request of a chat completion.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ChatRequest {
    /// The model to ask for.
    pub model: Option<String>,
    /// The turns of the conversation.
    pub messages: Vec<Message>,
    /// How many tokens the reply may hold.
    pub max_tokens: Option<usize>,
    /// The temperature of the sampler.
    pub temperature: Option<f32>,
    /// The top-p of the sampler.
    pub top_p: Option<f32>,
    /// The seed of the sampler.
    pub seed: Option<u64>,
    /// Whether the reply is streamed.
    pub stream: bool,
}

impl ChatRequest {
    /// The request as the body of the call.
    pub fn to_json(&self) -> String {
        let mut members: Vec<(String, JsonValue)> = Vec::new();
        if let Some(model) = &self.model {
            members.push(("model".to_string(), JsonValue::String(model.clone())));
        }
        members.push((
            "messages".to_string(),
            JsonValue::Array(
                self.messages
                    .iter()
                    .map(|message| {
                        JsonValue::Object(vec![
                            (
                                "role".to_string(),
                                JsonValue::String(message.role.as_str().to_string()),
                            ),
                            (
                                "content".to_string(),
                                JsonValue::String(message.content.clone()),
                            ),
                        ])
                    })
                    .collect(),
            ),
        ));
        if let Some(max_tokens) = self.max_tokens {
            members.push((
                "max_tokens".to_string(),
                JsonValue::Number(max_tokens as f64),
            ));
        }
        if let Some(temperature) = self.temperature {
            members.push((
                "temperature".to_string(),
                JsonValue::Number(round(temperature)),
            ));
        }
        if let Some(top_p) = self.top_p {
            members.push(("top_p".to_string(), JsonValue::Number(round(top_p))));
        }
        if let Some(seed) = self.seed {
            members.push(("seed".to_string(), JsonValue::Number(seed as f64)));
        }
        members.push(("stream".to_string(), JsonValue::Bool(self.stream)));
        JsonValue::Object(members).write()
    }
}

/// Asks the endpoint whether it is alive.
pub fn health(endpoint: &Endpoint) -> Result<Health, ClientError> {
    let url = endpoint.health_url();
    let (status, body) = send(endpoint, "GET", "/health", None)?;
    if !(200..300).contains(&status) {
        return Err(status_error(&url, status, &String::from_utf8_lossy(&body)));
    }
    let value = parse_json(&url, &body)?;
    Ok(Health {
        ready: value
            .get("session_ready")
            .or_else(|| value.get("ready"))
            .and_then(|ready| ready.as_bool()),
        model: value.get("model").and_then(|model| model.as_str()).map(String::from),
        status: value
            .get("status")
            .and_then(|status| status.as_str())
            .map(String::from),
    })
}

/// Asks the endpoint which models it serves.
pub fn models(endpoint: &Endpoint) -> Result<Vec<Model>, ClientError> {
    let url = endpoint.models_url();
    let (status, body) = send(endpoint, "GET", &format!("{}/models", endpoint.prefix), None)?;
    if !(200..300).contains(&status) {
        return Err(status_error(&url, status, &String::from_utf8_lossy(&body)));
    }
    let value = parse_json(&url, &body)?;
    let Some(items) = value.get("data").and_then(|data| data.as_array()) else {
        return Err(ClientError::Malformed {
            url,
            reason: "the answer holds no list of models".to_string(),
        });
    };
    let mut models = Vec::with_capacity(items.len());
    for item in items {
        let Some(id) = item.get("id").and_then(|id| id.as_str()) else {
            continue;
        };
        models.push(Model {
            id: id.to_string(),
        });
    }
    Ok(models)
}

/// Asks the endpoint for a chat completion, and waits for the whole reply.
pub fn chat(endpoint: &Endpoint, request: &ChatRequest) -> Result<Reply, ClientError> {
    let url = endpoint.chat_url();
    let body = request.to_json();
    let (status, answer) = send(
        endpoint,
        "POST",
        &format!("{}/chat/completions", endpoint.prefix),
        Some(&body),
    )?;
    if !(200..300).contains(&status) {
        return Err(status_error(
            &url,
            status,
            &String::from_utf8_lossy(&answer),
        ));
    }
    let value = parse_json(&url, &answer)?;
    reply_of(&url, &value, "chat.completion")
}

/// Asks the endpoint for a chat completion, and reads it as it comes.
///
/// The tokens are handed over as they arrive, so the window shows the reply
/// while the server is still writing it.
pub fn chat_stream(
    endpoint: &Endpoint,
    request: &ChatRequest,
    mut on_token: impl FnMut(&str),
) -> Result<Reply, ClientError> {
    let url = endpoint.chat_url();
    let mut request = request.clone();
    request.stream = true;
    let body = request.to_json();

    let mut stream = connect(endpoint, &format!("{}/chat/completions", endpoint.prefix))?;
    let (header, reader) = send_request(
        &mut stream,
        endpoint,
        "POST",
        &format!("{}/chat/completions", endpoint.prefix),
        Some(&body),
    )?;
    if !(200..300).contains(&header.status) {
        let body = read_body(reader, &header)?;
        return Err(status_error(
            &url,
            header.status,
            &String::from_utf8_lossy(&body),
        ));
    }

    let mut reply = Reply::default();
    let mut body = Body::new(reader, &header);
    let mut line = String::new();
    loop {
        match body.read_line(&mut line) {
            Ok(false) => break,
            Ok(true) => {}
            Err(reason) => return Err(reason),
        }
        let Some(payload) = line.strip_prefix("data:") else {
            continue;
        };
        let payload = payload.trim();
        if payload.is_empty() {
            continue;
        }
        if payload == "[DONE]" {
            break;
        }
        let value = match qwen_sm89_runner::json::parse(payload) {
            Ok(value) => value,
            Err(e) => {
                return Err(ClientError::Stream {
                    url: url.clone(),
                    reason: format!("a chunk of the stream is not JSON: {e}"),
                })
            }
        };
        let chunk = match chunk_of(&value) {
            Some(chunk) => chunk,
            None => continue,
        };
        if let Some(text) = chunk.text {
            reply.text.push_str(&text);
            on_token(&text);
        }
        if chunk.finish_reason.is_some() {
            reply.finish_reason = chunk.finish_reason.clone();
        }
        if let Some(usage) = chunk.usage {
            reply.usage = Some(usage);
        }
        if let Some(measurements) = chunk.measurements {
            reply.measurements = Some(measurements);
        }
    }
    Ok(reply)
}

/// One chunk of a stream.
struct Chunk {
    /// The text the chunk carries.
    text: Option<String>,
    /// Why the reply stopped.
    finish_reason: Option<String>,
    /// The usage the chunk carries.
    usage: Option<Usage>,
    /// The measurements the chunk carries.
    measurements: Option<Measurements>,
}

/// The chunk of a value of the OpenAI API.
fn chunk_of(value: &JsonValue) -> Option<Chunk> {
    let choices = value.get("choices").and_then(|choices| choices.as_array())?;
    let choice = choices.first()?;
    let text = choice
        .get("delta")
        .and_then(|delta| delta.get("content"))
        .and_then(|content| content.as_str())
        .map(String::from)
        .or_else(|| {
            choice
                .get("text")
                .and_then(|text| text.as_str())
                .map(String::from)
        });
    let finish_reason = choice
        .get("finish_reason")
        .and_then(|reason| reason.as_str())
        .map(String::from);
    Some(Chunk {
        text,
        finish_reason,
        usage: value.get("usage").map(usage_of),
        measurements: value.get("timings").map(measurements_of),
    })
}

/// The reply of a value of the OpenAI API.
fn reply_of(url: &str, value: &JsonValue, _object: &str) -> Result<Reply, ClientError> {
    let choices = value
        .get("choices")
        .and_then(|choices| choices.as_array())
        .ok_or_else(|| ClientError::Malformed {
            url: url.to_string(),
            reason: "the answer holds no choices".to_string(),
        })?;
    let choice = choices
        .first()
        .ok_or_else(|| ClientError::Malformed {
            url: url.to_string(),
            reason: "the answer holds an empty list of choices".to_string(),
        })?;
    let text = choice
        .get("message")
        .and_then(|message| message.get("content"))
        .and_then(|content| content.as_str())
        .or_else(|| choice.get("text").and_then(|text| text.as_str()))
        .unwrap_or("")
        .to_string();
    let finish_reason = choice
        .get("finish_reason")
        .and_then(|reason| reason.as_str())
        .map(String::from);
    Ok(Reply {
        text,
        finish_reason,
        usage: value.get("usage").map(usage_of),
        measurements: value.get("timings").map(measurements_of),
    })
}

/// The usage of a value of the OpenAI API.
fn usage_of(value: &JsonValue) -> Usage {
    Usage {
        prompt_tokens: count_of(value.get("prompt_tokens")),
        completion_tokens: count_of(value.get("completion_tokens")),
        total_tokens: count_of(value.get("total_tokens")),
    }
}

/// The measurements of a value of the OpenAI API.
fn measurements_of(value: &JsonValue) -> Measurements {
    Measurements {
        prefill_ms: measure_of(value.get("prefill_ms")),
        prefill_tokens_per_second: measure_of(value.get("prefill_tokens_per_second")),
        decode_ms: measure_of(value.get("decode_ms")),
        decode_tokens_per_second: measure_of(value.get("decode_tokens_per_second")),
        total_ms: measure_of(value.get("total_ms")),
    }
}

/// A sampler number, as the body of the request carries it.
///
/// The sampler takes single-precision numbers, and the widest form of a
/// single-precision number is long: `0.9` is `0.8999999761581421` in it. The
/// number is written the way it was asked for, to six places, which is the
/// number the user meant.
fn round(value: f32) -> f64 {
    (f64::from(value) * 1e6).round() / 1e6
}

/// A count of a value, when it is one.
fn count_of(value: Option<&JsonValue>) -> Option<u32> {
    value
        .and_then(|value| value.as_f64())
        .filter(|number| number.is_finite() && *number >= 0.0)
        .map(|number| number as u32)
}

/// A measurement of a value, when it is one.
fn measure_of(value: Option<&JsonValue>) -> Option<f64> {
    value
        .and_then(|value| value.as_f64())
        .filter(|number| number.is_finite())
}

/// The status line and the headers of an answer.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
struct Header {
    /// The status of the answer.
    status: u16,
    /// The length of the body, when the answer names one.
    length: Option<usize>,
    /// Whether the body is chunked.
    chunked: bool,
}

/// Sends a request and reads the whole answer.
fn send(
    endpoint: &Endpoint,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> Result<(u16, Vec<u8>), ClientError> {
    let mut stream = connect(endpoint, path)?;
    let (header, reader) = send_request(&mut stream, endpoint, method, path, body)?;
    let body = read_body(reader, &header)?;
    Ok((header.status, body))
}

/// Opens a connection to the endpoint.
fn connect(endpoint: &Endpoint, path: &str) -> Result<TcpStream, ClientError> {
    let url = endpoint.url_of(path);
    TcpStream::connect((endpoint.host.as_str(), endpoint.port)).map_err(|e| {
        ClientError::Connect {
            url,
            reason: e.to_string(),
        }
    })
}

/// Writes a request and reads the status line and the headers of the answer.
///
/// The reader of the answer is returned with it: it holds the bytes of the
/// body that came with the headers, so the body is read from it and not from
/// the socket.
fn send_request(
    stream: &mut TcpStream,
    endpoint: &Endpoint,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> Result<(Header, BufReader<TcpStream>), ClientError> {
    let url = endpoint.url_of(path);
    let mut request = format!("{method} {path} HTTP/1.1\r\n");
    request.push_str(&format!("Host: {}:{}\r\n", endpoint.host, endpoint.port));
    request.push_str("Accept: application/json\r\n");
    request.push_str("Connection: close\r\n");
    if let Some(body) = body {
        request.push_str("Content-Type: application/json\r\n");
        request.push_str(&format!("Content-Length: {}\r\n", body.len()));
    }
    request.push_str("\r\n");
    if let Some(body) = body {
        request.push_str(body);
    }
    stream
        .write_all(request.as_bytes())
        .and_then(|_| stream.flush())
        .map_err(|e| ClientError::Connect {
            url: url.clone(),
            reason: e.to_string(),
        })?;

    let mut reader = BufReader::new(
        stream
            .try_clone()
            .map_err(|e| ClientError::Connect {
                url: url.clone(),
                reason: e.to_string(),
            })?,
    );
    let mut line = String::new();
    let read = reader.read_line(&mut line).map_err(|e| ClientError::Connect {
        url: url.clone(),
        reason: e.to_string(),
    })?;
    if read == 0 {
        return Err(ClientError::Connect {
            url,
            reason: "the endpoint closed the connection without an answer".to_string(),
        });
    }
    let mut parts = line.split_whitespace();
    let _version = parts.next().unwrap_or("");
    let status = parts
        .next()
        .and_then(|status| status.parse::<u16>().ok())
        .ok_or_else(|| ClientError::Malformed {
            url: url.clone(),
            reason: format!("the status line {line:?} is not one the client reads"),
        })?;

    let mut header = Header {
        status,
        length: None,
        chunked: false,
    };
    loop {
        let mut line = String::new();
        let read = reader.read_line(&mut line).map_err(|e| ClientError::Malformed {
            url: url.clone(),
            reason: e.to_string(),
        })?;
        if read == 0 {
            break;
        }
        let line = line.trim();
        if line.is_empty() {
            break;
        }
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        match name.trim().to_ascii_lowercase().as_str() {
            "content-length" => header.length = value.trim().parse::<usize>().ok(),
            "transfer-encoding" => {
                if value.to_ascii_lowercase().contains("chunked") {
                    header.chunked = true;
                }
            }
            _ => {}
        }
    }
    Ok((header, reader))
}

/// Reads the whole body of an answer.
fn read_body(reader: BufReader<TcpStream>, header: &Header) -> Result<Vec<u8>, ClientError> {
    let mut body = Body::new(reader, header);
    let mut out = Vec::new();
    let mut line = Vec::new();
    while body.read_more(&mut line)? > 0 {
        out.extend_from_slice(&line);
        line.clear();
    }
    Ok(out)
}

/// The body of an answer, as a stream of bytes.
///
/// The body has a length, or it is chunked, or it ends with the connection.
/// All three are read the same way.
struct Body {
    reader: BufReader<TcpStream>,
    kind: BodyKind,
    /// The bytes of the chunk that is being read.
    chunk_left: usize,
    /// The bytes that were read and are not a line yet.
    buffer: Vec<u8>,
}

/// The kind of the body.
enum BodyKind {
    /// The body has a length.
    Length(usize),
    /// The body is chunked.
    Chunked,
    /// The body ends with the connection.
    UntilEof,
}

impl Body {
    /// The body of an answer.
    fn new(reader: BufReader<TcpStream>, header: &Header) -> Body {
        let kind = if header.chunked {
            BodyKind::Chunked
        } else {
            match header.length {
                Some(length) => BodyKind::Length(length),
                None => BodyKind::UntilEof,
            }
        };
        Body {
            reader,
            kind,
            chunk_left: 0,
            buffer: Vec::new(),
        }
    }

    /// Reads the next bytes of the body into `out`, and says how many it
    /// read.
    fn read_more(&mut self, out: &mut Vec<u8>) -> Result<usize, ClientError> {
        match self.kind {
            BodyKind::Length(0) => Ok(0),
            BodyKind::Length(remaining) => {
                let mut chunk = [0u8; 4096];
                let want = remaining.min(chunk.len());
                let read = self.read(&mut chunk[..want])?;
                out.extend_from_slice(&chunk[..read]);
                self.kind = BodyKind::Length(remaining - read);
                Ok(read)
            }
            BodyKind::UntilEof => {
                let mut chunk = [0u8; 4096];
                let read = self.read(&mut chunk)?;
                out.extend_from_slice(&chunk[..read]);
                Ok(read)
            }
            BodyKind::Chunked => {
                if self.chunk_left == 0 {
                    let mut line = String::new();
                    let read = self.reader.read_line(&mut line).map_err(|e| {
                        ClientError::Stream {
                            url: String::new(),
                            reason: e.to_string(),
                        }
                    })?;
                    if read == 0 {
                        return Ok(0);
                    }
                    let size = line
                        .trim()
                        .split(';')
                        .next()
                        .unwrap_or("")
                        .trim()
                        .to_string();
                    let size = usize::from_str_radix(&size, 16).map_err(|_| {
                        ClientError::Stream {
                            url: String::new(),
                            reason: format!("the chunk size {size:?} is not a number"),
                        }
                    })?;
                    if size == 0 {
                        // The last chunk is followed by the trailers.
                        loop {
                            let mut trailer = String::new();
                            let read = self.reader.read_line(&mut trailer).map_err(|e| {
                                ClientError::Stream {
                                    url: String::new(),
                                    reason: e.to_string(),
                                }
                            })?;
                            if read == 0 || trailer.trim().is_empty() {
                                break;
                            }
                        }
                        return Ok(0);
                    }
                    self.chunk_left = size;
                }
                let mut chunk = vec![0u8; self.chunk_left.min(4096)];
                let read = self.read(&mut chunk)?;
                self.chunk_left -= read;
                out.extend_from_slice(&chunk[..read]);
                if self.chunk_left == 0 {
                    // The chunk is ended by a line ending of its own, which
                    // is not part of the body.
                    let mut ending = String::new();
                    let read = self.reader.read_line(&mut ending).map_err(|e| {
                        ClientError::Stream {
                            url: String::new(),
                            reason: e.to_string(),
                        }
                    })?;
                    if read > 0 && !ending.trim().is_empty() {
                        return Err(ClientError::Stream {
                            url: String::new(),
                            reason: format!("the chunk ends with {ending:?}"),
                        });
                    }
                }
                Ok(read)
            }
        }
    }

    /// Reads into a buffer, and says how much it read.
    fn read(&mut self, buffer: &mut [u8]) -> Result<usize, ClientError> {
        self.reader
            .read(buffer)
            .map_err(|e| ClientError::Stream {
                url: String::new(),
                reason: e.to_string(),
            })
    }

    /// Reads the next line of the body.
    ///
    /// The line is written into `line`, and the answer says whether there
    /// was one.
    fn read_line(&mut self, line: &mut String) -> Result<bool, ClientError> {
        loop {
            // The line is taken out of the buffer first: the buffer may hold
            // the end of the body and more than one line at the same time.
            if let Some(at) = self.buffer.iter().position(|byte| *byte == b'\n') {
                let mut head: Vec<u8> = self.buffer.drain(..=at).collect();
                head.pop();
                if head.last() == Some(&b'\r') {
                    head.pop();
                }
                *line = String::from_utf8_lossy(&head).into_owned();
                return Ok(true);
            }
            let read = {
                let mut buffer = std::mem::take(&mut self.buffer);
                let read = self.read_more(&mut buffer);
                self.buffer = buffer;
                read?
            };
            if read == 0 {
                if self.buffer.is_empty() {
                    return Ok(false);
                }
                // The last line of the body has no line ending.
                *line = String::from_utf8_lossy(&self.buffer).into_owned();
                self.buffer.clear();
                return Ok(true);
            }
        }
    }
}

/// The error of an answer that is not a success.
fn status_error(url: &str, status: u16, body: &str) -> ClientError {
    let text = body.trim();
    let reason = match qwen_sm89_runner::json::parse(text) {
        Ok(value) => value
            .get("error")
            .and_then(|error| error.get("message"))
            .and_then(|message| message.as_str())
            .map(String::from)
            .unwrap_or_else(|| text.to_string()),
        Err(_) => text.to_string(),
    };
    let reason = if reason.is_empty() {
        "the endpoint said no more".to_string()
    } else {
        reason
    };
    ClientError::Status {
        url: url.to_string(),
        status,
        reason,
    }
}

/// The body of an answer, as a JSON value.
fn parse_json(url: &str, body: &[u8]) -> Result<JsonValue, ClientError> {
    let text = String::from_utf8_lossy(body);
    qwen_sm89_runner::json::parse(text.trim()).map_err(|e| ClientError::Malformed {
        url: url.to_string(),
        reason: format!("the answer is not JSON: {e}"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_urls_of_the_endpoint_of_the_product_are_the_ones_it_serves() {
        // The address is the one the endpoint of the product bound; the client
        // only reads it. The paths are the paths that endpoint serves.
        let endpoint = Endpoint::parse("http://127.0.0.1:8080/v1").expect("it parses");
        assert_eq!(endpoint.host, "127.0.0.1");
        assert_eq!(endpoint.port, 8080);
        assert_eq!(endpoint.prefix, "/v1");
        assert_eq!(endpoint.health_url(), "http://127.0.0.1:8080/health");
        assert_eq!(
            endpoint.models_url(),
            "http://127.0.0.1:8080/v1/models"
        );
        assert_eq!(
            endpoint.chat_url(),
            "http://127.0.0.1:8080/v1/chat/completions"
        );
    }

    #[test]
    fn an_endpoint_without_a_path_serves_the_api_under_v1() {
        let endpoint = Endpoint::parse("http://192.168.0.2:9000").expect("it parses");
        assert_eq!(endpoint.port, 9000);
        assert_eq!(endpoint.prefix, "/v1");
        assert_eq!(
            endpoint.models_url(),
            "http://192.168.0.2:9000/v1/models"
        );
    }

    #[test]
    fn an_endpoint_that_needs_tls_is_refused() {
        let error = Endpoint::parse("https://127.0.0.1:8080/v1").unwrap_err();
        assert!(matches!(error, ClientError::Configuration(_)));
        assert!(error.to_string().contains("TLS"));
    }

    #[test]
    fn an_endpoint_without_a_scheme_is_refused() {
        let error = Endpoint::parse("127.0.0.1:8080").unwrap_err();
        assert!(matches!(error, ClientError::Configuration(_)));
    }

    #[test]
    fn an_ipv6_endpoint_is_read_without_its_brackets() {
        // The host is what a socket connects to, and a socket takes no
        // brackets: an endpoint whose host kept them could never be reached.
        let endpoint = Endpoint::parse("http://[::1]:8080/v1").expect("it parses");
        assert_eq!(endpoint.host, "::1");
        assert_eq!(endpoint.port, 8080);
        assert_eq!(endpoint.prefix, "/v1");
    }

    #[test]
    fn the_urls_of_an_ipv6_endpoint_are_written_in_brackets() {
        let endpoint = Endpoint::parse("http://[::1]:8080/v1").expect("it parses");
        assert_eq!(endpoint.origin(), "http://[::1]:8080");
        assert_eq!(endpoint.health_url(), "http://[::1]:8080/health");
        assert_eq!(
            endpoint.chat_url(),
            "http://[::1]:8080/v1/chat/completions"
        );
    }

    #[test]
    fn an_ipv6_endpoint_without_a_port_is_read() {
        let endpoint = Endpoint::parse("http://[::1]/v1").expect("it parses");
        assert_eq!(endpoint.host, "::1");
        assert_eq!(endpoint.port, 80);
    }

    #[test]
    fn the_request_carries_the_messages_and_the_options() {
        let request = ChatRequest {
            model: Some("m".to_string()),
            messages: vec![Message::new(crate::chat::Role::User, "hi")],
            max_tokens: Some(8),
            temperature: Some(0.5),
            top_p: Some(0.9),
            seed: Some(7),
            stream: true,
        };
        let value = qwen_sm89_runner::json::parse(&request.to_json()).expect("the body is JSON");
        assert_eq!(value.get("model").and_then(|m| m.as_str()), Some("m"));
        assert_eq!(value.get("stream").and_then(|s| s.as_bool()), Some(true));
        let messages = value
            .get("messages")
            .and_then(|m| m.as_array())
            .expect("the body holds the messages");
        assert_eq!(messages.len(), 1);
        assert_eq!(
            messages[0].get("role").and_then(|r| r.as_str()),
            Some("user")
        );
        assert_eq!(
            messages[0].get("content").and_then(|c| c.as_str()),
            Some("hi")
        );
        assert_eq!(value.get("max_tokens").and_then(|m| m.as_f64()), Some(8.0));
    }

    #[test]
    fn a_number_the_server_does_not_report_is_none() {
        let value = qwen_sm89_runner::json::parse(
            r#"{"choices":[{"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}]}"#,
        )
        .expect("the answer is JSON");
        let reply = reply_of("http://x", &value, "chat.completion").expect("the reply is read");
        assert_eq!(reply.text, "hi");
        assert_eq!(reply.finish_reason.as_deref(), Some("stop"));
        let timings = reply.timings();
        assert_eq!(timings.prompt_tokens, None);
        assert_eq!(timings.decode_tokens_per_second, None);
        assert_eq!(timings.prefill_ms, None);
    }

    #[test]
    fn the_numbers_the_server_reports_are_read() {
        let value = qwen_sm89_runner::json::parse(
            r#"{"choices":[{"message":{"content":"hi"},"finish_reason":"stop"}],
                "usage":{"prompt_tokens":4,"completion_tokens":2,"total_tokens":6},
                "timings":{"prefill_ms":1.5,"decode_tokens_per_second":20.0}}"#,
        )
        .expect("the answer is JSON");
        let reply = reply_of("http://x", &value, "chat.completion").expect("the reply is read");
        let timings = reply.timings();
        assert_eq!(timings.prompt_tokens, Some(4));
        assert_eq!(timings.completion_tokens, Some(2));
        assert_eq!(timings.total_tokens, Some(6));
        assert_eq!(timings.prefill_ms, Some(1.5));
        assert_eq!(timings.decode_tokens_per_second, Some(20.0));
        assert_eq!(timings.decode_ms, None);
    }

    #[test]
    fn a_chunk_of_a_stream_carries_its_text_and_its_numbers() {
        let value = qwen_sm89_runner::json::parse(
            r#"{"choices":[{"delta":{"content":"hi"},"finish_reason":null}],
                "usage":{"prompt_tokens":1}}"#,
        )
        .expect("the chunk is JSON");
        let chunk = chunk_of(&value).expect("the chunk is read");
        assert_eq!(chunk.text.as_deref(), Some("hi"));
        assert_eq!(chunk.finish_reason, None);
        assert_eq!(chunk.usage.map(|usage| usage.prompt_tokens), Some(Some(1)));
    }
}
