//! The endpoint of the product, over loopback.
//!
//! The tests stand the endpoint on a free port of the loopback address and
//! talk to it with a socket of their own: no HTTP crate, no network, and no
//! card. The session is the tiny fixture on the CPU reference backend, so
//! every answer comes from the engine of the product and from nothing else.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use barracuda::runtime::{BackendPolicy, LoadOptions, Runtime};
use barracuda::server::{Endpoint, Server};
use qwen_sm89_runner::json::{parse, JsonValue};

/// The tiny fixture with a byte-level tokenizer, on disk.
fn tiny_model(dir: &Path) -> PathBuf {
    let model = dir.join("tiny.gguf");
    std::fs::write(&model, testutil::qwen3_fixture_seeded_with_tokenizer(7)).expect("the fixture is written");
    model
}

/// A runtime with the tiny fixture loaded, and its trace.
fn loaded_runtime(dir: &Path) -> (Arc<Runtime>, trace::TraceId) {
    let model = tiny_model(dir);
    // The CPU reference backend is the oracle and it needs no card.
    let runtime = Arc::new(Runtime::with_policy(BackendPolicy::CpuReference));
    let handle = runtime.load(&model.to_string_lossy());
    wait_ready(&runtime, handle.id());
    (runtime, handle.id())
}

/// Waits until the session is ready, or gives up.
fn wait_ready(runtime: &Runtime, id: trace::TraceId) {
    for _ in 0..600 {
        if runtime.report(id).map(|report| report.ready).unwrap_or(false) {
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    panic!("the session never became ready");
}

/// The endpoint, on a free port of the loopback address.
fn start(runtime: Arc<Runtime>, file: &Path) -> Server {
    Server::start_at(
        runtime,
        Endpoint {
            bind: "127.0.0.1".to_string(),
            port: None,
        },
        file.to_path_buf(),
    )
    .expect("the endpoint starts")
}

/// Sends a request and reads the whole answer.
fn request(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
    let mut stream = TcpStream::connect(addr).expect("the endpoint accepts");
    let mut head = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
    if let Some(body) = body {
        head.push_str("Content-Type: application/json\r\n");
        head.push_str(&format!("Content-Length: {}\r\n", body.len()));
    }
    head.push_str("\r\n");
    if let Some(body) = body {
        head.push_str(body);
    }
    stream
        .write_all(head.as_bytes())
        .expect("the request is written");
    let mut answer = String::new();
    stream
        .read_to_string(&mut answer)
        .expect("the answer is read");
    let (head, body) = answer.split_once("\r\n\r\n").expect("the answer has a head");
    let status = head
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse::<u16>().ok())
        .expect("the answer has a status");
    (status, body.to_string())
}

/// Sends a request and reads the events of the stream, as they arrive.
fn stream(addr: SocketAddr, path: &str, body: &str) -> Vec<String> {
    let mut stream = TcpStream::connect(addr).expect("the endpoint accepts");
    let mut request = format!("POST {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
    request.push_str("Content-Type: application/json\r\n");
    request.push_str(&format!("Content-Length: {}\r\n\r\n", body.len()));
    request.push_str(body);
    stream
        .write_all(request.as_bytes())
        .expect("the request is written");
    stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .expect("the timeout is set");

    let mut answer = String::new();
    let mut chunk = [0u8; 4096];
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(read) => {
                answer.push_str(&String::from_utf8_lossy(&chunk[..read]));
            }
            Err(_) => break,
        }
    }
    answer
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(|line| line.trim().to_string())
        .collect()
}

/// The value of a member of a JSON document.
fn member<'a>(value: &'a JsonValue, path: &[&str]) -> Option<&'a JsonValue> {
    let mut current = value;
    for name in path {
        current = current.get(name)?;
    }
    Some(current)
}

#[test]
fn the_health_of_the_endpoint_says_that_a_session_is_ready() {
    let dir = tempfile::tempdir().expect("the directory is there");
    let (runtime, _) = loaded_runtime(dir.path());
    let file = dir.path().join("endpoint.txt");
    let server = start(Arc::clone(&runtime), &file);

    let (status, body) = request(server.local_addr(), "GET", "/health", None);
    assert_eq!(status, 200);
    let value = parse(&body).expect("the body is JSON");
    assert_eq!(member(&value, &["status"]).and_then(|s| s.as_str()), Some("ok"));
    assert_eq!(
        member(&value, &["session_ready"]).and_then(|r| r.as_bool()),
        Some(true)
    );
    assert_eq!(
        member(&value, &["model"]).and_then(|m| m.as_str()),
        Some("tiny"),
        "the model is named"
    );
    runtime.shutdown();
}

#[test]
fn the_model_list_names_the_model_that_is_ready() {
    let dir = tempfile::tempdir().expect("the directory is there");
    let (runtime, _) = loaded_runtime(dir.path());
    let server = start(Arc::clone(&runtime), &dir.path().join("endpoint.txt"));

    let (status, body) = request(server.local_addr(), "GET", "/v1/models", None);
    assert_eq!(status, 200);
    let value = parse(&body).expect("the body is JSON");
    assert_eq!(
        member(&value, &["object"]).and_then(|o| o.as_str()),
        Some("list")
    );
    let data = member(&value, &["data"])
        .and_then(|data| data.as_array())
        .expect("the body holds a list");
    assert_eq!(data.len(), 1);
    assert_eq!(data[0].get("id").and_then(|id| id.as_str()), Some("tiny"));
    assert_eq!(
        data[0].get("object").and_then(|o| o.as_str()),
        Some("model")
    );
    assert_eq!(
        data[0].get("owned_by").and_then(|o| o.as_str()),
        Some("barracuda")
    );
    runtime.shutdown();
}

#[test]
fn a_chat_completion_answers_with_the_message_and_the_numbers() {
    let dir = tempfile::tempdir().expect("the directory is there");
    let (runtime, _) = loaded_runtime(dir.path());
    let server = start(Arc::clone(&runtime), &dir.path().join("endpoint.txt"));

    let body = r#"{"model":"tiny","messages":[{"role":"user","content":"hello"}],
        "max_tokens":8,"temperature":0.0,"seed":7}"#;
    let (status, answer) = request(
        server.local_addr(),
        "POST",
        "/v1/chat/completions",
        Some(body),
    );
    assert_eq!(status, 200);
    let value = parse(&answer).expect("the body is JSON");
    assert_eq!(
        member(&value, &["object"]).and_then(|o| o.as_str()),
        Some("chat.completion")
    );
    let choices = member(&value, &["choices"])
        .and_then(|choices| choices.as_array())
        .expect("the body holds choices");
    assert_eq!(choices.len(), 1);
    assert_eq!(
        choices[0]
            .get("message")
            .and_then(|message| message.get("role"))
            .and_then(|role| role.as_str()),
        Some("assistant")
    );
    assert!(choices[0]
        .get("message")
        .and_then(|message| message.get("content"))
        .and_then(|content| content.as_str())
        .is_some());
    // The reason is never a guess: the fixture carries no end-of-text token, so
    // the model can never end a reply by itself and a reply that used its whole
    // budget of 8 tokens was cut off by it. A reply that says "stop" here would
    // be a reply that was cut off and called whole.
    let used = member(&value, &["usage"])
        .and_then(|usage| usage.get("completion_tokens"))
        .and_then(|tokens| tokens.as_f64())
        .expect("the body holds the tokens of the reply");
    assert_eq!(used, 8.0, "the fixture cannot end a reply by itself");
    assert_eq!(
        choices[0].get("finish_reason").and_then(|r| r.as_str()),
        Some("length"),
        "a reply that used its whole budget of 8 tokens was cut off"
    );
    // The usage and the timings are there.
    let usage = member(&value, &["usage"]).expect("the body holds a usage");
    assert!(usage.get("prompt_tokens").and_then(|t| t.as_f64()).is_some());
    assert!(usage
        .get("completion_tokens")
        .and_then(|t| t.as_f64())
        .is_some());
    let timings = member(&value, &["timings"]).expect("the body holds the timings");
    assert!(timings.get("prefill_ms").and_then(|t| t.as_f64()).is_some());
    assert!(timings.get("decode_ms").and_then(|t| t.as_f64()).is_some());
    assert!(timings
        .get("decode_tokens_per_second")
        .and_then(|t| t.as_f64())
        .is_some());
    runtime.shutdown();
}

#[test]
fn a_streamed_chat_completion_arrives_in_more_than_one_chunk() {
    let dir = tempfile::tempdir().expect("the directory is there");
    let (runtime, _) = loaded_runtime(dir.path());
    let server = start(Arc::clone(&runtime), &dir.path().join("endpoint.txt"));

    let body = r#"{"model":"tiny","messages":[{"role":"user","content":"hello"}],
        "max_tokens":8,"stream":true}"#;
    let frames = stream(server.local_addr(), "/v1/chat/completions", body);
    assert!(
        frames.len() > 2,
        "the reply must arrive in more than one chunk: {frames:?}"
    );
    assert_eq!(
        frames.last().map(|frame| frame.as_str()),
        Some("[DONE]"),
        "the stream ends with the marker: {frames:?}"
    );

    // Every chunk but the marker is a JSON chunk, and the last one carries
    // the numbers of the reply.
    let chunks: Vec<&String> = frames
        .iter()
        .filter(|frame| frame.as_str() != "[DONE]")
        .collect();
    for chunk in &chunks {
        let value = parse(chunk).expect("a chunk is JSON");
        assert_eq!(
            value.get("object").and_then(|o| o.as_str()),
            Some("chat.completion.chunk")
        );
    }
    let last = parse(chunks.last().expect("there is a chunk")).expect("a chunk is JSON");
    // The last chunk says why the reply stopped, and it says what happened: the
    // fixture carries no end-of-text token, so the reply used its whole budget
    // of 8 tokens and was cut off by it.
    let used = member(&last, &["usage"])
        .and_then(|usage| usage.get("completion_tokens"))
        .and_then(|tokens| tokens.as_f64())
        .expect("the last chunk holds the tokens of the reply");
    assert_eq!(used, 8.0, "the fixture cannot end a reply by itself");
    let reason = member(&last, &["choices"])
        .and_then(|choices| choices.as_array())
        .and_then(|choices| choices.first())
        .and_then(|choice| choice.get("finish_reason"))
        .and_then(|reason| reason.as_str());
    assert_eq!(reason, Some("length"), "the reply was cut off by its budget");
    assert!(
        member(&last, &["usage"]).is_some(),
        "the last chunk carries the usage"
    );
    assert!(
        member(&last, &["timings"]).is_some(),
        "the last chunk carries the timings"
    );
    runtime.shutdown();
}

#[test]
fn a_body_that_is_not_json_is_refused() {
    let dir = tempfile::tempdir().expect("the directory is there");
    let (runtime, _) = loaded_runtime(dir.path());
    let server = start(Arc::clone(&runtime), &dir.path().join("endpoint.txt"));

    let (status, body) = request(
        server.local_addr(),
        "POST",
        "/v1/chat/completions",
        Some("{not json"),
    );
    assert_eq!(status, 400);
    let value = parse(&body).expect("the body is JSON");
    assert!(member(&value, &["error", "message"]).is_some());
    assert!(member(&value, &["error", "type"]).is_some());
    runtime.shutdown();
}

#[test]
fn a_request_without_messages_is_refused() {
    let dir = tempfile::tempdir().expect("the directory is there");
    let (runtime, _) = loaded_runtime(dir.path());
    let server = start(Arc::clone(&runtime), &dir.path().join("endpoint.txt"));

    let (status, body) = request(
        server.local_addr(),
        "POST",
        "/v1/chat/completions",
        Some(r#"{"model":"tiny"}"#),
    );
    assert_eq!(status, 400);
    let value = parse(&body).expect("the body is JSON");
    assert!(member(&value, &["error", "message"]).is_some());
    runtime.shutdown();
}

#[test]
fn a_path_that_does_not_exist_is_not_found() {
    let dir = tempfile::tempdir().expect("the directory is there");
    let (runtime, _) = loaded_runtime(dir.path());
    let server = start(Arc::clone(&runtime), &dir.path().join("endpoint.txt"));

    let (status, body) = request(server.local_addr(), "GET", "/v1/nothing", None);
    assert_eq!(status, 404);
    let value = parse(&body).expect("the body is JSON");
    assert!(member(&value, &["error", "message"]).is_some());
    runtime.shutdown();
}

#[test]
fn a_wrong_method_on_a_known_path_is_refused() {
    let dir = tempfile::tempdir().expect("the directory is there");
    let (runtime, _) = loaded_runtime(dir.path());
    let server = start(Arc::clone(&runtime), &dir.path().join("endpoint.txt"));

    let (status, body) = request(server.local_addr(), "GET", "/v1/chat/completions", None);
    assert_eq!(status, 405);
    let value = parse(&body).expect("the body is JSON");
    assert!(member(&value, &["error", "message"]).is_some());

    let (status, _) = request(server.local_addr(), "POST", "/health", Some("{}"));
    assert_eq!(status, 405);
    runtime.shutdown();
}

#[test]
fn a_chunked_body_is_refused() {
    let dir = tempfile::tempdir().expect("the directory is there");
    let (runtime, _) = loaded_runtime(dir.path());
    let server = start(Arc::clone(&runtime), &dir.path().join("endpoint.txt"));

    let mut stream = TcpStream::connect(server.local_addr()).expect("the endpoint accepts");
    let request = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\
        Transfer-Encoding: chunked\r\nContent-Type: application/json\r\n\r\n0\r\n\r\n";
    stream
        .write_all(request.as_bytes())
        .expect("the request is written");
    let mut answer = String::new();
    stream
        .read_to_string(&mut answer)
        .expect("the answer is read");
    assert!(
        answer.starts_with("HTTP/1.1 400"),
        "a chunked body is refused: {answer}"
    );
    runtime.shutdown();
}

#[test]
fn without_a_ready_session_the_endpoint_says_so() {
    let dir = tempfile::tempdir().expect("the directory is there");
    // A runtime with no session at all: nothing is loaded.
    let runtime = Arc::new(Runtime::with_policy(BackendPolicy::CpuReference));
    let server = start(Arc::clone(&runtime), &dir.path().join("endpoint.txt"));

    for path in ["/v1/models", "/v1/stats", "/stats"] {
        let (status, body) = request(server.local_addr(), "GET", path, None);
        assert_eq!(status, 503, "{path} must say that no session is ready");
        let value = parse(&body).expect("the body is JSON");
        assert!(member(&value, &["error", "message"]).is_some());
    }
    let (status, _) = request(
        server.local_addr(),
        "POST",
        "/v1/chat/completions",
        Some(r#"{"messages":[{"role":"user","content":"hi"}]}"#),
    );
    assert_eq!(status, 503);
    runtime.shutdown();
}

#[test]
fn the_statistics_of_the_session_hold_the_measurements_it_took() {
    let dir = tempfile::tempdir().expect("the directory is there");
    let (runtime, _) = loaded_runtime(dir.path());
    let server = start(Arc::clone(&runtime), &dir.path().join("endpoint.txt"));

    // Before any call there is no last call: it is null, not zero.
    let (status, body) = request(server.local_addr(), "GET", "/v1/stats", None);
    assert_eq!(status, 200);
    let value = parse(&body).expect("the body is JSON");
    assert_eq!(
        member(&value, &["session", "ready"]).and_then(|r| r.as_bool()),
        Some(true)
    );
    assert_eq!(
        member(&value, &["last_call"]),
        Some(&JsonValue::Null),
        "a call that was not made is null, not zero"
    );

    // One call, and then the numbers of it are there.
    let (status, _) = request(
        server.local_addr(),
        "POST",
        "/v1/chat/completions",
        Some(r#"{"model":"tiny","messages":[{"role":"user","content":"hello"}],"max_tokens":8}"#),
    );
    assert_eq!(status, 200);

    let (status, body) = request(server.local_addr(), "GET", "/v1/stats", None);
    assert_eq!(status, 200);
    let value = parse(&body).expect("the body is JSON");
    let last = member(&value, &["last_call"]).expect("the last call is there");
    let prefill = last
        .get("prefill_ms")
        .and_then(|ms| ms.as_f64())
        .expect("the prefill was measured");
    let decode = last
        .get("decode_ms")
        .and_then(|ms| ms.as_f64())
        .expect("the decode was measured");
    assert!(prefill > 0.0, "the prefill took time: {prefill}");
    assert!(decode > 0.0, "the decode took time: {decode}");
    assert!(
        last.get("prefill_tokens_per_second")
            .and_then(|rate| rate.as_f64())
            .is_some(),
        "the rate of the prefill is measured"
    );
    assert!(
        last.get("decode_tokens_per_second")
            .and_then(|rate| rate.as_f64())
            .is_some(),
        "the rate of the decode is measured"
    );
    assert_eq!(
        member(&value, &["totals", "calls"]).and_then(|c| c.as_f64()),
        Some(1.0)
    );
    assert!(
        member(&value, &["totals", "generated_tokens"])
            .and_then(|t| t.as_f64())
            .expect("the tokens are counted")
            > 0.0
    );
    // The model and the calibration are named.
    assert_eq!(
        member(&value, &["model", "id"]).and_then(|id| id.as_str()),
        Some("tiny")
    );
    let chosen = member(&value, &["calibration", "chosen"])
        .and_then(|c| c.as_str())
        .expect("the configuration is named");
    assert!(
        chosen.starts_with("cpu reference ctx "),
        "the configuration is the one that was measured: {chosen}"
    );
    assert!(
        member(&value, &["calibration", "tokens_per_second"])
            .and_then(|rate| rate.as_f64())
            .is_some(),
        "the calibration rate is measured"
    );
    runtime.shutdown();
}

#[test]
fn the_url_of_the_endpoint_is_the_port_it_bound() {
    let dir = tempfile::tempdir().expect("the directory is there");
    let runtime = Arc::new(Runtime::with_policy(BackendPolicy::CpuReference));
    let file = dir.path().join("endpoint.txt");
    let server = start(Arc::clone(&runtime), &file);

    let port = server.local_addr().port();
    assert!(port > 0, "the endpoint bound a port");
    assert_eq!(
        server.base_url(),
        format!("http://127.0.0.1:{port}/v1"),
        "the URL names the port the listener bound"
    );
    let written = std::fs::read_to_string(&file).expect("the file is there");
    assert_eq!(
        written.trim(),
        server.base_url(),
        "the file of the endpoint holds the URL the listener bound"
    );
    runtime.shutdown();
}

#[test]
fn a_port_that_is_taken_is_refused_and_never_moved_silently() {
    let dir = tempfile::tempdir().expect("the directory is there");
    let runtime = Arc::new(Runtime::with_policy(BackendPolicy::CpuReference));
    let first = start(Arc::clone(&runtime), &dir.path().join("one.txt"));
    let taken = first.local_addr().port();

    let error = match Server::start_at(
        Arc::clone(&runtime),
        Endpoint {
            bind: "127.0.0.1".to_string(),
            port: Some(taken),
        },
        dir.path().join("two.txt"),
    ) {
        Ok(_) => panic!("a port that is taken is refused"),
        Err(e) => e,
    };
    assert!(
        error.to_string().contains("cannot bind"),
        "the message says what happened: {error}"
    );
    runtime.shutdown();
}

#[test]
fn a_budget_above_the_remaining_context_is_cut_down_and_the_answer_says_so() {
    // The endpoint never refuses a budget a client names: a budget the session
    // cannot give in full is cut to what the window has left after the prompt,
    // and the answer carries a warning that says so.
    let dir = tempfile::tempdir().expect("the directory is there");
    let model = tiny_model(dir.path());
    let runtime = Arc::new(Runtime::with_policy(BackendPolicy::CpuReference));
    // A short window keeps the reply of the CPU reference backend short.
    let handle = runtime.load_with_options(
        &model.to_string_lossy(),
        LoadOptions {
            context: Some(64),
            ..LoadOptions::default()
        },
    );
    wait_ready(&runtime, handle.id());
    let server = start(Arc::clone(&runtime), &dir.path().join("endpoint.txt"));
    let ctx = runtime
        .report(handle.id())
        .and_then(|report| report.context)
        .expect("the session knows the context it runs at");

    // The prompt takes at least one token, so a budget of the whole context is
    // above what is left of it.
    let body = format!(
        r#"{{"model":"tiny","messages":[{{"role":"user","content":"hello"}}],"max_tokens":{ctx}}}"#
    );
    let (status, answer) = request(
        server.local_addr(),
        "POST",
        "/v1/chat/completions",
        Some(&body),
    );
    assert_eq!(status, 200, "the call ran: {answer}");
    let value = parse(&answer).expect("the body is JSON");
    let warnings = member(&value, &["warnings"])
        .and_then(|warnings| warnings.as_array())
        .expect("the answer carries the warnings");
    let text = warnings
        .iter()
        .filter_map(|warning| warning.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    assert!(
        text.contains("the window has left after the prompt"),
        "the warning says what the call produced: {text}"
    );
    let used = member(&value, &["usage", "completion_tokens"])
        .and_then(|tokens| tokens.as_f64())
        .expect("the body holds the tokens of the reply");
    assert!(
        used < ctx as f64,
        "the reply was cut to what the window had left: {used} of {ctx}"
    );
    runtime.shutdown();
}

#[test]
fn the_reason_of_a_call_is_named_as_the_openai_api_names_it() {
    use barracuda::runtime::StopReason;
    assert_eq!(StopReason::EndOfText.as_str(), "stop");
    assert_eq!(StopReason::Length.as_str(), "length");
}
