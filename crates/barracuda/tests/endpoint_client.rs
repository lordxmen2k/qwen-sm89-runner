//! The client of the endpoint of the product, over loopback.
//!
//! Two kinds of test live here. Some stand a tiny server of their own — `std`
//! only, no crate — that answers with the canned bodies of the OpenAI API, so
//! the reading of a malformed answer is exercised without a model. The others
//! start the endpoint of the product itself, with the tiny fixture on the CPU
//! reference backend, and talk to it with the client the window uses: the
//! panel is proved against the real endpoint and against nothing else.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener};
use std::sync::Arc;
use std::time::Duration;

use barracuda::chat::{Message, Role};
use barracuda::endpoint_client::{self, ChatRequest, Endpoint};
use barracuda::runtime::{BackendPolicy, Runtime};
use barracuda::server::{Endpoint as ServerEndpoint, Server};

/// A server that answers every request with the given answer.
fn serve(answer: String) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").expect("the test server binds");
    let addr = listener.local_addr().expect("the test server has an address");
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else {
                continue;
            };
            // The request is read, so that the client never writes into a
            // broken pipe.
            let mut reader = BufReader::new(stream.try_clone().expect("the stream clones"));
            let mut length = 0usize;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 {
                    break;
                }
                if line == "\r\n" {
                    break;
                }
                if let Some((name, value)) = line.split_once(':') {
                    if name.trim().eq_ignore_ascii_case("content-length") {
                        length = value.trim().parse().unwrap_or(0);
                    }
                }
            }
            if length > 0 {
                let mut body = vec![0u8; length];
                let _ = reader.read_exact(&mut body);
            }
            let _ = stream.write_all(answer.as_bytes());
            let _ = stream.flush();
        }
    });
    addr
}

/// An answer with a body of a known length.
fn answer(status: &str, content_type: &str, body: &str) -> String {
    format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n\
         Connection: close\r\n\r\n{body}",
        body.len()
    )
}

/// The endpoint of a test server.
fn endpoint_of(addr: SocketAddr) -> Endpoint {
    Endpoint::parse(&format!("http://127.0.0.1:{}", addr.port())).expect("the endpoint parses")
}

/// The request of a chat completion.
fn request() -> ChatRequest {
    ChatRequest {
        model: Some("the-model".to_string()),
        messages: vec![Message::new(Role::User, "hello")],
        max_tokens: Some(8),
        temperature: Some(0.5),
        top_p: Some(0.9),
        seed: Some(7),
        stream: false,
    }
}

#[test]
fn the_health_of_the_endpoint_is_read() {
    let addr = serve(answer(
        "200 OK",
        "application/json",
        r#"{"status":"ok","session_ready":true,"model":"m"}"#,
    ));
    let health = endpoint_client::health(&endpoint_of(addr)).expect("the health is read");
    assert_eq!(health.ready, Some(true));
    assert_eq!(health.model.as_deref(), Some("m"));
    assert_eq!(health.status.as_deref(), Some("ok"));
}

#[test]
fn the_models_of_the_endpoint_are_read() {
    let addr = serve(answer(
        "200 OK",
        "application/json",
        r#"{"object":"list","data":[{"id":"a","object":"model","owned_by":"someone"},
           {"id":"b","object":"model","owned_by":"someone"}]}"#,
    ));
    let models = endpoint_client::models(&endpoint_of(addr)).expect("the models are read");
    assert_eq!(models.len(), 2);
    assert_eq!(models[0].id, "a");
    assert_eq!(models[1].id, "b");
}

#[test]
fn a_chat_completion_is_read_with_the_numbers_the_server_reports() {
    let addr = serve(answer(
        "200 OK",
        "application/json",
        r#"{"id":"1","object":"chat.completion","created":1,"model":"m",
           "choices":[{"index":0,"message":{"role":"assistant","content":"hi there"},
           "finish_reason":"stop"}],"usage":{"prompt_tokens":4,"completion_tokens":2,
           "total_tokens":6},"timings":{"prefill_ms":1.5,"decode_tokens_per_second":20.0}}"#,
    ));
    let reply = endpoint_client::chat(&endpoint_of(addr), &request()).expect("the reply is read");
    assert_eq!(reply.text, "hi there");
    assert_eq!(reply.finish_reason.as_deref(), Some("stop"));
    let timings = reply.timings();
    assert_eq!(timings.prompt_tokens, Some(4));
    assert_eq!(timings.completion_tokens, Some(2));
    assert_eq!(timings.total_tokens, Some(6));
    assert_eq!(timings.prefill_ms, Some(1.5));
    assert_eq!(timings.decode_tokens_per_second, Some(20.0));
    assert_eq!(
        timings.decode_ms, None,
        "a number the server does not report is none"
    );
}

#[test]
fn a_chat_completion_without_numbers_reports_none() {
    let addr = serve(answer(
        "200 OK",
        "application/json",
        r#"{"id":"1","object":"chat.completion","created":1,"model":"m",
           "choices":[{"index":0,"message":{"role":"assistant","content":"hi"},
           "finish_reason":"stop"}]}"#,
    ));
    let reply = endpoint_client::chat(&endpoint_of(addr), &request()).expect("the reply is read");
    assert_eq!(reply.text, "hi");
    let timings = reply.timings();
    assert_eq!(timings.prompt_tokens, None);
    assert_eq!(timings.completion_tokens, None);
    assert_eq!(timings.prefill_ms, None);
    assert_eq!(timings.decode_tokens_per_second, None);
}

#[test]
fn a_streamed_chat_completion_arrives_token_by_token() {
    let addr = serve(answer(
        "200 OK",
        "text/event-stream",
        "data: {\"choices\":[{\"delta\":{\"content\":\"he\"}}]}\n\n\
         data: {\"choices\":[{\"delta\":{\"content\":\"llo\"}}]}\n\n\
         data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":3,\
         \"completion_tokens\":2},\"timings\":{\"prefill_ms\":0.5}}\n\n\
         data: [DONE]\n\n",
    ));
    let mut tokens: Vec<String> = Vec::new();
    let reply = endpoint_client::chat_stream(&endpoint_of(addr), &request(), |token| {
        tokens.push(token.to_string())
    })
    .expect("the stream is read");
    assert_eq!(tokens, vec!["he".to_string(), "llo".to_string()]);
    assert_eq!(reply.text, "hello");
    assert_eq!(reply.finish_reason.as_deref(), Some("stop"));
    let timings = reply.timings();
    assert_eq!(timings.prompt_tokens, Some(3));
    assert_eq!(timings.completion_tokens, Some(2));
    assert_eq!(timings.prefill_ms, Some(0.5));
    assert_eq!(timings.decode_ms, None);
}

#[test]
fn a_status_that_is_not_a_success_is_an_error_with_the_reason() {
    let addr = serve(answer(
        "503 Service Unavailable",
        "application/json",
        r#"{"error":{"message":"no model is loaded","type":"server_error"}}"#,
    ));
    let error = endpoint_client::chat(&endpoint_of(addr), &request()).expect_err("the call is refused");
    let text = error.to_string();
    assert!(text.contains("503"), "the status is in the message: {text}");
    assert!(
        text.contains("no model is loaded"),
        "the reason of the server is in the message: {text}"
    );
}

#[test]
fn an_answer_that_is_not_json_is_an_error() {
    let addr = serve(answer("200 OK", "application/json", "not!"));
    let error = endpoint_client::chat(&endpoint_of(addr), &request()).expect_err("the answer is refused");
    assert!(
        error.to_string().contains("not JSON"),
        "the message says what is wrong: {error}"
    );
}

#[test]
fn a_chunk_of_a_stream_that_is_not_json_is_an_error() {
    let addr = serve(answer(
        "200 OK",
        "text/event-stream",
        "data: {not json\n\n",
    ));
    let error = endpoint_client::chat_stream(&endpoint_of(addr), &request(), |_| {})
        .expect_err("the stream is refused");
    assert!(
        error.to_string().contains("malformed"),
        "the message says what is wrong: {error}"
    );
}

#[test]
fn an_endpoint_that_is_not_there_is_an_error() {
    // A port that nothing listens on: the client refuses it with a clear
    // message and never panics.
    let listener = TcpListener::bind("127.0.0.1:0").expect("the test binds");
    let port = listener.local_addr().expect("the test has an address").port();
    drop(listener);
    let endpoint = Endpoint::parse(&format!("http://127.0.0.1:{port}")).expect("it parses");
    let error = endpoint_client::health(&endpoint).expect_err("the endpoint is not there");
    assert!(
        error.to_string().contains("could not be reached"),
        "the message says what happened: {error}"
    );
}

#[test]
fn the_client_reads_a_chunked_stream() {
    // A server that answers with a chunked body, the way the endpoint of the
    // product answers a streamed completion.
    let listener = TcpListener::bind("127.0.0.1:0").expect("the test server binds");
    let addr = listener.local_addr().expect("the test server has an address");
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else {
                continue;
            };
            let mut reader = BufReader::new(stream.try_clone().expect("the stream clones"));
            let mut length = 0usize;
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 {
                    break;
                }
                if line == "\r\n" {
                    break;
                }
                if let Some((name, value)) = line.split_once(':') {
                    if name.trim().eq_ignore_ascii_case("content-length") {
                        length = value.trim().parse().unwrap_or(0);
                    }
                }
            }
            if length > 0 {
                let mut body = vec![0u8; length];
                let _ = reader.read_exact(&mut body);
            }
            let _ = stream.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\
                  Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
            );
            for frame in [
                "data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"b\"}}]}\n\n",
                "data: [DONE]\n\n",
            ] {
                let _ = stream.write_all(format!("{:x}\r\n", frame.len()).as_bytes());
                let _ = stream.write_all(frame.as_bytes());
                let _ = stream.write_all(b"\r\n");
            }
            let _ = stream.write_all(b"0\r\n\r\n");
            let _ = stream.flush();
        }
    });

    let mut tokens: Vec<String> = Vec::new();
    let reply = endpoint_client::chat_stream(&endpoint_of(addr), &request(), |token| {
        tokens.push(token.to_string())
    })
    .expect("the stream is read");
    assert_eq!(tokens, vec!["a".to_string(), "b".to_string()]);
    assert_eq!(reply.text, "ab");
}

#[test]
fn the_client_writes_the_request_the_server_expects() {
    // The server reads the request and answers with the body it was sent.
    let listener = TcpListener::bind("127.0.0.1:0").expect("the test server binds");
    let addr = listener.local_addr().expect("the test server has an address");
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else {
                continue;
            };
            let mut reader = BufReader::new(stream.try_clone().expect("the stream clones"));
            let mut length = 0usize;
            let mut head = String::new();
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 {
                    break;
                }
                head.push_str(&line);
                if line == "\r\n" {
                    break;
                }
                if let Some((name, value)) = line.split_once(':') {
                    if name.trim().eq_ignore_ascii_case("content-length") {
                        length = value.trim().parse().unwrap_or(0);
                    }
                }
            }
            let mut body = vec![0u8; length];
            let _ = reader.read_exact(&mut body);
            let _ = sender.send((head, String::from_utf8_lossy(&body).into_owned()));
            let answer = "{\"choices\":[{\"message\":{\"content\":\"ok\"}}]}";
            let _ = stream.write_all(
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\
                     Connection: close\r\n\r\n{answer}",
                    answer.len()
                )
                .as_bytes(),
            );
            let _ = stream.flush();
        }
    });

    let request = ChatRequest {
        model: Some("the-model".to_string()),
        messages: vec![Message::new(Role::User, "hello")],
        max_tokens: Some(8),
        temperature: Some(0.5),
        top_p: Some(0.9),
        seed: Some(7),
        stream: true,
    };
    let _ = endpoint_client::chat(&endpoint_of(addr), &request);
    let (head, body) = receiver.recv().expect("the server read the request");
    assert!(head.starts_with("POST /v1/chat/completions HTTP/1.1"), "{head}");
    assert!(head.contains("Content-Type: application/json"), "{head}");
    assert!(
        head.contains(&format!("Content-Length: {}", body.len())),
        "the length of the body is right: {head}"
    );
    assert!(body.contains("\"messages\""), "{body}");
    assert!(body.contains("\"role\":\"user\""), "{body}");
    assert!(body.contains("\"content\":\"hello\""), "{body}");
    assert!(body.contains("\"max_tokens\":8"), "{body}");
    assert!(body.contains("\"temperature\":0.5"), "{body}");
    assert!(body.contains("\"top_p\":0.9"), "{body}");
    assert!(body.contains("\"seed\":7"), "{body}");
}

/// The tiny fixture with a byte-level tokenizer, on disk.
fn tiny_model(dir: &std::path::Path) -> std::path::PathBuf {
    let model = dir.join("tiny.gguf");
    std::fs::write(&model, testutil::qwen3_fixture_seeded_with_tokenizer(7))
        .expect("the fixture is written");
    model
}

/// The endpoint of the product itself, with the tiny fixture loaded on the
/// CPU reference backend, and the client address of it.
///
/// The client of the window talks to this and to nothing else, so these tests
/// exercise the panel against the real endpoint of the product and never
/// against a server of someone else.
fn product_endpoint(dir: &std::path::Path) -> (Arc<Runtime>, Server, Endpoint) {
    let model = tiny_model(dir);
    let runtime = Arc::new(Runtime::with_policy(BackendPolicy::CpuReference));
    let handle = runtime.load(&model.to_string_lossy());
    let mut ready = false;
    for _ in 0..600 {
        if runtime
            .report(handle.id())
            .map(|report| report.ready)
            .unwrap_or(false)
        {
            ready = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(ready, "the session never became ready");

    let server = Server::start_at(
        Arc::clone(&runtime),
        ServerEndpoint {
            bind: "127.0.0.1".to_string(),
            port: None,
        },
        dir.join("endpoint.txt"),
    )
    .expect("the endpoint of the product starts");
    let endpoint =
        Endpoint::parse(&server.client_base_url()).expect("the address of the endpoint parses");
    (runtime, server, endpoint)
}

/// The request of a chat completion against the endpoint of the product.
fn product_request(model: &str) -> ChatRequest {
    ChatRequest {
        model: Some(model.to_string()),
        messages: vec![Message::new(Role::User, "hello")],
        max_tokens: Some(8),
        temperature: Some(0.0),
        top_p: None,
        seed: Some(7),
        stream: false,
    }
}

#[test]
fn the_client_reads_the_health_and_the_models_of_the_endpoint_of_the_product() {
    let dir = tempfile::tempdir().expect("the directory is there");
    let (runtime, _server, endpoint) = product_endpoint(dir.path());

    let health = endpoint_client::health(&endpoint).expect("the health is read");
    assert_eq!(
        health.ready,
        Some(true),
        "the endpoint serves the session that is ready"
    );
    assert_eq!(health.model.as_deref(), Some("tiny"));
    assert_eq!(health.status.as_deref(), Some("ok"));

    let models = endpoint_client::models(&endpoint).expect("the models are read");
    assert_eq!(models.len(), 1);
    assert_eq!(models[0].id, "tiny");

    runtime.shutdown();
}

#[test]
fn the_client_reads_a_reply_of_the_endpoint_of_the_product() {
    let dir = tempfile::tempdir().expect("the directory is there");
    let (runtime, _server, endpoint) = product_endpoint(dir.path());

    let reply = endpoint_client::chat(&endpoint, &product_request("tiny")).expect("the reply is read");
    assert!(!reply.text.is_empty(), "the endpoint of the product answered");
    // The fixture carries no end-of-text token, so a reply that used its whole
    // budget was cut off by it. A reply that said "stop" here would be a cut
    // reply called whole.
    assert_eq!(reply.finish_reason.as_deref(), Some("length"));
    let timings = reply.timings();
    assert_eq!(timings.completion_tokens, Some(8));
    assert!(timings.prompt_tokens.is_some());
    assert!(
        timings.decode_tokens_per_second.is_some(),
        "the endpoint measured the decode"
    );

    runtime.shutdown();
}

#[test]
fn the_client_reads_the_stream_of_the_endpoint_of_the_product() {
    let dir = tempfile::tempdir().expect("the directory is there");
    let (runtime, _server, endpoint) = product_endpoint(dir.path());

    let mut tokens: Vec<String> = Vec::new();
    let reply = endpoint_client::chat_stream(&endpoint, &product_request("tiny"), |token| {
        tokens.push(token.to_string())
    })
    .expect("the stream is read");
    assert!(!tokens.is_empty(), "the reply arrived token by token");
    assert_eq!(
        reply.text,
        tokens.concat(),
        "the reply is the tokens that arrived"
    );
    assert_eq!(reply.finish_reason.as_deref(), Some("length"));
    assert_eq!(reply.timings().completion_tokens, Some(8));

    runtime.shutdown();
}

#[test]
fn the_client_reports_what_the_endpoint_of_the_product_refuses() {
    let dir = tempfile::tempdir().expect("the directory is there");
    let (runtime, _server, endpoint) = product_endpoint(dir.path());

    let error = endpoint_client::chat(&endpoint, &product_request("not-loaded"))
        .expect_err("the endpoint refuses a model it does not serve");
    let text = error.to_string();
    assert!(text.contains("404"), "the status is in the message: {text}");
    assert!(
        text.contains("is not loaded"),
        "the reason of the endpoint is in the message: {text}"
    );

    runtime.shutdown();
}
