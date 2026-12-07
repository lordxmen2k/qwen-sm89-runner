//! The HTTP of the endpoint: reading a request and writing a response.
//!
//! The endpoint speaks HTTP/1.1 and nothing more. A request body is read from
//! its `Content-Length`; a chunked request body is refused, because the
//! endpoint does not implement it and a body it cannot read is a body it must
//! not guess at. A streamed answer is written with the chunked transfer
//! encoding, which every HTTP/1.1 client reads.
//!
//! A malformed request never panics and never crashes the endpoint: it is
//! answered with a 400 and the connection is closed.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;

use qwen_sm89_runner::json::JsonValue;

/// The largest header block the endpoint reads.
const MAX_HEADER_BYTES: usize = 64 * 1024;

/// The largest body the endpoint reads.
const MAX_BODY_BYTES: usize = 8 * 1024 * 1024;

/// One request, as it was read from the socket.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Request {
    /// The method of the request.
    pub method: String,
    /// The path of the request, without the query string.
    pub path: String,
    /// The body of the request.
    pub body: String,
}

/// Why a request could not be read.
#[derive(Debug)]
pub enum ReadError {
    /// The request is malformed. The answer is a 400.
    Malformed(String),
    /// The connection failed.
    Io(std::io::Error),
}

impl From<std::io::Error> for ReadError {
    fn from(error: std::io::Error) -> ReadError {
        ReadError::Io(error)
    }
}

/// Reads one request from the connection.
///
/// The header block is read first, and the body is read after it, from the
/// `Content-Length` the header block carries.
pub fn read_request(reader: &mut BufReader<TcpStream>) -> Result<Request, ReadError> {
    let mut head: Vec<u8> = Vec::new();
    loop {
        let mut line: Vec<u8> = Vec::new();
        // One line is never read past the cap. A client that sends a line of
        // a gigabyte must not make the endpoint allocate a gigabyte before
        // the size is looked at.
        let read = reader
            .by_ref()
            .take(MAX_HEADER_BYTES as u64)
            .read_until(b'\n', &mut line)?;
        if read == 0 {
            return Err(ReadError::Malformed(
                "the request ended before the header block was complete".to_string(),
            ));
        }
        if line.len() >= MAX_HEADER_BYTES && !line.ends_with(b"\n") {
            return Err(ReadError::Malformed(
                "a line of the header block is longer than the endpoint reads".to_string(),
            ));
        }
        head.extend_from_slice(&line);
        if head.len() > MAX_HEADER_BYTES {
            return Err(ReadError::Malformed(
                "the header block is longer than the endpoint reads".to_string(),
            ));
        }
        if line == b"\r\n" || line == b"\n" {
            break;
        }
    }

    let text = String::from_utf8_lossy(&head);
    let mut lines = text.split('\n').map(|line| line.trim_end_matches('\r'));
    let request_line = lines.next().unwrap_or("").trim().to_string();
    if request_line.is_empty() {
        return Err(ReadError::Malformed(
            "the request line is empty".to_string(),
        ));
    }
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let target = parts.next().unwrap_or("").to_string();
    let version = parts.next().unwrap_or("").to_string();
    if method.is_empty() || target.is_empty() {
        return Err(ReadError::Malformed(
            "the request line names no method or no target".to_string(),
        ));
    }
    if !version.starts_with("HTTP/1.") {
        return Err(ReadError::Malformed(format!(
            "the endpoint speaks HTTP/1.1, not {version:?}"
        )));
    }

    let mut length: Option<usize> = None;
    let mut chunked = false;
    for line in lines {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Some((name, value)) = line.split_once(':') else {
            return Err(ReadError::Malformed(format!(
                "the header {line:?} is not a name and a value"
            )));
        };
        let name = name.trim().to_ascii_lowercase();
        let value = value.trim();
        match name.as_str() {
            "content-length" => {
                let parsed = value.parse::<usize>().map_err(|_| {
                    ReadError::Malformed(format!(
                        "the content length {value:?} is not a number of bytes"
                    ))
                })?;
                if parsed > MAX_BODY_BYTES {
                    return Err(ReadError::Malformed(format!(
                        "the body is longer than the {MAX_BODY_BYTES} bytes the endpoint reads"
                    )));
                }
                length = Some(parsed);
            }
            "transfer-encoding" => {
                if value.to_ascii_lowercase().contains("chunked") {
                    chunked = true;
                }
            }
            _ => {}
        }
    }
    if chunked {
        return Err(ReadError::Malformed(
            "the endpoint does not read a chunked body".to_string(),
        ));
    }

    let mut body = vec![0u8; length.unwrap_or(0)];
    if !body.is_empty() {
        // A body that is shorter than its content length is a malformed
        // request, and it is answered like every other one: a client that
        // is cut off must not be left without an answer. An error that is
        // not the end of the body — a timeout, a reset — is left as it is,
        // so the caller can tell it apart.
        reader.read_exact(&mut body).map_err(|e| {
            if e.kind() == std::io::ErrorKind::UnexpectedEof {
                ReadError::Malformed(format!(
                    "the body is not the {} bytes its content length says",
                    body.len()
                ))
            } else {
                ReadError::Io(e)
            }
        })?;
    }
    let body = String::from_utf8_lossy(&body).into_owned();

    // The query string is not part of the path the endpoint routes on.
    let path = target.split('?').next().unwrap_or("").to_string();
    Ok(Request {
        method: method.to_ascii_uppercase(),
        path,
        body,
    })
}

/// One response, as it is written to the socket.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Response {
    /// The status of the response.
    pub status: u16,
    /// The reason of the status.
    pub reason: &'static str,
    /// The type of the body.
    pub content_type: &'static str,
    /// The body of the response.
    pub body: String,
    /// The headers the response adds, such as `Allow`.
    pub headers: Vec<(String, String)>,
}

impl Response {
    /// A response with a body of its own.
    pub fn json(status: u16, reason: &'static str, body: String) -> Response {
        Response {
            status,
            reason,
            content_type: "application/json",
            body,
            headers: Vec::new(),
        }
    }

    /// The error of the endpoint, in the shape the OpenAI API uses.
    ///
    /// The body is `{"error":{"message":…,"type":…}}`, and every error of the
    /// endpoint has that shape.
    pub fn error(status: u16, reason: &'static str, message: &str, kind: &str) -> Response {
        let body = JsonValue::Object(vec![(
            "error".to_string(),
            JsonValue::Object(vec![
                ("message".to_string(), JsonValue::String(message.to_string())),
                ("type".to_string(), JsonValue::String(kind.to_string())),
            ]),
        )])
        .write();
        Response::json(status, reason, body)
    }

    /// The response with a header added.
    pub fn with_header(mut self, name: &str, value: &str) -> Response {
        self.headers.push((name.to_string(), value.to_string()));
        self
    }

    /// Writes the response to the socket.
    ///
    /// The body is written in one go: the endpoint answers a short body, and
    /// the length of the body is in the header, so a client knows when the
    /// answer is complete.
    pub fn write_to(&self, out: &mut impl Write) -> std::io::Result<()> {
        let mut head = format!("HTTP/1.1 {} {}\r\n", self.status, self.reason);
        head.push_str(&format!("Content-Type: {}\r\n", self.content_type));
        head.push_str(&format!("Content-Length: {}\r\n", self.body.len()));
        head.push_str("Connection: close\r\n");
        for (name, value) in &self.headers {
            head.push_str(&format!("{name}: {value}\r\n"));
        }
        head.push_str("\r\n");
        out.write_all(head.as_bytes())?;
        out.write_all(self.body.as_bytes())?;
        out.flush()
    }
}

/// The header of a stream of events.
///
/// The body is written with the chunked transfer encoding, so a client knows
/// where the stream ends without waiting for the connection to close, and a
/// strict client reads it as it reads any other chunked answer.
pub fn stream_header() -> String {
    let mut head = String::from("HTTP/1.1 200 OK\r\n");
    head.push_str("Content-Type: text/event-stream\r\n");
    head.push_str("Cache-Control: no-cache\r\n");
    head.push_str("Transfer-Encoding: chunked\r\n");
    head.push_str("Connection: close\r\n");
    head.push_str("\r\n");
    head
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_error_of_the_endpoint_has_the_openai_shape() {
        let response = Response::error(400, "Bad Request", "the body is not JSON", "invalid_request_error");
        assert_eq!(response.status, 400);
        let value = qwen_sm89_runner::json::parse(&response.body).expect("the body is JSON");
        let error = value.get("error").expect("the body holds an error");
        assert_eq!(
            error.get("message").and_then(|m| m.as_str()),
            Some("the body is not JSON")
        );
        assert_eq!(
            error.get("type").and_then(|m| m.as_str()),
            Some("invalid_request_error")
        );
    }

    #[test]
    fn the_response_carries_its_length() {
        let response = Response::json(200, "OK", "{}".to_string());
        let mut out: Vec<u8> = Vec::new();
        response.write_to(&mut out).expect("the response is written");
        let text = String::from_utf8(out).expect("the response is text");
        assert!(text.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(text.contains("Content-Length: 2\r\n"));
        assert!(text.ends_with("\r\n\r\n{}"));
    }
}
