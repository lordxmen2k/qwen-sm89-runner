//! A loopback HTTP listener for the tests that prove what reaches the wire.
//!
//! The tests never depend on a network: they start a listener on the loopback
//! interface, let curl talk to it, and read back the requests it made.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread;

/// A listener that answers a fixed number of requests and then stops.
pub struct Listener {
    /// The base URL of the listener, without a trailing slash.
    pub base: String,
    /// The requests it was asked, in order.
    requests: thread::JoinHandle<Vec<String>>,
}

impl Listener {
    /// Start a listener that answers `count` requests with `answer`.
    ///
    /// `count` must be the number of requests the code under test really
    /// makes: a listener that waits for one request more than it gets would
    /// never answer [`Listener::asked`].
    pub fn start<F>(count: usize, mut answer: F) -> Listener
    where
        F: FnMut(&str) -> Vec<u8> + Send + 'static,
    {
        let listener =
            TcpListener::bind("127.0.0.1:0").expect("the loopback interface is available");
        let port = listener
            .local_addr()
            .expect("the listener has an address")
            .port();
        let requests = thread::spawn(move || {
            let mut seen: Vec<String> = Vec::new();
            for _ in 0..count {
                let Ok((mut stream, _)) = listener.accept() else {
                    break;
                };
                let request = read_head(&mut stream);
                let response = answer(&request);
                let _ = stream.write_all(&response);
                let _ = stream.flush();
                seen.push(request);
            }
            seen
        });
        Listener {
            base: format!("http://127.0.0.1:{port}"),
            requests,
        }
    }

    /// The requests the listener was asked, once it has answered them all.
    pub fn asked(self) -> Vec<String> {
        self.requests.join().unwrap_or_default()
    }
}

/// Read a request head: everything up to the blank line that ends it.
fn read_head(stream: &mut std::net::TcpStream) -> String {
    let mut buffer: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 1024];
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(count) => {
                buffer.extend_from_slice(&chunk[..count]);
                if buffer.windows(4).any(|window| window == b"\r\n\r\n")
                    || buffer.len() > 64 * 1024
                {
                    break;
                }
            }
            Err(_) => break,
        }
    }
    String::from_utf8_lossy(&buffer).into_owned()
}

/// A response with a status line and a body.
///
/// A HEAD is answered with the headers alone, as a server must: curl reads a
/// body that follows the headers of a HEAD as the beginning of the next
/// response.
pub fn reply(status: &str, body: &[u8], request: &str) -> Vec<u8> {
    let head_only = request.starts_with("HEAD ");
    let mut out = format!(
        "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    )
    .into_bytes();
    if !head_only {
        out.extend_from_slice(body);
    }
    out
}
