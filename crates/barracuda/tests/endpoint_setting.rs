// The endpoint the product listens on. It is a setting the user edits, it is
// kept in the settings file, and it is used from the moment it is applied: an
// endpoint that changes on every run is what the setting exists to stop.

use barracuda::persist::Settings;
use barracuda::server::{endpoint_of, Endpoint, Server, ServerError, DEFAULT_BIND};
use barracuda::ui::app::BarracudaApp;
use std::sync::Arc;

#[test]
fn an_address_and_a_port_are_an_endpoint() {
    let endpoint = Endpoint::parse("127.0.0.1:8080").expect("an address and a port");
    assert_eq!(
        endpoint,
        Endpoint {
            bind: "127.0.0.1".to_string(),
            port: Some(8080)
        }
    );
}

#[test]
fn a_port_alone_is_a_port_on_the_loopback_address() {
    let endpoint = Endpoint::parse(" 8080 ").expect("a port alone");
    assert_eq!(
        endpoint,
        Endpoint {
            bind: DEFAULT_BIND.to_string(),
            port: Some(8080)
        }
    );
}

#[test]
fn an_address_in_brackets_is_an_ipv6_endpoint() {
    let endpoint = Endpoint::parse("[::1]:8080").expect("an IPv6 address and a port");
    assert_eq!(
        endpoint,
        Endpoint {
            bind: "::1".to_string(),
            port: Some(8080)
        }
    );
}

#[test]
fn a_port_of_zero_is_refused() {
    // Zero is a port the operating system chooses, which is exactly what this
    // setting exists to stop.
    let reason = Endpoint::parse("127.0.0.1:0").expect_err("a port of 0 is not an endpoint");
    assert!(matches!(reason, ServerError::Configuration(_)), "{reason}");
    assert!(reason.to_string().contains('0'), "{reason}");
}

#[test]
fn a_port_that_is_not_a_number_is_refused() {
    let reason = Endpoint::parse("127.0.0.1:http").expect_err("a port is a number");
    assert!(reason.to_string().contains("http"), "{reason}");
}

#[test]
fn a_port_above_the_last_port_is_refused() {
    assert!(Endpoint::parse("127.0.0.1:65536").is_err());
}

#[test]
fn an_address_that_is_not_an_address_is_refused() {
    let reason = Endpoint::parse("not an address:8080").expect_err("an address is an address");
    assert!(reason.to_string().contains("not an address"), "{reason}");
}

#[test]
fn an_empty_text_is_not_an_endpoint() {
    let reason = Endpoint::parse("   ").expect_err("an empty text is not an endpoint");
    assert!(reason.to_string().contains("empty"), "{reason}");
}

#[test]
fn the_text_of_an_endpoint_is_what_it_is_typed_as() {
    for text in ["127.0.0.1:8080", "[::1]:8080"] {
        let endpoint = Endpoint::parse(text).expect("an endpoint");
        assert_eq!(endpoint.text(), text);
    }
    assert_eq!(
        Endpoint::parse("8080").expect("a port alone").text(),
        format!("{DEFAULT_BIND}:8080")
    );
}

#[test]
fn the_endpoint_of_the_settings_is_the_one_that_is_used() {
    let endpoint = endpoint_of(Some("127.0.0.1:9999")).expect("the endpoint of the settings");
    assert_eq!(
        endpoint,
        Endpoint {
            bind: "127.0.0.1".to_string(),
            port: Some(9999)
        },
        "what the user chose is what the product listens on"
    );
}

#[test]
fn no_endpoint_in_the_settings_is_the_endpoint_of_the_environment() {
    assert_eq!(
        endpoint_of(None).expect("the environment is read"),
        Endpoint::from_env().expect("the environment is read")
    );
    assert_eq!(
        endpoint_of(Some("   ")).expect("an empty setting is no setting"),
        Endpoint::from_env().expect("the environment is read")
    );
}

#[test]
fn an_endpoint_of_the_settings_that_is_not_an_endpoint_is_refused() {
    assert!(endpoint_of(Some("nonsense")).is_err());
}

// ---------------------------------------------------------------------
// The window: the endpoint is applied at once and kept.
// ---------------------------------------------------------------------

/// A window that serves an endpoint of its own, on a port the system chose.
fn window_with_an_endpoint(
    dir: &std::path::Path,
) -> (Arc<barracuda::runtime::Runtime>, BarracudaApp) {
    let runtime = Arc::new(barracuda::runtime::Runtime::new());
    let server = Server::start_at(
        Arc::clone(&runtime),
        Endpoint {
            bind: "127.0.0.1".to_string(),
            port: None,
        },
        dir.join("endpoint.txt"),
    )
    .expect("the endpoint of the product starts");
    let app = BarracudaApp::new(
        Arc::clone(&runtime),
        Some(server),
        None,
        Settings::default(),
        dir.join("settings.json"),
        None,
    );
    (runtime, app)
}

#[test]
fn an_endpoint_that_is_applied_is_the_endpoint_that_serves() {
    let dir = tempfile::tempdir().unwrap();
    let (_runtime, mut app) = window_with_an_endpoint(dir.path());
    let before = app.base_url().expect("an endpoint is running");

    app.apply_endpoint("127.0.0.1:8123");

    let after = app.base_url().expect("an endpoint is running");
    assert_ne!(before, after, "the endpoint moved");
    assert!(
        after.contains(":8123"),
        "the endpoint listens where it was told: {after}"
    );
    assert_eq!(
        app.settings().endpoint.as_deref(),
        Some("127.0.0.1:8123"),
        "the endpoint is kept for the next run"
    );
    assert!(
        std::fs::read_to_string(dir.path().join("endpoint.txt"))
            .expect("the file of the endpoint is written")
            .contains(":8123"),
        "the file names the endpoint that is running"
    );
}

#[test]
fn the_client_of_the_window_follows_the_endpoint_that_was_applied() {
    let dir = tempfile::tempdir().unwrap();
    let (_runtime, mut app) = window_with_an_endpoint(dir.path());

    app.apply_endpoint("127.0.0.1:8124");

    let endpoint = app
        .client_endpoint()
        .expect("the window holds a client of the endpoint");
    assert!(
        endpoint.base.contains(":8124"),
        "the client talks to the endpoint that is running: {}",
        endpoint.base
    );
    assert!(app.client_problem().is_none());
}

#[test]
fn a_text_that_is_not_an_endpoint_leaves_the_endpoint_that_serves_alone() {
    let dir = tempfile::tempdir().unwrap();
    let (_runtime, mut app) = window_with_an_endpoint(dir.path());
    let before = app.base_url().expect("an endpoint is running");

    app.apply_endpoint("nonsense");

    assert_eq!(app.base_url().as_deref(), Some(before.as_str()));
    assert!(app.settings().endpoint.is_none(), "nothing was written");
    assert!(
        app.notice().is_some_and(|notice| !notice.is_empty()),
        "the window says why: {:?}",
        app.notice()
    );
}

#[test]
fn a_port_that_is_taken_leaves_the_endpoint_that_serves_alone() {
    let dir = tempfile::tempdir().unwrap();
    let taken = std::net::TcpListener::bind("127.0.0.1:0").expect("a port is taken");
    let port = taken.local_addr().expect("the port is known").port();
    let (_runtime, mut app) = window_with_an_endpoint(dir.path());
    let before = app.base_url().expect("an endpoint is running");

    app.apply_endpoint(&format!("127.0.0.1:{port}"));

    assert_eq!(
        app.base_url().as_deref(),
        Some(before.as_str()),
        "the endpoint that serves keeps serving"
    );
    assert!(app.settings().endpoint.is_none(), "nothing was written");
    assert!(
        app.notice()
            .is_some_and(|notice| notice.contains(&port.to_string())),
        "the window says which port could not be bound: {:?}",
        app.notice()
    );
}

#[test]
fn going_back_to_a_free_port_forgets_the_endpoint_that_was_kept() {
    let dir = tempfile::tempdir().unwrap();
    let (_runtime, mut app) = window_with_an_endpoint(dir.path());
    app.apply_endpoint("127.0.0.1:8125");

    app.use_default_endpoint();

    assert!(app.settings().endpoint.is_none());
    assert!(
        app.base_url().is_some(),
        "the product still serves an endpoint"
    );
}
