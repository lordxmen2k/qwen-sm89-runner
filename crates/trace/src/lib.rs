//! The Barracuda event spine.
//!
//! Typed events, a registry of traces, a bounded per-trace log and a
//! notification path to the UI. This crate depends on nothing but the
//! standard library: it must never learn what a widget is.

pub mod event;
pub mod registry;

pub use event::{Event, EventKind, Level, SourceKind, TraceId, TuneCandidate};
pub use registry::{TraceHandle, TraceRegistry, TraceUpdate};

/// The largest number of events a single trace keeps.
pub const TRACE_EVENT_CAPACITY: usize = 10_000;
