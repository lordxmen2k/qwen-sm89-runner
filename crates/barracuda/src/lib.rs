//! Barracuda AI Systems Accelerator.
//!
//! The product crate: the hardware probe, the tuning policy, the runtime that
//! runs a model on a worker thread and records every step as a trace, and the
//! model acquisition that feeds the runtime.

pub mod branding;
pub mod download;
pub mod error;
pub mod hardware;
pub mod persist;
pub mod runtime;
pub mod tuning;
pub mod ui;
