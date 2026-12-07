//! Shared, GUI-free building blocks of the sm_89 runner.
//!
//! This library target exists so that `crates/barracuda` can reuse the model
//! reference resolver and the digest checker instead of carrying a second copy
//! of them. The binary in `src/main.rs` uses this same library.

pub mod chat;
pub mod hf;
pub mod json;
pub mod model_ref;
pub mod sha256;

#[cfg(test)]
mod test_http;
