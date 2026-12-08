//! The interface of the product.
//!
//! Everything the interface shows is computed outside a widget, so that it
//! can be tested without a display. This module holds the theme and the view
//! model, and the eframe application that paints what they produce.

pub mod about;
pub mod app;
pub mod run_tab;
pub mod theme;
pub mod trace_tab;
pub mod view_model;
