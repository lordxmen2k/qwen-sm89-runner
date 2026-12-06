//! The interface of the product.
//!
//! Everything the interface shows is computed outside a widget, so that it
//! can be tested without a display. This module holds the theme and the view
//! model; the eframe application comes later.

pub mod theme;
pub mod view_model;
