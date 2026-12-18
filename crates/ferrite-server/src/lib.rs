#![forbid(unsafe_code)]

pub mod api;
pub mod router;

pub use router::{AppState, build_router};
