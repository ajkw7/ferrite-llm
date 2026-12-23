#![forbid(unsafe_code)]

pub mod api;
pub mod auth;
pub mod router;

pub use auth::ApiKey;
pub use router::{AppState, DEFAULT_MAX_PROMPT_BYTES, build_router};
