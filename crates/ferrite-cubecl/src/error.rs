use thiserror::Error;

/// Errors returned by the CubeCL GPU backend.
#[derive(Debug, Error)]
pub enum CubeError {
    #[error("no usable CubeCL GPU device found: {0}")]
    NoDevice(String),

    #[error("unsupported weight type for CubeCL backend: {0}")]
    UnsupportedWeightType(String),

    #[error("invalid tensor shape for '{name}': {reason}")]
    InvalidShape { name: String, reason: String },

    #[error("missing tensor '{0}'")]
    MissingTensor(String),

    #[error("KV cache mismatch: {0}")]
    KvMismatch(String),

    #[error("CubeCL launch error: {0}")]
    Launch(String),

    #[error("CubeCL readback error: {0}")]
    Readback(String),
}
