use thiserror::Error;

#[derive(Debug, Error)]
pub enum GgufError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("invalid GGUF magic bytes (expected b\"GGUF\")")]
    InvalidMagic,

    #[error("unsupported GGUF version: {0} (supported: 2, 3)")]
    UnsupportedVersion(u32),

    #[error("unexpected end of file while reading {0}")]
    UnexpectedEof(&'static str),

    #[error("invalid UTF-8 string in GGUF metadata or tensor name: {0}")]
    InvalidUtf8(#[from] std::string::FromUtf8Error),

    #[error("unknown GGUF metadata value type id: {0}")]
    UnknownValueType(u32),

    #[error("unknown GGML tensor type id: {0}")]
    UnknownGgmlType(u32),

    #[error("unsupported GGML tensor type: {0}")]
    UnsupportedGgmlType(String),

    #[error("missing required metadata key: {0}")]
    MissingMetadata(String),

    #[error("invalid metadata value for key '{key}': {reason}")]
    InvalidMetadata { key: String, reason: String },

    #[error("tensor not found: {0}")]
    TensorNotFound(String),

    #[error("tensor '{name}' out of bounds: offset={offset}, size={size}, file_len={file_len}")]
    TensorOutOfBounds {
        name: String,
        offset: usize,
        size: usize,
        file_len: usize,
    },

    #[error("integer overflow while computing {0}")]
    Overflow(&'static str),

    #[error("invalid alignment value: {0} (must be non-zero power of two)")]
    InvalidAlignment(usize),
}
