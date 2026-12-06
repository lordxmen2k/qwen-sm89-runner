use thiserror::Error;

#[derive(Debug, Error)]
pub enum GgufError {
    #[error("bad magic: expected GGUF")]
    BadMagic,
    #[error("unsupported GGUF version {0}")]
    UnsupportedVersion(u32),
    #[error("unexpected end of file")]
    Truncated,
    #[error("unknown metadata value type {0}")]
    UnknownValueType(u32),
    #[error("metadata key {0} is missing")]
    MissingKey(String),
    #[error("metadata key {0} has the wrong type")]
    WrongType(String),
    #[error("invalid utf-8 in string")]
    InvalidUtf8,
    #[error("unknown tensor type id {0}")]
    UnknownTensorType(u32),
    #[error("malformed split shard file name")]
    BadShardName,
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}
