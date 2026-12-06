use thiserror::Error;

#[derive(Debug, Error)]
pub enum TokenizerError {
    #[error("metadata key {0} is missing or malformed")]
    Metadata(String),
    #[error("malformed merge entry {0:?}, expected \"left right\"")]
    BadMerge(String),
    #[error("token {0:?} is not in the vocabulary")]
    UnknownToken(String),
    #[error("token id {0} is out of range")]
    UnknownId(u32),
    #[error("decoded bytes are not valid utf-8")]
    InvalidUtf8,
    #[error("pre-tokenizer regex error: {0}")]
    Regex(String),
}
