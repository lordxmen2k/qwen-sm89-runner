pub mod error;
mod metadata;
mod model;
mod reader;
mod shard;
mod tensor;

pub use error::GgufError;
pub use metadata::{Metadata, Value};
pub use model::{GgufModel, TensorFault, TensorRef};
pub use shard::{align_up, Shard};
pub use tensor::TensorInfo;

mod lib_parse {
    pub(crate) use crate::parse;
}

use reader::Reader;

#[derive(Debug)]
pub struct GgufFile {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata: Metadata,
    pub tensors: Vec<TensorInfo>,
    pub alignment: u64,
    pub header_end: u64,
}

pub fn parse(bytes: &[u8]) -> Result<GgufFile, GgufError> {
    let mut r = Reader::new(bytes);
    let magic = r.take(4)?;
    if magic != b"GGUF".as_slice() {
        return Err(GgufError::BadMagic);
    }
    let version = r.u32()?;
    if version != 3 {
        return Err(GgufError::UnsupportedVersion(version));
    }
    let tensor_count = r.u64()?;
    let kv_count = r.u64()?;

    let mut metadata = Metadata::default();
    for _ in 0..kv_count {
        let key = r.string()?;
        let value = Value::read(&mut r)?;
        metadata.insert(key, value);
    }

    let mut tensors = Vec::with_capacity((tensor_count as usize).min(4096));
    for _ in 0..tensor_count {
        tensors.push(TensorInfo::read(&mut r)?);
    }

    let alignment = match metadata.u32("general.alignment") {
        Ok(v) if v > 0 => v as u64,
        _ => 32,
    };
    let header_end = r.position() as u64;

    Ok(GgufFile { version, tensor_count, metadata, tensors, alignment, header_end })
}
