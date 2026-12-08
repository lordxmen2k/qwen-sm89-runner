use std::path::Path;

use quant::{byte_len, QuantError};

use crate::error::GgufError;
use crate::metadata::Metadata;
use crate::shard::Shard;
use crate::tensor::TensorInfo;

pub struct TensorRef<'a> {
    pub info: &'a TensorInfo,
    pub data: &'a [u8],
}

/// Why the data of a tensor cannot be read out of the file it is in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorFault {
    /// The file ends before the tensor does: it holds `file_len` bytes, and the
    /// tensor starts at `offset` and is `len` bytes long.
    Truncated { offset: u64, len: u64, file_len: u64 },
    /// The tensor holds a number of elements that is not a multiple of the
    /// block size of its type, so its length cannot be said.
    NotBlockAligned { count: u64, block: usize },
}

pub struct GgufModel {
    shards: Vec<Shard>,
}

impl GgufModel {
    pub fn open(path: &Path) -> Result<GgufModel, GgufError> {
        let first = Shard::open(path)?;
        let count = match first.file.metadata.u32("general.split.count") {
            Ok(v) => v as usize,
            Err(_) => 1,
        };

        let mut shards = Vec::new();
        if count <= 1 {
            shards.push(first);
        } else {
            let dir = path.parent().unwrap_or_else(|| Path::new("."));
            let stem = split_stem(path)?;
            for i in 1..=count {
                let name = format!("{stem}-{i:05}-of-{count:05}.gguf");
                shards.push(Shard::open(&dir.join(name))?);
            }
        }
        Ok(GgufModel { shards })
    }

    pub fn metadata(&self) -> &Metadata {
        &self.shards[0].file.metadata
    }

    /// Opens the same model again, from the same files.
    ///
    /// A caller that has to keep the weights of a model while something else
    /// owns the model itself -- an engine that streams weights out of the file
    /// -- opens its own mapping instead of borrowing one, because a borrow
    /// would tie the two together for as long as both live.
    pub fn reopen(&self) -> Result<GgufModel, GgufError> {
        let mut shards = Vec::with_capacity(self.shards.len());
        for shard in &self.shards {
            shards.push(Shard::open(&shard.path)?);
        }
        Ok(GgufModel { shards })
    }

    /// The shards of the model, in the order they were opened.
    ///
    /// A caller that needs the bytes of one tensor many times -- an engine
    /// that streams weights to a device instead of holding them all -- reads
    /// them from here, through `Shard::bytes`, rather than rebuilding the
    /// whole tensor list on every lookup.
    pub fn shards(&self) -> &[Shard] {
        &self.shards
    }

    pub fn tensors(&self) -> Result<Vec<TensorRef<'_>>, GgufError> {
        let mut out = Vec::new();
        for shard in &self.shards {
            for info in &shard.file.tensors {
                let len = byte_len(info.ggml_type, info.element_count())
                    .map_err(|_| GgufError::UnknownTensorType(info.ggml_type))?;
                let start = (shard.data_start + info.offset) as usize;
                let data = shard.bytes().get(start..start + len).ok_or(GgufError::Truncated)?;
                out.push(TensorRef { info, data });
            }
        }
        Ok(out)
    }

    /// The tensor headers of every shard, in the order the shards were opened.
    ///
    /// The header of a file states the type of every tensor whatever the type
    /// is, so this reads a model whose tensors use a type this build does not
    /// decode. `tensors` cannot: it has to say how long the data of a tensor is
    /// before it can hand the bytes over, and one type it does not know makes
    /// the whole list unreadable.
    pub fn tensor_infos(&self) -> Vec<&TensorInfo> {
        self.shards
            .iter()
            .flat_map(|shard| shard.file.tensors.iter())
            .collect()
    }

    /// The tensors whose data cannot be read out of the file, with the reason.
    ///
    /// A tensor of a type this build does not decode is not here: its length
    /// cannot be said, so nothing is claimed about its data, and the reader is
    /// told the type instead. Every other tensor is measured against the file
    /// it sits in, so a file that was cut short is not called whole.
    pub fn unreadable_tensors(&self) -> Vec<(&TensorInfo, TensorFault)> {
        let mut out = Vec::new();
        for shard in &self.shards {
            let file_len = shard.bytes().len() as u64;
            for info in &shard.file.tensors {
                let count = info.element_count();
                let len = match byte_len(info.ggml_type, count) {
                    Ok(len) => len as u64,
                    Err(QuantError::NotBlockAligned(_)) => {
                        let block = quant::block_size(info.ggml_type).unwrap_or(1);
                        out.push((info, TensorFault::NotBlockAligned { count, block }));
                        continue;
                    }
                    // A type this build does not decode, or a type id that is
                    // not a type at all: nothing can be said about the length.
                    Err(_) => continue,
                };
                let offset = shard.data_start + info.offset;
                let fits = match offset.checked_add(len) {
                    Some(end) => end <= file_len,
                    None => false,
                };
                if !fits {
                    out.push((info, TensorFault::Truncated { offset, len, file_len }));
                }
            }
        }
        out
    }

    pub fn tensor(&self, name: &str) -> Result<Option<TensorRef<'_>>, GgufError> {
        Ok(self.tensors()?.into_iter().find(|t| t.info.name == name))
    }
}

fn split_stem(path: &Path) -> Result<String, GgufError> {
    let name = path.file_name().and_then(|n| n.to_str()).ok_or(GgufError::BadShardName)?;
    let of_at = name.rfind("-of-").ok_or(GgufError::BadShardName)?;
    let head = &name[..of_at];
    let dash = head.rfind('-').ok_or(GgufError::BadShardName)?;
    Ok(head[..dash].to_owned())
}
