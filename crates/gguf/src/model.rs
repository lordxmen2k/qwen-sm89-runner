use std::path::Path;

use quant::byte_len;

use crate::error::GgufError;
use crate::metadata::Metadata;
use crate::shard::Shard;
use crate::tensor::TensorInfo;

pub struct TensorRef<'a> {
    pub info: &'a TensorInfo,
    pub data: &'a [u8],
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
