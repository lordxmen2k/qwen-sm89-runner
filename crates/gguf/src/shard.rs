use std::path::{Path, PathBuf};

use memmap2::Mmap;

use crate::error::GgufError;
use crate::lib_parse::parse;
use crate::GgufFile;

pub struct Shard {
    pub path: PathBuf,
    pub file: GgufFile,
    pub data_start: u64,
    mmap: Mmap,
}

impl Shard {
    pub fn open(path: &Path) -> Result<Shard, GgufError> {
        let f = std::fs::File::open(path)?;
        // SAFETY: the file is opened read-only and nothing writes through this mapping.
        let mmap = unsafe { Mmap::map(&f)? };
        let file = parse(&mmap)?;
        let data_start = align_up(file.header_end, file.alignment);
        Ok(Shard { path: path.to_owned(), file, data_start, mmap })
    }

    pub fn bytes(&self) -> &[u8] {
        &self.mmap
    }
}

pub fn align_up(value: u64, alignment: u64) -> u64 {
    if alignment == 0 {
        return value;
    }
    (value + alignment - 1) / alignment * alignment
}
