use thiserror::Error;

#[derive(Debug, Error, PartialEq)]
pub enum QuantError {
    #[error("unknown ggml type id {0}")]
    UnknownType(u32),
    #[error("source length {got} does not match expected {want} bytes")]
    BadLength { got: usize, want: usize },
    #[error("element count {0} is not a multiple of the block size")]
    NotBlockAligned(u64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    Q4K,
    Q6K,
    Iq4Xs,
}

impl GgmlType {
    pub fn from_id(id: u32) -> Result<GgmlType, QuantError> {
        Ok(match id {
            0 => GgmlType::F32,
            1 => GgmlType::F16,
            12 => GgmlType::Q4K,
            14 => GgmlType::Q6K,
            23 => GgmlType::Iq4Xs,
            other => return Err(QuantError::UnknownType(other)),
        })
    }

    pub fn id(self) -> u32 {
        match self {
            GgmlType::F32 => 0,
            GgmlType::F16 => 1,
            GgmlType::Q4K => 12,
            GgmlType::Q6K => 14,
            GgmlType::Iq4Xs => 23,
        }
    }

    pub fn block_size(self) -> usize {
        match self {
            GgmlType::F32 | GgmlType::F16 => 1,
            GgmlType::Q4K | GgmlType::Q6K | GgmlType::Iq4Xs => 256,
        }
    }

    pub fn type_size(self) -> usize {
        match self {
            GgmlType::F32 => 4,
            GgmlType::F16 => 2,
            GgmlType::Q4K => 144,
            GgmlType::Q6K => 210,
            GgmlType::Iq4Xs => 136,
        }
    }

    pub fn bits_per_weight(self) -> f32 {
        self.type_size() as f32 * 8.0 / self.block_size() as f32
    }
}

pub fn block_size(id: u32) -> Result<usize, QuantError> {
    Ok(GgmlType::from_id(id)?.block_size())
}

pub fn type_size(id: u32) -> Result<usize, QuantError> {
    Ok(GgmlType::from_id(id)?.type_size())
}

pub fn bits_per_weight(id: u32) -> Result<f32, QuantError> {
    Ok(GgmlType::from_id(id)?.bits_per_weight())
}

pub fn byte_len(id: u32, element_count: u64) -> Result<usize, QuantError> {
    let ty = GgmlType::from_id(id)?;
    let block = ty.block_size() as u64;
    if element_count % block != 0 {
        return Err(QuantError::NotBlockAligned(element_count));
    }
    Ok(((element_count / block) * ty.type_size() as u64) as usize)
}
