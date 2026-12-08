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

/// The tensor types this build decodes.
///
/// The ids, the block sizes and the block byte sizes are ggml's own, read from
/// `ggml/include/ggml.h` and `ggml/src/ggml-common.h`; they are never guessed,
/// because a wrong id makes a model decode as a quantisation it does not hold.
/// A type that is not listed here is refused, and the refusal names the id.
///
/// The variant names are ggml's spellings, so a name in a log or an error is
/// the name the rest of the ecosystem uses.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Iq3Xxs,
    Iq4Nl,
    Iq3S,
    Iq4Xs,
    Bf16,
}

impl GgmlType {
    pub fn from_id(id: u32) -> Result<GgmlType, QuantError> {
        Ok(match id {
            0 => GgmlType::F32,
            1 => GgmlType::F16,
            2 => GgmlType::Q4_0,
            3 => GgmlType::Q4_1,
            6 => GgmlType::Q5_0,
            7 => GgmlType::Q5_1,
            8 => GgmlType::Q8_0,
            10 => GgmlType::Q2K,
            11 => GgmlType::Q3K,
            12 => GgmlType::Q4K,
            13 => GgmlType::Q5K,
            14 => GgmlType::Q6K,
            18 => GgmlType::Iq3Xxs,
            20 => GgmlType::Iq4Nl,
            21 => GgmlType::Iq3S,
            23 => GgmlType::Iq4Xs,
            30 => GgmlType::Bf16,
            other => return Err(QuantError::UnknownType(other)),
        })
    }

    pub fn id(self) -> u32 {
        match self {
            GgmlType::F32 => 0,
            GgmlType::F16 => 1,
            GgmlType::Q4_0 => 2,
            GgmlType::Q4_1 => 3,
            GgmlType::Q5_0 => 6,
            GgmlType::Q5_1 => 7,
            GgmlType::Q8_0 => 8,
            GgmlType::Q2K => 10,
            GgmlType::Q3K => 11,
            GgmlType::Q4K => 12,
            GgmlType::Q5K => 13,
            GgmlType::Q6K => 14,
            GgmlType::Iq3Xxs => 18,
            GgmlType::Iq4Nl => 20,
            GgmlType::Iq3S => 21,
            GgmlType::Iq4Xs => 23,
            GgmlType::Bf16 => 30,
        }
    }

    pub fn block_size(self) -> usize {
        match self {
            GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16 => 1,
            GgmlType::Q4_0
            | GgmlType::Q4_1
            | GgmlType::Q5_0
            | GgmlType::Q5_1
            | GgmlType::Q8_0
            | GgmlType::Iq4Nl => 32,
            GgmlType::Q2K
            | GgmlType::Q3K
            | GgmlType::Q4K
            | GgmlType::Q5K
            | GgmlType::Q6K
            | GgmlType::Iq3Xxs
            | GgmlType::Iq3S
            | GgmlType::Iq4Xs => 256,
        }
    }

    pub fn type_size(self) -> usize {
        match self {
            GgmlType::F32 => 4,
            GgmlType::F16 => 2,
            GgmlType::Bf16 => 2,
            GgmlType::Q4_0 => 18,
            GgmlType::Q4_1 => 20,
            GgmlType::Q5_0 => 22,
            GgmlType::Q5_1 => 24,
            GgmlType::Q8_0 => 34,
            GgmlType::Q2K => 84,
            GgmlType::Q3K => 110,
            GgmlType::Q4K => 144,
            GgmlType::Q5K => 176,
            GgmlType::Q6K => 210,
            GgmlType::Iq3Xxs => 98,
            GgmlType::Iq4Nl => 18,
            GgmlType::Iq3S => 110,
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
