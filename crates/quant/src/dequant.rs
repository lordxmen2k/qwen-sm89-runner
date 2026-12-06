use crate::types::{GgmlType, QuantError};

pub fn dequantize(_ty: GgmlType, _src: &[u8], _dst: &mut [f32]) -> Result<(), QuantError> {
    Err(QuantError::UnknownType(u32::MAX))
}
