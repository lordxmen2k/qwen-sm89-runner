use crate::error::GgufError;
use crate::reader::Reader;

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64,
}

impl TensorInfo {
    pub(crate) fn read(r: &mut Reader) -> Result<TensorInfo, GgufError> {
        let name = r.string()?;
        let n_dims = r.u32()? as usize;
        let mut dims = Vec::with_capacity(n_dims.min(8));
        for _ in 0..n_dims {
            dims.push(r.u64()?);
        }
        let ggml_type = r.u32()?;
        let offset = r.u64()?;
        Ok(TensorInfo { name, dims, ggml_type, offset })
    }

    pub fn element_count(&self) -> u64 {
        self.dims.iter().product()
    }
}
