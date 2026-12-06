use std::collections::BTreeMap;

use crate::error::GgufError;
use crate::reader::Reader;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    Array(Vec<Value>),
}

impl Value {
    pub(crate) fn read(r: &mut Reader) -> Result<Value, GgufError> {
        let ty = r.u32()?;
        Self::read_payload(r, ty)
    }

    pub(crate) fn read_payload(r: &mut Reader, ty: u32) -> Result<Value, GgufError> {
        Ok(match ty {
            0 => Value::U8(r.u8()?),
            1 => Value::I8(r.i8()?),
            2 => Value::U16(r.u16()?),
            3 => Value::I16(r.i16()?),
            4 => Value::U32(r.u32()?),
            5 => Value::I32(r.i32()?),
            6 => Value::F32(r.f32()?),
            7 => Value::Bool(r.u8()? != 0),
            8 => Value::String(r.string()?),
            9 => {
                let elem_ty = r.u32()?;
                let count = r.u64()? as usize;
                let mut items = Vec::with_capacity(count.min(1024));
                for _ in 0..count {
                    items.push(Self::read_payload(r, elem_ty)?);
                }
                Value::Array(items)
            }
            10 => Value::U64(r.u64()?),
            11 => Value::I64(r.i64()?),
            12 => Value::F64(r.f64()?),
            other => return Err(GgufError::UnknownValueType(other)),
        })
    }
}

#[derive(Debug, Default, Clone)]
pub struct Metadata {
    map: BTreeMap<String, Value>,
}

impl Metadata {
    pub(crate) fn insert(&mut self, key: String, value: Value) {
        self.map.insert(key, value);
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.map.get(key)
    }

    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.map.keys().map(|k| k.as_str())
    }

    pub fn u32(&self, key: &str) -> Result<u32, GgufError> {
        match self.get(key) {
            Some(Value::U32(v)) => Ok(*v),
            Some(_) => Err(GgufError::WrongType(key.to_owned())),
            None => Err(GgufError::MissingKey(key.to_owned())),
        }
    }

    pub fn f32(&self, key: &str) -> Result<f32, GgufError> {
        match self.get(key) {
            Some(Value::F32(v)) => Ok(*v),
            Some(_) => Err(GgufError::WrongType(key.to_owned())),
            None => Err(GgufError::MissingKey(key.to_owned())),
        }
    }

    /// Returns the f32 at `key`, accepting either an F32 or an F64 metadata
    /// value, or `default` when the key is absent or has another type.
    pub fn f32_or(&self, key: &str, default: f32) -> f32 {
        match self.get(key) {
            Some(Value::F32(v)) => *v,
            Some(Value::F64(v)) => *v as f32,
            _ => default,
        }
    }

    pub fn u32_or(&self, key: &str, default: u32) -> u32 {
        self.u32(key).unwrap_or(default)
    }

    pub fn str(&self, key: &str) -> Result<&str, GgufError> {
        match self.get(key) {
            Some(Value::String(v)) => Ok(v.as_str()),
            Some(_) => Err(GgufError::WrongType(key.to_owned())),
            None => Err(GgufError::MissingKey(key.to_owned())),
        }
    }

    pub fn array(&self, key: &str) -> Result<&[Value], GgufError> {
        match self.get(key) {
            Some(Value::Array(v)) => Ok(v.as_slice()),
            Some(_) => Err(GgufError::WrongType(key.to_owned())),
            None => Err(GgufError::MissingKey(key.to_owned())),
        }
    }
}
