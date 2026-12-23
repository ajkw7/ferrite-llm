use std::fmt;

use crate::error::GgufError;

/// GGML quantization / tensor element formats supported by ferrite-llm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q4K = 12,
    Q5K = 13,
    Q6K = 14,
}

impl GgmlType {
    pub fn from_u32(id: u32) -> Result<Self, GgufError> {
        match id {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            12 => Ok(Self::Q4K),
            13 => Ok(Self::Q5K),
            14 => Ok(Self::Q6K),
            other => Err(GgufError::UnknownGgmlType(other)),
        }
    }

    pub fn id(self) -> u32 {
        self as u32
    }

    /// Number of logical scalar elements per quantization block.
    pub fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 => 1,
            Self::Q4_0 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 => 32,
            Self::Q4K | Self::Q5K | Self::Q6K => 256,
        }
    }

    /// Encoded size in bytes per quantization block.
    pub fn type_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
            // 2-byte f16 scale + 16 bytes packed 4-bit weights (32 elems)
            Self::Q4_0 => 18,
            // 2-byte f16 scale + 4 bytes of high bits + 16 bytes of low nibbles
            Self::Q5_0 => 22,
            // As Q5_0, with a 2-byte f16 offset after the scale
            Self::Q5_1 => 24,
            // 2-byte f16 scale + 2-byte f16 offset scale + 12 bytes with 8 pairs of 6-bit scale and
            // offset + 128 bytes of low nibbles (256 elems)
            Self::Q4K => 144,
            // As Q4_K, with 32 bytes of high bits before the nibbles
            Self::Q5K => 176,
            // 128 bytes of low nibbles + 64 bytes of high bit pairs + 16 signed i8 scales
            // + 2-byte f16 scale (256 elems)
            Self::Q6K => 210,
            // 2-byte f16 scale + 32 bytes signed i8 weights (32 elems)
            Self::Q8_0 => 34,
        }
    }

    /// Total encoded byte size for `element_count` elements.
    pub fn byte_size_for_elements(self, element_count: usize) -> Result<usize, GgufError> {
        let bs = self.block_size();
        let blocks = if bs == 1 {
            element_count
        } else {
            if !element_count.is_multiple_of(bs) {
                return Err(GgufError::UnsupportedGgmlType(format!(
                    "{self} requires element count divisible by {bs}, got {element_count}"
                )));
            }
            element_count / bs
        };
        blocks
            .checked_mul(self.type_size())
            .ok_or(GgufError::Overflow("tensor byte size"))
    }
}

impl fmt::Display for GgmlType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::F32 => write!(f, "F32"),
            Self::F16 => write!(f, "F16"),
            Self::Q4_0 => write!(f, "Q4_0"),
            Self::Q5_0 => write!(f, "Q5_0"),
            Self::Q5_1 => write!(f, "Q5_1"),
            Self::Q8_0 => write!(f, "Q8_0"),
            Self::Q4K => write!(f, "Q4_K"),
            Self::Q5K => write!(f, "Q5_K"),
            Self::Q6K => write!(f, "Q6_K"),
        }
    }
}

/// GGUF v2/v3 metadata value types.
#[derive(Debug, Clone, PartialEq)]
pub enum MetadataValue {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Array(Vec<MetadataValue>),
    Uint64(u64),
    Int64(i64),
    Float64(f64),
}

impl MetadataValue {
    pub fn type_id(&self) -> u32 {
        match self {
            Self::Uint8(_) => 0,
            Self::Int8(_) => 1,
            Self::Uint16(_) => 2,
            Self::Int16(_) => 3,
            Self::Uint32(_) => 4,
            Self::Int32(_) => 5,
            Self::Float32(_) => 6,
            Self::Bool(_) => 7,
            Self::String(_) => 8,
            Self::Array(_) => 9,
            Self::Uint64(_) => 10,
            Self::Int64(_) => 11,
            Self::Float64(_) => 12,
        }
    }

    pub fn as_u32(&self) -> Option<u32> {
        match self {
            Self::Uint8(v) => Some(*v as u32),
            Self::Uint16(v) => Some(*v as u32),
            Self::Uint32(v) => Some(*v),
            Self::Int32(v) if *v >= 0 => Some(*v as u32),
            Self::Uint64(v) => u32::try_from(*v).ok(),
            Self::Int64(v) if *v >= 0 => u32::try_from(*v).ok(),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        match self {
            Self::Uint8(v) => Some(*v as usize),
            Self::Uint16(v) => Some(*v as usize),
            Self::Uint32(v) => Some(*v as usize),
            Self::Int32(v) if *v >= 0 => Some(*v as usize),
            Self::Uint64(v) => usize::try_from(*v).ok(),
            Self::Int64(v) if *v >= 0 => usize::try_from(*v).ok(),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::Float32(v) => Some(*v),
            Self::Float64(v) => Some(*v as f32),
            Self::Int32(v) => Some(*v as f32),
            Self::Uint32(v) => Some(*v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[MetadataValue]> {
        match self {
            Self::Array(arr) => Some(arr.as_slice()),
            _ => None,
        }
    }
}

/// Tensor descriptor stored in the GGUF header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    /// Dimensions in GGUF order (innermost / contiguous dimension first).
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    /// Offset relative to the start of the aligned tensor data section.
    pub offset: u64,
}

impl TensorInfo {
    pub fn element_count(&self) -> Result<usize, GgufError> {
        let mut count: usize = 1;
        for &d in &self.dims {
            let dim = usize::try_from(d).map_err(|_| GgufError::Overflow("tensor dimension"))?;
            count = count
                .checked_mul(dim)
                .ok_or(GgufError::Overflow("tensor element count"))?;
        }
        Ok(count)
    }

    pub fn byte_size(&self) -> Result<usize, GgufError> {
        let elements = self.element_count()?;
        self.ggml_type.byte_size_for_elements(elements)
    }
}

/// Align `offset` up to the nearest multiple of `alignment`.
pub fn align_up(offset: usize, alignment: usize) -> Result<usize, GgufError> {
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(GgufError::InvalidAlignment(alignment));
    }
    let rem = offset % alignment;
    if rem == 0 {
        Ok(offset)
    } else {
        offset
            .checked_add(alignment - rem)
            .ok_or(GgufError::Overflow("tensor data alignment"))
    }
}
