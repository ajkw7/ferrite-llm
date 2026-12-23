use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;

use crate::error::GgufError;
use crate::types::{GgmlType, MetadataValue, TensorInfo, align_up};

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
pub const DEFAULT_ALIGNMENT: usize = 32;

/// Largest tensor rank in GGML (`GGML_MAX_DIMS`).
const MAX_DIMS: usize = 4;
/// Nesting limit for metadata arrays; model files use at most one level.
const MAX_ARRAY_DEPTH: usize = 8;
/// Smallest encoding of a metadata entry: key length, value type, one-byte value.
const MIN_METADATA_BYTES: usize = 8 + 4 + 1;
/// Smallest encoding of a tensor entry: name length, rank, type, offset.
const MIN_TENSOR_INFO_BYTES: usize = 8 + 4 + 4 + 8;

enum Backing {
    Mmap(Mmap),
    Owned(Vec<u8>),
}

impl Backing {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Mmap(m) => m.as_ref(),
            Self::Owned(v) => v.as_slice(),
        }
    }
}

/// Memory-mapped (or in-memory) GGUF v2/v3 file reader.
pub struct GgufFile {
    backing: Backing,
    version: u32,
    alignment: usize,
    tensor_data_offset: usize,
    metadata: HashMap<String, MetadataValue>,
    tensors: Vec<TensorInfo>,
    tensor_index: HashMap<String, usize>,
}

impl GgufFile {
    /// Open a GGUF file from disk using `memmap2` for zero-copy weight access.
    #[allow(unsafe_code)]
    #[deny(unsafe_op_in_unsafe_fn)]
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, GgufError> {
        let file = File::open(path)?;
        // SAFETY: We treat the mapped file as immutable read-only weight storage.
        // External mutation of an active model file while loaded is outside the
        // safe contract of memory-mapped model loading (same as llama.cpp).
        let mmap = unsafe { Mmap::map(&file)? };
        Self::parse(Backing::Mmap(mmap))
    }

    /// Parse a GGUF file directly from an owned byte buffer.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, GgufError> {
        Self::parse(Backing::Owned(bytes))
    }

    fn parse(backing: Backing) -> Result<Self, GgufError> {
        let mut cursor = Cursor::new(backing.as_slice());

        let magic = cursor.read_bytes(4, "magic")?;
        if magic != GGUF_MAGIC {
            return Err(GgufError::InvalidMagic);
        }

        let version = cursor.read_u32()?;
        if version != 2 && version != 3 {
            return Err(GgufError::UnsupportedVersion(version));
        }

        let tensor_count =
            usize::try_from(cursor.read_u64()?).map_err(|_| GgufError::Overflow("tensor_count"))?;
        let metadata_count = usize::try_from(cursor.read_u64()?)
            .map_err(|_| GgufError::Overflow("metadata_kv_count"))?;

        cursor.check_count(metadata_count, MIN_METADATA_BYTES, "metadata entries")?;
        let mut metadata = HashMap::with_capacity(metadata_count);
        for _ in 0..metadata_count {
            let key = cursor.read_string()?;
            let val_type = cursor.read_u32()?;
            let val = cursor.read_metadata_value(val_type, 0)?;
            metadata.insert(key, val);
        }

        cursor.check_count(tensor_count, MIN_TENSOR_INFO_BYTES, "tensor entries")?;
        let mut tensors = Vec::with_capacity(tensor_count);
        let mut tensor_index = HashMap::with_capacity(tensor_count);
        for i in 0..tensor_count {
            let name = cursor.read_string()?;
            let n_dims = cursor.read_u32()? as usize;
            if n_dims > MAX_DIMS {
                return Err(GgufError::InvalidTensorShape {
                    name,
                    dims: Vec::new(),
                    reason: format!("{n_dims} dimensions (at most {MAX_DIMS})"),
                });
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(cursor.read_u64()?);
            }
            let ggml_type = GgmlType::from_u32(cursor.read_u32()?)?;
            let offset = cursor.read_u64()?;
            tensor_index.insert(name.clone(), i);
            tensors.push(TensorInfo {
                name,
                dims,
                ggml_type,
                offset,
            });
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(MetadataValue::as_usize)
            .unwrap_or(DEFAULT_ALIGNMENT);
        let tensor_data_offset = align_up(cursor.pos, alignment)?;

        let file_len = backing.as_slice().len();
        for info in &tensors {
            // Quantized blocks never span rows.
            let row = info.dims.first().copied().unwrap_or(1);
            if info.dims.contains(&0) || !row.is_multiple_of(info.ggml_type.block_size() as u64) {
                return Err(GgufError::InvalidTensorShape {
                    name: info.name.clone(),
                    dims: info.dims.clone(),
                    reason: format!("not valid for type {}", info.ggml_type),
                });
            }
            let rel_offset =
                usize::try_from(info.offset).map_err(|_| GgufError::Overflow("tensor offset"))?;
            let abs_offset = tensor_data_offset
                .checked_add(rel_offset)
                .ok_or(GgufError::Overflow("tensor absolute offset"))?;
            let size = info.byte_size()?;
            let end = abs_offset
                .checked_add(size)
                .ok_or(GgufError::Overflow("tensor end offset"))?;
            if end > file_len {
                return Err(GgufError::TensorOutOfBounds {
                    name: info.name.clone(),
                    offset: abs_offset,
                    size,
                    file_len,
                });
            }
        }

        Ok(Self {
            backing,
            version,
            alignment,
            tensor_data_offset,
            metadata,
            tensors,
            tensor_index,
        })
    }

    pub fn version(&self) -> u32 {
        self.version
    }

    pub fn alignment(&self) -> usize {
        self.alignment
    }

    pub fn tensor_data_offset(&self) -> usize {
        self.tensor_data_offset
    }

    pub fn file_len(&self) -> usize {
        self.backing.as_slice().len()
    }

    pub fn metadata(&self) -> &HashMap<String, MetadataValue> {
        &self.metadata
    }

    pub fn get_metadata(&self, key: &str) -> Option<&MetadataValue> {
        self.metadata.get(key)
    }

    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        let &idx = self.tensor_index.get(name)?;
        self.tensors.get(idx)
    }

    pub fn contains_tensor(&self, name: &str) -> bool {
        self.tensor_index.contains_key(name)
    }

    /// Borrow the raw aligned byte slice for a tensor directly from the mmap/buffer.
    pub fn tensor_data(&self, name: &str) -> Result<&[u8], GgufError> {
        let info = self
            .tensor_info(name)
            .ok_or_else(|| GgufError::TensorNotFound(name.to_string()))?;
        let rel_offset =
            usize::try_from(info.offset).map_err(|_| GgufError::Overflow("tensor offset"))?;
        let start = self
            .tensor_data_offset
            .checked_add(rel_offset)
            .ok_or(GgufError::Overflow("tensor absolute offset"))?;
        let size = info.byte_size()?;
        let end = start
            .checked_add(size)
            .ok_or(GgufError::Overflow("tensor end offset"))?;
        let data = self.backing.as_slice();
        data.get(start..end)
            .ok_or_else(|| GgufError::TensorOutOfBounds {
                name: name.to_string(),
                offset: start,
                size,
                file_len: data.len(),
            })
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_bytes(&mut self, len: usize, what: &'static str) -> Result<&'a [u8], GgufError> {
        let end = self.pos.checked_add(len).ok_or(GgufError::Overflow(what))?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or(GgufError::UnexpectedEof(what))?;
        self.pos = end;
        Ok(slice)
    }

    /// Reject an entry count that cannot fit in the rest of the file, before allocating for it.
    fn check_count(
        &self,
        count: usize,
        min_entry_bytes: usize,
        what: &'static str,
    ) -> Result<(), GgufError> {
        if count > (self.data.len() - self.pos) / min_entry_bytes {
            return Err(GgufError::UnexpectedEof(what));
        }
        Ok(())
    }

    fn read_u8(&mut self) -> Result<u8, GgufError> {
        Ok(self.read_bytes(1, "u8")?[0])
    }

    fn read_i8(&mut self) -> Result<i8, GgufError> {
        Ok(self.read_u8()? as i8)
    }

    fn read_u16(&mut self) -> Result<u16, GgufError> {
        let b = self.read_bytes(2, "u16")?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_i16(&mut self) -> Result<i16, GgufError> {
        let b = self.read_bytes(2, "i16")?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, GgufError> {
        let b = self.read_bytes(4, "u32")?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32(&mut self) -> Result<i32, GgufError> {
        let b = self.read_bytes(4, "i32")?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, GgufError> {
        let b = self.read_bytes(8, "u64")?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_i64(&mut self) -> Result<i64, GgufError> {
        let b = self.read_bytes(8, "i64")?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_f32(&mut self) -> Result<f32, GgufError> {
        Ok(f32::from_bits(self.read_u32()?))
    }

    fn read_f64(&mut self) -> Result<f64, GgufError> {
        Ok(f64::from_bits(self.read_u64()?))
    }

    fn read_string(&mut self) -> Result<String, GgufError> {
        let len =
            usize::try_from(self.read_u64()?).map_err(|_| GgufError::Overflow("string length"))?;
        let bytes = self.read_bytes(len, "string")?;
        Ok(String::from_utf8(bytes.to_vec())?)
    }

    fn read_metadata_value(
        &mut self,
        val_type: u32,
        depth: usize,
    ) -> Result<MetadataValue, GgufError> {
        match val_type {
            0 => Ok(MetadataValue::Uint8(self.read_u8()?)),
            1 => Ok(MetadataValue::Int8(self.read_i8()?)),
            2 => Ok(MetadataValue::Uint16(self.read_u16()?)),
            3 => Ok(MetadataValue::Int16(self.read_i16()?)),
            4 => Ok(MetadataValue::Uint32(self.read_u32()?)),
            5 => Ok(MetadataValue::Int32(self.read_i32()?)),
            6 => Ok(MetadataValue::Float32(self.read_f32()?)),
            7 => Ok(MetadataValue::Bool(self.read_u8()? != 0)),
            8 => Ok(MetadataValue::String(self.read_string()?)),
            9 => {
                if depth >= MAX_ARRAY_DEPTH {
                    return Err(GgufError::NestingTooDeep(MAX_ARRAY_DEPTH));
                }
                let elem_type = self.read_u32()?;
                let count = usize::try_from(self.read_u64()?)
                    .map_err(|_| GgufError::Overflow("array length"))?;
                let mut items = Vec::with_capacity(count.min(4096));
                for _ in 0..count {
                    items.push(self.read_metadata_value(elem_type, depth + 1)?);
                }
                Ok(MetadataValue::Array(items))
            }
            10 => Ok(MetadataValue::Uint64(self.read_u64()?)),
            11 => Ok(MetadataValue::Int64(self.read_i64()?)),
            12 => Ok(MetadataValue::Float64(self.read_f64()?)),
            other => Err(GgufError::UnknownValueType(other)),
        }
    }
}
