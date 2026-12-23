use std::marker::PhantomData;

use cubecl::prelude::*;
use cubecl::server::Handle;

use crate::error::CubeError;

/// Bounds-checked device buffer holding `len` elements of type `T`.
///
/// Isolates the single `unsafe` call required by CubeCL 0.11's `BufferArg::from_raw_parts`
/// behind a safe constructor invariant: `handle` was allocated for at least
/// `len * size_of::<T>()` bytes.
pub struct GpuBuf<T: CubeElement> {
    handle: Handle,
    len: usize,
    _marker: PhantomData<T>,
}

impl<T: CubeElement> GpuBuf<T> {
    /// Allocate an uninitialized device buffer of `len` elements.
    pub fn empty(client: &Client, len: usize) -> Self {
        let byte_len = len.checked_mul(std::mem::size_of::<T>()).unwrap_or(0);
        // CubeCL requires non-zero allocations for valid bindings on some backends.
        let alloc_bytes = byte_len.max(4);
        let handle = client.empty(alloc_bytes);
        Self {
            handle,
            len,
            _marker: PhantomData,
        }
    }

    /// Upload a host slice into a new device buffer.
    pub fn from_slice(client: &Client, data: &[T]) -> Self
    where
        T: bytemuck::Pod,
    {
        if data.is_empty() {
            return Self::empty(client, 0);
        }
        let bytes = bytemuck::cast_slice(data);
        let handle = client.create_from_slice(bytes);
        Self {
            handle,
            len: data.len(),
            _marker: PhantomData,
        }
    }

    /// Upload raw bytes padded up to a multiple of `size_of::<u32>()` as a `GpuBuf<u32>`.
    pub fn from_bytes_padded_u32(client: &Client, bytes: &[u8]) -> GpuBuf<u32> {
        let word_count = bytes.len().div_ceil(4).max(1);
        let mut padded = vec![0u8; word_count * 4];
        padded[..bytes.len()].copy_from_slice(bytes);
        let handle = client.create_from_slice(&padded);
        GpuBuf {
            handle,
            len: word_count,
            _marker: PhantomData,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn handle(&self) -> &Handle {
        &self.handle
    }

    /// Build a CubeCL `BufferArg` for kernel launch.
    pub fn arg(&self) -> BufferArg {
        // SAFETY: `GpuBuf` constructors always allocate at least `len * size_of::<T>()` bytes.
        #[allow(unsafe_code)]
        unsafe {
            BufferArg::from_raw_parts(self.handle.clone(), self.len)
        }
    }

    /// Read the first `count` elements back to the host.
    pub fn read_prefix(&self, client: &Client, count: usize) -> Result<Vec<T>, CubeError>
    where
        T: bytemuck::Pod,
    {
        if count > self.len {
            return Err(CubeError::Readback(format!(
                "requested {count} elements from buffer of length {}",
                self.len
            )));
        }
        if count == 0 {
            return Ok(Vec::new());
        }
        let bytes = client
            .read_one(self.handle.clone())
            .map_err(|e| CubeError::Readback(format!("{e:?}")))?;
        let elem_bytes = count * std::mem::size_of::<T>();
        if bytes.len() < elem_bytes {
            return Err(CubeError::Readback(format!(
                "short readback: got {} bytes, expected at least {elem_bytes}",
                bytes.len()
            )));
        }
        let slice = &bytes[..elem_bytes];
        let mut out = vec![T::zeroed(); count];
        bytemuck::cast_slice_mut(&mut out).copy_from_slice(slice);
        Ok(out)
    }

    /// Read the entire buffer back to the host.
    pub fn read_all(&self, client: &Client) -> Result<Vec<T>, CubeError>
    where
        T: bytemuck::Pod,
    {
        self.read_prefix(client, self.len)
    }
}
