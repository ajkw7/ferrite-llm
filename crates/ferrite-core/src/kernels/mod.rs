#[cfg(target_arch = "x86_64")]
pub mod avx2;
pub mod scalar;

use ferrite_gguf::GgmlType;

pub use scalar::{apply_rope, rmsnorm, silu_mul};

/// Selected execution backend for quantized matrix-vector multiplication.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeBackend {
    Auto,
    Scalar,
    Avx2,
    #[cfg(feature = "wgpu-backend")]
    Wgpu,
}

impl ComputeBackend {
    pub fn avx2_available() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    pub fn effective_cpu_backend(self) -> Self {
        match self {
            Self::Scalar => Self::Scalar,
            Self::Avx2 if Self::avx2_available() => Self::Avx2,
            Self::Auto if Self::avx2_available() => Self::Avx2,
            _ => Self::Scalar,
        }
    }
}

/// Compute `out[r] = dot(W[r, :], x)` for row-major quantized matrix `W` of shape `[rows, cols]`.
/// Automatically parallelizes row chunks with `std::thread::scope` when `rows >= 128 && num_threads > 1`.
#[allow(clippy::too_many_arguments)]
pub fn matvec_quantized(
    weight_bytes: &[u8],
    ggml_type: GgmlType,
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
    backend: ComputeBackend,
    num_threads: usize,
) {
    let row_bytes = (cols / ggml_type.block_size()) * ggml_type.type_size();
    let cpu_backend = backend.effective_cpu_backend();

    let compute_row_chunk = |row_start: usize, out_chunk: &mut [f32]| {
        for (i, out_val) in out_chunk.iter_mut().enumerate() {
            let r = row_start + i;
            let w_row = &weight_bytes[r * row_bytes..(r + 1) * row_bytes];
            *out_val = dot_row(w_row, ggml_type, x, cpu_backend);
        }
    };

    if rows >= 128 && num_threads > 1 {
        let threads = num_threads.min(rows);
        let chunk_rows = rows.div_ceil(threads);
        std::thread::scope(|s| {
            let mut row_start = 0usize;
            for out_chunk in out[..rows].chunks_mut(chunk_rows) {
                let start = row_start;
                row_start += out_chunk.len();
                s.spawn(move || compute_row_chunk(start, out_chunk));
            }
        });
    } else {
        compute_row_chunk(0, &mut out[..rows]);
    }
}

#[inline]
#[allow(unsafe_code)]
fn dot_row(w_row: &[u8], ggml_type: GgmlType, x: &[f32], backend: ComputeBackend) -> f32 {
    match (ggml_type, backend) {
        #[cfg(target_arch = "x86_64")]
        (GgmlType::Q8_0, ComputeBackend::Avx2) => {
            // SAFETY: `effective_cpu_backend()` verified AVX2+FMA support and
            // `matvec_quantized` guarantees `w_row.len() == (x.len() / 32) * 34`.
            unsafe { avx2::dot_q8_0_f32_avx2(w_row, x) }
        }
        #[cfg(target_arch = "x86_64")]
        (GgmlType::Q4_0, ComputeBackend::Avx2) => {
            // SAFETY: `effective_cpu_backend()` verified AVX2+FMA support and
            // `matvec_quantized` guarantees `w_row.len() == (x.len() / 32) * 18`.
            unsafe { avx2::dot_q4_0_f32_avx2(w_row, x) }
        }
        #[cfg(target_arch = "x86_64")]
        (GgmlType::F32, ComputeBackend::Avx2) => {
            // SAFETY: `effective_cpu_backend()` verified AVX2+FMA support and
            // `matvec_quantized` guarantees `w_row.len() == x.len() * 4`.
            unsafe { avx2::dot_f32_avx2(w_row, x) }
        }
        (GgmlType::Q8_0, _) => scalar::dot_q8_0_f32_scalar(w_row, x),
        (GgmlType::Q4_0, _) => scalar::dot_q4_0_f32_scalar(w_row, x),
        (GgmlType::F16, _) => scalar::dot_f16_f32_scalar(w_row, x),
        (GgmlType::F32, _) => scalar::dot_f32_scalar(w_row, x),
    }
}
