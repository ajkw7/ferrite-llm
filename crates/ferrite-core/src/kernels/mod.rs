#[cfg(target_arch = "x86_64")]
pub mod avx2;
pub mod scalar;

use ferrite_gguf::GgmlType;

use crate::model::CoreError;
use crate::quant;

pub use scalar::{apply_rope, apply_rope_frequencies, rmsnorm, rope_frequencies, silu_mul};

/// The CPU features the AVX2 kernels are compiled for (`target_feature` in `avx2.rs`). F16C is not
/// one of them: the `half` crate converts block scales, and checks for it by itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuFeatures {
    pub avx2: bool,
    pub fma: bool,
}

impl CpuFeatures {
    /// The features of this machine; all `false` on other architectures than x86-64.
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Self {
                avx2: std::arch::is_x86_feature_detected!("avx2"),
                fma: std::arch::is_x86_feature_detected!("fma"),
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self {
                avx2: false,
                fma: false,
            }
        }
    }
}

/// Selected execution backend for quantized matrix-vector multiplication.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeBackend {
    Auto,
    Scalar,
    Avx2,
    #[cfg(feature = "wgpu-backend")]
    Wgpu,
    #[cfg(feature = "cubecl-wgpu")]
    CubeclWgpu,
    #[cfg(feature = "cubecl-cuda")]
    CubeclCuda,
}

impl ComputeBackend {
    pub fn avx2_available() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    /// Fail if this backend was asked for by name but `cpu` cannot run it. [`Self::Auto`] always
    /// passes. A missing GPU is only noticed when a model is loaded.
    pub fn check(self, cpu: CpuFeatures) -> Result<(), CoreError> {
        let missing = match (cpu.avx2, cpu.fma) {
            _ if self != Self::Avx2 => return Ok(()),
            (true, true) => return Ok(()),
            (false, true) => "AVX2",
            (true, false) => "FMA",
            (false, false) => "AVX2 and FMA",
        };
        Err(CoreError::MissingCpuFeatures(missing))
    }

    /// The kernels that run on this CPU. [`Self::Avx2`] becomes [`Self::Scalar`] if the CPU cannot
    /// run it, so the matvec functions are always safe to call; use [`Self::check`] to refuse it.
    pub fn effective_cpu_backend(self) -> Self {
        match self {
            Self::Scalar => Self::Scalar,
            Self::Avx2 if Self::avx2_available() => Self::Avx2,
            Self::Auto if Self::avx2_available() => Self::Avx2,
            // For the matrices that are not on the GPU.
            #[cfg(feature = "wgpu-backend")]
            Self::Wgpu => Self::Auto.effective_cpu_backend(),
            #[cfg(feature = "cubecl-wgpu")]
            Self::CubeclWgpu => Self::Auto.effective_cpu_backend(),
            #[cfg(feature = "cubecl-cuda")]
            Self::CubeclCuda => Self::Auto.effective_cpu_backend(),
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
    matmul_quantized(
        weight_bytes,
        ggml_type,
        rows,
        cols,
        &x[..cols],
        &mut out[..rows],
        backend,
        num_threads,
    );
}

/// [`matvec_quantized`] for several vectors: `xs` holds them one after the other, and so does `out`
/// the results. Each weight row is read once for all vectors.
#[allow(clippy::too_many_arguments)]
pub fn matmul_quantized(
    weight_bytes: &[u8],
    ggml_type: GgmlType,
    rows: usize,
    cols: usize,
    xs: &[f32],
    out: &mut [f32],
    backend: ComputeBackend,
    num_threads: usize,
) {
    if xs.is_empty() || rows == 0 {
        return;
    }
    let row_bytes = (cols / ggml_type.block_size()) * ggml_type.type_size();
    let cpu_backend = backend.effective_cpu_backend();

    // `outs` has the part of each vector's result that starts at `row_start`.
    let compute_rows = |row_start: usize, mut outs: Vec<&mut [f32]>| {
        let n_rows = outs.first().map_or(0, |o| o.len());
        for i in 0..n_rows {
            let r = row_start + i;
            let w_row = &weight_bytes[r * row_bytes..(r + 1) * row_bytes];
            for (x, out) in xs.chunks_exact(cols).zip(outs.iter_mut()) {
                out[i] = dot_row(w_row, ggml_type, x, cpu_backend);
            }
        }
    };

    let threads = if rows >= 128 {
        num_threads.clamp(1, rows)
    } else {
        1
    };
    let chunk_rows = rows.div_ceil(threads);
    let mut parts: Vec<Vec<&mut [f32]>> = Vec::new();
    parts.resize_with(rows.div_ceil(chunk_rows), Vec::new);
    for out in out.chunks_exact_mut(rows) {
        for (part, chunk) in parts.iter_mut().zip(out.chunks_mut(chunk_rows)) {
            part.push(chunk);
        }
    }
    if parts.len() == 1 {
        parts.into_iter().for_each(|outs| compute_rows(0, outs));
    } else {
        std::thread::scope(|s| {
            let compute_rows = &compute_rows;
            for (i, outs) in parts.into_iter().enumerate() {
                s.spawn(move || compute_rows(i * chunk_rows, outs));
            }
        });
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
        #[cfg(target_arch = "x86_64")]
        (GgmlType::Q4K, ComputeBackend::Avx2) => {
            // SAFETY: `effective_cpu_backend()` verified AVX2+FMA support.
            unsafe { avx2::dot_q4_k_f32_avx2(w_row, x) }
        }
        #[cfg(target_arch = "x86_64")]
        (GgmlType::Q6K, ComputeBackend::Avx2) => {
            // SAFETY: `effective_cpu_backend()` verified AVX2+FMA support.
            unsafe { avx2::dot_q6_k_f32_avx2(w_row, x) }
        }
        (GgmlType::Q8_0, _) => scalar::dot_q8_0_f32_scalar(w_row, x),
        (GgmlType::Q4_0, _) => scalar::dot_q4_0_f32_scalar(w_row, x),
        (GgmlType::Q5_0, _) => scalar::dot_unpacked(w_row, x, quant::unpack_q5_0),
        (GgmlType::Q5_1, _) => scalar::dot_unpacked(w_row, x, quant::unpack_q5_1),
        (GgmlType::Q4K, _) => scalar::dot_unpacked(w_row, x, quant::unpack_q4_k),
        (GgmlType::Q5K, _) => scalar::dot_unpacked(w_row, x, quant::unpack_q5_k),
        (GgmlType::Q6K, _) => scalar::dot_unpacked(w_row, x, quant::unpack_q6_k),
        (GgmlType::F16, _) => scalar::dot_f16_f32_scalar(w_row, x),
        (GgmlType::F32, _) => scalar::dot_f32_scalar(w_row, x),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_named_avx2_backend_needs_the_cpu_features() {
        for (avx2, fma, missing) in [
            (false, false, "without AVX2 and FMA"),
            (false, true, "without AVX2"),
            (true, false, "without FMA"),
        ] {
            let cpu = CpuFeatures { avx2, fma };
            let err = ComputeBackend::Avx2.check(cpu).err().map(|e| e.to_string());
            assert!(
                err.as_ref().is_some_and(|e| e.ends_with(missing)),
                "{err:?}"
            );
            assert!(ComputeBackend::Auto.check(cpu).is_ok());
            assert!(ComputeBackend::Scalar.check(cpu).is_ok());
        }
        assert!(
            ComputeBackend::Avx2
                .check(CpuFeatures {
                    avx2: true,
                    fma: true
                })
                .is_ok()
        );
    }

    #[test]
    fn the_check_agrees_with_the_dispatch() {
        let refused = ComputeBackend::Avx2.check(CpuFeatures::detect()).is_err();
        assert_eq!(refused, !ComputeBackend::avx2_available());
        assert_eq!(
            refused,
            ComputeBackend::Avx2.effective_cpu_backend() == ComputeBackend::Scalar
        );
    }
}
