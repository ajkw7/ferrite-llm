//! The GPU backend against the scalar kernels. Without a GPU the tests only say so.
#![cfg(feature = "wgpu-backend")]

use ferrite_core::kernels::matmul_quantized;
use ferrite_core::wgpu_backend::WgpuExecutor;
use ferrite_core::{ComputeBackend, CoreError, LlamaModel, quantize_q4_0, quantize_q8_0};
use ferrite_gguf::{GgmlType, GgufFile, SyntheticModelConfig, build_synthetic_llama_gguf};
use ferrite_kv::{BlockTable, KvCacheConfig, KvDtype, PagedKvCache};
use std::error::Error;

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

#[test]
fn matmul_matches_the_scalar_kernels() -> Result<(), Box<dyn Error>> {
    let Some(gpu) = WgpuExecutor::try_new() else {
        eprintln!("skipped: no GPU");
        return Ok(());
    };
    eprintln!("GPU: {}", gpu.adapter());
    // More rows than one dimension of a dispatch can count, and more than 64 blocks in a row.
    for (rows, cols, n) in [(3, 32, 1), (70_000, 64, 2), (5, 32 * 70, 3)] {
        let values =
            |len: usize, f: f32| -> Vec<f32> { (0..len).map(|i| (i as f32 * f).sin()).collect() };
        let weights = values(rows * cols, 0.37);
        let xs = values(n * cols, 0.11);
        for (ty, bytes) in [
            (GgmlType::Q8_0, quantize_q8_0(&weights)),
            (GgmlType::Q4_0, quantize_q4_0(&weights)),
        ] {
            let mut expected = vec![0.0; rows * n];
            matmul_quantized(
                &bytes,
                ty,
                rows,
                cols,
                &xs,
                &mut expected,
                ComputeBackend::Scalar,
                1,
            );
            let tensor = gpu.upload(ty, &bytes, rows, cols).ok_or("not uploaded")?;
            let got = gpu.matmul(&[&tensor, &tensor], &xs).ok_or("no result")?;
            assert_eq!(got.len(), 2);
            for got in &got {
                let diff = max_diff(got, &expected);
                assert!(diff < 1e-2, "{ty} {rows}x{cols}: {diff}");
            }
        }
    }
    Ok(())
}

/// The K-quant kernels, and block scales that are subnormal as `f16`.
#[test]
fn random_blocks_match_the_scalar_kernels() -> Result<(), Box<dyn Error>> {
    let Some(gpu) = WgpuExecutor::try_new() else {
        eprintln!("skipped: no GPU");
        return Ok(());
    };
    let mut seed = 1u32;
    let mut byte = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 24) as u8
    };
    for (rows, cols, n) in [(3, 256, 1), (33_000, 256, 1), (5, 256 * 9, 3)] {
        let xs: Vec<f32> = (0..n * cols).map(|i| (i as f32 * 0.11).sin()).collect();
        for (ty, scales) in [
            (GgmlType::Q8_0, &[0][..]),
            (GgmlType::Q4_0, &[0]),
            (GgmlType::Q4K, &[0, 2]),
            (GgmlType::Q5K, &[0, 2]),
            (GgmlType::Q6K, &[208]),
        ] {
            let mut bytes: Vec<u8> = (0..rows * ty.byte_size_for_elements(cols)?)
                .map(|_| byte())
                .collect();
            // About 6e-5 or less: one block in two is subnormal, some scales are negative.
            for block in bytes.chunks_mut(ty.type_size()) {
                for at in scales {
                    block[at + 1] &= 0x87;
                }
            }
            let mut expected = vec![0.0; rows * n];
            matmul_quantized(
                &bytes,
                ty,
                rows,
                cols,
                &xs,
                &mut expected,
                ComputeBackend::Scalar,
                1,
            );
            let size = expected.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            assert!(size > 1e-3, "{ty}: {size}");
            let tensor = gpu.upload(ty, &bytes, rows, cols).ok_or("not uploaded")?;
            let got = gpu.matmul(&[&tensor], &xs).ok_or("no result")?;
            let diff = max_diff(&got[0], &expected);
            assert!(diff < 1e-4 * size, "{ty} {rows}x{cols}: {diff} of {size}");
        }
    }
    // These have no kernel.
    for ty in [GgmlType::Q5_0, GgmlType::Q5_1, GgmlType::F16, GgmlType::F32] {
        assert!(
            gpu.upload(ty, &vec![0; ty.byte_size_for_elements(256)?], 1, 256)
                .is_none()
        );
    }
    Ok(())
}

#[test]
fn a_model_gives_the_same_logits() -> Result<(), Box<dyn Error>> {
    for ty in [GgmlType::Q8_0, GgmlType::Q4_0, GgmlType::F16] {
        let bytes = build_synthetic_llama_gguf(&SyntheticModelConfig::tiny(ty))?;
        let mut logits = Vec::new();
        for backend in [ComputeBackend::Scalar, ComputeBackend::Wgpu] {
            let model =
                match LlamaModel::from_gguf(GgufFile::from_bytes(bytes.clone())?, backend, 1) {
                    Err(CoreError::NoGpu) => {
                        eprintln!("skipped: no GPU");
                        return Ok(());
                    }
                    model => model?,
                };
            if let Some((_, on_gpu, total)) = model.gpu() {
                assert_eq!(on_gpu, if ty == GgmlType::F16 { 0 } else { total });
            }
            let mc = model.config();
            let mut kv = PagedKvCache::new(KvCacheConfig {
                n_layers: mc.n_layers,
                n_kv_heads: mc.n_kv_heads,
                head_dim: mc.head_dim,
                block_size: 4,
                num_blocks: 8,
                dtype: KvDtype::F32,
                enable_prefix_cache: false,
            });
            let mut table = BlockTable::new();
            kv.ensure_capacity(&mut table, 6)?;
            logits.push(model.forward_sequence(&[1, 5, 12, 23, 34, 45], 0, &mut table, &mut kv)?);
        }
        let diff = max_diff(&logits[0].concat(), &logits[1].concat());
        assert!(diff < 1e-2, "{ty}: {diff}");
    }
    Ok(())
}
