//! K-quants and the types that `Q4_K_M` and `Q5_K_M` files fall back to.

use std::error::Error;

use ferrite_core::{BatchToken, ComputeBackend, LlamaModel, dequantize_row, matvec_quantized};
use ferrite_gguf::{
    GgmlType, GgufFile, GgufWriter, SyntheticModelConfig, build_synthetic_llama_gguf,
};
use ferrite_kv::{BlockTable, KvCacheConfig, KvDtype, PagedKvCache};

const TYPES: [GgmlType; 5] = [
    GgmlType::Q5_0,
    GgmlType::Q5_1,
    GgmlType::Q4K,
    GgmlType::Q5K,
    GgmlType::Q6K,
];

/// Encoded blocks of one type and their values, from the reference decoder.
fn vector(ty: GgmlType) -> Result<(Vec<u8>, Vec<f32>), Box<dyn Error>> {
    let data: serde_json::Value = serde_json::from_str(include_str!("data/quant_vectors.json"))?;
    let entry = &data[ty.to_string()];
    let hex = entry["bytes"].as_str().ok_or("no bytes")?;
    let bytes = (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16))
        .collect::<Result<_, _>>()?;
    Ok((bytes, serde_json::from_value(entry["values"].clone())?))
}

#[test]
fn decoding_matches_the_reference() -> Result<(), Box<dyn Error>> {
    for ty in TYPES {
        let (bytes, values) = vector(ty)?;
        assert_eq!(
            ty.byte_size_for_elements(values.len())?,
            bytes.len(),
            "{ty}"
        );
        assert_eq!(GgmlType::from_u32(ty.id())?, ty);
        let mut got = vec![0.0; values.len()];
        dequantize_row(ty, &bytes, &mut got);
        for (i, (g, w)) in got.iter().zip(&values).enumerate() {
            assert!(
                (g - w).abs() <= 1e-6 * w.abs().max(0.1),
                "{ty} element {i}: {g} {w}"
            );
        }
    }
    Ok(())
}

#[test]
fn products_match_the_reference_on_every_backend() -> Result<(), Box<dyn Error>> {
    for ty in TYPES {
        let (bytes, values) = vector(ty)?;
        // One element at a time finds swapped positions, a dense vector finds wrong sums.
        let n = values.len();
        let dense: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin()).collect();
        let one_hot = (0..n).map(|i| {
            let mut x = vec![0.0; n];
            x[i] = 1.0;
            x
        });
        for x in one_hot.chain([dense]) {
            let want: f32 = values.iter().zip(&x).map(|(w, x)| w * x).sum();
            for backend in [ComputeBackend::Scalar, ComputeBackend::Auto] {
                let mut out = [0.0];
                matvec_quantized(&bytes, ty, 1, n, &x, &mut out, backend, 1);
                assert!(
                    (out[0] - want).abs() < 1e-3,
                    "{ty} {backend:?}: {} {want}",
                    out[0]
                );
            }
        }
    }
    Ok(())
}

fn logits(gguf: GgufFile, backend: ComputeBackend) -> Result<Vec<f32>, Box<dyn Error>> {
    model_logits(&LlamaModel::from_gguf(gguf, backend, 2)?)
}

fn model_logits(model: &LlamaModel) -> Result<Vec<f32>, Box<dyn Error>> {
    let mc = model.config();
    let mut kv = PagedKvCache::new(KvCacheConfig {
        n_layers: mc.n_layers,
        n_kv_heads: mc.n_kv_heads,
        head_dim: mc.head_dim,
        block_size: 4,
        num_blocks: 2,
        dtype: KvDtype::F32,
        enable_prefix_cache: false,
    });
    let mut table = BlockTable::new();
    kv.ensure_capacity(&mut table, 3)?;
    let mut logits = None;
    for (pos, token_id) in [1, 20, 33].into_iter().enumerate() {
        let mut batch = [BatchToken {
            token_id,
            pos,
            block_table: &mut table,
            compute_logits: true,
        }];
        logits = model.forward_batch(&mut batch, &mut kv)?.remove(0);
    }
    logits.ok_or_else(|| "no logits".into())
}

/// Two copies of a synthetic model whose matrices, embeddings included, hold the same values: one
/// in the types of a `Q4_K_M` file, the other as `F32`.
fn q4_k_m_pair() -> Result<(GgufFile, GgufFile), Box<dyn Error>> {
    let src = build_synthetic_llama_gguf(&SyntheticModelConfig::small(GgmlType::F32))?;
    let src = GgufFile::from_bytes(src)?;
    let (mut packed, mut plain) = (GgufWriter::default(), GgufWriter::default());
    for (k, v) in src.metadata() {
        packed.add_metadata(k.clone(), v.clone());
        plain.add_metadata(k.clone(), v.clone());
    }
    let mut seed = 1u32;
    for t in src.tensors() {
        let raw = src.tensor_data(&t.name)?.to_vec();
        if t.dims.len() < 2 {
            packed.add_tensor(t.name.clone(), t.dims.clone(), t.ggml_type, raw.clone());
            plain.add_tensor(t.name.clone(), t.dims.clone(), t.ggml_type, raw);
            continue;
        }
        let ty = match t.name.as_str() {
            "output.weight" => GgmlType::Q6K,
            n if n.contains("attn_v") || n.contains("ffn_down") => GgmlType::Q6K,
            n if n.contains("ffn_up") => GgmlType::Q5_0,
            _ => GgmlType::Q4K,
        };
        // Random weights, with block scales that keep them small.
        let mut bytes: Vec<u8> = (0..ty.byte_size_for_elements(t.element_count()?)?)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed >> 24) as u8
            })
            .collect();
        for block in bytes.chunks_mut(ty.type_size()) {
            // `half` little-endian: 0x0C00 is about 2.4e-4 and 0x1400 about 9.8e-4.
            let scales: &[(usize, u16)] = match ty {
                GgmlType::Q4K => &[(0, 0x0C00), (2, 0x0C00)],
                GgmlType::Q6K => &[(208, 0x0400)],
                _ => &[(0, 0x1400)],
            };
            for &(at, bits) in scales {
                block[at..at + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
        let mut values = vec![0.0; t.element_count()?];
        dequantize_row(ty, &bytes, &mut values);
        let values = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        packed.add_tensor(t.name.clone(), t.dims.clone(), ty, bytes);
        plain.add_tensor(t.name.clone(), t.dims.clone(), GgmlType::F32, values);
    }
    Ok((
        GgufFile::from_bytes(packed.to_bytes()?)?,
        GgufFile::from_bytes(plain.to_bytes()?)?,
    ))
}

#[test]
fn a_q4_k_m_model_gives_the_logits_of_its_f32_copy() -> Result<(), Box<dyn Error>> {
    for backend in [ComputeBackend::Scalar, ComputeBackend::Auto] {
        let (packed, plain) = q4_k_m_pair()?;
        let (got, want) = (logits(packed, backend)?, logits(plain, backend)?);
        let size = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(size > 0.01 && size.is_finite(), "{size}");
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-3 * size.max(1.0), "{backend:?}: {g} {w}");
        }
    }
    Ok(())
}

/// The GPU kernels against the reference decoder, one element at a time.
#[cfg(feature = "wgpu-backend")]
#[test]
fn gpu_products_match_the_reference() -> Result<(), Box<dyn Error>> {
    let Some(gpu) = ferrite_core::WgpuExecutor::try_new() else {
        eprintln!("skipped: no GPU");
        return Ok(());
    };
    for ty in [GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K] {
        let (bytes, values) = vector(ty)?;
        let n = values.len();
        let identity: Vec<f32> = (0..n * n).map(|i| f32::from(i % (n + 1) == 0)).collect();
        let tensor = gpu.upload(ty, &bytes, 1, n).ok_or("not uploaded")?;
        let got = gpu
            .matmul(&[&tensor], &identity)
            .ok_or("no result")?
            .remove(0);
        assert_eq!(got.len(), n);
        for (i, (g, w)) in got.iter().zip(&values).enumerate() {
            assert!(
                (g - w).abs() <= 1e-5 * w.abs().max(0.1),
                "{ty} element {i}: {g} {w}"
            );
        }
    }
    Ok(())
}

/// The `Q5_0` matrices stay on the CPU, all others go to the GPU.
#[cfg(feature = "wgpu-backend")]
#[test]
fn a_q4_k_m_model_works_on_the_gpu() -> Result<(), Box<dyn Error>> {
    let (packed, plain) = q4_k_m_pair()?;
    let model = match LlamaModel::from_gguf(packed, ComputeBackend::Wgpu, 2) {
        Err(ferrite_core::CoreError::NoGpu) => {
            eprintln!("skipped: no GPU");
            return Ok(());
        }
        model => model?,
    };
    let layers = model.config().n_layers;
    let counts = model.gpu().map(|(_, on_gpu, total)| (on_gpu, total));
    assert_eq!(counts, Some((layers * 6 + 1, layers * 7 + 1)));
    let (got, want) = (
        model_logits(&model)?,
        logits(plain, ComputeBackend::Scalar)?,
    );
    let size = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() < 1e-3 * size.max(1.0), "{g} {w}");
    }
    Ok(())
}

#[test]
fn rows_that_split_a_block_are_refused() -> Result<(), Box<dyn Error>> {
    let mut w = GgufWriter::default();
    w.add_tensor("t", vec![128, 2], GgmlType::Q4K, vec![0; 144]);
    assert!(GgufFile::from_bytes(w.to_bytes()?).is_err());
    assert!(build_synthetic_llama_gguf(&SyntheticModelConfig::small(GgmlType::Q4K)).is_err());
    Ok(())
}
