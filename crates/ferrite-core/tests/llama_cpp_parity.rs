//! Parity tests for SmolLM2-shaped (`llama`) and Qwen2.5-shaped (`qwen2`) models.
//!
//! Always-on tests validate backend parity (`Scalar`, `Avx2`, and `CubeclWgpu` when compiled with
//! `--features cubecl-wgpu` and a GPU is present) on synthetic models matching each architecture's
//! quirks:
//! - SmolLM2: GQA, tied embeddings, interleaved RoPE.
//! - Qwen2.5: Q/K/V attention biases (`bq`/`bk`/`bv`), `HalfSplit` RoPE, `rope_theta = 1_000_000.0`,
//!   and tied embeddings.
//!
//! Real-model parity tests run automatically when environment variables are provided:
//! - `FERRITE_SMOLLM2_GGUF` (optional `FERRITE_SMOLLM2_REF_LOGITS` or `LLAMA_CPP_BIN`)
//! - `FERRITE_QWEN25_GGUF` (optional `FERRITE_QWEN25_REF_LOGITS` or `LLAMA_CPP_BIN`)

use std::collections::HashSet;
use std::error::Error;
use std::path::Path;

use ferrite_core::{ComputeBackend, LlamaModel, dequantize_row};
use ferrite_gguf::{
    GgmlType, GgufFile, GgufWriter, MetadataValue, RopeLayout, SyntheticModelConfig,
    build_synthetic_llama_gguf,
};
use ferrite_kv::{BlockTable, KvCacheConfig, KvDtype, PagedKvCache};

#[derive(Debug, Clone, Copy)]
struct LogitMetrics {
    max_abs_diff: f32,
    mean_abs_diff: f32,
    rmse: f32,
    cosine_sim: f32,
    top1_match: bool,
    top5_overlap: usize,
}

fn top_indices(values: &[f32], k: usize) -> Vec<usize> {
    let mut indexed: Vec<(usize, f32)> = values.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
    indexed.truncate(k.min(indexed.len()));
    indexed.into_iter().map(|(i, _)| i).collect()
}

fn compute_metrics(a: &[f32], b: &[f32]) -> Result<LogitMetrics, Box<dyn Error>> {
    if a.len() != b.len() || a.is_empty() {
        return Err(format!("logit length mismatch: {} vs {}", a.len(), b.len()).into());
    }
    let mut max_abs_diff = 0.0f32;
    let mut sum_abs = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;

    for (&va, &vb) in a.iter().zip(b.iter()) {
        let diff = (va - vb).abs();
        if diff > max_abs_diff {
            max_abs_diff = diff;
        }
        let d = f64::from(va) - f64::from(vb);
        sum_abs += f64::from(diff);
        sum_sq += d * d;
        dot += f64::from(va) * f64::from(vb);
        norm_a += f64::from(va) * f64::from(va);
        norm_b += f64::from(vb) * f64::from(vb);
    }

    let n = a.len() as f64;
    let denom = (norm_a.sqrt() * norm_b.sqrt()).max(1e-12);
    let top5_a: HashSet<usize> = top_indices(a, 5).into_iter().collect();
    let top5_b = top_indices(b, 5);
    let top5_overlap = top5_b.iter().filter(|id| top5_a.contains(id)).count();

    Ok(LogitMetrics {
        max_abs_diff,
        mean_abs_diff: (sum_abs / n) as f32,
        rmse: (sum_sq / n).sqrt() as f32,
        cosine_sim: (dot / denom) as f32,
        top1_match: top_indices(a, 1) == top_indices(b, 1),
        top5_overlap,
    })
}

fn run_final_logits(
    model: &LlamaModel,
    tokens: &[u32],
) -> Result<Vec<f32>, Box<dyn Error>> {
    let mc = model.config();
    let mut kv = PagedKvCache::new(KvCacheConfig {
        n_layers: mc.n_layers,
        n_kv_heads: mc.n_kv_heads,
        head_dim: mc.head_dim,
        block_size: 4,
        num_blocks: tokens.len().div_ceil(4).max(1) + 2,
        dtype: KvDtype::F32,
        enable_prefix_cache: false,
    });
    let mut table = BlockTable::new();
    kv.ensure_capacity(&mut table, tokens.len())?;
    let seq = model.forward_sequence(tokens, 0, &mut table, &mut kv)?;
    seq.into_iter().last().ok_or_else(|| "no logits".into())
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// Build a SmolLM2-shaped synthetic GGUF (llama arch, GQA, tied embeddings, interleaved RoPE).
fn build_smollm2_shaped_gguf(ty: GgmlType) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut cfg = SyntheticModelConfig::tiny(ty);
    cfg.name = "synthetic-smollm2".to_string();
    let src = GgufFile::from_bytes(build_synthetic_llama_gguf(&cfg)?)?;
    let mut w = GgufWriter::default();
    for (k, v) in src.metadata() {
        w.add_metadata(k.clone(), v.clone());
    }
    w.add_metadata(
        "general.name",
        MetadataValue::String("synthetic-smollm2".into()),
    );
    for t in src.tensors() {
        // Omit output.weight so the loader exercises tied input/output embeddings.
        if t.name == "output.weight" {
            continue;
        }
        w.add_tensor(
            t.name.clone(),
            t.dims.clone(),
            t.ggml_type,
            src.tensor_data(&t.name)?.to_vec(),
        );
    }
    Ok(w.to_bytes()?)
}

/// Build a Qwen2.5-shaped synthetic GGUF (qwen2 arch, HalfSplit RoPE, rope_theta=1e6,
/// Q/K/V attention biases, tied embeddings).
fn build_qwen25_shaped_gguf(ty: GgmlType, with_biases: bool) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut cfg = SyntheticModelConfig::tiny(ty);
    cfg.name = "synthetic-qwen25".to_string();
    let src = GgufFile::from_bytes(build_synthetic_llama_gguf(&cfg)?)?;
    let mut w = GgufWriter::default();
    for (k, v) in src.metadata() {
        if k == "general.architecture" {
            w.add_metadata(k.clone(), MetadataValue::String("qwen2".into()));
        } else if k == "llama.rope.freq_base" {
            w.add_metadata(
                "qwen2.rope.freq_base",
                MetadataValue::Float32(1_000_000.0),
            );
        } else {
            w.add_metadata(k.replace("llama.", "qwen2."), v.clone());
        }
    }
    w.add_metadata(
        "general.name",
        MetadataValue::String("synthetic-qwen25".into()),
    );
    w.add_metadata(
        "tokenizer.ggml.pre",
        MetadataValue::String("qwen2".into()),
    );

    for t in src.tensors() {
        if t.name == "output.weight" {
            continue;
        }
        w.add_tensor(
            t.name.clone(),
            t.dims.clone(),
            t.ggml_type,
            src.tensor_data(&t.name)?.to_vec(),
        );
    }

    if with_biases {
        let q_dim = cfg.hidden_size;
        let kv_dim = cfg.n_kv_heads * (cfg.hidden_size / cfg.n_heads);
        for layer in 0..cfg.n_layers {
            let bq: Vec<f32> = (0..q_dim)
                .map(|i| ((layer * 31 + i) as f32 * 0.13).sin() * 0.15)
                .collect();
            let bk: Vec<f32> = (0..kv_dim)
                .map(|i| ((layer * 17 + i) as f32 * 0.19).cos() * 0.15)
                .collect();
            let bv: Vec<f32> = (0..kv_dim)
                .map(|i| ((layer * 23 + i) as f32 * 0.23).sin() * 0.15)
                .collect();
            w.add_tensor(
                format!("blk.{layer}.attn_q.bias"),
                vec![q_dim as u64],
                GgmlType::F32,
                f32_bytes(&bq),
            );
            w.add_tensor(
                format!("blk.{layer}.attn_k.bias"),
                vec![kv_dim as u64],
                GgmlType::F32,
                f32_bytes(&bk),
            );
            w.add_tensor(
                format!("blk.{layer}.attn_v.bias"),
                vec![kv_dim as u64],
                GgmlType::F32,
                f32_bytes(&bv),
            );
        }
    }

    Ok(w.to_bytes()?)
}

/// Build a Qwen2.5-shaped mixed-quant GGUF (`Q4K` / `Q6K` / `Q8_0` / `Q5_0`) and its F32 twin.
fn build_qwen25_mixed_kquant_pair() -> Result<(Vec<u8>, Vec<u8>), Box<dyn Error>> {
    let cfg = SyntheticModelConfig::small(GgmlType::F32);
    let src = GgufFile::from_bytes(build_synthetic_llama_gguf(&cfg)?)?;
    let (mut packed, mut plain) = (GgufWriter::default(), GgufWriter::default());
    for (k, v) in src.metadata() {
        let (key, val) = if k == "general.architecture" {
            (k.clone(), MetadataValue::String("qwen2".into()))
        } else if k == "llama.rope.freq_base" {
            (
                "qwen2.rope.freq_base".to_string(),
                MetadataValue::Float32(1_000_000.0),
            )
        } else {
            (k.replace("llama.", "qwen2."), v.clone())
        };
        packed.add_metadata(key.clone(), val.clone());
        plain.add_metadata(key, val);
    }

    let mut seed = 42u32;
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
            n if n.contains("attn_k") => GgmlType::Q8_0,
            n if n.contains("ffn_up") => GgmlType::Q5_0,
            _ => GgmlType::Q4K,
        };
        let mut bytes: Vec<u8> = (0..ty.byte_size_for_elements(t.element_count()?)?)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed >> 24) as u8
            })
            .collect();
        for block in bytes.chunks_mut(ty.type_size()) {
            let scales: &[(usize, u16)] = match ty {
                GgmlType::Q4K => &[(0, 0x0C00), (2, 0x0C00)],
                GgmlType::Q6K => &[(208, 0x0400)],
                _ => &[(0, 0x1400)],
            };
            for &(at, bits) in scales {
                block[at..at + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
        let mut values = vec![0.0f32; t.element_count()?];
        dequantize_row(ty, &bytes, &mut values);
        packed.add_tensor(t.name.clone(), t.dims.clone(), ty, bytes);
        plain.add_tensor(t.name.clone(), t.dims.clone(), GgmlType::F32, f32_bytes(&values));
    }

    Ok((packed.to_bytes()?, plain.to_bytes()?))
}

#[test]
fn parity_metrics_sanity() -> Result<(), Box<dyn Error>> {
    let a = [1.0f32, 3.0, 2.0, -1.0, 0.5, 4.0];
    let exact = compute_metrics(&a, &a)?;
    assert_eq!(exact.max_abs_diff, 0.0);
    assert_eq!(exact.mean_abs_diff, 0.0);
    assert_eq!(exact.rmse, 0.0);
    assert!((exact.cosine_sim - 1.0).abs() < 1e-6);
    assert!(exact.top1_match);
    assert_eq!(exact.top5_overlap, 5);
    Ok(())
}

#[test]
fn smollm2_shaped_backend_parity() -> Result<(), Box<dyn Error>> {
    let bytes = build_smollm2_shaped_gguf(GgmlType::Q8_0)?;
    let prompt = [1u32, 5, 12, 23, 34, 45];

    let scalar_model = LlamaModel::from_gguf(
        GgufFile::from_bytes(bytes.clone())?,
        ComputeBackend::Scalar,
        1,
    )?;
    assert_eq!(scalar_model.config().architecture, "llama");
    assert_eq!(scalar_model.config().rope_layout, RopeLayout::Interleaved);
    let ref_logits = run_final_logits(&scalar_model, &prompt)?;

    if ComputeBackend::avx2_available() {
        let avx2_model = LlamaModel::from_gguf(
            GgufFile::from_bytes(bytes.clone())?,
            ComputeBackend::Avx2,
            2,
        )?;
        let avx2_logits = run_final_logits(&avx2_model, &prompt)?;
        let m = compute_metrics(&ref_logits, &avx2_logits)?;
        assert!(m.max_abs_diff < 1e-3, "smollm2 avx2 metrics={m:?}");
        assert!(m.cosine_sim > 0.99999, "smollm2 avx2 metrics={m:?}");
        assert!(m.top1_match, "smollm2 avx2 top1 mismatch: {m:?}");
    }

    #[cfg(feature = "cubecl-wgpu")]
    if ferrite_cubecl::try_new_wgpu_client().is_ok() {
        let gpu_model = LlamaModel::from_gguf(
            GgufFile::from_bytes(bytes)?,
            ComputeBackend::CubeclWgpu,
            1,
        )?;
        let gpu_logits = run_final_logits(&gpu_model, &prompt)?;
        let m = compute_metrics(&ref_logits, &gpu_logits)?;
        assert!(m.max_abs_diff < 1e-2, "smollm2 cubecl-wgpu metrics={m:?}");
        assert!(m.cosine_sim > 0.999, "smollm2 cubecl-wgpu metrics={m:?}");
    }

    Ok(())
}

#[test]
fn qwen25_shaped_bias_halfsplit_backend_parity() -> Result<(), Box<dyn Error>> {
    let bytes_biased = build_qwen25_shaped_gguf(GgmlType::Q8_0, true)?;
    let bytes_unbiased = build_qwen25_shaped_gguf(GgmlType::Q8_0, false)?;
    let prompt = [1u32, 4, 9, 16, 25, 36];

    let scalar_biased = LlamaModel::from_gguf(
        GgufFile::from_bytes(bytes_biased.clone())?,
        ComputeBackend::Scalar,
        1,
    )?;
    assert_eq!(scalar_biased.config().architecture, "qwen2");
    assert_eq!(scalar_biased.config().rope_layout, RopeLayout::HalfSplit);
    assert!((scalar_biased.config().rope_theta - 1_000_000.0).abs() < 1.0);
    let biased_logits = run_final_logits(&scalar_biased, &prompt)?;

    let scalar_unbiased = LlamaModel::from_gguf(
        GgufFile::from_bytes(bytes_unbiased)?,
        ComputeBackend::Scalar,
        1,
    )?;
    let unbiased_logits = run_final_logits(&scalar_unbiased, &prompt)?;
    let bias_effect = compute_metrics(&biased_logits, &unbiased_logits)?;
    assert!(
        bias_effect.max_abs_diff > 1e-3,
        "Q/K/V biases had no measurable effect: {bias_effect:?}"
    );

    if ComputeBackend::avx2_available() {
        let avx2_model = LlamaModel::from_gguf(
            GgufFile::from_bytes(bytes_biased.clone())?,
            ComputeBackend::Avx2,
            2,
        )?;
        let avx2_logits = run_final_logits(&avx2_model, &prompt)?;
        let m = compute_metrics(&biased_logits, &avx2_logits)?;
        assert!(m.max_abs_diff < 1e-3, "qwen25 avx2 metrics={m:?}");
        assert!(m.cosine_sim > 0.99999, "qwen25 avx2 metrics={m:?}");
        assert!(m.top1_match, "qwen25 avx2 top1 mismatch: {m:?}");
    }

    #[cfg(feature = "cubecl-wgpu")]
    if ferrite_cubecl::try_new_wgpu_client().is_ok() {
        let gpu_model = LlamaModel::from_gguf(
            GgufFile::from_bytes(bytes_biased)?,
            ComputeBackend::CubeclWgpu,
            1,
        )?;
        let gpu_logits = run_final_logits(&gpu_model, &prompt)?;
        let m = compute_metrics(&biased_logits, &gpu_logits)?;
        assert!(m.max_abs_diff < 1e-2, "qwen25 cubecl-wgpu metrics={m:?}");
        assert!(m.cosine_sim > 0.999, "qwen25 cubecl-wgpu metrics={m:?}");
    }

    Ok(())
}

#[test]
fn qwen25_mixed_kquant_matches_f32_copy() -> Result<(), Box<dyn Error>> {
    let (packed, plain) = build_qwen25_mixed_kquant_pair()?;
    let prompt = [1u32, 7, 13, 21];
    let m_packed = LlamaModel::from_gguf(GgufFile::from_bytes(packed)?, ComputeBackend::Auto, 2)?;
    let m_plain = LlamaModel::from_gguf(GgufFile::from_bytes(plain)?, ComputeBackend::Scalar, 1)?;
    let got = run_final_logits(&m_packed, &prompt)?;
    let want = run_final_logits(&m_plain, &prompt)?;
    let metrics = compute_metrics(&got, &want)?;
    assert!(metrics.cosine_sim > 0.9999, "mixed k-quant metrics={metrics:?}");
    assert!(metrics.top1_match, "mixed k-quant top1 mismatch: {metrics:?}");
    Ok(())
}

fn load_reference_logits(path: &Path) -> Result<(Vec<u32>, Vec<f32>), Box<dyn Error>> {
    let text = std::fs::read_to_string(path)?;
    let v: serde_json::Value = serde_json::from_str(&text)?;
    let tokens: Vec<u32> = serde_json::from_value(v["prompt_tokens"].clone())?;
    let logits: Vec<f32> = serde_json::from_value(v["logits"].clone())?;
    Ok((tokens, logits))
}

fn run_real_model_parity(
    label: &str,
    model_env: &str,
    ref_logits_env: &str,
) -> Result<(), Box<dyn Error>> {
    let Ok(model_path) = std::env::var(model_env) else {
        eprintln!(
            "skipping {label} real-model parity: set {model_env}=path/to/model.gguf \
             (and optionally {ref_logits_env}=path/to/ref_logits.json or LLAMA_CPP_BIN)"
        );
        return Ok(());
    };
    let path = Path::new(&model_path);
    if !path.is_file() {
        eprintln!("skipping {label} real-model parity: file not found at {model_path}");
        return Ok(());
    }

    let (tokens, ref_logits) = match std::env::var(ref_logits_env) {
        Ok(ref_path) => {
            let (t, l) = load_reference_logits(Path::new(&ref_path))?;
            (t, Some(l))
        }
        Err(_) => (vec![1u32, 2, 3], None),
    };

    let gguf_scalar = GgufFile::open(path)?;
    let m_scalar = LlamaModel::from_gguf(gguf_scalar, ComputeBackend::Scalar, 1)?;
    let scalar_logits = run_final_logits(&m_scalar, &tokens)?;

    if ComputeBackend::avx2_available() {
        let m_avx2 = LlamaModel::from_gguf(GgufFile::open(path)?, ComputeBackend::Avx2, 4)?;
        let avx2_logits = run_final_logits(&m_avx2, &tokens)?;
        let m = compute_metrics(&scalar_logits, &avx2_logits)?;
        eprintln!("{label} scalar vs avx2: {m:?}");
        assert!(m.cosine_sim > 0.9999, "{label} scalar vs avx2: {m:?}");
        assert!(m.top1_match, "{label} scalar vs avx2 top1 mismatch: {m:?}");
    }

    if let Some(expected) = ref_logits {
        let m = compute_metrics(&scalar_logits, &expected)?;
        eprintln!("{label} ferrite vs ref logits: {m:?}");
        assert!(m.cosine_sim > 0.999, "{label} vs ref logits: {m:?}");
        assert!(m.top1_match, "{label} vs ref top1 mismatch: {m:?}");
    } else if std::env::var("LLAMA_CPP_BIN").is_ok() {
        eprintln!(
            "{label}: LLAMA_CPP_BIN is set; run benchmarks/compare_logits_llama_cpp.py \
             to dump and compare llama.cpp logits directly."
        );
    }

    Ok(())
}

#[test]
fn real_smollm2_parity_if_configured() -> Result<(), Box<dyn Error>> {
    run_real_model_parity(
        "smollm2",
        "FERRITE_SMOLLM2_GGUF",
        "FERRITE_SMOLLM2_REF_LOGITS",
    )
}

#[test]
fn real_qwen25_parity_if_configured() -> Result<(), Box<dyn Error>> {
    run_real_model_parity(
        "qwen25",
        "FERRITE_QWEN25_GGUF",
        "FERRITE_QWEN25_REF_LOGITS",
    )
}
