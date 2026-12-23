pub mod kernels;
pub mod model;
pub mod quant;
#[cfg(feature = "wgpu-backend")]
pub mod wgpu_backend;

pub use kernels::{
    ComputeBackend, CpuFeatures, apply_rope, apply_rope_frequencies, matvec_quantized, rmsnorm,
    rope_frequencies, silu_mul,
};
pub use model::{BatchToken, CoreError, LlamaModel};
pub use quant::{dequantize_q4_0, dequantize_q8_0, dequantize_row, quantize_q4_0, quantize_q8_0};
#[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cuda"))]
pub use ferrite_cubecl;
#[cfg(feature = "wgpu-backend")]
pub use wgpu_backend::WgpuExecutor;

#[cfg(test)]
mod tests {
    use super::*;
    use ferrite_gguf::{
        GgmlType, GgufError, GgufFile, GgufWriter, MetadataValue, ModelConfig, RopeLayout,
        SyntheticModelConfig, build_synthetic_llama_gguf,
    };
    use ferrite_kv::{BlockTable, KvCacheConfig, KvDtype, PagedKvCache};

    #[test]
    fn quant_round_trip_accuracy() {
        let src: Vec<f32> = (0..1024)
            .map(|i| ((i as f32) * 0.037).sin() * 1.5)
            .collect();

        let q8 = quantize_q8_0(&src);
        let mut dq8 = vec![0.0f32; src.len()];
        dequantize_q8_0(&q8, &mut dq8);
        let max_err_q8 = src
            .iter()
            .zip(dq8.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_q8 < 0.03, "q8 max err={max_err_q8}");

        let q4 = quantize_q4_0(&src);
        let mut dq4 = vec![0.0f32; src.len()];
        dequantize_q4_0(&q4, &mut dq4);
        let max_err_q4 = src
            .iter()
            .zip(dq4.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_q4 < 0.25, "q4 max err={max_err_q4}");
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_matches_scalar_parity() {
        if !ComputeBackend::avx2_available() {
            return;
        }
        for cols in [32usize, 64, 256, 1024, 2048] {
            let rows = 16;
            let w_f32: Vec<f32> = (0..(rows * cols))
                .map(|i| ((i as f32) * 0.013).sin() * 0.8)
                .collect();
            let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.029).cos()).collect();

            for (ty, encoded) in [
                (GgmlType::Q8_0, quantize_q8_0(&w_f32)),
                (GgmlType::Q4_0, quantize_q4_0(&w_f32)),
                (
                    GgmlType::F32,
                    w_f32
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<u8>>(),
                ),
            ] {
                let mut out_s = vec![0.0f32; rows];
                let mut out_a = vec![0.0f32; rows];
                matvec_quantized(
                    &encoded,
                    ty,
                    rows,
                    cols,
                    &x,
                    &mut out_s,
                    ComputeBackend::Scalar,
                    1,
                );
                matvec_quantized(
                    &encoded,
                    ty,
                    rows,
                    cols,
                    &x,
                    &mut out_a,
                    ComputeBackend::Avx2,
                    1,
                );
                let max_diff = out_s
                    .iter()
                    .zip(out_a.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(max_diff < 1e-3, "ty={ty} cols={cols} max_diff={max_diff}");
            }
        }
    }

    #[test]
    fn sequential_vs_batched_forward_equivalence() -> Result<(), Box<dyn std::error::Error>> {
        let cfg = SyntheticModelConfig::tiny(GgmlType::Q8_0);
        let bytes = build_synthetic_llama_gguf(&cfg)?;
        let gguf = GgufFile::from_bytes(bytes)?;
        let model = LlamaModel::from_gguf(gguf, ComputeBackend::Auto, 1)?;
        let mc = model.config();

        let kv_cfg = KvCacheConfig {
            n_layers: mc.n_layers,
            n_kv_heads: mc.n_kv_heads,
            head_dim: mc.head_dim,
            block_size: 4,
            num_blocks: 32,
            dtype: KvDtype::F32,
            enable_prefix_cache: false,
        };

        let prompt = [1u32, 5, 12, 23, 34, 45];

        // Sequential single-token forward
        let mut kv_seq = PagedKvCache::new(kv_cfg.clone());
        let mut tbl_seq = BlockTable::new();
        kv_seq.ensure_capacity(&mut tbl_seq, prompt.len())?;
        let mut last_seq = Vec::new();
        for (pos, &tok) in prompt.iter().enumerate() {
            let mut batch = [BatchToken {
                token_id: tok,
                pos,
                block_table: &mut tbl_seq,
                compute_logits: pos + 1 == prompt.len(),
            }];
            let out = model.forward_batch(&mut batch, &mut kv_seq)?;
            if let Some(l) = out.into_iter().next().flatten() {
                last_seq = l;
            }
        }

        // Batched prefill forward
        let mut kv_bat = PagedKvCache::new(kv_cfg);
        let mut tbl_bat = BlockTable::new();
        kv_bat.ensure_capacity(&mut tbl_bat, prompt.len())?;
        let mut last_bat = Vec::new();
        for chunk_start in (0..prompt.len()).step_by(3) {
            let chunk_end = (chunk_start + 3).min(prompt.len());
            for (pos, &tok) in prompt[chunk_start..chunk_end].iter().enumerate() {
                let abs_pos = chunk_start + pos;
                let mut batch = [BatchToken {
                    token_id: tok,
                    pos: abs_pos,
                    block_table: &mut tbl_bat,
                    compute_logits: abs_pos + 1 == prompt.len(),
                }];
                let out = model.forward_batch(&mut batch, &mut kv_bat)?;
                if let Some(l) = out.into_iter().next().flatten() {
                    last_bat = l;
                }
            }
        }

        assert_eq!(last_seq.len(), last_bat.len());
        let max_diff = last_seq
            .iter()
            .zip(last_bat.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "max_diff={max_diff}");

        // Several tokens in one call: exactly the same numbers, for one thread and for more.
        for threads in [1, 3] {
            let gguf = GgufFile::from_bytes(build_synthetic_llama_gguf(&cfg)?)?;
            let model = LlamaModel::from_gguf(gguf, ComputeBackend::Auto, threads)?;
            let mut table = BlockTable::new();
            kv_seq.ensure_capacity(&mut table, prompt.len())?;
            let first = model.forward_sequence(&prompt[..2], 0, &mut table, &mut kv_seq)?;
            let rest = model.forward_sequence(&prompt[2..], 2, &mut table, &mut kv_seq)?;
            assert_eq!((first.len(), rest.len()), (2, 4));
            assert_eq!(rest.last(), Some(&last_seq));
            kv_seq.free_table(&mut table);
        }
        Ok(())
    }

    /// Copy a synthetic model, optionally as `qwen2` with the Q/K rows in Hugging Face order,
    /// and with one tensor's dimensions replaced.
    fn rebuild(
        src: &GgufFile,
        as_qwen2: bool,
        reshape: Option<(&str, Vec<u64>)>,
    ) -> Result<GgufFile, Box<dyn std::error::Error>> {
        let cfg = ModelConfig::from_gguf(src)?;
        let mut w = GgufWriter::default();
        for (k, v) in src.metadata() {
            if !as_qwen2 {
                w.add_metadata(k.clone(), v.clone());
            } else if k == "general.architecture" {
                w.add_metadata(k.clone(), MetadataValue::String("qwen2".into()));
            } else {
                w.add_metadata(k.replace("llama.", "qwen2."), v.clone());
            }
        }
        for t in src.tensors() {
            let mut data = src.tensor_data(&t.name)?.to_vec();
            if as_qwen2 && (t.name.contains("attn_q") || t.name.contains("attn_k")) {
                // Inverse of llama.cpp's `permute`: GGUF row 2i+s of a head was row s*half+i.
                let row = data.len() / t.dims[1] as usize;
                let half = cfg.head_dim / 2;
                let gguf_rows = data.clone();
                for (r, chunk) in gguf_rows.chunks(row).enumerate() {
                    let (head, i) = (r / cfg.head_dim, r % cfg.head_dim);
                    let dst = (head * cfg.head_dim + (i % 2) * half + i / 2) * row;
                    data[dst..dst + row].copy_from_slice(chunk);
                }
            }
            let dims = match &reshape {
                Some((name, dims)) if *name == t.name => dims.clone(),
                _ => t.dims.clone(),
            };
            w.add_tensor(t.name.clone(), dims, t.ggml_type, data);
        }
        Ok(GgufFile::from_bytes(w.to_bytes()?)?)
    }

    fn last_logits(gguf: GgufFile) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        let model = LlamaModel::from_gguf(gguf, ComputeBackend::Scalar, 1)?;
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
        let mut logits = Vec::new();
        for (pos, token_id) in [1u32, 5, 12, 23, 34, 45].into_iter().enumerate() {
            let mut batch = [BatchToken {
                token_id,
                pos,
                block_table: &mut table,
                compute_logits: true,
            }];
            logits = model
                .forward_batch(&mut batch, &mut kv)?
                .remove(0)
                .unwrap_or_default();
        }
        Ok(logits)
    }

    #[test]
    fn rope_layouts_match_the_ggml_definitions() {
        // One head of four values at position 1: the pair rates are 1 and 1/100.
        let (s0, c0) = 1.0f32.sin_cos();
        let (s1, c1) = 0.01f32.sin_cos();
        let mut v = [1.0f32, 2.0, 3.0, 4.0];
        apply_rope(&mut v, 1, 4, 1, 10_000.0, RopeLayout::Interleaved);
        let want = [
            c0 - 2.0 * s0,
            s0 + 2.0 * c0,
            3.0 * c1 - 4.0 * s1,
            3.0 * s1 + 4.0 * c1,
        ];
        assert!(
            v.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-5),
            "{v:?}"
        );

        let mut v = [1.0f32, 2.0, 3.0, 4.0];
        apply_rope(&mut v, 1, 4, 1, 10_000.0, RopeLayout::HalfSplit);
        let want = [
            c0 - 3.0 * s0,
            2.0 * c1 - 4.0 * s1,
            s0 + 3.0 * c0,
            2.0 * s1 + 4.0 * c1,
        ];
        assert!(
            v.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-5),
            "{v:?}"
        );
    }

    #[test]
    fn rope_scaling_divides_the_rotation_rates() -> Result<(), Box<dyn std::error::Error>> {
        let freqs = rope_frequencies(4, 10_000.0, 0.5, Some(&[1.0, 8.0]));
        assert!((freqs[0] - 0.5).abs() < 1e-7 && (freqs[1] - 0.01 * 0.5 / 8.0).abs() < 1e-7);

        let bytes = build_synthetic_llama_gguf(&SyntheticModelConfig::tiny(GgmlType::F32))?;
        let src = GgufFile::from_bytes(bytes)?;
        let with = |factors: Option<Vec<f32>>, linear: f32| {
            let mut w = GgufWriter::default();
            for (k, v) in src.metadata() {
                w.add_metadata(k.clone(), v.clone());
            }
            w.add_metadata("llama.rope.scaling.factor", MetadataValue::Float32(linear));
            for t in src.tensors() {
                w.add_tensor(
                    t.name.clone(),
                    t.dims.clone(),
                    t.ggml_type,
                    src.tensor_data(&t.name)?.to_vec(),
                );
            }
            if let Some(f) = factors {
                let data = f.iter().flat_map(|v| v.to_le_bytes()).collect();
                w.add_tensor(
                    "rope_freqs.weight",
                    vec![f.len() as u64],
                    GgmlType::F32,
                    data,
                );
            }
            last_logits(GgufFile::from_bytes(w.to_bytes()?)?)
        };
        let diff = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        let plain = with(None, 1.0)?;
        let linear = with(None, 8.0)?;
        assert!(diff(&plain, &linear) > 1e-3, "linear scaling had no effect");
        // A `rope_freqs` tensor that divides every pair by 8 is linear scaling by 8.
        assert!(diff(&linear, &with(Some(vec![8.0; 16]), 1.0)?) < 1e-5);
        assert!(diff(&plain, &with(Some(vec![1.0; 16]), 1.0)?) < 1e-5);

        assert!(with(Some(vec![1.0; 15]), 1.0).is_err());
        assert!(with(Some(vec![0.0; 16]), 1.0).is_err());
        Ok(())
    }

    #[test]
    fn llama_and_unpermuted_qwen2_weights_give_the_same_logits()
    -> Result<(), Box<dyn std::error::Error>> {
        let bytes = build_synthetic_llama_gguf(&SyntheticModelConfig::tiny(GgmlType::F32))?;
        let llama = GgufFile::from_bytes(bytes)?;
        let qwen = rebuild(&llama, true, None)?;
        let (a, b) = (last_logits(llama)?, last_logits(qwen)?);
        let max_diff = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(!a.is_empty() && max_diff < 1e-4, "max_diff={max_diff}");
        Ok(())
    }

    #[test]
    fn a_model_refuses_avx2_on_a_cpu_without_it() -> Result<(), Box<dyn std::error::Error>> {
        let bytes = build_synthetic_llama_gguf(&SyntheticModelConfig::tiny(GgmlType::Q8_0))?;
        let old = CpuFeatures {
            avx2: false,
            fma: false,
        };
        let load = |backend| {
            let gguf = GgufFile::from_bytes(bytes.clone())?;
            LlamaModel::from_gguf_on(old, gguf, backend, 1).map(|_| ())
        };
        assert!(matches!(
            load(ComputeBackend::Avx2),
            Err(CoreError::MissingCpuFeatures(_))
        ));
        load(ComputeBackend::Auto)?;
        load(ComputeBackend::Scalar)?;
        Ok(())
    }

    #[test]
    fn tensor_shapes_must_match_the_metadata() -> Result<(), Box<dyn std::error::Error>> {
        let bytes = build_synthetic_llama_gguf(&SyntheticModelConfig::tiny(GgmlType::F32))?;
        let src = GgufFile::from_bytes(bytes)?;
        for (name, dims) in [
            ("token_embd.weight", vec![128, 3]),
            ("blk.1.attn_k.weight", vec![128, 32]),
            ("blk.0.ffn_norm.weight", vec![64]),
            ("output.weight", vec![64, 64]),
        ] {
            let bad = rebuild(&src, false, Some((name, dims)))?;
            let err = LlamaModel::from_gguf(bad, ComputeBackend::Scalar, 1);
            assert!(
                matches!(&err, Err(CoreError::Gguf(GgufError::InvalidTensorShape { name: n, .. })) if n == name),
                "{name}"
            );
        }
        Ok(())
    }

    #[cfg(feature = "wgpu-backend")]
    #[test]
    fn wgpu_backend_parity_if_available() {
        let Some(exec) = WgpuExecutor::try_new() else {
            return;
        };
        let rows = 8;
        let cols = 128;
        let w_f32: Vec<f32> = (0..(rows * cols))
            .map(|i| ((i as f32) * 0.017).sin() * 0.5)
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.031).cos()).collect();

        let q8 = quantize_q8_0(&w_f32);
        let mut ref_q8 = vec![0.0f32; rows];
        matvec_quantized(
            &q8,
            GgmlType::Q8_0,
            rows,
            cols,
            &x,
            &mut ref_q8,
            ComputeBackend::Scalar,
            1,
        );
        if let Some(gpu_q8) = exec.matvec_q8_0(&q8, rows, cols, &x) {
            let max_diff = ref_q8
                .iter()
                .zip(gpu_q8.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-2, "wgpu q8 max_diff={max_diff}");
        }

        let q4 = quantize_q4_0(&w_f32);
        let mut ref_q4 = vec![0.0f32; rows];
        matvec_quantized(
            &q4,
            GgmlType::Q4_0,
            rows,
            cols,
            &x,
            &mut ref_q4,
            ComputeBackend::Scalar,
            1,
        );
        if let Some(gpu_q4) = exec.matvec_q4_0(&q4, rows, cols, &x) {
            let max_diff = ref_q4
                .iter()
                .zip(gpu_q4.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-2, "wgpu q4 max_diff={max_diff}");
        }
    }

    #[cfg(feature = "cubecl-wgpu")]
    #[test]
    fn cubecl_wgpu_forward_and_cow_parity() -> Result<(), Box<dyn std::error::Error>> {
        if ferrite_cubecl::try_new_wgpu_client().is_err() {
            eprintln!("skipping cubecl_wgpu_forward_and_cow_parity: no usable wgpu device");
            return Ok(());
        }

        for (ty, tol) in [
            (GgmlType::F32, 1e-3f32),
            (GgmlType::Q8_0, 1e-2f32),
            (GgmlType::Q4_0, 1e-2f32),
        ] {
            let cfg = SyntheticModelConfig::tiny(ty);
            let bytes = build_synthetic_llama_gguf(&cfg)?;
            let m_cpu = LlamaModel::from_gguf(
                GgufFile::from_bytes(bytes.clone())?,
                ComputeBackend::Scalar,
                1,
            )?;
            let m_gpu =
                LlamaModel::from_gguf(GgufFile::from_bytes(bytes)?, ComputeBackend::CubeclWgpu, 1)?;
            let mc = m_cpu.config();
            let kv_cfg = KvCacheConfig {
                n_layers: mc.n_layers,
                n_kv_heads: mc.n_kv_heads,
                head_dim: mc.head_dim,
                block_size: 4,
                num_blocks: 16,
                dtype: KvDtype::F32,
                enable_prefix_cache: true,
            };

            let prompt = [1u32, 2, 3, 4, 5, 6];
            let mut kv_cpu = PagedKvCache::new(kv_cfg.clone());
            let mut kv_gpu = PagedKvCache::new(kv_cfg);
            let mut t_cpu = BlockTable::new();
            let mut t_gpu = BlockTable::new();
            kv_cpu.ensure_capacity(&mut t_cpu, prompt.len() + 2)?;
            kv_gpu.ensure_capacity(&mut t_gpu, prompt.len() + 2)?;

            let seq_cpu = m_cpu.forward_sequence(&prompt, 0, &mut t_cpu, &mut kv_cpu)?;
            let seq_gpu = m_gpu.forward_sequence(&prompt, 0, &mut t_gpu, &mut kv_gpu)?;
            assert_eq!(seq_cpu.len(), seq_gpu.len());
            for (step, (lc, lg)) in seq_cpu.iter().zip(seq_gpu.iter()).enumerate() {
                let diff = lc
                    .iter()
                    .zip(lg.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(diff < tol, "ty={ty} step={step} diff={diff} tol={tol}");
            }

            // Seal prefix block 0 and branch a divergent continuation (CoW copy on GPU).
            kv_cpu.seal_block(&mut t_cpu, 0, &prompt[0..4])?;
            kv_gpu.seal_block(&mut t_gpu, 0, &prompt[0..4])?;
            let mut c_cpu = kv_cpu.match_prefix(&prompt[0..4]).table;
            let mut c_gpu = kv_gpu.match_prefix(&prompt[0..4]).table;
            kv_cpu.ensure_capacity(&mut c_cpu, 6)?;
            kv_gpu.ensure_capacity(&mut c_gpu, 6)?;

            let b_cpu = m_cpu.forward_batch(
                &mut [
                    BatchToken {
                        token_id: 7,
                        pos: 6,
                        block_table: &mut t_cpu,
                        compute_logits: true,
                    },
                    BatchToken {
                        token_id: 9,
                        pos: 4,
                        block_table: &mut c_cpu,
                        compute_logits: true,
                    },
                ],
                &mut kv_cpu,
            )?;
            let b_gpu = m_gpu.forward_batch(
                &mut [
                    BatchToken {
                        token_id: 7,
                        pos: 6,
                        block_table: &mut t_gpu,
                        compute_logits: true,
                    },
                    BatchToken {
                        token_id: 9,
                        pos: 4,
                        block_table: &mut c_gpu,
                        compute_logits: true,
                    },
                ],
                &mut kv_gpu,
            )?;
            for (i, (oc, og)) in b_cpu.iter().zip(b_gpu.iter()).enumerate() {
                let (Some(lc), Some(lg)) = (oc, og) else {
                    return Err("expected logits".into());
                };
                let diff = lc
                    .iter()
                    .zip(lg.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(diff < tol, "ty={ty} cow_batch={i} diff={diff} tol={tol}");
            }
        }
        Ok(())
    }
}
