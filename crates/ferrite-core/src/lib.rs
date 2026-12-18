pub mod kernels;
pub mod model;
pub mod quant;
#[cfg(feature = "wgpu-backend")]
pub mod wgpu_backend;

pub use kernels::{ComputeBackend, apply_rope, matvec_quantized, rmsnorm, silu_mul};
pub use model::{BatchToken, CoreError, LlamaModel};
pub use quant::{dequantize_q4_0, dequantize_q8_0, quantize_q4_0, quantize_q8_0};
#[cfg(feature = "wgpu-backend")]
pub use wgpu_backend::WgpuExecutor;

#[cfg(test)]
mod tests {
    use super::*;
    use ferrite_gguf::{GgmlType, GgufFile, SyntheticModelConfig, build_synthetic_llama_gguf};
    use ferrite_kv::{BlockTable, KvCacheConfig, KvDtype, PagedKvCache};

    #[test]
    fn quant_round_trip_accuracy() {
        let src: Vec<f32> = (0..1024).map(|i| ((i as f32) * 0.037).sin() * 1.5).collect();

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
                    w_f32.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
                ),
            ] {
                let mut out_s = vec![0.0f32; rows];
                let mut out_a = vec![0.0f32; rows];
                matvec_quantized(&encoded, ty, rows, cols, &x, &mut out_s, ComputeBackend::Scalar, 1);
                matvec_quantized(&encoded, ty, rows, cols, &x, &mut out_a, ComputeBackend::Avx2, 1);
                let max_diff = out_s
                    .iter()
                    .zip(out_a.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 1e-3,
                    "ty={ty} cols={cols} max_diff={max_diff}"
                );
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
        matvec_quantized(&q8, GgmlType::Q8_0, rows, cols, &x, &mut ref_q8, ComputeBackend::Scalar, 1);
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
        matvec_quantized(&q4, GgmlType::Q4_0, rows, cols, &x, &mut ref_q4, ComputeBackend::Scalar, 1);
        if let Some(gpu_q4) = exec.matvec_q4_0(&q4, rows, cols, &x) {
            let max_diff = ref_q4
                .iter()
                .zip(gpu_q4.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-2, "wgpu q4 max_diff={max_diff}");
        }
    }
}
