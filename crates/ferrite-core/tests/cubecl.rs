//! Whole-model prefill and decode parity tests for CubeCL GPU backends
//! (`cubecl-wgpu` and `cubecl-cuda`) against the CPU `Scalar` reference.
#![cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cuda"))]

use ferrite_core::{BatchToken, ComputeBackend, LlamaModel, ferrite_cubecl};
use ferrite_gguf::{GgmlType, GgufFile, SyntheticModelConfig, build_synthetic_llama_gguf};
use ferrite_kv::{BlockTable, KvCacheConfig, KvDtype, PagedKvCache};
use std::error::Error;

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn available_backends(test_name: &str) -> Vec<(&'static str, ComputeBackend)> {
    let mut backends = Vec::new();
    #[cfg(feature = "cubecl-wgpu")]
    match ferrite_cubecl::try_new_wgpu_client() {
        Ok(_) => backends.push(("cubecl-wgpu", ComputeBackend::CubeclWgpu)),
        Err(err) => eprintln!("skipping cubecl-wgpu in {test_name}: {err}"),
    }
    #[cfg(feature = "cubecl-cuda")]
    match ferrite_cubecl::try_new_cuda_client() {
        Ok(_) => backends.push(("cubecl-cuda", ComputeBackend::CubeclCuda)),
        Err(err) => eprintln!("skipping cubecl-cuda in {test_name}: {err}"),
    }
    backends
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx as u32
}

fn verify_prefill_and_decode(
    backend_name: &str,
    backend: ComputeBackend,
    ty: GgmlType,
    tol: f32,
) -> Result<(), Box<dyn Error>> {
    let cfg = SyntheticModelConfig::tiny(ty);
    let bytes = build_synthetic_llama_gguf(&cfg)?;
    let cpu_model = LlamaModel::from_gguf(
        GgufFile::from_bytes(bytes.clone())?,
        ComputeBackend::Scalar,
        1,
    )?;
    let gpu_model = LlamaModel::from_gguf(GgufFile::from_bytes(bytes)?, backend, 1)?;
    let mc = cpu_model.config();

    let kv_cfg = KvCacheConfig {
        n_layers: mc.n_layers,
        n_kv_heads: mc.n_kv_heads,
        head_dim: mc.head_dim,
        block_size: 4,
        num_blocks: 32,
        dtype: KvDtype::F32,
        enable_prefix_cache: true,
    };

    let prompt = [1u32, 5, 12, 23, 34, 45];
    let mut kv_cpu = PagedKvCache::new(kv_cfg.clone());
    let mut kv_gpu = PagedKvCache::new(kv_cfg);
    let mut t_cpu = BlockTable::new();
    let mut t_gpu = BlockTable::new();
    let decode_steps = 4usize;
    kv_cpu.ensure_capacity(&mut t_cpu, prompt.len() + decode_steps)?;
    kv_gpu.ensure_capacity(&mut t_gpu, prompt.len() + decode_steps)?;

    // Prefill parity
    let prefill_cpu = cpu_model.forward_sequence(&prompt, 0, &mut t_cpu, &mut kv_cpu)?;
    let prefill_gpu = gpu_model.forward_sequence(&prompt, 0, &mut t_gpu, &mut kv_gpu)?;
    assert_eq!(prefill_cpu.len(), prefill_gpu.len());
    for (step, (lc, lg)) in prefill_cpu.iter().zip(prefill_gpu.iter()).enumerate() {
        let diff = max_diff(lc, lg);
        assert!(
            diff < tol,
            "{backend_name} {ty} prefill step={step} diff={diff} tol={tol}"
        );
    }

    // Autoregressive decode parity (feeding CPU greedy token to both to avoid drift masking errors)
    let mut next_tok = prefill_cpu.last().map(|l| argmax(l)).unwrap_or(1);
    for step in 0..decode_steps {
        let pos = prompt.len() + step;
        let out_cpu = cpu_model.forward_batch(
            &mut [BatchToken {
                token_id: next_tok,
                pos,
                block_table: &mut t_cpu,
                compute_logits: true,
            }],
            &mut kv_cpu,
        )?;
        let out_gpu = gpu_model.forward_batch(
            &mut [BatchToken {
                token_id: next_tok,
                pos,
                block_table: &mut t_gpu,
                compute_logits: true,
            }],
            &mut kv_gpu,
        )?;
        let (Some(Some(lc)), Some(Some(lg))) = (out_cpu.first(), out_gpu.first()) else {
            return Err("expected decode logits".into());
        };
        let diff = max_diff(lc, lg);
        assert!(
            diff < tol,
            "{backend_name} {ty} decode step={step} diff={diff} tol={tol}"
        );
        next_tok = argmax(lc);
    }

    // Sealed prefix + CoW branch check across a mixed batch
    kv_cpu.seal_block(&mut t_cpu, 0, &prompt[0..4])?;
    kv_gpu.seal_block(&mut t_gpu, 0, &prompt[0..4])?;
    let mut b_cpu = kv_cpu.match_prefix(&prompt[0..4]).table;
    let mut b_gpu = kv_gpu.match_prefix(&prompt[0..4]).table;
    kv_cpu.ensure_capacity(&mut b_cpu, 6)?;
    kv_gpu.ensure_capacity(&mut b_gpu, 6)?;

    let batch_cpu = cpu_model.forward_batch(
        &mut [
            BatchToken {
                token_id: 7,
                pos: prompt.len() + decode_steps,
                block_table: &mut t_cpu,
                compute_logits: true,
            },
            BatchToken {
                token_id: 9,
                pos: 4,
                block_table: &mut b_cpu,
                compute_logits: true,
            },
        ],
        &mut kv_cpu,
    )?;
    let batch_gpu = gpu_model.forward_batch(
        &mut [
            BatchToken {
                token_id: 7,
                pos: prompt.len() + decode_steps,
                block_table: &mut t_gpu,
                compute_logits: true,
            },
            BatchToken {
                token_id: 9,
                pos: 4,
                block_table: &mut b_gpu,
                compute_logits: true,
            },
        ],
        &mut kv_gpu,
    )?;
    for (i, (oc, og)) in batch_cpu.iter().zip(batch_gpu.iter()).enumerate() {
        let (Some(lc), Some(lg)) = (oc, og) else {
            return Err("expected mixed-batch logits".into());
        };
        let diff = max_diff(lc, lg);
        assert!(
            diff < tol,
            "{backend_name} {ty} cow_batch={i} diff={diff} tol={tol}"
        );
    }

    Ok(())
}

#[test]
fn cubecl_whole_model_prefill_decode_parity() -> Result<(), Box<dyn Error>> {
    let backends = available_backends("cubecl_whole_model_prefill_decode_parity");
    let cases = [
        (GgmlType::F32, 1e-3f32),
        (GgmlType::F16, 1e-2f32),
        (GgmlType::Q8_0, 1e-2f32),
        (GgmlType::Q4_0, 1e-2f32),
    ];
    for (backend_name, backend) in backends {
        for (ty, tol) in cases {
            verify_prefill_and_decode(backend_name, backend, ty, tol)?;
        }
    }
    Ok(())
}
