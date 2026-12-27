#![forbid(unsafe_code)]

use std::time::Instant;

use ferrite_core::{
    ComputeBackend, CpuFeatures, LlamaModel, matvec_quantized, quantize_q4_0, quantize_q8_0,
};
use ferrite_engine::{
    MetricsRegistry, SamplingParams, Scheduler, SchedulerConfig, Sequence, StreamEvent,
    speculative_generate,
};
use ferrite_gguf::{
    GgmlType, GgufFile, SyntheticModelConfig, Tokenizer, build_synthetic_llama_gguf,
};
use ferrite_grammar::{GrammarMasker, JsonConstraint, JsonFsm, SchemaNode};
use ferrite_kv::{BlockTable, ContiguousKvBaseline, KvCacheConfig, KvDtype, PagedKvCache};
use tokio::sync::mpsc;

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn bench_matmul() {
    println!("## 1. Quantized Matmul Microbenchmark (Scalar vs AVX2+FMA)");
    // Without this, the AVX2 column would show the scalar kernels again.
    if let Err(err) = ComputeBackend::Avx2.check(CpuFeatures::detect()) {
        println!("Skipped: {err}.\n");
        return;
    }
    println!(
        "| Format | Shape (rows x cols) | Scalar (ms) | AVX2 (ms) | Speedup | Bandwidth (GB/s) |"
    );
    println!("| --- | --- | ---: | ---: | ---: | ---: |");

    let shapes = [(1024usize, 1024usize), (2048, 2048), (2048, 5632)];
    let iters = 8usize;

    for (rows, cols) in shapes {
        let w_f32: Vec<f32> = (0..(rows * cols))
            .map(|i| ((i as f32) * 0.007).sin() * 0.5)
            .collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.013).cos()).collect();
        let mut out = vec![0.0f32; rows];

        for (label, ty, encoded) in [
            ("Q8_0", GgmlType::Q8_0, quantize_q8_0(&w_f32)),
            ("Q4_0", GgmlType::Q4_0, quantize_q4_0(&w_f32)),
        ] {
            // Warmup
            matvec_quantized(
                &encoded,
                ty,
                rows,
                cols,
                &x,
                &mut out,
                ComputeBackend::Scalar,
                1,
            );
            matvec_quantized(
                &encoded,
                ty,
                rows,
                cols,
                &x,
                &mut out,
                ComputeBackend::Avx2,
                1,
            );

            let t0 = Instant::now();
            for _ in 0..iters {
                matvec_quantized(
                    &encoded,
                    ty,
                    rows,
                    cols,
                    &x,
                    &mut out,
                    ComputeBackend::Scalar,
                    1,
                );
            }
            let scalar_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            let t1 = Instant::now();
            for _ in 0..iters {
                matvec_quantized(
                    &encoded,
                    ty,
                    rows,
                    cols,
                    &x,
                    &mut out,
                    ComputeBackend::Avx2,
                    1,
                );
            }
            let avx_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            let speedup = scalar_ms / avx_ms.max(1e-9);
            let bytes = (encoded.len() + x.len() * 4 + out.len() * 4) as f64;
            let gbps = bytes / (avx_ms / 1000.0) / 1e9;

            println!(
                "| {label} | {rows} x {cols} | {scalar_ms:.3} | {avx_ms:.3} | {speedup:.2}x | {gbps:.2} |"
            );
        }
    }
    println!();
}

#[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cuda"))]
struct CubeBenchTarget {
    label: &'static str,
    backend: ComputeBackend,
}

#[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cuda"))]
fn compiled_cubecl_targets() -> Vec<CubeBenchTarget> {
    vec![
        #[cfg(feature = "cubecl-wgpu")]
        CubeBenchTarget {
            label: "CubeCL wgpu",
            backend: ComputeBackend::CubeclWgpu,
        },
        #[cfg(feature = "cubecl-cuda")]
        CubeBenchTarget {
            label: "CubeCL CUDA",
            backend: ComputeBackend::CubeclCuda,
        },
    ]
}

#[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cuda"))]
fn time_cpu_matmul(
    encoded: &[u8],
    ty: GgmlType,
    shape: (usize, usize),
    xs: &[f32],
    out: &mut [f32],
    backend: ComputeBackend,
    iters: usize,
) -> f64 {
    use ferrite_core::kernels::matmul_quantized;
    let (rows, cols) = shape;
    matmul_quantized(encoded, ty, rows, cols, xs, out, backend, 1);
    let t0 = Instant::now();
    for _ in 0..iters {
        matmul_quantized(encoded, ty, rows, cols, xs, out, backend, 1);
    }
    t0.elapsed().as_secs_f64() * 1000.0 / iters as f64
}

#[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cuda"))]
fn synthetic_quant_bytes(
    ty: GgmlType,
    rows: usize,
    cols: usize,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut seed = 0x1337_u32;
    let total_elems = rows
        .checked_mul(cols)
        .ok_or("quantized matrix dimensions overflow")?;
    let mut bytes: Vec<u8> = (0..ty.byte_size_for_elements(total_elems)?)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 24) as u8
        })
        .collect();
    let scales: &[(usize, u16)] = match ty {
        GgmlType::Q4K | GgmlType::Q5K => &[(0, 0x0C00), (2, 0x0C00)],
        GgmlType::Q6K => &[(208, 0x0400)],
        GgmlType::Q5_0 => &[(0, 0x1400)],
        GgmlType::Q5_1 => &[(0, 0x1400), (2, 0x1400)],
        _ => &[],
    };
    if !scales.is_empty() {
        for block in bytes.chunks_mut(ty.type_size()) {
            for &(at, bits) in scales {
                block[at..at + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
    }
    Ok(bytes)
}

#[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cuda"))]
fn build_synthetic_q4_k_m_gguf(
    cfg: &SyntheticModelConfig,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    use ferrite_gguf::GgufWriter;

    let src = GgufFile::from_bytes(build_synthetic_llama_gguf(cfg)?)?;
    let mut writer = GgufWriter::default();
    for (k, v) in src.metadata() {
        writer.add_metadata(k.clone(), v.clone());
    }
    let mut seed = 1u32;
    for t in src.tensors() {
        let raw = src.tensor_data(&t.name)?.to_vec();
        if t.dims.len() < 2 {
            writer.add_tensor(t.name.clone(), t.dims.clone(), t.ggml_type, raw);
            continue;
        }
        let ty = match t.name.as_str() {
            "output.weight" => GgmlType::Q6K,
            n if n.contains("attn_v") || n.contains("ffn_down") => GgmlType::Q6K,
            n if n.contains("ffn_up") => GgmlType::Q5_0,
            _ => GgmlType::Q4K,
        };
        let mut bytes: Vec<u8> = (0..ty.byte_size_for_elements(t.element_count()?)?)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed >> 24) as u8
            })
            .collect();
        let scales: &[(usize, u16)] = match ty {
            GgmlType::Q4K => &[(0, 0x0C00), (2, 0x0C00)],
            GgmlType::Q6K => &[(208, 0x0400)],
            _ => &[(0, 0x1400)],
        };
        for block in bytes.chunks_mut(ty.type_size()) {
            for &(at, bits) in scales {
                block[at..at + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
        writer.add_tensor(t.name.clone(), t.dims.clone(), ty, bytes);
    }
    Ok(writer.to_bytes()?)
}

#[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cuda"))]
fn bench_cubecl_matmul(
    target: &CubeBenchTarget,
    avx2_ok: bool,
) -> Result<bool, Box<dyn std::error::Error>> {
    use ferrite_core::ferrite_cubecl::{CubeWeight, GpuBuf};

    let client_res = match target.backend {
        #[cfg(feature = "cubecl-wgpu")]
        ComputeBackend::CubeclWgpu => ferrite_core::ferrite_cubecl::try_new_wgpu_client(),
        #[cfg(feature = "cubecl-cuda")]
        ComputeBackend::CubeclCuda => ferrite_core::ferrite_cubecl::try_new_cuda_client(),
        _ => return Ok(false),
    };
    let (client, device_name) = match client_res {
        Ok(pair) => pair,
        Err(err) => {
            println!("Skipped {}: no usable GPU adapter ({err}).\n", target.label);
            return Ok(false);
        }
    };

    println!(
        "## 1b. Quantized Matmul on {} (Decode n=1 & Prefill n=32)",
        target.label
    );
    println!("Device: `{device_name}` (GPU timing includes kernel launch + host readback).\n");
    println!(
        "| Format | Shape (rows x cols) | n_tokens | Scalar (ms) | AVX2 (ms) | GPU (ms) | GPU vs AVX2 | GPU BW (GB/s) |"
    );
    println!("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |");

    let shapes = [(1024usize, 1024usize), (2048, 2048), (2048, 5632)];
    let token_counts = [1usize, 32usize];

    for (rows, cols) in shapes {
        let w_f32: Vec<f32> = (0..(rows * cols))
            .map(|i| ((i as f32) * 0.007).sin() * 0.5)
            .collect();
        let mut weights = vec![
            ("Q8_0", GgmlType::Q8_0, quantize_q8_0(&w_f32)),
            ("Q4_0", GgmlType::Q4_0, quantize_q4_0(&w_f32)),
        ];
        if (rows, cols) == (2048, 5632) {
            for (label, ty) in [
                ("Q5_0", GgmlType::Q5_0),
                ("Q5_1", GgmlType::Q5_1),
                ("Q4_K", GgmlType::Q4K),
                ("Q5_K", GgmlType::Q5K),
                ("Q6_K", GgmlType::Q6K),
            ] {
                weights.push((label, ty, synthetic_quant_bytes(ty, rows, cols)?));
            }
        }

        for (label, ty, encoded) in &weights {
            let w_gpu = CubeWeight::upload(&client, *ty, encoded, rows, cols)?;
            for &n_tokens in &token_counts {
                let iters = if n_tokens == 1 { 8usize } else { 4usize };
                let xs: Vec<f32> = (0..(n_tokens * cols))
                    .map(|i| ((i as f32) * 0.013).cos())
                    .collect();
                let mut out = vec![0.0f32; n_tokens * rows];
                let x_gpu = GpuBuf::from_slice(&client, &xs);
                let out_gpu = GpuBuf::<f32>::empty(&client, n_tokens * rows);

                let scalar_ms = time_cpu_matmul(
                    encoded,
                    *ty,
                    (rows, cols),
                    &xs,
                    &mut out,
                    ComputeBackend::Scalar,
                    iters,
                );
                let avx_ms = if avx2_ok {
                    Some(time_cpu_matmul(
                        encoded,
                        *ty,
                        (rows, cols),
                        &xs,
                        &mut out,
                        ComputeBackend::Avx2,
                        iters,
                    ))
                } else {
                    None
                };

                w_gpu.matmul(&client, &x_gpu, &out_gpu, n_tokens)?;
                let _ = out_gpu.read_all(&client)?;
                let t2 = Instant::now();
                for _ in 0..iters {
                    w_gpu.matmul(&client, &x_gpu, &out_gpu, n_tokens)?;
                    let _ = out_gpu.read_all(&client)?;
                }
                let gpu_ms = t2.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                let bytes = (encoded.len() + xs.len() * 4 + out.len() * 4) as f64;
                let gbps = bytes / (gpu_ms / 1000.0).max(1e-9) / 1e9;
                let avx_cell = match avx_ms {
                    Some(ms) => format!("{ms:.3}"),
                    None => "n/a".to_string(),
                };
                let speedup_cell = match avx_ms {
                    Some(ms) => format!("{:.2}x", ms / gpu_ms.max(1e-9)),
                    None => format!("{:.2}x (vs scalar)", scalar_ms / gpu_ms.max(1e-9)),
                };

                println!(
                    "| {label} | {rows} x {cols} | {n_tokens} | {scalar_ms:.3} | {avx_cell} | {gpu_ms:.3} | {speedup_cell} | {gbps:.2} |"
                );
            }
        }
    }
    println!();
    Ok(true)
}

#[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cuda"))]
fn argmax_token(logits: &[f32]) -> u32 {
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

#[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cuda"))]
fn measure_model_prefill_decode(
    model: &LlamaModel,
    prompt: &[u32],
    decode_tokens: usize,
) -> Result<(f64, f64, f64), Box<dyn std::error::Error>> {
    use ferrite_core::BatchToken;
    let mc = model.config();
    let kv_cfg = KvCacheConfig {
        n_layers: mc.n_layers,
        n_kv_heads: mc.n_kv_heads,
        head_dim: mc.head_dim,
        block_size: 16,
        num_blocks: 64,
        dtype: KvDtype::F32,
        enable_prefix_cache: false,
    };
    let mut kv = PagedKvCache::new(kv_cfg);
    let mut table = BlockTable::new();
    kv.ensure_capacity(&mut table, prompt.len() + decode_tokens)?;

    // Warmup one token so JIT/pipelines are initialized before timing.
    let mut warm_table = BlockTable::new();
    kv.ensure_capacity(&mut warm_table, 2)?;
    let _ = model.forward_sequence(&prompt[..1], 0, &mut warm_table, &mut kv)?;
    kv.free_table(&mut warm_table);

    let t_prefill = Instant::now();
    let prefill_logits = model.forward_sequence(prompt, 0, &mut table, &mut kv)?;
    let ttft_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
    let prefill_tok_s = prompt.len() as f64 / (ttft_ms / 1000.0).max(1e-9);

    let mut next_tok = prefill_logits.last().map(|l| argmax_token(l)).unwrap_or(1);
    let t_decode = Instant::now();
    for step in 0..decode_tokens {
        let out = model.forward_batch(
            &mut [BatchToken {
                token_id: next_tok,
                pos: prompt.len() + step,
                block_table: &mut table,
                compute_logits: true,
            }],
            &mut kv,
        )?;
        if let Some(Some(logits)) = out.first() {
            next_tok = argmax_token(logits);
        }
    }
    let decode_s = t_decode.elapsed().as_secs_f64().max(1e-9);
    let decode_tok_s = decode_tokens as f64 / decode_s;
    kv.free_table(&mut table);
    Ok((prefill_tok_s, decode_tok_s, ttft_ms))
}

#[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cuda"))]
fn bench_cubecl_models(target: &CubeBenchTarget) -> Result<(), Box<dyn std::error::Error>> {
    println!(
        "## 1c. Whole-Model Prefill & Decode on {} (Synthetic `small`, prompt=64, decode=32)",
        target.label
    );
    println!(
        "| Format | Backend | Prefill (tok/s) | Decode (tok/s) | TTFT (ms) |"
    );
    println!("| --- | --- | ---: | ---: | ---: |");

    let prompt: Vec<u32> = (0..64).map(|i| ((i * 7 + 3) % 80 + 3) as u32).collect();
    let decode_tokens = 32usize;

    for (label, bytes) in [
        (
            "Q8_0",
            build_synthetic_llama_gguf(&SyntheticModelConfig::small(GgmlType::Q8_0))?,
        ),
        (
            "Q4_0",
            build_synthetic_llama_gguf(&SyntheticModelConfig::small(GgmlType::Q4_0))?,
        ),
        (
            "Q4_K_M",
            build_synthetic_q4_k_m_gguf(&SyntheticModelConfig::small(GgmlType::F32))?,
        ),
    ] {
        let cpu_model = LlamaModel::from_gguf(
            GgufFile::from_bytes(bytes.clone())?,
            ComputeBackend::Auto,
            2,
        )?;
        let gpu_model =
            LlamaModel::from_gguf(GgufFile::from_bytes(bytes)?, target.backend, 1)?;

        let (cpu_prefill, cpu_decode, cpu_ttft) =
            measure_model_prefill_decode(&cpu_model, &prompt, decode_tokens)?;
        let (gpu_prefill, gpu_decode, gpu_ttft) =
            measure_model_prefill_decode(&gpu_model, &prompt, decode_tokens)?;

        println!(
            "| {label} | CPU Auto | {cpu_prefill:.1} | {cpu_decode:.1} | {cpu_ttft:.2} |"
        );
        println!(
            "| {label} | {} | {gpu_prefill:.1} | {gpu_decode:.1} | {gpu_ttft:.2} |",
            target.label
        );
    }
    println!();
    Ok(())
}

#[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cuda"))]
fn bench_cubecl_all() -> Result<(), Box<dyn std::error::Error>> {
    let avx2_ok = ComputeBackend::Avx2
        .check(CpuFeatures::detect())
        .is_ok();
    let targets = compiled_cubecl_targets();
    for target in &targets {
        if bench_cubecl_matmul(target, avx2_ok)? {
            bench_cubecl_models(target)?;
        }
    }
    Ok(())
}

fn bench_scheduler() -> Result<(), Box<dyn std::error::Error>> {
    println!("## 2. Continuous Batching + Chunked Prefill vs Sequential Baseline");
    println!(
        "| Mode | Concurrency | Total (ms) | Throughput (tok/s) | TTFT p50 (ms) | TTFT p99 (ms) | E2E p99 (ms) |"
    );
    println!("| --- | ---: | ---: | ---: | ---: | ---: | ---: |");

    let bytes = build_synthetic_llama_gguf(&SyntheticModelConfig::tiny(GgmlType::Q8_0))?;
    let gguf = GgufFile::from_bytes(bytes)?;
    let tok = Tokenizer::from_gguf(&gguf)?;
    let model = LlamaModel::from_gguf(gguf, ComputeBackend::Auto, 2)?;
    let mc = model.config();

    for concurrency in [4usize, 8, 16] {
        for (mode_name, chunked, max_seqs, max_batch_tokens) in [
            ("Sequential (max_seqs=1)", false, 1usize, 512usize),
            ("Continuous + Chunked", true, concurrency, 64usize),
        ] {
            let kv_cfg = KvCacheConfig {
                n_layers: mc.n_layers,
                n_kv_heads: mc.n_kv_heads,
                head_dim: mc.head_dim,
                block_size: 8,
                num_blocks: 256,
                dtype: KvDtype::F16,
                enable_prefix_cache: false,
            };
            let sched_cfg = SchedulerConfig {
                max_num_seqs: max_seqs,
                max_num_batched_tokens: max_batch_tokens,
                prefill_chunk_size: 16,
                enable_chunked_prefill: chunked,
                enable_prefix_cache: false,
            };
            let mut sched = Scheduler::new(sched_cfg, PagedKvCache::new(kv_cfg));
            let metrics = MetricsRegistry::new();
            let mut rxs = Vec::with_capacity(concurrency);

            let t0 = Instant::now();
            for i in 0..concurrency {
                let prompt_len = if i % 2 == 0 { 96 } else { 24 };
                let prompt: Vec<u32> = (0..prompt_len)
                    .map(|j| ((i * 7 + j * 3) % 80 + 3) as u32)
                    .collect();
                let (tx, rx) = mpsc::unbounded_channel();
                sched.add_request(
                    Sequence::new(
                        format!("req-{i}"),
                        prompt,
                        SamplingParams {
                            max_tokens: 16,
                            temperature: 0.0,
                            ..Default::default()
                        },
                        tx,
                    ),
                    &metrics,
                );
                rxs.push(rx);
            }

            while sched.has_pending() {
                sched.step(&model, &tok, &metrics)?;
            }
            let total_ms = t0.elapsed().as_secs_f64() * 1000.0;

            let mut ttfts = Vec::new();
            let mut e2es = Vec::new();
            let mut gen_tokens = 0usize;
            for mut rx in rxs {
                while let Ok(ev) = rx.try_recv() {
                    if let StreamEvent::Done {
                        completion_tokens,
                        ttft_ms,
                        total_ms: req_ms,
                        ..
                    } = ev
                    {
                        gen_tokens += completion_tokens;
                        ttfts.push(ttft_ms);
                        e2es.push(req_ms);
                    }
                }
            }
            ttfts.sort_by(|a, b| a.total_cmp(b));
            e2es.sort_by(|a, b| a.total_cmp(b));
            let tok_s = gen_tokens as f64 / (total_ms / 1000.0).max(1e-9);

            println!(
                "| {mode_name} | {concurrency} | {total_ms:.1} | {tok_s:.1} | {:.1} | {:.1} | {:.1} |",
                percentile(&ttfts, 0.50),
                percentile(&ttfts, 0.99),
                percentile(&e2es, 0.99),
            );
        }
    }
    println!();
    Ok(())
}

fn bench_kv_memory() -> Result<(), Box<dyn std::error::Error>> {
    println!("## 3. Paged KV-Cache vs Static Contiguous KV Allocation");
    println!(
        "32 concurrent variable-length sequences (lengths 16..512, `max_seq_len = 512`, `block_size = 16`, F16):"
    );
    println!();
    println!(
        "| Allocator | Allocated Slots | Used Tokens | Utilization | Internal Frag. | Allocated Bytes |"
    );
    println!("| --- | ---: | ---: | ---: | ---: | ---: |");

    let n_layers = 12;
    let n_kv_heads = 4;
    let head_dim = 64;
    let max_seq_len = 512;
    let block_size = 16;

    let mut contig =
        ContiguousKvBaseline::new(n_layers, n_kv_heads, head_dim, max_seq_len, KvDtype::F16);
    let mut paged = PagedKvCache::new(KvCacheConfig {
        n_layers,
        n_kv_heads,
        head_dim,
        block_size,
        num_blocks: 1024,
        dtype: KvDtype::F16,
        enable_prefix_cache: false,
    });
    let mut tables = Vec::new();
    let lengths: Vec<usize> = (0..32)
        .map(|i| {
            let v = [18, 24, 35, 48, 64, 72, 95, 128, 160, 210, 300, 512][i % 12];
            v as usize
        })
        .collect();

    for &len in &lengths {
        contig.admit_sequence(len);
        let mut t = BlockTable::new();
        paged.ensure_capacity(&mut t, len)?;
        tables.push(t);
    }

    let pstats = paged.stats();
    println!(
        "| Static Contiguous | {} | {} | {:.1}% | {:.1}% | {} KB |",
        contig.allocated_slots(),
        contig.used_tokens(),
        contig.utilization_ratio() * 100.0,
        contig.internal_fragmentation_ratio() * 100.0,
        contig.bytes_allocated() / 1024,
    );
    println!(
        "| Paged KV-Cache | {} | {} | {:.1}% | {:.1}% | {} KB |",
        pstats.allocated_slots,
        pstats.active_tokens,
        pstats.utilization_ratio * 100.0,
        pstats.internal_fragmentation_ratio * 100.0,
        pstats.bytes_allocated / 1024,
    );

    let budget_bytes = pstats.bytes_allocated;
    let contig_max = contig.max_concurrent_in_budget(budget_bytes);
    println!();
    println!(
        "- Under a `{} KB` KV memory budget, static contiguous allocation supports **{contig_max}** worst-case sequences while paged allocation holds all **32** active sequences simultaneously.",
        budget_bytes / 1024
    );

    for mut t in tables {
        paged.free_table(&mut t);
    }
    println!();
    Ok(())
}

fn bench_prefix_cache() -> Result<(), Box<dyn std::error::Error>> {
    println!("## 4. Automatic Prefix Caching (APC)");
    println!("16 requests sharing a 128-token system prompt + 16-token unique query:");
    println!();
    println!(
        "| Prefix Cache | Total (ms) | Mean TTFT (ms) | Prefill Tokens Computed | Cached Tokens Skipped | Cache Hits |"
    );
    println!("| --- | ---: | ---: | ---: | ---: | ---: |");

    let bytes = build_synthetic_llama_gguf(&SyntheticModelConfig::tiny(GgmlType::Q8_0))?;
    let gguf = GgufFile::from_bytes(bytes)?;
    let tok = Tokenizer::from_gguf(&gguf)?;
    let model = LlamaModel::from_gguf(gguf, ComputeBackend::Auto, 2)?;
    let mc = model.config();
    let shared_prefix: Vec<u32> = (0..128).map(|i| ((i % 70) + 3) as u32).collect();

    for enable_apc in [false, true] {
        let kv_cfg = KvCacheConfig {
            n_layers: mc.n_layers,
            n_kv_heads: mc.n_kv_heads,
            head_dim: mc.head_dim,
            block_size: 16,
            num_blocks: 128,
            dtype: KvDtype::F16,
            enable_prefix_cache: enable_apc,
        };
        let sched_cfg = SchedulerConfig {
            max_num_seqs: 1,
            max_num_batched_tokens: 256,
            prefill_chunk_size: 256,
            enable_chunked_prefill: false,
            enable_prefix_cache: enable_apc,
        };
        let mut sched = Scheduler::new(sched_cfg, PagedKvCache::new(kv_cfg));
        let metrics = MetricsRegistry::new();

        let t0 = Instant::now();
        let mut ttfts = Vec::new();
        let mut cached_total = 0usize;

        for i in 0..16usize {
            let mut prompt = shared_prefix.clone();
            for j in 0..16usize {
                prompt.push(((i * 11 + j * 5) % 70 + 3) as u32);
            }
            let (tx, mut rx) = mpsc::unbounded_channel();
            sched.add_request(
                Sequence::new(
                    format!("apc-{i}"),
                    prompt,
                    SamplingParams {
                        max_tokens: 4,
                        temperature: 0.0,
                        ..Default::default()
                    },
                    tx,
                ),
                &metrics,
            );
            while sched.has_pending() {
                sched.step(&model, &tok, &metrics)?;
            }
            while let Ok(ev) = rx.try_recv() {
                if let StreamEvent::Done {
                    ttft_ms,
                    cached_prompt_tokens,
                    ..
                } = ev
                {
                    ttfts.push(ttft_ms);
                    cached_total += cached_prompt_tokens;
                }
            }
        }

        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mean_ttft = ttfts.iter().sum::<f64>() / ttfts.len().max(1) as f64;
        let prefilled = metrics
            .tokens_prefilled_total
            .load(std::sync::atomic::Ordering::Relaxed);
        let hits = sched.kv_cache.stats().prefix_hits;
        let label = if enable_apc { "ON" } else { "OFF" };

        println!(
            "| {label} | {total_ms:.1} | {mean_ttft:.2} | {prefilled} | {cached_total} | {hits} |"
        );
    }
    println!();
    Ok(())
}

fn bench_grammar_and_speculative() -> Result<(), Box<dyn std::error::Error>> {
    println!("## 5. Constrained JSON Decoding & Speculative Decoding");

    let bytes = build_synthetic_llama_gguf(&SyntheticModelConfig::tiny(GgmlType::Q8_0))?;
    let gguf = GgufFile::from_bytes(bytes)?;
    let tok = Tokenizer::from_gguf(&gguf)?;
    let draft = LlamaModel::from_gguf(gguf, ComputeBackend::Auto, 1)?;
    let target_bytes = build_synthetic_llama_gguf(&SyntheticModelConfig::tiny(GgmlType::Q8_0))?;
    let target =
        LlamaModel::from_gguf(GgufFile::from_bytes(target_bytes)?, ComputeBackend::Auto, 1)?;

    // Grammar masking microbenchmark
    let mut masker = GrammarMasker::from_tokenizer(&tok);
    let schema = serde_json::json!({
        "type": "object",
        "properties": {
            "status": { "type": "string", "enum": ["ok", "error"] },
            "count": { "type": "integer" }
        },
        "required": ["status", "count"],
        "additionalProperties": false
    });
    let constraint = JsonConstraint::JsonSchema(SchemaNode::from_json_schema(&schema)?);
    let fsm = JsonFsm::new(&constraint);
    let mut logits = vec![0.0f32; tok.vocab_size()];
    // Warm mask cache
    masker.apply_mask(&fsm, tok.eos_token_id(), &mut logits);
    let mask_iters = 5000usize;
    let t0 = Instant::now();
    for _ in 0..mask_iters {
        masker.apply_mask(&fsm, tok.eos_token_id(), &mut logits);
    }
    let mask_us = t0.elapsed().as_secs_f64() * 1_000_000.0 / mask_iters as f64;
    println!("- **JSON Schema Grammar Masking Overhead** (cached state): `{mask_us:.2} µs/token`");

    // Speculative decoding (identical draft/target verifies 100% acceptance)
    let mc = target.config();
    let kv_cfg = KvCacheConfig {
        n_layers: mc.n_layers,
        n_kv_heads: mc.n_kv_heads,
        head_dim: mc.head_dim,
        block_size: 8,
        num_blocks: 64,
        dtype: KvDtype::F32,
        enable_prefix_cache: false,
    };
    let mut d_kv = PagedKvCache::new(kv_cfg.clone());
    let mut t_kv = PagedKvCache::new(kv_cfg);
    let spec = speculative_generate(
        &draft,
        &mut d_kv,
        &target,
        &mut t_kv,
        &[1, 5, 9, 13, 17, 21],
        24,
        4,
        &SamplingParams {
            temperature: 0.0,
            max_tokens: 24,
            ..Default::default()
        },
        None,
    )?;
    println!(
        "- **Speculative Decoding** (identical draft/target, `K=4`, 24 tokens): acceptance `{:.1}%` (`{}/{}`), `{:.2}` tokens/target-step",
        spec.acceptance_rate() * 100.0,
        spec.accepted_tokens,
        spec.proposed_tokens,
        spec.tokens_per_target_step()
    );
    println!();
    Ok(())
}

fn bench_profile_cpu_matmul() {
    use ferrite_core::kernels::matmul_quantized;

    println!("## P1. CPU Quantized Matmul Profile (Latency & Effective Bandwidth)");
    let avx2_ok = ComputeBackend::Avx2.check(CpuFeatures::detect()).is_ok();
    let backend = if avx2_ok {
        ComputeBackend::Avx2
    } else {
        ComputeBackend::Scalar
    };
    println!("Backend: `{backend:?}`\n");
    println!("| Format | Shape (rows x cols) | n_tokens | Latency (ms) | Effective BW (GB/s) |");
    println!("| --- | --- | ---: | ---: | ---: |");

    let shapes = [
        (256usize, 256usize),
        (512, 512),
        (1024, 1024),
        (2048, 2048),
        (2048, 5632),
    ];
    let token_counts = [1usize, 8, 32, 64];

    for (rows, cols) in shapes {
        let w_f32: Vec<f32> = (0..(rows * cols))
            .map(|i| ((i as f32) * 0.007).sin() * 0.5)
            .collect();
        for (label, ty, encoded) in [
            ("Q8_0", GgmlType::Q8_0, quantize_q8_0(&w_f32)),
            ("Q4_0", GgmlType::Q4_0, quantize_q4_0(&w_f32)),
        ] {
            for &n_tokens in &token_counts {
                let iters = if rows * cols >= 2048 * 2048 && n_tokens >= 32 {
                    3usize
                } else {
                    8usize
                };
                let xs: Vec<f32> = (0..(n_tokens * cols))
                    .map(|i| ((i as f32) * 0.013).cos())
                    .collect();
                let mut out = vec![0.0f32; n_tokens * rows];
                matmul_quantized(&encoded, ty, rows, cols, &xs, &mut out, backend, 1);
                let t0 = Instant::now();
                for _ in 0..iters {
                    matmul_quantized(&encoded, ty, rows, cols, &xs, &mut out, backend, 1);
                }
                let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                let bytes = (encoded.len() + xs.len() * 4 + out.len() * 4) as f64;
                let gbps = bytes / (ms / 1000.0).max(1e-9) / 1e9;
                println!("| {label} | {rows} x {cols} | {n_tokens} | {ms:.3} | {gbps:.2} |");
            }
        }
    }
    println!();
}

#[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cuda"))]
fn bench_profile_cubecl_target(target: &CubeBenchTarget) -> Result<(), Box<dyn std::error::Error>> {
    use ferrite_core::ferrite_cubecl::{CubeForwardInput, CubeWeight, GpuBuf};

    let client_res = match target.backend {
        #[cfg(feature = "cubecl-wgpu")]
        ComputeBackend::CubeclWgpu => ferrite_core::ferrite_cubecl::try_new_wgpu_client(),
        #[cfg(feature = "cubecl-cuda")]
        ComputeBackend::CubeclCuda => ferrite_core::ferrite_cubecl::try_new_cuda_client(),
        _ => return Ok(()),
    };
    let (client, device_name) = match client_res {
        Ok(pair) => pair,
        Err(err) => {
            println!("Skipped {}: no usable GPU adapter ({err}).\n", target.label);
            return Ok(());
        }
    };

    println!(
        "## P2. {} Matmul Launch+Readback vs Amortized Kernel-Only",
        target.label
    );
    println!("Device: `{device_name}`\n");
    println!(
        "| Format | Shape (rows x cols) | n_tokens | Launch+Read (ms) | Amortized N+1sync (ms) | Readback Delta (ms) | Amortized BW (GB/s) |"
    );
    println!("| --- | --- | ---: | ---: | ---: | ---: | ---: |");

    let shapes = [
        (256usize, 256usize),
        (512, 512),
        (1024, 1024),
        (2048, 2048),
        (2048, 5632),
    ];
    let token_counts = [1usize, 8, 32, 64];

    for (rows, cols) in shapes {
        let w_f32: Vec<f32> = (0..(rows * cols))
            .map(|i| ((i as f32) * 0.007).sin() * 0.5)
            .collect();
        for (label, ty, encoded) in [
            ("Q8_0", GgmlType::Q8_0, quantize_q8_0(&w_f32)),
            ("Q4_0", GgmlType::Q4_0, quantize_q4_0(&w_f32)),
        ] {
            let w_gpu = CubeWeight::upload(&client, ty, &encoded, rows, cols)?;
            for &n_tokens in &token_counts {
                let iters = if rows * cols >= 2048 * 2048 && n_tokens >= 32 {
                    4usize
                } else {
                    12usize
                };
                let xs: Vec<f32> = (0..(n_tokens * cols))
                    .map(|i| ((i as f32) * 0.013).cos())
                    .collect();
                let x_gpu = GpuBuf::from_slice(&client, &xs);
                let out_gpu = GpuBuf::<f32>::empty(&client, n_tokens * rows);

                // Warmup
                w_gpu.matmul(&client, &x_gpu, &out_gpu, n_tokens)?;
                let _ = out_gpu.read_all(&client)?;

                // Single launch + readback per iteration
                let t_single = Instant::now();
                for _ in 0..iters {
                    w_gpu.matmul(&client, &x_gpu, &out_gpu, n_tokens)?;
                    let _ = out_gpu.read_all(&client)?;
                }
                let single_ms = t_single.elapsed().as_secs_f64() * 1000.0 / iters as f64;

                // Amortized: N launches, 1 readback/sync at the end
                let t_amort = Instant::now();
                for _ in 0..iters {
                    w_gpu.matmul(&client, &x_gpu, &out_gpu, n_tokens)?;
                }
                let _ = out_gpu.read_all(&client)?;
                let amort_ms = t_amort.elapsed().as_secs_f64() * 1000.0 / iters as f64;
                let delta_ms = single_ms - amort_ms;
                let bytes = (encoded.len() + xs.len() * 4 + (n_tokens * rows) * 4) as f64;
                let gbps = bytes / (amort_ms / 1000.0).max(1e-9) / 1e9;
                println!(
                    "| {label} | {rows} x {cols} | {n_tokens} | {single_ms:.3} | {amort_ms:.3} | {delta_ms:.3} | {gbps:.2} |"
                );
            }
        }
    }
    println!();

    println!(
        "## P3. {} `CubeExecutor::forward_profiled` Phase Breakdown (`small` vs `medium`)",
        target.label
    );
    println!(
        "| Model | n_tokens | KV Setup (ms) | Alloc+Upload (ms) | Layers Dispatch (ms) | Logits+Readback (ms) | Total (ms) |"
    );
    println!("| --- | ---: | ---: | ---: | ---: | ---: | ---: |");

    for (model_label, cfg) in [
        ("small", SyntheticModelConfig::small(GgmlType::Q8_0)),
        ("medium", SyntheticModelConfig::medium(GgmlType::Q8_0)),
    ] {
        let bytes = build_synthetic_llama_gguf(&cfg)?;
        let model = LlamaModel::from_gguf(GgufFile::from_bytes(bytes)?, target.backend, 1)?;
        let Some(cube) = model.cube_executor() else {
            continue;
        };
        let mc = model.config();
        let kv_cfg = KvCacheConfig {
            n_layers: mc.n_layers,
            n_kv_heads: mc.n_kv_heads,
            head_dim: mc.head_dim,
            block_size: 16,
            num_blocks: 32,
            dtype: KvDtype::F32,
            enable_prefix_cache: false,
        };
        for &n_tokens in &[1usize, 32usize] {
            let hidden = vec![0.1f32; n_tokens * mc.hidden_size];
            let positions: Vec<u32> = (0..n_tokens).map(|i| i as u32).collect();
            let phys_blocks: Vec<u32> = (0..n_tokens).map(|i| (i / 16) as u32).collect();
            let slots: Vec<u32> = (0..n_tokens).map(|i| (i % 16) as u32).collect();
            let max_blocks = n_tokens.div_ceil(16).max(1);
            let flat_block_tables: Vec<u32> = (0..max_blocks).map(|i| i as u32).collect();
            let table_offsets = vec![0u32; n_tokens];
            let logit_indices = vec![(n_tokens - 1) as u32];
            let input = CubeForwardInput {
                hidden: &hidden,
                n_tokens,
                positions: &positions,
                phys_blocks: &phys_blocks,
                slots: &slots,
                flat_block_tables: &flat_block_tables,
                table_offsets: &table_offsets,
                cow_copies: &[],
                logit_indices: &logit_indices,
                kv_config: &kv_cfg,
            };
            // Warmup (allocates KV pool & compiles pipelines)
            let _ = cube.forward_profiled(&input)?;

            let iters = if n_tokens == 1 { 6usize } else { 3usize };
            let mut kv_sum = 0.0;
            let mut alloc_sum = 0.0;
            let mut layers_sum = 0.0;
            let mut out_sum = 0.0;
            let mut total_sum = 0.0;
            for _ in 0..iters {
                let (_, p) = cube.forward_profiled(&input)?;
                kv_sum += p.kv_setup_ms;
                alloc_sum += p.alloc_upload_ms;
                layers_sum += p.layers_dispatch_ms;
                out_sum += p.logits_readback_ms;
                total_sum += p.total_ms;
            }
            let d = iters as f64;
            println!(
                "| {model_label} | {n_tokens} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} |",
                kv_sum / d,
                alloc_sum / d,
                layers_sum / d,
                out_sum / d,
                total_sum / d
            );
        }
    }
    println!();
    Ok(())
}

fn run_profile() -> Result<(), Box<dyn std::error::Error>> {
    println!("# `ferrite-llm` Profile Report\n");
    println!("Measured via `cargo run --release -p ferrite-bench -- --profile`.\n");
    println!(
        "Environment: Windows (`x86_64`), AVX2+FMA available: `{}`.\n",
        ComputeBackend::avx2_available()
    );
    bench_profile_cpu_matmul();
    #[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cuda"))]
    {
        for target in &compiled_cubecl_targets() {
            bench_profile_cubecl_target(target)?;
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if std::env::args().any(|a| a == "--profile") {
        return run_profile();
    }
    println!("# `ferrite-llm` Benchmarks\n");
    println!("Measured via `cargo run --release -p ferrite-bench`.\n");
    println!(
        "Environment: Windows (`x86_64`), AVX2+FMA available: `{}`.\n",
        ComputeBackend::avx2_available()
    );
    bench_matmul();
    #[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cuda"))]
    bench_cubecl_all()?;
    bench_scheduler()?;
    bench_kv_memory()?;
    bench_prefix_cache()?;
    bench_grammar_and_speculative()?;
    Ok(())
}
