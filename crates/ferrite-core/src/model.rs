use ferrite_gguf::{GgmlType, GgufError, GgufFile, ModelConfig, TensorInfo};
use ferrite_kv::{BlockTable, KvCacheError, PagedKvCache, paged_gqa_attention};
use half::f16;
use thiserror::Error;

use crate::kernels::{
    ComputeBackend, CpuFeatures, apply_rope_frequencies, matmul_quantized, rmsnorm,
    rope_frequencies, silu_mul,
};
#[cfg(feature = "wgpu-backend")]
use crate::wgpu_backend::GpuWeights;

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("GGUF error: {0}")]
    Gguf(#[from] GgufError),

    #[error("KV-cache error: {0}")]
    KvCache(#[from] KvCacheError),

    #[error("token id {token_id} out of range (vocab_size={vocab_size})")]
    InvalidTokenId { token_id: u32, vocab_size: usize },

    #[error("the avx2 backend cannot run on a CPU without {0}")]
    MissingCpuFeatures(&'static str),

    #[cfg(feature = "wgpu-backend")]
    #[error("no usable GPU found")]
    NoGpu,

    #[cfg(feature = "wgpu-backend")]
    #[error("the GPU did not return a result")]
    GpuFailed,

    #[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cuda"))]
    #[error("CubeCL backend error: {0}")]
    Cube(#[from] ferrite_cubecl::CubeError),
}

/// Single token entry inside a continuous batch (chunked prefill or decode).
pub struct BatchToken<'a> {
    pub token_id: u32,
    pub pos: usize,
    pub block_table: &'a mut BlockTable,
    /// When `false` (interior prefill tokens), skip the expensive LM head projection.
    pub compute_logits: bool,
}

#[derive(Clone, Copy)]
struct TensorRef {
    offset: usize,
    len: usize,
    ggml_type: GgmlType,
}

struct LayerWeights {
    attn_norm: Vec<f32>,
    wq: TensorRef,
    wk: TensorRef,
    wv: TensorRef,
    wo: TensorRef,
    bq: Option<Vec<f32>>,
    bk: Option<Vec<f32>>,
    bv: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    w_gate: TensorRef,
    w_up: TensorRef,
    w_down: TensorRef,
}

/// Loaded Llama / Qwen2.5 / SmolLM2 model referencing zero-copy GGUF tensor bytes.
pub struct LlamaModel {
    gguf: GgufFile,
    config: ModelConfig,
    backend: ComputeBackend,
    num_threads: usize,
    token_embd: TensorRef,
    layers: Vec<LayerWeights>,
    output_norm: Vec<f32>,
    output: TensorRef,
    /// Rotation per position of each value pair, with the model's RoPE scaling applied.
    rope_freqs: Vec<f32>,
    #[cfg(feature = "wgpu-backend")]
    gpu: Option<GpuWeights>,
    #[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cuda"))]
    cube: Option<ferrite_cubecl::CubeExecutor>,
}

impl LlamaModel {
    /// Fails if `backend` was asked for by name but this machine cannot run it.
    pub fn from_gguf(
        gguf: GgufFile,
        backend: ComputeBackend,
        num_threads: usize,
    ) -> Result<Self, CoreError> {
        Self::from_gguf_on(CpuFeatures::detect(), gguf, backend, num_threads)
    }

    pub(crate) fn from_gguf_on(
        cpu: CpuFeatures,
        gguf: GgufFile,
        backend: ComputeBackend,
        num_threads: usize,
    ) -> Result<Self, CoreError> {
        backend.check(cpu)?;
        let config = ModelConfig::from_gguf(&gguf)?;
        let h = config.hidden_size;
        let (q_dim, kv_dim, inter) = (config.q_dim(), config.kv_dim(), config.intermediate_size);
        let vocab = config.vocab_size;
        let token_embd = resolve_tensor_ref(&gguf, "token_embd.weight", &[h, vocab])?;
        let output_norm = load_f32_tensor(&gguf, "output_norm.weight", h)?;
        let output = if gguf.contains_tensor("output.weight") {
            resolve_tensor_ref(&gguf, "output.weight", &[h, vocab])?
        } else {
            // Tied input/output embeddings (used by SmolLM2 / Qwen2.5-0.5B).
            token_embd
        };

        // Llama 3.1 and later: one divisor per value pair, computed by the converter.
        let rope_factors =
            load_optional_f32_tensor(&gguf, "rope_freqs.weight", config.head_dim / 2)?;
        if rope_factors
            .iter()
            .flatten()
            .any(|f| !f.is_finite() || *f <= 0.0)
        {
            return Err(CoreError::Gguf(GgufError::UnsupportedRopeScaling(
                "tensor 'rope_freqs.weight' has values that are not positive".to_string(),
            )));
        }
        let rope_freqs = rope_frequencies(
            config.head_dim,
            config.rope_theta,
            config.rope_freq_scale,
            rope_factors.as_deref(),
        );

        let mut layers = Vec::new();
        for i in 0..config.n_layers {
            let p = format!("blk.{i}");
            let bq = load_optional_f32_tensor(&gguf, &format!("{p}.attn_q.bias"), q_dim)?;
            let bk = load_optional_f32_tensor(&gguf, &format!("{p}.attn_k.bias"), kv_dim)?;
            let bv = load_optional_f32_tensor(&gguf, &format!("{p}.attn_v.bias"), kv_dim)?;
            layers.push(LayerWeights {
                attn_norm: load_f32_tensor(&gguf, &format!("{p}.attn_norm.weight"), h)?,
                wq: resolve_tensor_ref(&gguf, &format!("{p}.attn_q.weight"), &[h, q_dim])?,
                wk: resolve_tensor_ref(&gguf, &format!("{p}.attn_k.weight"), &[h, kv_dim])?,
                wv: resolve_tensor_ref(&gguf, &format!("{p}.attn_v.weight"), &[h, kv_dim])?,
                wo: resolve_tensor_ref(&gguf, &format!("{p}.attn_output.weight"), &[q_dim, h])?,
                bq,
                bk,
                bv,
                ffn_norm: load_f32_tensor(&gguf, &format!("{p}.ffn_norm.weight"), h)?,
                w_gate: resolve_tensor_ref(&gguf, &format!("{p}.ffn_gate.weight"), &[h, inter])?,
                w_up: resolve_tensor_ref(&gguf, &format!("{p}.ffn_up.weight"), &[h, inter])?,
                w_down: resolve_tensor_ref(&gguf, &format!("{p}.ffn_down.weight"), &[inter, h])?,
            });
        }

        #[cfg(feature = "wgpu-backend")]
        let gpu = if backend == ComputeBackend::Wgpu {
            let mut gpu = GpuWeights::new().ok_or(CoreError::NoGpu)?;
            let mut add = |name: &str, t: &TensorRef, rows, cols| -> Result<(), CoreError> {
                gpu.add(name, t.ggml_type, gguf.tensor_data(name)?, rows, cols);
                Ok(())
            };
            for (i, lw) in layers.iter().enumerate() {
                for (name, t, rows, cols) in [
                    ("attn_q", &lw.wq, q_dim, h),
                    ("attn_k", &lw.wk, kv_dim, h),
                    ("attn_v", &lw.wv, kv_dim, h),
                    ("attn_output", &lw.wo, h, q_dim),
                    ("ffn_gate", &lw.w_gate, inter, h),
                    ("ffn_up", &lw.w_up, inter, h),
                    ("ffn_down", &lw.w_down, h, inter),
                ] {
                    add(&format!("blk.{i}.{name}.weight"), t, rows, cols)?;
                }
            }
            add(output_name(&gguf), &output, vocab, h)?;
            Some(gpu)
        } else {
            None
        };

        #[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cuda"))]
        let cube = init_cube_executor(
            backend,
            &gguf,
            &config,
            &layers,
            &output_norm,
            &output,
            &rope_freqs,
        )?;

        Ok(Self {
            gguf,
            config,
            backend,
            num_threads: num_threads.max(1),
            token_embd,
            layers,
            output_norm,
            output,
            rope_freqs,
            #[cfg(feature = "wgpu-backend")]
            gpu,
            #[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cuda"))]
            cube,
        })
    }

    /// The GPU in use, with the number of weight matrices on it and of all.
    #[cfg(any(
        feature = "wgpu-backend",
        feature = "cubecl-wgpu",
        feature = "cubecl-cuda"
    ))]
    pub fn gpu(&self) -> Option<(&str, usize, usize)> {
        let total = self.layers.len() * 7 + 1;
        #[cfg(feature = "wgpu-backend")]
        if let Some(gpu) = self.gpu.as_ref() {
            return Some((gpu.adapter(), gpu.len(), total));
        }
        #[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cuda"))]
        if let Some(cube) = self.cube.as_ref() {
            return Some((cube.adapter(), cube.weight_count(), total));
        }
        None
    }

    /// Multiply each `(name, weights, rows)` with the vectors in `xs`, which have `cols` elements.
    fn matmul(
        &self,
        weights: &[(&str, &TensorRef, usize)],
        cols: usize,
        xs: &[f32],
        outs: &mut [&mut [f32]],
    ) -> Result<(), CoreError> {
        #[cfg(feature = "wgpu-backend")]
        if let Some(gpu) = self.gpu.as_ref().filter(|_| !xs.is_empty()) {
            let names: Vec<&str> = weights.iter().map(|w| w.0).collect();
            if gpu.matmul(&names, xs, outs)? {
                return Ok(());
            }
        }
        for ((name, t, rows), out) in weights.iter().zip(outs) {
            let bytes = self.gguf.tensor_data(name)?;
            matmul_quantized(
                bytes,
                t.ggml_type,
                *rows,
                cols,
                xs,
                out,
                self.backend,
                self.num_threads,
            );
        }
        Ok(())
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn backend(&self) -> ComputeBackend {
        self.backend
    }

    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    fn tensor_bytes(&self, r: TensorRef) -> &[u8] {
        // Pre-validated by `GgufFile::tensor_data` during load.
        let _ = (r.offset, r.len);
        &[]
    }

    fn embedding_lookup(&self, token_id: u32, out: &mut [f32]) -> Result<(), CoreError> {
        let tid = token_id as usize;
        if tid >= self.config.vocab_size {
            return Err(CoreError::InvalidTokenId {
                token_id,
                vocab_size: self.config.vocab_size,
            });
        }
        let h = self.config.hidden_size;
        let data = self.gguf.tensor_data("token_embd.weight")?;
        let _ = self.tensor_bytes(self.token_embd);

        let ty = self.token_embd.ggml_type;
        let row_bytes = h / ty.block_size() * ty.type_size();
        crate::quant::dequantize_row(ty, &data[tid * row_bytes..(tid + 1) * row_bytes], out);
        Ok(())
    }

    /// Execute a forward pass over a mixed batch of prefill/decode tokens.
    /// Returns `Some(logits)` for every batch entry where `compute_logits == true`.
    pub fn forward_batch(
        &self,
        batch: &mut [BatchToken<'_>],
        kv_cache: &mut PagedKvCache,
    ) -> Result<Vec<Option<Vec<f32>>>, CoreError> {
        let mut tokens = Vec::with_capacity(batch.len());
        let mut tables = Vec::with_capacity(batch.len());
        for (table, bt) in batch.iter_mut().enumerate() {
            tokens.push(ForwardToken {
                token_id: bt.token_id,
                pos: bt.pos,
                table,
                compute_logits: bt.compute_logits,
            });
            tables.push(&mut *bt.block_table);
        }
        self.forward(&tokens, &mut tables, kv_cache)
    }

    /// Compute consecutive tokens of one sequence, the first at `start_pos`, and return the logits
    /// after each. The result is the same as one call per token, but every weight row is read once
    /// for all of them.
    pub fn forward_sequence(
        &self,
        token_ids: &[u32],
        start_pos: usize,
        block_table: &mut BlockTable,
        kv_cache: &mut PagedKvCache,
    ) -> Result<Vec<Vec<f32>>, CoreError> {
        let tokens: Vec<ForwardToken> = token_ids
            .iter()
            .enumerate()
            .map(|(i, &token_id)| ForwardToken {
                token_id,
                pos: start_pos + i,
                table: 0,
                compute_logits: true,
            })
            .collect();
        let logits = self.forward(&tokens, &mut [block_table], kv_cache)?;
        Ok(logits.into_iter().flatten().collect())
    }

    /// Tokens that share a table must be in the order of their positions.
    fn forward(
        &self,
        tokens: &[ForwardToken],
        tables: &mut [&mut BlockTable],
        kv_cache: &mut PagedKvCache,
    ) -> Result<Vec<Option<Vec<f32>>>, CoreError> {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate_size;
        let n = tokens.len();

        // One row per token in all of these.
        let mut hidden = vec![0.0f32; n * h];
        for (t, x) in tokens.iter().zip(hidden.chunks_exact_mut(h)) {
            self.embedding_lookup(t.token_id, x)?;
        }

        #[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cuda"))]
        if let Some(cube) = self.cube.as_ref() {
            return self.forward_cube(cube, tokens, tables, kv_cache, &hidden);
        }

        let mut x_norm = vec![0.0f32; n * h];
        let mut q = vec![0.0f32; n * q_dim];
        let mut k = vec![0.0f32; n * kv_dim];
        let mut v = vec![0.0f32; n * kv_dim];
        let mut attn_out = vec![0.0f32; n * q_dim];
        let mut proj = vec![0.0f32; n * h];
        let mut gate = vec![0.0f32; n * inter];
        let mut up = vec![0.0f32; n * inter];
        let mut down = vec![0.0f32; n * h];
        let mut scores_scratch = Vec::new();

        let norm_rows = |xs: &[f32], weight: &[f32], out: &mut [f32]| {
            for (x, o) in xs.chunks_exact(h).zip(out.chunks_exact_mut(h)) {
                rmsnorm(x, weight, cfg.rms_norm_eps, o);
            }
        };

        for (layer_idx, lw) in self.layers.iter().enumerate() {
            let p = format!("blk.{layer_idx}");
            let name = |tensor: &str| format!("{p}.{tensor}.weight");

            // Pre-attention RMSNorm
            norm_rows(&hidden, &lw.attn_norm, &mut x_norm);

            // Q / K / V projections
            let (nq, nk, nv) = (name("attn_q"), name("attn_k"), name("attn_v"));
            self.matmul(
                &[
                    (&nq, &lw.wq, q_dim),
                    (&nk, &lw.wk, kv_dim),
                    (&nv, &lw.wv, kv_dim),
                ],
                h,
                &x_norm,
                &mut [&mut q, &mut k, &mut v],
            )?;

            for (i, t) in tokens.iter().enumerate() {
                let q = &mut q[i * q_dim..(i + 1) * q_dim];
                let k = &mut k[i * kv_dim..(i + 1) * kv_dim];
                let v = &mut v[i * kv_dim..(i + 1) * kv_dim];
                if let Some(bq) = &lw.bq {
                    add_bias(q, bq);
                }
                if let Some(bk) = &lw.bk {
                    add_bias(k, bk);
                }
                if let Some(bv) = &lw.bv {
                    add_bias(v, bv);
                }

                // RoPE on Q and K
                apply_rope_frequencies(
                    q,
                    cfg.n_heads,
                    cfg.head_dim,
                    t.pos,
                    &self.rope_freqs,
                    cfg.rope_layout,
                );
                apply_rope_frequencies(
                    k,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    t.pos,
                    &self.rope_freqs,
                    cfg.rope_layout,
                );

                // Store K/V into paged physical pool (CoW safe on shared prefix blocks)
                kv_cache.write_kv_for_pos(tables[t.table], layer_idx, t.pos, k, v)?;

                // Paged Grouped-Query Attention
                paged_gqa_attention(
                    q,
                    layer_idx,
                    t.pos,
                    tables[t.table],
                    kv_cache.pool(),
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    &mut scores_scratch,
                    &mut attn_out[i * q_dim..(i + 1) * q_dim],
                );
            }

            // Output projection + residual
            self.matmul(
                &[(&name("attn_output"), &lw.wo, h)],
                q_dim,
                &attn_out,
                &mut [&mut proj],
            )?;
            add_bias(&mut hidden, &proj);

            // Pre-FFN RMSNorm
            norm_rows(&hidden, &lw.ffn_norm, &mut x_norm);

            // SwiGLU FFN: down(silu(gate(x)) * up(x)) + residual
            self.matmul(
                &[
                    (&name("ffn_gate"), &lw.w_gate, inter),
                    (&name("ffn_up"), &lw.w_up, inter),
                ],
                h,
                &x_norm,
                &mut [&mut gate, &mut up],
            )?;
            silu_mul(&mut gate, &up);
            self.matmul(
                &[(&name("ffn_down"), &lw.w_down, h)],
                inter,
                &gate,
                &mut [&mut down],
            )?;
            add_bias(&mut hidden, &down);
        }

        let mut last = Vec::new();
        for (t, x) in tokens.iter().zip(hidden.chunks_exact(h)) {
            if t.compute_logits {
                last.extend_from_slice(x);
            }
        }
        let mut last_norm = vec![0.0f32; last.len()];
        norm_rows(&last, &self.output_norm, &mut last_norm);
        let mut logits = vec![0.0f32; last.len() / h * cfg.vocab_size];
        let output = (output_name(&self.gguf), &self.output, cfg.vocab_size);
        self.matmul(&[output], h, &last_norm, &mut [&mut logits])?;

        let mut logits = logits.chunks_exact(cfg.vocab_size).map(<[f32]>::to_vec);
        Ok(tokens
            .iter()
            .map(|t| {
                if t.compute_logits {
                    logits.next()
                } else {
                    None
                }
            })
            .collect())
    }

    #[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cuda"))]
    fn forward_cube(
        &self,
        cube: &ferrite_cubecl::CubeExecutor,
        tokens: &[ForwardToken],
        tables: &mut [&mut BlockTable],
        kv_cache: &mut PagedKvCache,
        hidden: &[f32],
    ) -> Result<Vec<Option<Vec<f32>>>, CoreError> {
        let mut positions = Vec::with_capacity(tokens.len());
        let mut phys_blocks = Vec::with_capacity(tokens.len());
        let mut slots = Vec::with_capacity(tokens.len());
        let mut logit_indices = Vec::new();
        for (i, t) in tokens.iter().enumerate() {
            let (phys_id, slot) = kv_cache.reserve_kv_pos(tables[t.table], 0, t.pos)?;
            positions.push(t.pos as u32);
            phys_blocks.push(phys_id);
            slots.push(slot as u32);
            if t.compute_logits {
                logit_indices.push(i as u32);
            }
        }
        let cow_copies = kv_cache.take_cow_copies();
        let mut flat_block_tables = Vec::new();
        let mut table_offsets = Vec::with_capacity(tokens.len());
        for t in tokens {
            table_offsets.push(flat_block_tables.len() as u32);
            flat_block_tables.extend_from_slice(&tables[t.table].blocks);
        }

        let input = ferrite_cubecl::CubeForwardInput {
            hidden,
            n_tokens: tokens.len(),
            positions: &positions,
            phys_blocks: &phys_blocks,
            slots: &slots,
            flat_block_tables: &flat_block_tables,
            table_offsets: &table_offsets,
            cow_copies: &cow_copies,
            logit_indices: &logit_indices,
            kv_config: kv_cache.config(),
        };
        let raw_logits = cube.forward(&input)?;
        let vocab = self.config.vocab_size;
        let mut logits = raw_logits.chunks_exact(vocab).map(<[f32]>::to_vec);
        Ok(tokens
            .iter()
            .map(|t| {
                if t.compute_logits {
                    logits.next()
                } else {
                    None
                }
            })
            .collect())
    }
}

#[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cuda"))]
fn init_cube_executor(
    backend: ComputeBackend,
    gguf: &GgufFile,
    config: &ModelConfig,
    layers: &[LayerWeights],
    output_norm: &[f32],
    output: &TensorRef,
    rope_freqs: &[f32],
) -> Result<Option<ferrite_cubecl::CubeExecutor>, CoreError> {
    let client_pair = match backend {
        #[cfg(feature = "cubecl-wgpu")]
        ComputeBackend::CubeclWgpu => Some(ferrite_cubecl::try_new_wgpu_client()?),
        #[cfg(feature = "cubecl-cuda")]
        ComputeBackend::CubeclCuda => Some(ferrite_cubecl::try_new_cuda_client()?),
        _ => None,
    };
    let Some((client, adapter)) = client_pair else {
        return Ok(None);
    };

    let h = config.hidden_size;
    let q_dim = config.q_dim();
    let kv_dim = config.kv_dim();
    let inter = config.intermediate_size;
    let vocab = config.vocab_size;

    let upload_w =
        |name: &str, t: &TensorRef, rows, cols| -> Result<ferrite_cubecl::CubeWeight, CoreError> {
            let bytes = gguf.tensor_data(name)?;
            Ok(ferrite_cubecl::CubeWeight::upload(
                &client,
                t.ggml_type,
                bytes,
                rows,
                cols,
            )?)
        };

    let mut cube_layers = Vec::with_capacity(layers.len());
    for (i, lw) in layers.iter().enumerate() {
        let p = format!("blk.{i}");
        cube_layers.push(ferrite_cubecl::CubeLayerWeights {
            attn_norm: ferrite_cubecl::GpuBuf::from_slice(&client, &lw.attn_norm),
            wq: upload_w(&format!("{p}.attn_q.weight"), &lw.wq, q_dim, h)?,
            wk: upload_w(&format!("{p}.attn_k.weight"), &lw.wk, kv_dim, h)?,
            wv: upload_w(&format!("{p}.attn_v.weight"), &lw.wv, kv_dim, h)?,
            wo: upload_w(&format!("{p}.attn_output.weight"), &lw.wo, h, q_dim)?,
            bq: lw
                .bq
                .as_deref()
                .map(|b| ferrite_cubecl::GpuBuf::from_slice(&client, b)),
            bk: lw
                .bk
                .as_deref()
                .map(|b| ferrite_cubecl::GpuBuf::from_slice(&client, b)),
            bv: lw
                .bv
                .as_deref()
                .map(|b| ferrite_cubecl::GpuBuf::from_slice(&client, b)),
            ffn_norm: ferrite_cubecl::GpuBuf::from_slice(&client, &lw.ffn_norm),
            w_gate: upload_w(&format!("{p}.ffn_gate.weight"), &lw.w_gate, inter, h)?,
            w_up: upload_w(&format!("{p}.ffn_up.weight"), &lw.w_up, inter, h)?,
            w_down: upload_w(&format!("{p}.ffn_down.weight"), &lw.w_down, h, inter)?,
        });
    }

    let params = ferrite_cubecl::CubeModelParams {
        hidden_size: h,
        intermediate_size: inter,
        n_layers: config.n_layers,
        n_heads: config.n_heads,
        n_kv_heads: config.n_kv_heads,
        head_dim: config.head_dim,
        vocab_size: vocab,
        rms_norm_eps: config.rms_norm_eps,
        rope_layout: config.rope_layout,
    };
    let out_norm = ferrite_cubecl::GpuBuf::from_slice(&client, output_norm);
    let out_w = upload_w(output_name(gguf), output, vocab, h)?;
    let rope = ferrite_cubecl::GpuBuf::from_slice(&client, rope_freqs);

    Ok(Some(ferrite_cubecl::CubeExecutor::new(
        client,
        adapter,
        params,
        cube_layers,
        out_norm,
        out_w,
        rope,
    )))
}

/// A token to compute, with the index of its block table.
struct ForwardToken {
    token_id: u32,
    pos: usize,
    table: usize,
    compute_logits: bool,
}

/// The output matrix is the embedding matrix if the file has no separate one.
fn output_name(gguf: &GgufFile) -> &'static str {
    if gguf.contains_tensor("output.weight") {
        "output.weight"
    } else {
        "token_embd.weight"
    }
}

#[inline]
fn add_bias(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

/// Look up a tensor and check its shape, which the forward pass relies on.
fn checked_tensor_info<'a>(
    gguf: &'a GgufFile,
    name: &str,
    expected: &[usize],
) -> Result<&'a TensorInfo, CoreError> {
    let info = gguf
        .tensor_info(name)
        .ok_or_else(|| GgufError::TensorNotFound(name.to_string()))?;
    if !info
        .dims
        .iter()
        .copied()
        .eq(expected.iter().map(|&d| d as u64))
    {
        return Err(CoreError::Gguf(GgufError::InvalidTensorShape {
            name: name.to_string(),
            dims: info.dims.clone(),
            reason: format!("the model metadata requires {expected:?}"),
        }));
    }
    Ok(info)
}

fn resolve_tensor_ref(
    gguf: &GgufFile,
    name: &str,
    expected: &[usize],
) -> Result<TensorRef, CoreError> {
    let info = checked_tensor_info(gguf, name, expected)?;
    let len = info.byte_size()?;
    Ok(TensorRef {
        offset: info.offset as usize,
        len,
        ggml_type: info.ggml_type,
    })
}

fn load_f32_tensor(gguf: &GgufFile, name: &str, len: usize) -> Result<Vec<f32>, CoreError> {
    let info = checked_tensor_info(gguf, name, &[len])?;
    let bytes = gguf.tensor_data(name)?;
    let count = info.element_count()?;
    let mut out = vec![0.0f32; count];
    match info.ggml_type {
        GgmlType::F32 => {
            for (i, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
                out[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        GgmlType::F16 => {
            for (i, chunk) in bytes.as_chunks::<2>().0.iter().enumerate() {
                out[i] = f16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
            }
        }
        other => {
            return Err(CoreError::Gguf(GgufError::UnsupportedGgmlType(format!(
                "norm/bias tensor '{name}' has type {other}"
            ))));
        }
    }
    Ok(out)
}

fn load_optional_f32_tensor(
    gguf: &GgufFile,
    name: &str,
    len: usize,
) -> Result<Option<Vec<f32>>, CoreError> {
    if gguf.contains_tensor(name) {
        Ok(Some(load_f32_tensor(gguf, name, len)?))
    } else {
        Ok(None)
    }
}
