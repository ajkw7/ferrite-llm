use ferrite_gguf::{GgmlType, GgufError, GgufFile, ModelConfig};
use ferrite_kv::{BlockTable, KvCacheError, PagedKvCache, paged_gqa_attention};
use half::f16;
use thiserror::Error;

use crate::kernels::{ComputeBackend, apply_rope, matvec_quantized, rmsnorm, silu_mul};

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("GGUF error: {0}")]
    Gguf(#[from] GgufError),

    #[error("KV-cache error: {0}")]
    KvCache(#[from] KvCacheError),

    #[error("token id {token_id} out of range (vocab_size={vocab_size})")]
    InvalidTokenId { token_id: u32, vocab_size: usize },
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
}

impl LlamaModel {
    pub fn from_gguf(
        gguf: GgufFile,
        backend: ComputeBackend,
        num_threads: usize,
    ) -> Result<Self, CoreError> {
        let config = ModelConfig::from_gguf(&gguf)?;
        let token_embd = resolve_tensor_ref(&gguf, "token_embd.weight")?;
        let output_norm = load_f32_tensor(&gguf, "output_norm.weight")?;
        let output = if gguf.contains_tensor("output.weight") {
            resolve_tensor_ref(&gguf, "output.weight")?
        } else {
            // Tied input/output embeddings (used by SmolLM2 / Qwen2.5-0.5B).
            token_embd
        };

        let mut layers = Vec::with_capacity(config.n_layers);
        for i in 0..config.n_layers {
            let p = format!("blk.{i}");
            let bq = load_optional_f32_tensor(&gguf, &format!("{p}.attn_q.bias"))?;
            let bk = load_optional_f32_tensor(&gguf, &format!("{p}.attn_k.bias"))?;
            let bv = load_optional_f32_tensor(&gguf, &format!("{p}.attn_v.bias"))?;
            layers.push(LayerWeights {
                attn_norm: load_f32_tensor(&gguf, &format!("{p}.attn_norm.weight"))?,
                wq: resolve_tensor_ref(&gguf, &format!("{p}.attn_q.weight"))?,
                wk: resolve_tensor_ref(&gguf, &format!("{p}.attn_k.weight"))?,
                wv: resolve_tensor_ref(&gguf, &format!("{p}.attn_v.weight"))?,
                wo: resolve_tensor_ref(&gguf, &format!("{p}.attn_output.weight"))?,
                bq,
                bk,
                bv,
                ffn_norm: load_f32_tensor(&gguf, &format!("{p}.ffn_norm.weight"))?,
                w_gate: resolve_tensor_ref(&gguf, &format!("{p}.ffn_gate.weight"))?,
                w_up: resolve_tensor_ref(&gguf, &format!("{p}.ffn_up.weight"))?,
                w_down: resolve_tensor_ref(&gguf, &format!("{p}.ffn_down.weight"))?,
            });
        }

        Ok(Self {
            gguf,
            config,
            backend,
            num_threads: num_threads.max(1),
            token_embd,
            layers,
            output_norm,
            output,
        })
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

        match self.token_embd.ggml_type {
            GgmlType::F32 => {
                let row_bytes = h * 4;
                let row = &data[tid * row_bytes..(tid + 1) * row_bytes];
                for (i, chunk) in row.as_chunks::<4>().0.iter().enumerate() {
                    out[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                }
            }
            GgmlType::F16 => {
                let row_bytes = h * 2;
                let row = &data[tid * row_bytes..(tid + 1) * row_bytes];
                for (i, chunk) in row.as_chunks::<2>().0.iter().enumerate() {
                    out[i] = f16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
                }
            }
            GgmlType::Q8_0 => {
                let row_bytes = (h / 32) * 34;
                let row = &data[tid * row_bytes..(tid + 1) * row_bytes];
                crate::quant::dequantize_q8_0(row, out);
            }
            GgmlType::Q4_0 => {
                let row_bytes = (h / 32) * 18;
                let row = &data[tid * row_bytes..(tid + 1) * row_bytes];
                crate::quant::dequantize_q4_0(row, out);
            }
        }
        Ok(())
    }

    /// Execute a forward pass over a mixed batch of prefill/decode tokens.
    /// Returns `Some(logits)` for every batch entry where `compute_logits == true`.
    pub fn forward_batch(
        &self,
        batch: &mut [BatchToken<'_>],
        kv_cache: &mut PagedKvCache,
    ) -> Result<Vec<Option<Vec<f32>>>, CoreError> {
        let cfg = &self.config;
        let h = cfg.hidden_size;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let inter = cfg.intermediate_size;
        let batch_len = batch.len();

        let mut hidden_states = vec![vec![0.0f32; h]; batch_len];
        for (i, bt) in batch.iter().enumerate() {
            self.embedding_lookup(bt.token_id, &mut hidden_states[i])?;
        }

        let mut x_norm = vec![0.0f32; h];
        let mut q = vec![0.0f32; q_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut attn_out = vec![0.0f32; q_dim];
        let mut proj = vec![0.0f32; h];
        let mut gate = vec![0.0f32; inter];
        let mut up = vec![0.0f32; inter];
        let mut down = vec![0.0f32; h];
        let mut scores_scratch = Vec::new();

        for (layer_idx, lw) in self.layers.iter().enumerate() {
            let p = format!("blk.{layer_idx}");
            let wq_bytes = self.gguf.tensor_data(&format!("{p}.attn_q.weight"))?;
            let wk_bytes = self.gguf.tensor_data(&format!("{p}.attn_k.weight"))?;
            let wv_bytes = self.gguf.tensor_data(&format!("{p}.attn_v.weight"))?;
            let wo_bytes = self.gguf.tensor_data(&format!("{p}.attn_output.weight"))?;
            let wg_bytes = self.gguf.tensor_data(&format!("{p}.ffn_gate.weight"))?;
            let wu_bytes = self.gguf.tensor_data(&format!("{p}.ffn_up.weight"))?;
            let wd_bytes = self.gguf.tensor_data(&format!("{p}.ffn_down.weight"))?;

            for (i, bt) in batch.iter_mut().enumerate() {
                let x = &mut hidden_states[i];

                // Pre-attention RMSNorm
                rmsnorm(x, &lw.attn_norm, cfg.rms_norm_eps, &mut x_norm);

                // Q / K / V projections
                matvec_quantized(wq_bytes, lw.wq.ggml_type, q_dim, h, &x_norm, &mut q, self.backend, self.num_threads);
                matvec_quantized(wk_bytes, lw.wk.ggml_type, kv_dim, h, &x_norm, &mut k, self.backend, self.num_threads);
                matvec_quantized(wv_bytes, lw.wv.ggml_type, kv_dim, h, &x_norm, &mut v, self.backend, self.num_threads);

                if let Some(bq) = &lw.bq {
                    add_bias(&mut q, bq);
                }
                if let Some(bk) = &lw.bk {
                    add_bias(&mut k, bk);
                }
                if let Some(bv) = &lw.bv {
                    add_bias(&mut v, bv);
                }

                // RoPE on Q and K
                apply_rope(&mut q, cfg.n_heads, cfg.head_dim, bt.pos, cfg.rope_theta);
                apply_rope(&mut k, cfg.n_kv_heads, cfg.head_dim, bt.pos, cfg.rope_theta);

                // Store K/V into paged physical pool (CoW safe on shared prefix blocks)
                kv_cache.write_kv_for_pos(bt.block_table, layer_idx, bt.pos, &k, &v)?;

                // Paged Grouped-Query Attention
                paged_gqa_attention(
                    &q,
                    layer_idx,
                    bt.pos,
                    bt.block_table,
                    kv_cache.pool(),
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    cfg.head_dim,
                    &mut scores_scratch,
                    &mut attn_out,
                );

                // Output projection + residual
                matvec_quantized(wo_bytes, lw.wo.ggml_type, h, q_dim, &attn_out, &mut proj, self.backend, self.num_threads);
                add_bias(x, &proj);

                // Pre-FFN RMSNorm
                rmsnorm(x, &lw.ffn_norm, cfg.rms_norm_eps, &mut x_norm);

                // SwiGLU FFN: down(silu(gate(x)) * up(x)) + residual
                matvec_quantized(wg_bytes, lw.w_gate.ggml_type, inter, h, &x_norm, &mut gate, self.backend, self.num_threads);
                matvec_quantized(wu_bytes, lw.w_up.ggml_type, inter, h, &x_norm, &mut up, self.backend, self.num_threads);
                silu_mul(&mut gate, &up);
                matvec_quantized(wd_bytes, lw.w_down.ggml_type, h, inter, &gate, &mut down, self.backend, self.num_threads);
                add_bias(x, &down);
            }
        }

        let out_name = if self.gguf.contains_tensor("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let out_bytes = self.gguf.tensor_data(out_name)?;

        let mut results = Vec::with_capacity(batch_len);
        for (i, bt) in batch.iter().enumerate() {
            if bt.compute_logits {
                rmsnorm(&hidden_states[i], &self.output_norm, cfg.rms_norm_eps, &mut x_norm);
                let mut logits = vec![0.0f32; cfg.vocab_size];
                matvec_quantized(
                    out_bytes,
                    self.output.ggml_type,
                    cfg.vocab_size,
                    h,
                    &x_norm,
                    &mut logits,
                    self.backend,
                    self.num_threads,
                );
                results.push(Some(logits));
            } else {
                results.push(None);
            }
        }

        Ok(results)
    }
}

#[inline]
fn add_bias(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

fn resolve_tensor_ref(gguf: &GgufFile, name: &str) -> Result<TensorRef, CoreError> {
    let info = gguf
        .tensor_info(name)
        .ok_or_else(|| GgufError::TensorNotFound(name.to_string()))?;
    let len = info.byte_size()?;
    Ok(TensorRef {
        offset: info.offset as usize,
        len,
        ggml_type: info.ggml_type,
    })
}

fn load_f32_tensor(gguf: &GgufFile, name: &str) -> Result<Vec<f32>, CoreError> {
    let info = gguf
        .tensor_info(name)
        .ok_or_else(|| GgufError::TensorNotFound(name.to_string()))?;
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

fn load_optional_f32_tensor(gguf: &GgufFile, name: &str) -> Result<Option<Vec<f32>>, CoreError> {
    if gguf.contains_tensor(name) {
        Ok(Some(load_f32_tensor(gguf, name)?))
    } else {
        Ok(None)
    }
}
