use std::fs;
use std::path::Path;

use half::f16;

use crate::error::GgufError;
use crate::reader::{DEFAULT_ALIGNMENT, GGUF_MAGIC};
use crate::types::{GgmlType, MetadataValue, align_up};

/// Spec-compliant GGUF v3 serializer used for tests, benchmarks, and synthetic models.
pub struct GgufWriter {
    alignment: usize,
    metadata: Vec<(String, MetadataValue)>,
    tensors: Vec<PendingTensor>,
}

struct PendingTensor {
    name: String,
    dims: Vec<u64>,
    ggml_type: GgmlType,
    data: Vec<u8>,
}

impl Default for GgufWriter {
    fn default() -> Self {
        Self::new(DEFAULT_ALIGNMENT)
    }
}

impl GgufWriter {
    pub fn new(alignment: usize) -> Self {
        Self {
            alignment,
            metadata: Vec::new(),
            tensors: Vec::new(),
        }
    }

    pub fn add_metadata(&mut self, key: impl Into<String>, value: MetadataValue) {
        self.metadata.push((key.into(), value));
    }

    pub fn add_tensor(
        &mut self,
        name: impl Into<String>,
        dims: Vec<u64>,
        ggml_type: GgmlType,
        data: Vec<u8>,
    ) {
        self.tensors.push(PendingTensor {
            name: name.into(),
            dims,
            ggml_type,
            data,
        });
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, GgufError> {
        let mut header = Vec::new();
        header.extend_from_slice(GGUF_MAGIC);
        header.extend_from_slice(&3u32.to_le_bytes()); // GGUF v3
        header.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        header.extend_from_slice(&(self.metadata.len() as u64).to_le_bytes());

        for (k, v) in &self.metadata {
            write_string(&mut header, k);
            header.extend_from_slice(&v.type_id().to_le_bytes());
            write_metadata_value(&mut header, v);
        }

        // Compute aligned relative offsets for each tensor payload.
        let mut data_section = Vec::new();
        for t in &self.tensors {
            let rel_offset = align_up(data_section.len(), self.alignment)?;
            data_section.resize(rel_offset, 0);
            write_string(&mut header, &t.name);
            header.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in &t.dims {
                header.extend_from_slice(&d.to_le_bytes());
            }
            header.extend_from_slice(&t.ggml_type.id().to_le_bytes());
            header.extend_from_slice(&(rel_offset as u64).to_le_bytes());
            data_section.extend_from_slice(&t.data);
        }

        let aligned_header_len = align_up(header.len(), self.alignment)?;
        header.resize(aligned_header_len, 0);
        header.extend_from_slice(&data_section);
        Ok(header)
    }

    pub fn write_to_path<P: AsRef<Path>>(&self, path: P) -> Result<(), GgufError> {
        let bytes = self.to_bytes()?;
        fs::write(path, bytes)?;
        Ok(())
    }
}

fn write_string(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn write_metadata_value(out: &mut Vec<u8>, val: &MetadataValue) {
    match val {
        MetadataValue::Uint8(v) => out.push(*v),
        MetadataValue::Int8(v) => out.push(*v as u8),
        MetadataValue::Uint16(v) => out.extend_from_slice(&v.to_le_bytes()),
        MetadataValue::Int16(v) => out.extend_from_slice(&v.to_le_bytes()),
        MetadataValue::Uint32(v) => out.extend_from_slice(&v.to_le_bytes()),
        MetadataValue::Int32(v) => out.extend_from_slice(&v.to_le_bytes()),
        MetadataValue::Float32(v) => out.extend_from_slice(&v.to_bits().to_le_bytes()),
        MetadataValue::Bool(v) => out.push(u8::from(*v)),
        MetadataValue::String(s) => write_string(out, s),
        MetadataValue::Array(items) => {
            let elem_type = items.first().map(MetadataValue::type_id).unwrap_or(8);
            out.extend_from_slice(&elem_type.to_le_bytes());
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for item in items {
                write_metadata_value(out, item);
            }
        }
        MetadataValue::Uint64(v) => out.extend_from_slice(&v.to_le_bytes()),
        MetadataValue::Int64(v) => out.extend_from_slice(&v.to_le_bytes()),
        MetadataValue::Float64(v) => out.extend_from_slice(&v.to_bits().to_le_bytes()),
    }
}

/// Configuration for generating a deterministic, spec-compliant synthetic Llama GGUF v3 model.
#[derive(Debug, Clone)]
pub struct SyntheticModelConfig {
    pub name: String,
    pub n_layers: usize,
    pub hidden_size: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub intermediate_size: usize,
    pub max_seq_len: usize,
    pub quant_type: GgmlType,
    pub seed: u64,
}

impl SyntheticModelConfig {
    pub fn tiny(quant_type: GgmlType) -> Self {
        Self {
            name: "ferrite-synthetic-tiny".to_string(),
            n_layers: 2,
            hidden_size: 128,
            n_heads: 4,
            n_kv_heads: 2,
            intermediate_size: 256,
            max_seq_len: 512,
            quant_type,
            seed: 42,
        }
    }

    pub fn small(quant_type: GgmlType) -> Self {
        Self {
            name: "ferrite-synthetic-small".to_string(),
            n_layers: 4,
            hidden_size: 256,
            n_heads: 8,
            n_kv_heads: 4,
            intermediate_size: 512,
            max_seq_len: 1024,
            quant_type,
            seed: 1337,
        }
    }

    pub fn medium(quant_type: GgmlType) -> Self {
        Self {
            name: "ferrite-synthetic-medium".to_string(),
            n_layers: 6,
            hidden_size: 512,
            n_heads: 8,
            n_kv_heads: 4,
            intermediate_size: 1024,
            max_seq_len: 1024,
            quant_type,
            seed: 2026,
        }
    }
}

/// Built-in vocabulary containing special tokens, printable ASCII, JSON literals,
/// and common English words so synthetic models work with BPE and JSON grammar decoding.
pub fn synthetic_vocab() -> (Vec<String>, Vec<String>) {
    let mut tokens: Vec<String> = vec!["<unk>".to_string(), "<s>".to_string(), "</s>".to_string()];
    for ch in 32u8..=126u8 {
        tokens.push((ch as char).to_string());
    }
    tokens.push("\n".to_string());
    tokens.push("\t".to_string());

    // Common JSON and English tokens
    let extra = [
        "true",
        "false",
        "null",
        "the",
        "and",
        "is",
        "to",
        "of",
        "in",
        "for",
        "with",
        "on",
        "at",
        "be",
        "this",
        "that",
        "from",
        "by",
        "as",
        "an",
        "are",
        "it",
        "hello",
        "world",
        "rust",
        "llm",
        "status",
        "ok",
        "result",
        "answer",
        "error",
        "name",
        "value",
        "score",
        "count",
        "summary",
        "system",
        "user",
        "assistant",
    ];
    for w in extra {
        tokens.push(w.to_string());
    }

    let mut merges = Vec::new();
    for w in extra {
        let chars: Vec<char> = w.chars().collect();
        if chars.len() >= 2 {
            let mut acc = chars[0].to_string();
            for &c in &chars[1..] {
                let next = c.to_string();
                let merged = format!("{acc}{next}");
                if !tokens.contains(&merged) {
                    tokens.push(merged.clone());
                }
                merges.push(format!("{acc} {next}"));
                acc = merged;
            }
        }
    }

    (tokens, merges)
}

/// Build a complete synthetic Llama GGUF v3 file in memory.
pub fn build_synthetic_llama_gguf(cfg: &SyntheticModelConfig) -> Result<Vec<u8>, GgufError> {
    let (vocab, merges) = synthetic_vocab();
    let vocab_size = vocab.len();
    let head_dim = cfg.hidden_size / cfg.n_heads;
    let kv_dim = cfg.n_kv_heads * head_dim;

    let mut w = GgufWriter::new(DEFAULT_ALIGNMENT);
    w.add_metadata(
        "general.architecture",
        MetadataValue::String("llama".into()),
    );
    w.add_metadata("general.name", MetadataValue::String(cfg.name.clone()));
    w.add_metadata(
        "general.alignment",
        MetadataValue::Uint32(DEFAULT_ALIGNMENT as u32),
    );
    w.add_metadata(
        "llama.block_count",
        MetadataValue::Uint32(cfg.n_layers as u32),
    );
    w.add_metadata(
        "llama.embedding_length",
        MetadataValue::Uint32(cfg.hidden_size as u32),
    );
    w.add_metadata(
        "llama.attention.head_count",
        MetadataValue::Uint32(cfg.n_heads as u32),
    );
    w.add_metadata(
        "llama.attention.head_count_kv",
        MetadataValue::Uint32(cfg.n_kv_heads as u32),
    );
    w.add_metadata(
        "llama.attention.key_length",
        MetadataValue::Uint32(head_dim as u32),
    );
    w.add_metadata(
        "llama.feed_forward_length",
        MetadataValue::Uint32(cfg.intermediate_size as u32),
    );
    w.add_metadata(
        "llama.context_length",
        MetadataValue::Uint32(cfg.max_seq_len as u32),
    );
    w.add_metadata("llama.rope.freq_base", MetadataValue::Float32(10_000.0));
    w.add_metadata(
        "llama.attention.layer_norm_rms_epsilon",
        MetadataValue::Float32(1e-5),
    );
    w.add_metadata("tokenizer.ggml.model", MetadataValue::String("gpt2".into()));
    w.add_metadata(
        "tokenizer.ggml.pre",
        MetadataValue::String("default".into()),
    );
    w.add_metadata("tokenizer.ggml.bos_token_id", MetadataValue::Uint32(1));
    w.add_metadata("tokenizer.ggml.eos_token_id", MetadataValue::Uint32(2));
    w.add_metadata(
        "tokenizer.ggml.tokens",
        MetadataValue::Array(vocab.into_iter().map(MetadataValue::String).collect()),
    );
    w.add_metadata(
        "tokenizer.ggml.merges",
        MetadataValue::Array(merges.into_iter().map(MetadataValue::String).collect()),
    );

    let mut rng = SimpleRng(cfg.seed);

    // Token embeddings stored as F32 for clean lookup, linear projections in cfg.quant_type
    let embd = rng.gen_vec(vocab_size * cfg.hidden_size, 0.08);
    w.add_tensor(
        "token_embd.weight",
        vec![cfg.hidden_size as u64, vocab_size as u64],
        GgmlType::F32,
        encode_tensor(&embd, GgmlType::F32)?,
    );

    for layer in 0..cfg.n_layers {
        let p = format!("blk.{layer}");
        let ones = vec![1.0f32; cfg.hidden_size];
        w.add_tensor(
            format!("{p}.attn_norm.weight"),
            vec![cfg.hidden_size as u64],
            GgmlType::F32,
            encode_tensor(&ones, GgmlType::F32)?,
        );
        w.add_tensor(
            format!("{p}.ffn_norm.weight"),
            vec![cfg.hidden_size as u64],
            GgmlType::F32,
            encode_tensor(&ones, GgmlType::F32)?,
        );

        let scale_h = (1.0 / (cfg.hidden_size as f32).sqrt()) * 0.6;
        let scale_i = (1.0 / (cfg.intermediate_size as f32).sqrt()) * 0.6;

        let wq = rng.gen_vec(cfg.hidden_size * cfg.hidden_size, scale_h);
        let wk = rng.gen_vec(kv_dim * cfg.hidden_size, scale_h);
        let wv = rng.gen_vec(kv_dim * cfg.hidden_size, scale_h);
        let wo = rng.gen_vec(cfg.hidden_size * cfg.hidden_size, scale_h);
        let w_gate = rng.gen_vec(cfg.intermediate_size * cfg.hidden_size, scale_h);
        let w_up = rng.gen_vec(cfg.intermediate_size * cfg.hidden_size, scale_h);
        let w_down = rng.gen_vec(cfg.hidden_size * cfg.intermediate_size, scale_i);

        w.add_tensor(
            format!("{p}.attn_q.weight"),
            vec![cfg.hidden_size as u64, cfg.hidden_size as u64],
            cfg.quant_type,
            encode_tensor(&wq, cfg.quant_type)?,
        );
        w.add_tensor(
            format!("{p}.attn_k.weight"),
            vec![cfg.hidden_size as u64, kv_dim as u64],
            cfg.quant_type,
            encode_tensor(&wk, cfg.quant_type)?,
        );
        w.add_tensor(
            format!("{p}.attn_v.weight"),
            vec![cfg.hidden_size as u64, kv_dim as u64],
            cfg.quant_type,
            encode_tensor(&wv, cfg.quant_type)?,
        );
        w.add_tensor(
            format!("{p}.attn_output.weight"),
            vec![cfg.hidden_size as u64, cfg.hidden_size as u64],
            cfg.quant_type,
            encode_tensor(&wo, cfg.quant_type)?,
        );
        w.add_tensor(
            format!("{p}.ffn_gate.weight"),
            vec![cfg.hidden_size as u64, cfg.intermediate_size as u64],
            cfg.quant_type,
            encode_tensor(&w_gate, cfg.quant_type)?,
        );
        w.add_tensor(
            format!("{p}.ffn_up.weight"),
            vec![cfg.hidden_size as u64, cfg.intermediate_size as u64],
            cfg.quant_type,
            encode_tensor(&w_up, cfg.quant_type)?,
        );
        w.add_tensor(
            format!("{p}.ffn_down.weight"),
            vec![cfg.intermediate_size as u64, cfg.hidden_size as u64],
            cfg.quant_type,
            encode_tensor(&w_down, cfg.quant_type)?,
        );
    }

    w.add_tensor(
        "output_norm.weight",
        vec![cfg.hidden_size as u64],
        GgmlType::F32,
        encode_tensor(&vec![1.0f32; cfg.hidden_size], GgmlType::F32)?,
    );
    let out_w = rng.gen_vec(vocab_size * cfg.hidden_size, 0.08);
    w.add_tensor(
        "output.weight",
        vec![cfg.hidden_size as u64, vocab_size as u64],
        cfg.quant_type,
        encode_tensor(&out_w, cfg.quant_type)?,
    );

    w.to_bytes()
}

fn encode_tensor(src: &[f32], ty: GgmlType) -> Result<Vec<u8>, GgufError> {
    Ok(match ty {
        GgmlType::F32 => {
            let mut out = Vec::with_capacity(src.len() * 4);
            for &v in src {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }
        GgmlType::F16 => {
            let mut out = Vec::with_capacity(src.len() * 2);
            for &v in src {
                out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
            }
            out
        }
        GgmlType::Q8_0 => {
            let blocks = src.len() / 32;
            let mut out = Vec::with_capacity(blocks * 34);
            for chunk in src.as_chunks::<32>().0 {
                let mut max_abs = 0.0f32;
                for &v in chunk {
                    let a = v.abs();
                    if a > max_abs {
                        max_abs = a;
                    }
                }
                let scale = max_abs / 127.0;
                let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                out.extend_from_slice(&f16::from_f32(scale).to_le_bytes());
                for &v in chunk {
                    let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                    out.push(q as u8);
                }
            }
            out
        }
        GgmlType::Q4_0 => {
            let blocks = src.len() / 32;
            let mut out = Vec::with_capacity(blocks * 18);
            for chunk in src.as_chunks::<32>().0 {
                let mut max_abs = 0.0f32;
                let mut max_val = 0.0f32;
                for &v in chunk {
                    let a = v.abs();
                    if a > max_abs {
                        max_abs = a;
                        max_val = v;
                    }
                }
                let scale = max_val / -8.0;
                let inv = if scale != 0.0 { 1.0 / scale } else { 0.0 };
                out.extend_from_slice(&f16::from_f32(scale).to_le_bytes());
                for i in 0..16 {
                    let q0 = ((chunk[i] * inv + 8.5).floor().clamp(0.0, 15.0)) as u8;
                    let q1 = ((chunk[i + 16] * inv + 8.5).floor().clamp(0.0, 15.0)) as u8;
                    out.push(q0 | (q1 << 4));
                }
            }
            out
        }
        other => {
            return Err(GgufError::UnsupportedGgmlType(format!(
                "synthetic models cannot be written as {other}"
            )));
        }
    })
}

struct SimpleRng(u64);

impl SimpleRng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u64 << 24) as f32);
        u * 2.0 - 1.0
    }

    fn gen_vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.next_f32() * scale).collect()
    }
}
