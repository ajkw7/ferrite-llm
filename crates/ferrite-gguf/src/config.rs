use crate::error::GgufError;
use crate::reader::GgufFile;
use crate::types::MetadataValue;

/// Transformer hyperparameters extracted from GGUF metadata.
/// Supports Llama-3, Qwen2.5, and SmolLM2 (`llama` / `qwen2` architectures).
#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    pub architecture: String,
    pub model_name: String,
    pub n_layers: usize,
    pub hidden_size: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
}

impl ModelConfig {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, GgufError> {
        let arch = gguf
            .get_metadata("general.architecture")
            .and_then(MetadataValue::as_str)
            .ok_or_else(|| GgufError::MissingMetadata("general.architecture".to_string()))?
            .to_string();

        let model_name = gguf
            .get_metadata("general.name")
            .and_then(MetadataValue::as_str)
            .unwrap_or("unknown")
            .to_string();

        let key = |suffix: &str| format!("{arch}.{suffix}");

        let n_layers = get_usize(gguf, &key("block_count"))?;
        let hidden_size = get_usize(gguf, &key("embedding_length"))?;
        let n_heads = get_usize(gguf, &key("attention.head_count"))?;
        let n_kv_heads = gguf
            .get_metadata(&key("attention.head_count_kv"))
            .and_then(MetadataValue::as_usize)
            .unwrap_or(n_heads);

        if n_heads == 0 || n_kv_heads == 0 || !n_heads.is_multiple_of(n_kv_heads) {
            return Err(GgufError::InvalidMetadata {
                key: key("attention.head_count_kv"),
                reason: format!("n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})"),
            });
        }

        let head_dim = gguf
            .get_metadata(&key("attention.key_length"))
            .and_then(MetadataValue::as_usize)
            .unwrap_or(hidden_size / n_heads);

        let intermediate_size = get_usize(gguf, &key("feed_forward_length"))?;
        let max_seq_len = gguf
            .get_metadata(&key("context_length"))
            .and_then(MetadataValue::as_usize)
            .unwrap_or(2048);

        let rope_theta = gguf
            .get_metadata(&key("rope.freq_base"))
            .and_then(MetadataValue::as_f32)
            .unwrap_or(10_000.0);

        let rms_norm_eps = gguf
            .get_metadata(&key("attention.layer_norm_rms_epsilon"))
            .and_then(MetadataValue::as_f32)
            .unwrap_or(1e-5);

        let vocab_size = gguf
            .get_metadata("tokenizer.ggml.tokens")
            .and_then(MetadataValue::as_array)
            .map(|a| a.len())
            .or_else(|| {
                gguf.tensor_info("token_embd.weight")
                    .and_then(|t| t.dims.get(1).copied())
                    .and_then(|d| usize::try_from(d).ok())
            })
            .ok_or_else(|| GgufError::MissingMetadata("tokenizer.ggml.tokens".to_string()))?;

        let bos_token_id = gguf
            .get_metadata("tokenizer.ggml.bos_token_id")
            .and_then(MetadataValue::as_u32)
            .unwrap_or(1);
        let eos_token_id = gguf
            .get_metadata("tokenizer.ggml.eos_token_id")
            .and_then(MetadataValue::as_u32)
            .unwrap_or(2);

        Ok(Self {
            architecture: arch,
            model_name,
            n_layers,
            hidden_size,
            n_heads,
            n_kv_heads,
            head_dim,
            intermediate_size,
            vocab_size,
            max_seq_len,
            rope_theta,
            rms_norm_eps,
            bos_token_id,
            eos_token_id,
        })
    }

    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }
}

fn get_usize(gguf: &GgufFile, key: &str) -> Result<usize, GgufError> {
    let val = gguf
        .get_metadata(key)
        .ok_or_else(|| GgufError::MissingMetadata(key.to_string()))?;
    val.as_usize().ok_or_else(|| GgufError::InvalidMetadata {
        key: key.to_string(),
        reason: "expected unsigned integer".to_string(),
    })
}
