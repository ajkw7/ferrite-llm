use crate::error::GgufError;
use crate::reader::GgufFile;
use crate::types::MetadataValue;

/// How rotary embeddings pair up the values of an attention head.
///
/// GGUF files keep each architecture's own layout. The converter permutes `llama` Q/K weights to
/// the original interleaved order (`permute` in llama.cpp `conversion/llama.py`) and leaves
/// `qwen2` as in Hugging Face; llama.cpp selects `LLAMA_ROPE_TYPE_NORM` and `_NEOX` to match
/// (`llama_model_rope_type` in `src/llama-model.cpp`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeLayout {
    /// Pairs `(0, 1), (2, 3), ...`.
    Interleaved,
    /// Pairs `(i, i + head_dim / 2)`.
    HalfSplit,
}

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
    pub rope_layout: RopeLayout,
    /// Multiplier for every rotary angle: `1 / factor` of linear RoPE scaling, otherwise 1.
    pub rope_freq_scale: f32,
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

        let rope_layout = match arch.as_str() {
            "llama" => RopeLayout::Interleaved,
            "qwen2" => RopeLayout::HalfSplit,
            _ => return Err(GgufError::UnsupportedArchitecture(arch)),
        };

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
                reason: format!(
                    "n_heads ({n_heads}) must be divisible by n_kv_heads ({n_kv_heads})"
                ),
            });
        }

        let head_dim = gguf
            .get_metadata(&key("attention.key_length"))
            .and_then(MetadataValue::as_usize)
            .unwrap_or(hidden_size / n_heads);

        if head_dim == 0 || !head_dim.is_multiple_of(2) || head_dim.checked_mul(n_heads).is_none() {
            return Err(GgufError::InvalidMetadata {
                key: key("attention.key_length"),
                reason: format!("invalid head size {head_dim} for {n_heads} heads"),
            });
        }

        let intermediate_size = get_usize(gguf, &key("feed_forward_length"))?;
        let max_seq_len = gguf
            .get_metadata(&key("context_length"))
            .and_then(MetadataValue::as_usize)
            .unwrap_or(2048);

        let rope_theta = gguf
            .get_metadata(&key("rope.freq_base"))
            .and_then(MetadataValue::as_f32)
            .unwrap_or(10_000.0);

        let rope_freq_scale = rope_freq_scale(gguf, &arch)?;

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
            rope_layout,
            rope_freq_scale,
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

/// Read the RoPE scaling metadata the way llama.cpp does (`load_hparams` in `llama-model.cpp`):
/// a missing type means `linear`, and a missing or zero factor means no scaling. Every scheme
/// this crate does not implement is an error, because ignoring it gives wrong output.
fn rope_freq_scale(gguf: &GgufFile, arch: &str) -> Result<f32, GgufError> {
    let prefix = format!("{arch}.rope.scaling.");
    let type_key = format!("{prefix}type");
    let scaling_type = match gguf.get_metadata(&type_key) {
        None => "linear",
        Some(v) => v.as_str().ok_or_else(|| GgufError::InvalidMetadata {
            key: type_key.clone(),
            reason: "expected a string".to_string(),
        })?,
    };
    if !matches!(scaling_type, "none" | "linear") {
        return Err(GgufError::UnsupportedRopeScaling(format!(
            "{type_key} = '{scaling_type}'"
        )));
    }
    // YaRN and attention-factor settings, some of which apply whatever the type is.
    for key in gguf.metadata().keys() {
        if let Some(name) = key.strip_prefix(&prefix)
            && !matches!(
                name,
                "type" | "factor" | "original_context_length" | "finetuned"
            )
        {
            return Err(GgufError::UnsupportedRopeScaling(key.clone()));
        }
    }
    let mut tensors = vec!["rope_factors_long.weight", "rope_factors_short.weight"];
    if arch != "llama" {
        tensors.push("rope_freqs.weight");
    }
    if let Some(name) = tensors.into_iter().find(|name| gguf.contains_tensor(name)) {
        return Err(GgufError::UnsupportedRopeScaling(format!(
            "tensor '{name}' in a '{arch}' model"
        )));
    }

    let factor = [
        format!("{prefix}factor"),
        format!("{arch}.rope.scale_linear"),
    ]
    .into_iter()
    .find_map(|key| gguf.get_metadata(&key).map(|v| (key, v)));
    let Some((key, value)) = factor.filter(|_| scaling_type != "none") else {
        return Ok(1.0);
    };
    match value.as_f32() {
        Some(0.0) => Ok(1.0),
        Some(f) if f.is_finite() && f > 0.0 => Ok(1.0 / f),
        _ => Err(GgufError::InvalidMetadata {
            key,
            reason: "expected a positive number".to_string(),
        }),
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
