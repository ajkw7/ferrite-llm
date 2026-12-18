pub mod config;
pub mod error;
pub mod reader;
pub mod tokenizer;
pub mod types;
pub mod writer;

pub use config::ModelConfig;
pub use error::GgufError;
pub use reader::{DEFAULT_ALIGNMENT, GGUF_MAGIC, GgufFile};
pub use tokenizer::{Tokenizer, TokenizerKind};
pub use types::{GgmlType, MetadataValue, TensorInfo, align_up};
pub use writer::{GgufWriter, SyntheticModelConfig, build_synthetic_llama_gguf, synthetic_vocab};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_mmap_all_quant_types() -> Result<(), Box<dyn std::error::Error>> {
        for ty in [GgmlType::F32, GgmlType::F16, GgmlType::Q8_0, GgmlType::Q4_0] {
            let cfg = SyntheticModelConfig::tiny(ty);
            let bytes = build_synthetic_llama_gguf(&cfg)?;

            let tmp = tempfile::NamedTempFile::new()?;
            std::fs::write(tmp.path(), &bytes)?;

            let gguf = GgufFile::open(tmp.path())?;
            assert_eq!(gguf.version(), 3);
            assert_eq!(gguf.alignment(), DEFAULT_ALIGNMENT);

            let parsed_cfg = ModelConfig::from_gguf(&gguf)?;
            assert_eq!(parsed_cfg.architecture, "llama");
            assert_eq!(parsed_cfg.n_layers, cfg.n_layers);
            assert_eq!(parsed_cfg.hidden_size, cfg.hidden_size);
            assert_eq!(parsed_cfg.n_heads, cfg.n_heads);
            assert_eq!(parsed_cfg.n_kv_heads, cfg.n_kv_heads);

            let q0 = gguf.tensor_data("blk.0.attn_q.weight")?;
            let expected = ty.byte_size_for_elements(cfg.hidden_size * cfg.hidden_size)?;
            assert_eq!(q0.len(), expected);
        }
        Ok(())
    }

    #[test]
    fn rejects_corrupt_magic_and_truncated_tensor() {
        let err = GgufFile::from_bytes(b"NOPE\x03\x00\x00\x00".to_vec());
        assert!(matches!(err, Err(GgufError::InvalidMagic)));

        let cfg = SyntheticModelConfig::tiny(GgmlType::Q8_0);
        let mut bytes = build_synthetic_llama_gguf(&cfg).unwrap_or_default();
        bytes.truncate(bytes.len().saturating_sub(16));
        let err2 = GgufFile::from_bytes(bytes);
        assert!(matches!(err2, Err(GgufError::TensorOutOfBounds { .. })));
    }

    #[test]
    fn tokenizer_round_trip() -> Result<(), Box<dyn std::error::Error>> {
        let cfg = SyntheticModelConfig::tiny(GgmlType::Q8_0);
        let bytes = build_synthetic_llama_gguf(&cfg)?;
        let gguf = GgufFile::from_bytes(bytes)?;
        let tok = Tokenizer::from_gguf(&gguf)?;

        let text = "hello world: {\"status\": \"ok\", \"count\": 42}";
        let ids = tok.encode(text, true);
        assert_eq!(ids.first().copied(), Some(tok.bos_token_id()));
        let decoded = tok.decode(&ids);
        assert_eq!(decoded, text);
        Ok(())
    }
}
