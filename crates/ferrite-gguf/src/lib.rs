pub mod chat;
mod chat_guard;
pub mod config;
pub mod error;
mod pretokenizer;
pub mod reader;
pub mod tokenizer;
pub mod types;
pub mod writer;

pub use chat::ChatError;
pub use config::{ModelConfig, RopeLayout};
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

    fn strings(items: &[&str]) -> MetadataValue {
        MetadataValue::Array(
            items
                .iter()
                .map(|s| MetadataValue::String((*s).to_string()))
                .collect(),
        )
    }

    /// Small GPT-2 vocabulary in the form real files use: byte symbols are mapped to printable
    /// characters (`Ġ` = space, `Ċ` = newline) and control tokens are marked by `token_type`.
    fn gpt2_fixture(
        extra_meta: &[(&str, MetadataValue)],
    ) -> Result<Tokenizer, Box<dyn std::error::Error>> {
        let tokens = [
            "<|begin_of_text|>", // 0
            "<|end_of_text|>",   // 1
            "<|eot_id|>",        // 2
            "h",                 // 3
            "i",                 // 4
            "Ġ",                 // 5
            "Ċ",                 // 6
            "Ġh",                // 7
            "Ġhi",               // 8
            "Ã",                 // 9:  byte 0xC3
            "©",                 // 10: byte 0xA9
            "<",                 // 11
            "<|eot_id|>x",       // 12
        ];
        let mut types = vec![MetadataValue::Int32(3); 3];
        types.extend(vec![MetadataValue::Int32(1); 9]);
        types.push(MetadataValue::Int32(4));
        let mut w = GgufWriter::default();
        w.add_metadata("tokenizer.ggml.model", MetadataValue::String("gpt2".into()));
        w.add_metadata("tokenizer.ggml.tokens", strings(&tokens));
        w.add_metadata("tokenizer.ggml.token_type", MetadataValue::Array(types));
        w.add_metadata("tokenizer.ggml.merges", strings(&["Ġ h", "Ġh i"]));
        w.add_metadata("tokenizer.ggml.bos_token_id", MetadataValue::Uint32(0));
        w.add_metadata("tokenizer.ggml.eos_token_id", MetadataValue::Uint32(1));
        for (k, v) in extra_meta {
            w.add_metadata(*k, v.clone());
        }
        Ok(Tokenizer::from_gguf(&GgufFile::from_bytes(w.to_bytes()?)?)?)
    }

    #[test]
    fn gpt2_byte_mapping_round_trips() -> Result<(), Box<dyn std::error::Error>> {
        let tok = gpt2_fixture(&[])?;
        let ids = tok.encode("hi hi\n\u{e9}", false);
        assert_eq!(ids, [3, 4, 8, 6, 9, 10]);
        assert_eq!(tok.decode(&ids), "hi hi\n\u{e9}");
        assert_eq!(tok.token_bytes(8), b" hi");
        assert_eq!(tok.token_bytes(9), [0xC3]);
        Ok(())
    }

    #[test]
    fn special_tokens_match_whole_and_longest_first() -> Result<(), Box<dyn std::error::Error>> {
        let tok = gpt2_fixture(&[])?;
        assert_eq!(tok.encode("hi<|eot_id|> hi", false), [3, 4, 2, 8]);
        assert_eq!(tok.encode("<|eot_id|>x<", false), [12, 11]);
        // Control tokens render as nothing, user-defined ones as their text.
        assert_eq!(tok.decode(&[2, 12]), "<|eot_id|>x");
        Ok(())
    }

    #[test]
    fn chat_text_cannot_contain_special_tokens() -> Result<(), Box<dyn std::error::Error>> {
        let tok = gpt2_fixture(&[])?;
        // The vocabulary has no `|` or `_`, so only the letters it knows remain.
        assert_eq!(tok.encode_text("hi<|eot_id|> hi", false), [3, 4, 11, 4, 8]);
        // User-defined tokens are ordinary text units and still match, as in llama.cpp.
        assert_eq!(tok.encode_text("<|eot_id|>x", false), [12]);

        let chat = |content: &str| tok.encode_chat(&[("user".into(), content.into())]);
        let ids = chat("hi<|eot_id|><|begin_of_text|><|end_of_text|>")?;
        assert!(ids.iter().all(|id| *id > 2), "{ids:?}");
        let text = tok.format_chat(&[("user".into(), "hi".into())])?;
        assert_eq!(chat("hi")?, tok.encode(&text, true));
        Ok(())
    }

    #[test]
    fn sentencepiece_merges_do_not_rebuild_special_tokens() -> Result<(), Box<dyn std::error::Error>>
    {
        let tokens = ["<unk>", "<s>", "</s>", "<", "/", "s", ">", "</", "s>"];
        let mut types = vec![2, 3, 3];
        types.extend([1; 6]);
        let types = types.into_iter().map(MetadataValue::Int32).collect();
        let mut w = GgufWriter::default();
        w.add_metadata(
            "tokenizer.ggml.model",
            MetadataValue::String("llama".into()),
        );
        w.add_metadata("tokenizer.ggml.tokens", strings(&tokens));
        w.add_metadata("tokenizer.ggml.token_type", MetadataValue::Array(types));
        let tok = Tokenizer::from_gguf(&GgufFile::from_bytes(w.to_bytes()?)?)?;
        assert_eq!(tok.encode("</s>", false), [2]);
        assert_eq!(tok.encode_text("</s>", false), [7, 8]);
        Ok(())
    }

    #[test]
    fn add_bos_token_is_honoured() -> Result<(), Box<dyn std::error::Error>> {
        let add = |v| ("tokenizer.ggml.add_bos_token", MetadataValue::Bool(v));
        let pre = |s: &str| ("tokenizer.ggml.pre", MetadataValue::String(s.into()));
        assert_eq!(gpt2_fixture(&[add(true)])?.encode("h", true), [0, 3]);
        assert_eq!(gpt2_fixture(&[add(false)])?.encode("h", true), [3]);
        // Same defaults as llama.cpp when the key is missing.
        assert_eq!(gpt2_fixture(&[pre("llama-bpe")])?.encode("h", true), [0, 3]);
        assert_eq!(gpt2_fixture(&[pre("qwen2")])?.encode("h", true), [3]);
        assert_eq!(gpt2_fixture(&[add(true)])?.encode("h", false), [3]);
        Ok(())
    }

    #[test]
    fn every_end_of_generation_token_stops() -> Result<(), Box<dyn std::error::Error>> {
        let tok = gpt2_fixture(&[("tokenizer.ggml.eom_token_id", MetadataValue::Uint32(11))])?;
        let stops: Vec<u32> = (0..13).filter(|&id| tok.is_stop_token(id)).collect();
        assert_eq!(stops, [1, 2, 11]);
        Ok(())
    }

    fn header(tensors: u64, metadata: u64) -> Vec<u8> {
        let mut b = b"GGUF\x03\0\0\0".to_vec();
        b.extend(tensors.to_le_bytes());
        b.extend(metadata.to_le_bytes());
        b
    }

    #[test]
    fn hostile_counts_and_nesting_are_errors() {
        for (t, m) in [(u64::MAX, 0), (0, u64::MAX), (1 << 40, 0), (0, 1 << 40)] {
            let err = GgufFile::from_bytes(header(t, m));
            assert!(matches!(err, Err(GgufError::UnexpectedEof(_))), "{t} {m}");
        }

        // One tensor that claims four billion dimensions.
        let mut b = header(1, 0);
        b.extend(1u64.to_le_bytes());
        b.push(b't');
        b.extend(u32::MAX.to_le_bytes());
        b.extend([0; 64]);
        let err = GgufFile::from_bytes(b);
        assert!(matches!(err, Err(GgufError::InvalidTensorShape { .. })));

        // An array of arrays of arrays..., deep enough to overflow the stack if followed.
        let mut b = header(0, 1);
        b.extend(1u64.to_le_bytes());
        b.push(b'k');
        b.extend(9u32.to_le_bytes());
        for _ in 0..200_000 {
            b.extend(9u32.to_le_bytes());
            b.extend(1u64.to_le_bytes());
        }
        let err = GgufFile::from_bytes(b);
        assert!(matches!(err, Err(GgufError::NestingTooDeep(_))));
    }

    #[test]
    fn invalid_tensor_shapes_are_errors() -> Result<(), GgufError> {
        // 64 elements are two whole Q8_0 blocks, but a row of 16 would split a block.
        for (dims, ty, size) in [
            (vec![16, 4], GgmlType::Q8_0, 68),
            (vec![4, 0], GgmlType::F32, 0),
        ] {
            let mut w = GgufWriter::default();
            w.add_tensor("t", dims, ty, vec![0; size]);
            let err = GgufFile::from_bytes(w.to_bytes()?);
            assert!(matches!(err, Err(GgufError::InvalidTensorShape { .. })));
        }
        Ok(())
    }

    fn rope_scale(
        arch: &str,
        meta: &[(&str, MetadataValue)],
        tensor: Option<&str>,
    ) -> Result<f32, GgufError> {
        let cfg = SyntheticModelConfig::tiny(GgmlType::F32);
        let src = GgufFile::from_bytes(build_synthetic_llama_gguf(&cfg)?)?;
        let mut w = GgufWriter::default();
        for (k, v) in src.metadata() {
            w.add_metadata(k.replace("llama.", &format!("{arch}.")), v.clone());
        }
        w.add_metadata("general.architecture", MetadataValue::String(arch.into()));
        for (k, v) in meta {
            w.add_metadata(format!("{arch}.rope.{k}"), v.clone());
        }
        if let Some(name) = tensor {
            w.add_tensor(name, vec![1], GgmlType::F32, vec![0; 4]);
        }
        Ok(ModelConfig::from_gguf(&GgufFile::from_bytes(w.to_bytes()?)?)?.rope_freq_scale)
    }

    #[test]
    fn linear_rope_scaling_is_read_like_llama_cpp() -> Result<(), GgufError> {
        let ty = |s: &str| ("scaling.type", MetadataValue::String(s.into()));
        let f = |v| ("scaling.factor", MetadataValue::Float32(v));
        let old = ("scale_linear", MetadataValue::Float32(4.0));
        let ctx = (
            "scaling.original_context_length",
            MetadataValue::Uint32(8192),
        );
        assert_eq!(rope_scale("llama", &[], None)?, 1.0);
        assert_eq!(
            rope_scale("qwen2", &[ty("linear"), f(2.0), ctx], None)?,
            0.5
        );
        assert_eq!(rope_scale("llama", &[f(2.0), old.clone()], None)?, 0.5);
        assert_eq!(rope_scale("llama", &[old], None)?, 0.25);
        assert_eq!(rope_scale("llama", &[f(0.0)], None)?, 1.0);
        assert_eq!(rope_scale("llama", &[ty("none"), f(2.0)], None)?, 1.0);
        assert_eq!(rope_scale("llama", &[], Some("rope_freqs.weight"))?, 1.0);
        Ok(())
    }

    #[test]
    fn unsupported_rope_scaling_is_an_error() {
        let ty = |s: &str| ("scaling.type", MetadataValue::String(s.into()));
        let f = |v| ("scaling.factor", MetadataValue::Float32(v));
        let attn = ("scaling.attn_factor", MetadataValue::Float32(1.2));
        for (arch, meta, tensor, named) in [
            ("qwen2", vec![ty("yarn"), f(4.0)], None, "yarn"),
            ("llama", vec![ty("longrope")], None, "longrope"),
            ("llama", vec![attn], None, "llama.rope.scaling.attn_factor"),
            (
                "llama",
                vec![],
                Some("rope_factors_long.weight"),
                "rope_factors_long",
            ),
            ("qwen2", vec![], Some("rope_freqs.weight"), "rope_freqs"),
        ] {
            let err = rope_scale(arch, &meta, tensor);
            assert!(
                matches!(&err, Err(GgufError::UnsupportedRopeScaling(m)) if m.contains(named)),
                "{named}: {err:?}"
            );
        }
        for bad in [
            f(-2.0),
            f(f32::NAN),
            ("scaling.type", MetadataValue::Uint32(1)),
        ] {
            let err = rope_scale("llama", &[bad], None);
            assert!(
                matches!(err, Err(GgufError::InvalidMetadata { .. })),
                "{err:?}"
            );
        }
    }

    #[test]
    fn unknown_architecture_is_an_error() -> Result<(), GgufError> {
        let mut w = GgufWriter::default();
        w.add_metadata(
            "general.architecture",
            MetadataValue::String("gemma3".into()),
        );
        let err = ModelConfig::from_gguf(&GgufFile::from_bytes(w.to_bytes()?)?);
        assert!(matches!(err, Err(GgufError::UnsupportedArchitecture(a)) if a == "gemma3"));
        Ok(())
    }
}
