#![forbid(unsafe_code)]

pub mod fsm;
pub mod mask;
pub mod schema;

pub use fsm::JsonFsm;
pub use mask::GrammarMasker;
pub use schema::{JsonConstraint, SchemaNode};

#[cfg(test)]
mod tests {
    use super::*;
    use ferrite_gguf::{GgmlType, GgufFile, SyntheticModelConfig, Tokenizer, build_synthetic_llama_gguf};

    fn make_tokenizer() -> Result<Tokenizer, Box<dyn std::error::Error>> {
        let bytes = build_synthetic_llama_gguf(&SyntheticModelConfig::tiny(GgmlType::Q8_0))?;
        let gguf = GgufFile::from_bytes(bytes)?;
        Ok(Tokenizer::from_gguf(&gguf)?)
    }

    fn run_constrained_gen(
        tok: &Tokenizer,
        masker: &mut GrammarMasker,
        constraint: &JsonConstraint,
        seed: u64,
        max_steps: usize,
    ) -> String {
        let mut fsm = JsonFsm::new(constraint);
        let mut rng = seed;
        let mut out_ids = Vec::new();
        let vocab_size = tok.vocab_size();
        let eos = tok.eos_token_id();

        for _ in 0..max_steps {
            let mut logits = vec![0.0f32; vocab_size];
            for l in &mut logits {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                *l = ((rng >> 40) as f32) / ((1u64 << 24) as f32);
            }
            masker.apply_mask(&fsm, eos, &mut logits);
            let best = logits
                .iter()
                .enumerate()
                .filter(|(_, v)| v.is_finite())
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map(|(i, _)| i as u32);
            let Some(tid) = best else {
                break;
            };
            if tid == eos {
                break;
            }
            let accepted = fsm.advance_bytes(masker.token_bytes(tid));
            assert!(accepted);
            out_ids.push(tid);
        }
        tok.decode(&out_ids)
    }

    #[test]
    fn constrained_any_json_and_object_are_always_valid() -> Result<(), Box<dyn std::error::Error>> {
        let tok = make_tokenizer()?;
        let mut masker = GrammarMasker::from_tokenizer(&tok);

        let mut completed = 0usize;
        for seed in 1..=25u64 {
            let mut fsm = JsonFsm::new(&JsonConstraint::JsonObject);
            let mut rng = seed;
            let mut out_ids = Vec::new();
            let vocab_size = tok.vocab_size();
            let eos = tok.eos_token_id();
            for _ in 0..128 {
                let mut logits = vec![0.0f32; vocab_size];
                for (i, l) in logits.iter_mut().enumerate() {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    *l = ((rng >> 40) as f32) / ((1u64 << 24) as f32);
                    // Mild structural bias so random walk terminates inside 128 tokens.
                    let tb = masker.token_bytes(i as u32);
                    if matches!(tb, b"\"" | b"}" | b":" | b",") || i as u32 == eos {
                        *l += 0.35;
                    }
                }
                masker.apply_mask(&fsm, eos, &mut logits);
                let Some(tid) = logits
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| v.is_finite())
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map(|(i, _)| i as u32)
                else {
                    break;
                };
                if tid == eos {
                    break;
                }
                assert!(fsm.advance_bytes(masker.token_bytes(tid)));
                out_ids.push(tid);
                if fsm.is_complete() {
                    break;
                }
            }
            let out = tok.decode(&out_ids);
            if fsm.is_complete() {
                let v: serde_json::Value = serde_json::from_str(&out)?;
                assert!(v.is_object(), "seed={seed} out={out:?}");
                completed += 1;
            }
        }
        assert!(completed >= 15, "expected >=15 completed valid JSON objects, got {completed}/25");
        Ok(())
    }

    #[test]
    fn constrained_json_schema_enforces_keys_and_types() -> Result<(), Box<dyn std::error::Error>> {
        let tok = make_tokenizer()?;
        let mut masker = GrammarMasker::from_tokenizer(&tok);

        let schema_json = serde_json::json!({
            "type": "object",
            "properties": {
                "status": { "type": "string", "enum": ["ok", "error"] },
                "count": { "type": "integer" }
            },
            "required": ["status", "count"],
            "additionalProperties": false
        });
        let constraint = JsonConstraint::JsonSchema(SchemaNode::from_json_schema(&schema_json));

        let mut valid_count = 0usize;
        for seed in 1..=25u64 {
            let out = run_constrained_gen(&tok, &mut masker, &constraint, seed, 128);
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&out) {
                let status = v.get("status").and_then(|x| x.as_str()).unwrap_or("");
                assert!(status == "ok" || status == "error", "bad status: {status}");
                let count_ok = v.get("count").map(|x| x.is_number()).unwrap_or(false)
                    && !out.contains('.')
                    && !out.contains('E');
                assert!(count_ok, "bad count: {out}");
                valid_count += 1;
            }
        }
        assert!(valid_count >= 15, "expected high completion rate, got {valid_count}/25");
        Ok(())
    }

    #[test]
    fn fsm_rejects_invalid_transitions() {
        let mut fsm = JsonFsm::new(&JsonConstraint::JsonObject);
        assert!(!fsm.can_accept_bytes(b"[1,2]"));
        assert!(!fsm.can_accept_bytes(b"{\"a\":1,}"));
        assert!(fsm.advance_bytes(b"{\"a\":1}"));
        assert!(fsm.is_complete());
        assert!(!fsm.can_accept_bytes(b"x"));

        let mut arr_fsm = JsonFsm::new(&JsonConstraint::AnyJson);
        assert!(!arr_fsm.can_accept_bytes(b"[1,]"));
        assert!(arr_fsm.advance_bytes(b"[1,2]"));
        assert!(arr_fsm.is_complete());
    }
}
