#![forbid(unsafe_code)]

pub mod fsm;
pub mod mask;
pub mod schema;

pub use fsm::JsonFsm;
pub use mask::GrammarMasker;
pub use schema::{JsonConstraint, SchemaError, SchemaNode};

#[cfg(test)]
mod tests {
    use super::*;
    use ferrite_gguf::{
        GgmlType, GgufFile, SyntheticModelConfig, Tokenizer, build_synthetic_llama_gguf,
    };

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
                rng = rng
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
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
    fn constrained_any_json_and_object_are_always_valid() -> Result<(), Box<dyn std::error::Error>>
    {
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
                    rng = rng
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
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
        assert!(
            completed >= 15,
            "expected >=15 completed valid JSON objects, got {completed}/25"
        );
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
        let constraint = JsonConstraint::JsonSchema(SchemaNode::from_json_schema(&schema_json)?);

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
        assert!(
            valid_count >= 15,
            "expected high completion rate, got {valid_count}/25"
        );
        Ok(())
    }

    fn schema_fsm(schema: serde_json::Value) -> Result<JsonFsm, SchemaError> {
        let node = SchemaNode::from_json_schema(&schema)?;
        Ok(JsonFsm::new(&JsonConstraint::JsonSchema(node)))
    }

    /// True if `text` is a complete document for the schema.
    fn accepts(schema: serde_json::Value, text: &str) -> Result<bool, SchemaError> {
        let mut fsm = schema_fsm(schema)?;
        Ok(fsm.advance_bytes(text.as_bytes()) && fsm.is_complete())
    }

    #[test]
    fn unsupported_schemas_are_errors() {
        use serde_json::json;
        for (schema, path, named) in [
            (json!({ "$ref": "#/$defs/a" }), "#", "$ref"),
            (json!({ "anyOf": [{ "type": "string" }] }), "#", "anyOf"),
            (json!({ "type": "integer", "minimum": 1 }), "#", "minimum"),
            (
                json!({ "properties": { "a": { "type": "string", "pattern": "x" } } }),
                "#/properties/a",
                "pattern",
            ),
            (
                json!({ "type": "array", "items": { "const": 1 } }),
                "#/items",
                "const",
            ),
            (json!({ "type": ["string", "null"] }), "#", "type"),
            (json!({ "type": "text" }), "#", "text"),
            (json!({ "enum": ["a", 1] }), "#", "enum"),
            (json!({ "enum": [] }), "#", "enum"),
            (json!({ "enum": ["\u{1}"] }), "#", "control"),
            (json!({ "type": "integer", "enum": ["a"] }), "#", "enum"),
            (
                json!({ "type": "object", "additionalProperties": { "type": "null" } }),
                "#",
                "additional",
            ),
            (
                json!({ "required": ["a"], "additionalProperties": false }),
                "#",
                "'a'",
            ),
            (json!(false), "#", "schema object"),
        ] {
            let err = SchemaNode::from_json_schema(&schema);
            assert!(
                matches!(&err, Err(e) if e.path == path && e.reason.contains(named)),
                "{schema}: {err:?}"
            );
        }
    }

    #[test]
    fn annotations_are_accepted() -> Result<(), SchemaError> {
        let schema = serde_json::json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": "x", "$comment": "c", "title": "T", "description": "d",
            "type": "object",
            "properties": {
                // Property names are not keywords.
                "minimum": { "type": "integer", "description": "d", "default": 1, "examples": [2] },
                "title": { "type": "string", "deprecated": true, "readOnly": true }
            },
            "required": ["minimum"]
        });
        assert!(accepts(schema.clone(), "{\"minimum\":1,\"title\":\"x\"}")?);
        assert!(!accepts(schema, "{\"minimum\":\"1\"}")?);
        // Without `type`, the other keywords still apply.
        let untyped = serde_json::json!({ "properties": { "a": { "type": "null" } } });
        assert!(accepts(untyped.clone(), "{\"a\":null}")? && !accepts(untyped, "{\"a\":1}")?);
        // A required key that is not declared must stay reachable.
        let open = serde_json::json!({ "properties": { "a": {} }, "required": ["b"] });
        assert!(accepts(open, "{\"b\":1}")?);
        Ok(())
    }

    #[test]
    fn non_ascii_strings_are_allowed_and_must_be_valid_utf8() -> Result<(), SchemaError> {
        let text = "{\"cl\u{e9}\":\"\u{65e5}\u{672c} \u{1F642}\"}";
        let mut fsm = JsonFsm::new(&JsonConstraint::JsonObject);
        for b in text.as_bytes() {
            // One byte at a time, as byte tokens would produce it.
            assert!(fsm.advance_bytes(&[*b]));
        }
        assert!(fsm.is_complete());

        let mut open = JsonFsm::new(&JsonConstraint::AnyJson);
        assert!(open.advance_bytes(b"\"\xE6\x97"));
        for bad in [&b"\""[..], b"\\", b"a", b"\xE6", b"\xFF"] {
            assert!(!open.can_accept_bytes(bad), "{bad:?}");
        }
        assert!(open.can_accept_bytes(b"\xA5\""));
        for bad in [
            &b"\"\x80"[..],
            b"\"\xC0\xAF",
            b"\"\xED\xA0\x80",
            b"\"\xFF",
            b"\xC3\xA9",
        ] {
            assert!(
                !JsonFsm::new(&JsonConstraint::AnyJson).can_accept_bytes(bad),
                "{bad:?}"
            );
        }

        let schema = serde_json::json!({
            "properties": { "\u{e9}t\u{e9}": { "enum": ["\u{fc}ber", "a\"\\\n"] } },
            "required": ["\u{e9}t\u{e9}"], "additionalProperties": false
        });
        for (value, ok) in [
            ("\u{fc}ber", true),
            ("\u{f6}", false),
            ("a\\\"\\\\\\n", true),
            ("a\\n", false),
        ] {
            let doc = format!("{{\"\u{e9}t\u{e9}\":\"{value}\"}}");
            assert_eq!(accepts(schema.clone(), &doc)?, ok, "{doc}");
        }
        assert!(!schema_fsm(schema)?.can_accept_bytes("{\"\u{e8}".as_bytes()));
        Ok(())
    }

    #[test]
    fn escaped_keys_are_the_keys_they_spell() -> Result<(), SchemaError> {
        let schema = serde_json::json!({
            "properties": { "a/b": { "type": "integer" } }, "additionalProperties": true
        });
        assert!(accepts(schema.clone(), "{\"a\\/b\":1}")?);
        assert!(!accepts(schema.clone(), "{\"a\\/b\":\"x\"}")?);
        assert!(!accepts(schema, "{\"a/b\":1,\"a\\/b\":2}")?);
        Ok(())
    }

    fn tokenizer_of(vocab: &[&str]) -> Result<Tokenizer, Box<dyn std::error::Error>> {
        use ferrite_gguf::{GgufWriter, MetadataValue};
        let mut w = GgufWriter::default();
        w.add_metadata(
            "tokenizer.ggml.tokens",
            MetadataValue::Array(
                vocab
                    .iter()
                    .map(|t| MetadataValue::String((*t).into()))
                    .collect(),
            ),
        );
        Ok(Tokenizer::from_gguf(&GgufFile::from_bytes(w.to_bytes()?)?)?)
    }

    /// The tokens that `masker` leaves, with token 2 as EOS.
    fn allowed(masker: &mut GrammarMasker, fsm: &JsonFsm, vocab_size: usize) -> Vec<u32> {
        let mut logits = vec![0.0f32; vocab_size];
        masker.apply_mask(fsm, 2, &mut logits);
        (0..)
            .zip(&logits)
            .filter(|(_, l)| l.is_finite())
            .map(|(i, _)| i)
            .collect()
    }

    #[test]
    fn masker_allows_a_character_split_over_two_tokens() -> Result<(), Box<dyn std::error::Error>> {
        let vocab = ["<unk>", "<s>", "</s>", "\"", "a", "<0xC3>", "<0xA9>"];
        let tok = tokenizer_of(&vocab)?;
        let mut masker = GrammarMasker::from_tokenizer(&tok);
        let mut fsm = JsonFsm::new(&JsonConstraint::AnyJson);
        for (next, expected) in [
            (3, vec![3]),
            (5, vec![0, 3, 4, 5]),
            (6, vec![6]),
            (3, vec![0, 3, 4, 5]),
        ] {
            assert_eq!(allowed(&mut masker, &fsm, vocab.len()), expected);
            assert!(fsm.advance_bytes(masker.token_bytes(next)));
        }
        assert!(fsm.is_complete());
        Ok(())
    }

    #[test]
    fn numbers_at_the_root_may_end_but_need_not() -> Result<(), Box<dyn std::error::Error>> {
        let vocab = ["<unk>", "<s>", "</s>", "1", ".", "-"];
        let mut masker = GrammarMasker::from_tokenizer(&tokenizer_of(&vocab)?);
        for (schema, steps) in [
            (
                serde_json::json!({ "type": "integer" }),
                &[(5, vec![3, 5]), (3, vec![3]), (3, vec![2, 3])][..],
            ),
            (
                serde_json::json!({}),
                &[
                    (3, vec![3, 5]),
                    (4, vec![2, 3, 4]),
                    (3, vec![3]),
                    (3, vec![2, 3]),
                ],
            ),
        ] {
            let mut fsm = schema_fsm(schema)?;
            for (next, expected) in steps {
                assert_eq!(&allowed(&mut masker, &fsm, vocab.len()), expected);
                assert!(fsm.advance_bytes(masker.token_bytes(*next)));
                assert!(!fsm.is_complete());
            }
            assert!(fsm.can_end());
        }
        // Inside a container only the container can end the document.
        let mut open = JsonFsm::new(&JsonConstraint::AnyJson);
        assert!(open.advance_bytes(b"[1") && !open.can_end());
        assert!(open.advance_bytes(b"]") && open.can_end() && open.is_complete());
        Ok(())
    }

    /// Checks the syntax only: `Value` would also refuse numbers that do not fit `f64`.
    fn is_json(text: &str) -> bool {
        serde_json::from_str::<serde::de::IgnoredAny>(text).is_ok()
    }

    fn next_random(rng: &mut u64) -> usize {
        *rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*rng >> 33) as usize
    }

    #[test]
    fn numbers_are_accepted_exactly_when_serde_json_does() -> Result<(), SchemaError> {
        let mut rng = 1;
        let (mut valid, mut invalid) = (0, 0);
        for _ in 0..60_000 {
            let number: String = (0..=next_random(&mut rng) % 8)
                .map(|_| char::from(b"0123.eE+-"[next_random(&mut rng) % 9]))
                .collect();
            for (before, after) in [("", ""), ("[", "]"), ("{\"a\":[1,", "],\"b\":0}")] {
                let text = format!("{before}{number}{after}");
                let mut fsm = JsonFsm::new(&JsonConstraint::AnyJson);
                let accepted = fsm.advance_bytes(text.as_bytes()) && fsm.can_end();
                assert_eq!(accepted, is_json(&text), "{text}");
                *if accepted { &mut valid } else { &mut invalid } += 1;
            }
            let mut fsm = schema_fsm(serde_json::json!({ "type": "integer" }))?;
            assert_eq!(
                fsm.advance_bytes(number.as_bytes()) && fsm.can_end(),
                is_json(&number) && !number.contains(['.', 'e', 'E']),
                "{number}"
            );
        }
        assert!(valid > 10_000 && invalid > 10_000, "{valid} {invalid}");
        Ok(())
    }

    /// Tokens that cross several levels of a document, with and without characters that matter.
    #[rustfmt::skip]
    const WALK_VOCAB: &[&str] = &[
        "<unk>", "<s>", "</s>", "{", "}", "[", "]", ",", ":", "\"", "\\", "a", "b", "n", "ab", "u",
        "/", "0", "1", "-", ".", "e", "+", "true", "false", "null", "{\"", "\":", "\",\"", "\":\"",
        "\"}", "}}", "]}", "}]", "\"a\":", "\"b\":1", "a\":1,\"", "b\":1,\"a", "\":1,\"a\":", "\":1,\"ab",
        ",\"a\"", "\\n", "\\\"", "ab\"", "a\"}", "1}", "1]", "1,", ",1", "e1", ".1", "-1", "<0xC3>",
        "<0xA9>", "<0xE2>", "<0x82>", "<0xAC>", "<0xF0>", "<0x9F>", "<0xED>", "<0xA0>", "\u{e9}",
        "\u{20ac}\"", "[[", "[\"", "\"]", "\",", "{}", "[]", "\"\"",
    ];

    fn walk_schemas() -> Vec<serde_json::Value> {
        use serde_json::json;
        let closed = json!({
            "properties": {
                "a": { "type": "integer" }, "ab": { "type": "string" }, "b": {},
                "a\"b": { "enum": ["a", "ab", "a\nb", "\u{e9}", "\u{20ac}"] }
            },
            "required": ["ab"], "additionalProperties": false
        });
        vec![
            json!({}),
            json!({ "type": "object" }),
            json!({ "type": "number" }),
            json!({ "type": "string" }),
            json!({ "enum": ["a", "ab", "b\\", "\u{e9}\u{20ac}", "\u{e9}a", ""] }),
            json!({ "enum": ["a", "ab"] }),
            json!({ "type": "array", "items": closed.clone() }),
            closed.clone(),
            json!({
                "properties": { "a": closed, "b": { "items": { "type": "string" } } },
                "required": ["a", "u"]
            }),
            json!({ "properties": { "a": { "type": "null" } }, "additionalProperties": true }),
        ]
    }

    /// Masks from the cache must be those of a state computed anew, whatever led to the state.
    #[test]
    fn cached_masks_equal_fresh_ones() -> Result<(), Box<dyn std::error::Error>> {
        let tok = tokenizer_of(WALK_VOCAB)?;
        let mut shared = GrammarMasker::from_tokenizer(&tok);
        let mut evicting = GrammarMasker::from_tokenizer(&tok);
        evicting.max_cache_bytes = 20_000;
        let mut rng = 3;
        let (mut states, mut documents) = (0, 0);
        for round in 0..80 {
            for schema in walk_schemas() {
                let mut fsm = schema_fsm(schema.clone())?;
                let mut text = Vec::new();
                for _ in 0..30 {
                    // Neither the cache nor the state is shared.
                    let mut fresh_fsm = schema_fsm(schema.clone())?;
                    assert!(fresh_fsm.advance_bytes(&text));
                    let fresh: Vec<u32> = (0..WALK_VOCAB.len() as u32)
                        .filter(|&id| {
                            let bytes = shared.token_bytes(id);
                            if id == 2 {
                                fresh_fsm.can_end()
                            } else {
                                !bytes.is_empty() && fresh_fsm.can_accept_bytes(bytes)
                            }
                        })
                        .collect();
                    for masker in [&mut shared, &mut evicting] {
                        assert_eq!(
                            allowed(masker, &fsm, WALK_VOCAB.len()),
                            fresh,
                            "round {round} {schema} after {:?}",
                            String::from_utf8_lossy(&text)
                        );
                        let (_, bytes) = masker.cache_usage();
                        assert!(bytes <= masker.max_cache_bytes);
                    }
                    states += 1;
                    if fsm.can_end() {
                        documents += 1;
                        assert!(is_json(std::str::from_utf8(&text)?));
                    }
                    // Mostly tokens that do not end the walk.
                    let choices: Vec<u32> = fresh.into_iter().filter(|&id| id != 2).collect();
                    if choices.is_empty() {
                        break;
                    }
                    let next = choices[next_random(&mut rng) % choices.len()];
                    assert!(fsm.advance_bytes(shared.token_bytes(next)));
                    text.extend_from_slice(shared.token_bytes(next));
                }
            }
        }
        let (masks, _) = shared.cache_usage();
        assert!(
            states > 8000 && documents > 500 && masks < states * 3 / 4,
            "{states} states, {documents} documents, {masks} masks"
        );
        Ok(())
    }

    #[test]
    fn mask_cache_is_bounded_and_ignores_free_text() -> Result<(), Box<dyn std::error::Error>> {
        let vocab = ["<unk>", "<s>", "</s>", "\"", "a", "b", "<0xC3>", "<0xA9>"];
        let mut masker = GrammarMasker::from_tokenizer(&tokenizer_of(&vocab)?);
        let mut fsm = JsonFsm::new(&JsonConstraint::JsonObject);
        assert!(fsm.advance_bytes(b"{\"k\":\""));
        for i in 0..300 {
            allowed(&mut masker, &fsm, vocab.len());
            let text = if i % 3 == 0 { "\u{e9}" } else { "ab" };
            assert!(fsm.advance_bytes(text.as_bytes()));
        }
        assert_eq!(masker.cache_usage().0, 1);

        // Every new key is another state, because it may not be repeated.
        masker.max_cache_bytes = 50_000;
        let mut largest = 0;
        for i in 0..300 {
            let mut fsm = JsonFsm::new(&JsonConstraint::JsonObject);
            assert!(fsm.advance_bytes(format!("{{\"key {i}\":").as_bytes()));
            allowed(&mut masker, &fsm, vocab.len());
            let (masks, bytes) = masker.cache_usage();
            assert!(bytes <= 50_000);
            largest = largest.max(masks);
        }
        assert!((20..300).contains(&largest), "{largest}");
        Ok(())
    }

    #[test]
    fn schemas_over_the_limits_are_errors() {
        use serde_json::json;
        let properties = |n: usize| {
            let props: serde_json::Map<_, _> = (0..n)
                .map(|i| (format!("k{i}"), json!({ "type": "null" })))
                .collect();
            json!({ "type": "object", "properties": props })
        };
        let nested = |levels: usize| {
            (0..levels).fold(json!({}), |s, _| json!({ "type": "array", "items": s }))
        };
        let error = |schema: serde_json::Value| {
            SchemaNode::from_json_schema(&schema)
                .err()
                .map(|e| e.to_string())
                .unwrap_or_default()
        };
        // More than OpenAI accepts.
        assert_eq!(error(properties(5000)), "");
        assert_eq!(error(nested(64)), "");
        assert!(error(properties(20_000)).contains("20000 subschemas"));
        assert!(error(nested(65)).contains("64 levels"));
        let values: Vec<String> = (0..20_000).map(|i| i.to_string()).collect();
        assert!(error(json!({ "enum": values })).contains("too large"));
        assert!(error(json!({ "required": values })).contains("too large"));
        let long = "x".repeat(300_000);
        assert!(error(json!({ "enum": [long] })).contains("262144 bytes"));
        assert!(error(json!({ "properties": { long: {} } })).contains("262144 bytes"));
    }

    /// Finding a mask takes about as long for a large schema as for a small one.
    #[test]
    fn large_schemas_do_not_slow_masks_down() -> Result<(), Box<dyn std::error::Error>> {
        let tok = make_tokenizer()?;
        let time_with = |n: usize| -> Result<_, SchemaError> {
            let props: serde_json::Map<_, _> = (0..n)
                .map(|i| (format!("k{i}"), serde_json::json!({ "type": "null" })))
                .collect();
            let mut fsm = schema_fsm(serde_json::json!({ "properties": props }))?;
            assert!(fsm.advance_bytes(b"{\"k1\":null,\"k"));
            let mut logits = vec![0.0; tok.vocab_size()];
            let mut best = std::time::Duration::MAX;
            for _ in 0..10 {
                let mut masker = GrammarMasker::from_tokenizer(&tok);
                let start = std::time::Instant::now();
                // Computed once, then found in the cache.
                for _ in 0..5 {
                    masker.apply_mask(&fsm, 2, &mut logits);
                }
                best = best.min(start.elapsed());
            }
            Ok(best)
        };
        let (small, large) = (time_with(5)?, time_with(5000)?);
        assert!(large < small * 20, "{small:?} and {large:?}");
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
