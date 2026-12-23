//! Token ids from Hugging Face `tokenizers` and `sentencepiece` for small vocabularies trained
//! with them; see `about` in `data/tokenizer_vectors.json`.

use std::error::Error;
use std::time::{Duration, Instant};

use ferrite_gguf::{GgufError, GgufFile, GgufWriter, MetadataValue, Tokenizer};
use serde_json::Value;

fn vectors() -> Result<Value, Box<dyn Error>> {
    Ok(serde_json::from_str(include_str!(
        "data/tokenizer_vectors.json"
    ))?)
}

fn string(s: &str) -> MetadataValue {
    MetadataValue::String(s.to_string())
}

fn strings(v: &Value) -> MetadataValue {
    let items = v.as_array().into_iter().flatten().filter_map(Value::as_str);
    MetadataValue::Array(items.map(string).collect())
}

fn tokenizer(meta: Vec<(&str, MetadataValue)>) -> Result<Tokenizer, Box<dyn Error>> {
    let mut w = GgufWriter::default();
    for (k, v) in meta {
        w.add_metadata(format!("tokenizer.ggml.{k}"), v);
    }
    Ok(Tokenizer::from_gguf(&GgufFile::from_bytes(w.to_bytes()?)?)?)
}

fn sentencepiece(
    model: &Value,
    extra: Vec<(&str, MetadataValue)>,
) -> Result<Tokenizer, Box<dyn Error>> {
    let numbers = |key: &str| model[key].as_array().into_iter().flatten();
    let scores = numbers("scores").filter_map(Value::as_f64);
    let types = numbers("types").filter_map(Value::as_i64);
    let mut meta = vec![
        ("model", string("llama")),
        ("tokens", strings(&model["tokens"])),
        (
            "scores",
            MetadataValue::Array(scores.map(|s| MetadataValue::Float32(s as f32)).collect()),
        ),
        (
            "token_type",
            MetadataValue::Array(types.map(|t| MetadataValue::Int32(t as i32)).collect()),
        ),
    ];
    meta.extend(extra);
    tokenizer(meta)
}

fn check(tok: &Tokenizer, data: &Value, model: &Value) -> Result<(), Box<dyn Error>> {
    let inputs: Vec<String> = serde_json::from_value(data["inputs"].clone())?;
    let ids: Vec<Vec<u32>> = serde_json::from_value(model["ids"].clone())?;
    assert_eq!(inputs.len(), ids.len());
    for (text, ids) in inputs.iter().zip(ids) {
        assert_eq!(tok.encode(text, false), ids, "{text:?}");
        assert_eq!(tok.decode(&ids), *text);
    }
    Ok(())
}

#[test]
fn gpt2_vocabularies_match_hugging_face() -> Result<(), Box<dyn Error>> {
    let data = vectors()?;
    for pre in ["llama-bpe", "qwen2"] {
        let model = &data["bpe"][pre];
        let tok = tokenizer(vec![
            ("model", string("gpt2")),
            ("pre", string(pre)),
            ("tokens", strings(&model["tokens"])),
            ("merges", strings(&model["merges"])),
        ])?;
        check(&tok, &data, model)?;
    }
    Ok(())
}

#[test]
fn sentencepiece_vocabularies_match_sentencepiece() -> Result<(), Box<dyn Error>> {
    let data = vectors()?;
    let model = &data["spm"]["prefix"];
    check(&sentencepiece(model, vec![])?, &data, model)?;
    let model = &data["spm"]["no_prefix"];
    let off = ("add_space_prefix", MetadataValue::Bool(false));
    check(&sentencepiece(model, vec![off])?, &data, model)
}

#[test]
fn space_prefix_follows_special_tokens() -> Result<(), Box<dyn Error>> {
    let data = vectors()?;
    let model = &data["spm"]["prefix"];
    let text = |tok: &Tokenizer, s: &str| {
        let pieces = tok.encode(s, true).into_iter().map(|id| match id {
            1 => "|".to_string(),
            _ => tok.decode_token(id),
        });
        pieces.collect::<String>()
    };
    // The first `|` is the BOS that `encode` adds, the others are written in the text.
    let each = sentencepiece(model, vec![])?;
    assert_eq!(text(&each, "a<s>b<s> c"), "| a| b|  c");
    let scheme = |s| ("metaspace_prepend_scheme", string(s));
    let first = sentencepiece(model, vec![scheme("first")])?;
    assert_eq!(text(&first, "a<s>b"), "| a|b");
    assert_eq!(text(&first, " a"), "| a");
    assert!(sentencepiece(model, vec![scheme("last")]).is_err());
    Ok(())
}

#[test]
fn long_prompts_do_not_take_quadratic_time() -> Result<(), Box<dyn Error>> {
    let data = vectors()?;
    let spm = sentencepiece(&data["spm"]["prefix"], vec![])?;
    let model = &data["bpe"]["llama-bpe"];
    let bpe = tokenizer(vec![
        ("model", string("gpt2")),
        ("pre", string("llama-bpe")),
        ("tokens", strings(&model["tokens"])),
        ("merges", strings(&model["merges"])),
    ])?;
    // One word for both kinds. The old pair search needs over 10^10 steps for each.
    let text = "hello".repeat(40_000);
    let start = Instant::now();
    for tok in [spm, bpe] {
        let ids = tok.encode(&text, false);
        assert!(ids.len() < text.len());
        assert_eq!(tok.decode(&ids), text);
    }
    assert!(
        start.elapsed() < Duration::from_secs(20),
        "{:?}",
        start.elapsed()
    );
    Ok(())
}

#[test]
fn unknown_pre_tokenizers_are_refused() -> Result<(), Box<dyn Error>> {
    let load = |model: &str| {
        tokenizer(vec![
            ("model", string(model)),
            ("pre", string("no-such-split")),
            ("tokens", strings(&serde_json::json!(["a", "b", "c"]))),
        ])
    };
    let Err(err) = load("gpt2") else {
        return Err("the unknown split was accepted".into());
    };
    assert!(matches!(
        err.downcast_ref(),
        Some(GgufError::UnsupportedPreTokenizer(name)) if name == "no-such-split"
    ));
    // SentencePiece vocabularies have no such split.
    load("llama")?;
    Ok(())
}
