//! Dump final-step logits for a GGUF model as JSON for parity comparison against `llama.cpp`.
//!
//! Example:
//! ```text
//! cargo run --release -p ferrite-core --example dump_logits -- \
//!   --model path/to/model.gguf --prompt "Hello world" --backend scalar --top-k 10 --out out.json
//! ```

use std::error::Error;
use std::path::PathBuf;

use ferrite_core::{BatchToken, ComputeBackend, LlamaModel};
use ferrite_gguf::{GgufFile, RopeLayout, Tokenizer};
use ferrite_kv::{BlockTable, KvCacheConfig, KvDtype, PagedKvCache};
use serde_json::json;

struct CliArgs {
    model: PathBuf,
    prompt: Option<String>,
    tokens: Option<Vec<u32>>,
    backend: ComputeBackend,
    decode_steps: usize,
    top_k: usize,
    threads: usize,
    add_bos: bool,
    out: Option<PathBuf>,
}

fn usage() -> &'static str {
    "Usage: dump_logits --model <path.gguf> (--prompt <text> | --tokens <1,2,3>) \
     [--backend auto|scalar|avx2|wgpu|cubecl-wgpu|cubecl-cuda] \
     [--decode-steps N] [--top-k K] [--threads T] [--no-bos] [--out <path.json>]"
}

fn parse_backend(name: &str) -> Result<ComputeBackend, Box<dyn Error>> {
    match name.to_ascii_lowercase().as_str() {
        "auto" => Ok(ComputeBackend::Auto),
        "scalar" => Ok(ComputeBackend::Scalar),
        "avx2" => Ok(ComputeBackend::Avx2),
        #[cfg(feature = "wgpu-backend")]
        "wgpu" => Ok(ComputeBackend::Wgpu),
        #[cfg(not(feature = "wgpu-backend"))]
        "wgpu" => Err("backend 'wgpu' requires --features wgpu-backend".into()),
        #[cfg(feature = "cubecl-wgpu")]
        "cubecl-wgpu" => Ok(ComputeBackend::CubeclWgpu),
        #[cfg(not(feature = "cubecl-wgpu"))]
        "cubecl-wgpu" => Err("backend 'cubecl-wgpu' requires --features cubecl-wgpu".into()),
        #[cfg(feature = "cubecl-cuda")]
        "cubecl-cuda" => Ok(ComputeBackend::CubeclCuda),
        #[cfg(not(feature = "cubecl-cuda"))]
        "cubecl-cuda" => Err("backend 'cubecl-cuda' requires --features cubecl-cuda".into()),
        other => Err(format!("unknown backend '{other}'.\n{}", usage()).into()),
    }
}

fn parse_tokens(raw: &str) -> Result<Vec<u32>, Box<dyn Error>> {
    let mut tokens = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let id = trimmed
            .parse::<u32>()
            .map_err(|e| format!("invalid token id '{trimmed}': {e}"))?;
        tokens.push(id);
    }
    if tokens.is_empty() {
        return Err("at least one token id is required for --tokens".into());
    }
    Ok(tokens)
}

fn next_value(args: &[String], idx: &mut usize, flag: &str) -> Result<String, Box<dyn Error>> {
    *idx += 1;
    args.get(*idx)
        .cloned()
        .ok_or_else(|| format!("missing value for {flag}.\n{}", usage()).into())
}

fn parse_args() -> Result<CliArgs, Box<dyn Error>> {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    if raw.is_empty() || raw.iter().any(|a| a == "--help" || a == "-h") {
        return Err(usage().into());
    }

    let mut model: Option<PathBuf> = None;
    let mut prompt: Option<String> = None;
    let mut tokens: Option<Vec<u32>> = None;
    let mut backend = ComputeBackend::Auto;
    let mut decode_steps = 0usize;
    let mut top_k = 10usize;
    let mut threads = 1usize;
    let mut add_bos = true;
    let mut out: Option<PathBuf> = None;

    let mut i = 0usize;
    while i < raw.len() {
        match raw[i].as_str() {
            "--model" => model = Some(PathBuf::from(next_value(&raw, &mut i, "--model")?)),
            "--prompt" => prompt = Some(next_value(&raw, &mut i, "--prompt")?),
            "--tokens" => tokens = Some(parse_tokens(&next_value(&raw, &mut i, "--tokens")?)?),
            "--backend" => backend = parse_backend(&next_value(&raw, &mut i, "--backend")?)?,
            "--decode-steps" => {
                let v = next_value(&raw, &mut i, "--decode-steps")?;
                decode_steps = v.parse::<usize>()?;
            }
            "--top-k" => {
                let v = next_value(&raw, &mut i, "--top-k")?;
                top_k = v.parse::<usize>()?;
            }
            "--threads" => {
                let v = next_value(&raw, &mut i, "--threads")?;
                threads = v.parse::<usize>()?.max(1);
            }
            "--no-bos" => add_bos = false,
            "--out" => out = Some(PathBuf::from(next_value(&raw, &mut i, "--out")?)),
            other => return Err(format!("unknown argument '{other}'.\n{}", usage()).into()),
        }
        i += 1;
    }

    let model = model.ok_or_else(|| format!("missing --model.\n{}", usage()))?;
    if prompt.is_none() && tokens.is_none() {
        return Err(format!("provide --prompt or --tokens.\n{}", usage()).into());
    }
    if prompt.is_some() && tokens.is_some() {
        return Err("provide only one of --prompt or --tokens".into());
    }

    Ok(CliArgs {
        model,
        prompt,
        tokens,
        backend,
        decode_steps,
        top_k,
        threads,
        add_bos,
        out,
    })
}

fn argmax(logits: &[f32]) -> Result<u32, Box<dyn Error>> {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    Ok(u32::try_from(best_idx)?)
}

fn top_k_entries(logits: &[f32], k: usize, tokenizer: Option<&Tokenizer>) -> Vec<serde_json::Value> {
    let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
    indexed.truncate(k.min(indexed.len()));
    indexed
        .into_iter()
        .map(|(id, logit)| {
            let text = tokenizer
                .and_then(|t| u32::try_from(id).ok().map(|tid| t.decode_token(tid)))
                .unwrap_or_default();
            json!({
                "token_id": id,
                "logit": logit,
                "text": text,
            })
        })
        .collect()
}

fn rope_layout_name(layout: RopeLayout) -> &'static str {
    match layout {
        RopeLayout::Interleaved => "interleaved",
        RopeLayout::HalfSplit => "half_split",
    }
}

fn run_inference(
    model: &LlamaModel,
    prompt_tokens: &[u32],
    decode_steps: usize,
) -> Result<(Vec<u32>, Vec<f32>), Box<dyn Error>> {
    let mc = model.config();
    let total_tokens = prompt_tokens.len().saturating_add(decode_steps);
    let block_size = 16usize;
    let num_blocks = total_tokens.div_ceil(block_size).max(1) + 2;
    let mut kv = PagedKvCache::new(KvCacheConfig {
        n_layers: mc.n_layers,
        n_kv_heads: mc.n_kv_heads,
        head_dim: mc.head_dim,
        block_size,
        num_blocks,
        dtype: KvDtype::F32,
        enable_prefix_cache: false,
    });
    let mut table = BlockTable::new();
    kv.ensure_capacity(&mut table, total_tokens)?;

    let prefill = model.forward_sequence(prompt_tokens, 0, &mut table, &mut kv)?;
    let mut last_logits = prefill
        .into_iter()
        .last()
        .ok_or("prefill produced no logits")?;

    let mut generated = Vec::with_capacity(decode_steps);
    for pos in (prompt_tokens.len()..).take(decode_steps) {
        let next_tok = argmax(&last_logits)?;
        generated.push(next_tok);
        let mut batch = [BatchToken {
            token_id: next_tok,
            pos,
            block_table: &mut table,
            compute_logits: true,
        }];
        last_logits = model
            .forward_batch(&mut batch, &mut kv)?
            .into_iter()
            .next()
            .flatten()
            .ok_or("decode step produced no logits")?;
    }

    Ok((generated, last_logits))
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = parse_args()?;
    let gguf = GgufFile::open(&args.model)?;
    let tokenizer = Tokenizer::from_gguf(&gguf).ok();

    let prompt_tokens = match (&args.prompt, &args.tokens) {
        (Some(prompt), None) => {
            let tok = tokenizer
                .as_ref()
                .ok_or("model GGUF has no usable tokenizer; pass --tokens instead")?;
            let ids = tok.encode(prompt, args.add_bos);
            if ids.is_empty() {
                return Err("prompt encoded to zero tokens".into());
            }
            ids
        }
        (None, Some(tokens)) => tokens.clone(),
        _ => return Err("provide exactly one of --prompt or --tokens".into()),
    };

    let model = LlamaModel::from_gguf(gguf, args.backend, args.threads)?;
    let (generated, logits) = run_inference(&model, &prompt_tokens, args.decode_steps)?;
    let mut all_tokens = prompt_tokens.clone();
    all_tokens.extend_from_slice(&generated);

    let mc = model.config();
    let payload = json!({
        "model": {
            "path": args.model.display().to_string(),
            "architecture": mc.architecture,
            "name": mc.model_name,
            "n_layers": mc.n_layers,
            "hidden_size": mc.hidden_size,
            "n_heads": mc.n_heads,
            "n_kv_heads": mc.n_kv_heads,
            "head_dim": mc.head_dim,
            "intermediate_size": mc.intermediate_size,
            "vocab_size": mc.vocab_size,
            "rope_theta": mc.rope_theta,
            "rope_layout": rope_layout_name(mc.rope_layout),
            "rope_freq_scale": mc.rope_freq_scale,
            "rms_norm_eps": mc.rms_norm_eps,
            "backend": format!("{:?}", model.backend()),
            "threads": model.num_threads(),
        },
        "prompt": args.prompt,
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated,
        "all_tokens": all_tokens,
        "top_k": top_k_entries(&logits, args.top_k, tokenizer.as_ref()),
        "logits": logits,
    });

    let serialized = serde_json::to_string_pretty(&payload)?;
    if let Some(out_path) = &args.out {
        std::fs::write(out_path, serialized)?;
    } else {
        println!("{serialized}");
    }
    Ok(())
}
