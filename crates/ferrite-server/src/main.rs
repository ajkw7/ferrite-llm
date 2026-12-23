#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use clap::Parser;
use clap::builder::RangedU64ValueParser;
use ferrite_core::{ComputeBackend, CoreError, CpuFeatures, LlamaModel};
use ferrite_engine::{DraftModel, InferenceEngine, SchedulerConfig};
use ferrite_gguf::{
    GgmlType, GgufFile, ModelConfig, SyntheticModelConfig, Tokenizer, build_synthetic_llama_gguf,
};
use ferrite_kv::{KvCacheConfig, KvDtype, PagedKvCache};
use ferrite_server::{ApiKey, AppState, DEFAULT_MAX_PROMPT_BYTES, build_router};

/// Settings of a built-in model for a quantization format.
type SyntheticModel = fn(GgmlType) -> SyntheticModelConfig;

// No `Debug`, which would print the API key.
#[derive(Parser)]
#[command(
    name = "ferrite-serve",
    about = "Quantized LLM inference & paged KV-cache serving engine"
)]
struct Args {
    /// Path to a GGUF v2/v3 model file (Llama-3 / Qwen2.5 / SmolLM2).
    #[arg(long)]
    model: Option<PathBuf>,

    /// Run with a built-in synthetic Llama GGUF model (tiny | small | medium).
    #[arg(long, default_value = "tiny", value_parser = parse_synthetic)]
    synthetic: SyntheticModel,

    /// Quantization format for synthetic models (q8_0 | q4_0 | f16 | f32).
    #[arg(long, default_value = "q8_0", value_parser = parse_quant)]
    quant: GgmlType,

    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    #[arg(long, default_value_t = 8080)]
    port: u16,

    #[arg(long, default_value_t = 128, value_parser = at_least_one())]
    kv_blocks: usize,

    #[arg(long, default_value_t = 16, value_parser = at_least_one())]
    block_size: usize,

    #[arg(long, default_value_t = 128)]
    max_batch_tokens: usize,

    #[arg(long, default_value_t = 16, value_parser = at_least_one())]
    max_seqs: usize,

    #[arg(long, default_value_t = 32)]
    prefill_chunk_size: usize,

    #[arg(long, default_value_t = 4)]
    threads: usize,

    /// Compute backend: auto | scalar | avx2 | wgpu | cubecl-wgpu | cubecl-cuda.
    #[arg(long, default_value = "auto", value_parser = parse_backend)]
    backend: ComputeBackend,

    #[arg(long, default_value_t = false)]
    no_prefix_cache: bool,

    /// GGUF file of a smaller model with the same vocabulary, for speculative decoding.
    #[arg(long, requires = "model")]
    draft_model: Option<PathBuf>,

    /// Most tokens the draft model proposes at once.
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u16).range(1..=64))]
    draft_tokens: u16,

    /// KV blocks of the draft model (default: as many as `--kv-blocks`).
    #[arg(long, value_parser = at_least_one())]
    draft_kv_blocks: Option<usize>,

    /// Requests that may wait beyond the `--max-seqs` running ones; further ones get HTTP 429.
    #[arg(long, default_value_t = 256)]
    max_queue: usize,

    /// Longest accepted prompt in bytes (all chat messages together); longer ones get HTTP 413.
    #[arg(long, default_value_t = DEFAULT_MAX_PROMPT_BYTES)]
    max_prompt_bytes: usize,

    /// Require `Authorization: Bearer <key>` on every endpoint except /health. Other local users
    /// can see command lines, so prefer the FERRITE_API_KEY environment variable.
    #[arg(long)]
    api_key: Option<String>,
}

/// For counts with which the server could not answer anything if they were 0.
fn at_least_one() -> RangedU64ValueParser<usize> {
    RangedU64ValueParser::new().range(1..)
}

fn parse_synthetic(value: &str) -> Result<SyntheticModel, String> {
    match value.to_ascii_lowercase().as_str() {
        "tiny" => Ok(SyntheticModelConfig::tiny),
        "small" => Ok(SyntheticModelConfig::small),
        "medium" => Ok(SyntheticModelConfig::medium),
        _ => Err("valid values are tiny, small and medium".to_string()),
    }
}

fn parse_quant(value: &str) -> Result<GgmlType, String> {
    match value.to_ascii_lowercase().as_str() {
        "q8_0" => Ok(GgmlType::Q8_0),
        "q4_0" => Ok(GgmlType::Q4_0),
        "f16" => Ok(GgmlType::F16),
        "f32" => Ok(GgmlType::F32),
        _ => Err("valid values are q8_0, q4_0, f16 and f32".to_string()),
    }
}

fn parse_backend(value: &str) -> Result<ComputeBackend, String> {
    match value.to_ascii_lowercase().as_str() {
        "auto" => Ok(ComputeBackend::Auto),
        "scalar" => Ok(ComputeBackend::Scalar),
        "avx2" => Ok(ComputeBackend::Avx2),
        #[cfg(feature = "wgpu-backend")]
        "wgpu" => Ok(ComputeBackend::Wgpu),
        #[cfg(not(feature = "wgpu-backend"))]
        "wgpu" => Err("this needs a build with `--features wgpu-backend`".to_string()),
        #[cfg(feature = "cubecl-wgpu")]
        "cubecl-wgpu" => Ok(ComputeBackend::CubeclWgpu),
        #[cfg(not(feature = "cubecl-wgpu"))]
        "cubecl-wgpu" => Err("this needs a build with `--features cubecl-wgpu`".to_string()),
        #[cfg(feature = "cubecl-cuda")]
        "cubecl-cuda" => Ok(ComputeBackend::CubeclCuda),
        #[cfg(not(feature = "cubecl-cuda"))]
        "cubecl-cuda" => Err("this needs a build with `--features cubecl-cuda`".to_string()),
        _ => Err(
            "valid values are auto, scalar, avx2, wgpu, cubecl-wgpu and cubecl-cuda".to_string(),
        ),
    }
}

/// What to print for an error that ends the server.
fn describe(err: &(dyn std::error::Error + 'static)) -> String {
    match err.downcast_ref() {
        #[cfg(feature = "wgpu-backend")]
        Some(CoreError::NoGpu) => "--backend wgpu found no usable GPU. Check that the graphics \
                driver supports Vulkan, DirectX 12 or Metal, or use the CPU with --backend auto."
            .to_string(),
        Some(CoreError::MissingCpuFeatures(missing)) => format!(
            "--backend avx2 needs a CPU with AVX2 and FMA, and this one has no {}. Use --backend \
             auto, which picks the fastest kernels the CPU can run.",
            missing.replace(" and ", " or ")
        ),
        _ => err.to_string(),
    }
}

/// Log how much of a model is on the GPU. Returns `false` if the GPU was asked for but none of the
/// weights can be used there.
#[cfg(any(
    feature = "wgpu-backend",
    feature = "cubecl-wgpu",
    feature = "cubecl-cuda"
))]
fn uses_gpu_if_asked(model: &LlamaModel) -> bool {
    let Some((gpu, on_gpu, total)) = model.gpu() else {
        return true;
    };
    tracing::info!("gpu={gpu} matrices_on_gpu={on_gpu}/{total}");
    on_gpu > 0
}

/// The key from `--api-key` or, without it, `FERRITE_API_KEY`. Errors never contain the key.
fn api_key(flag: Option<&str>) -> Result<Option<ApiKey>, &'static str> {
    if let Some(key) = flag {
        return ApiKey::new(key).map(Some);
    }
    match std::env::var_os("FERRITE_API_KEY") {
        Some(key) => ApiKey::new(key.to_str().unwrap_or("\0")).map(Some),
        None => Ok(None),
    }
}

fn kv_config(
    args: &Args,
    mc: &ModelConfig,
    num_blocks: usize,
    prefix_cache: bool,
) -> Result<KvCacheConfig, String> {
    let cfg = KvCacheConfig {
        n_layers: mc.n_layers,
        n_kv_heads: mc.n_kv_heads,
        head_dim: mc.head_dim,
        block_size: args.block_size,
        num_blocks,
        dtype: KvDtype::F16,
        enable_prefix_cache: prefix_cache,
    };
    // `KvCacheConfig` calculates sizes without overflow checks, and numbers blocks with `u32`.
    let per_slot = [
        cfg.n_layers,
        2,
        cfg.n_kv_heads,
        cfg.head_dim,
        cfg.dtype.elem_bytes(),
    ];
    let fits = per_slot
        .into_iter()
        .chain([args.block_size, num_blocks])
        .try_fold(1usize, usize::checked_mul)
        .is_some_and(|bytes| isize::try_from(bytes).is_ok());
    if !fits || u32::try_from(num_blocks).is_err() {
        return Err(format!(
            "a KV pool of {num_blocks} blocks with {} tokens each is too large",
            args.block_size
        ));
    }
    Ok(cfg)
}

fn load_draft(
    args: &Args,
    path: &Path,
    target: &Tokenizer,
    backend: ComputeBackend,
) -> Result<DraftModel, Box<dyn std::error::Error>> {
    tracing::info!("loading draft model via mmap: {}", path.display());
    let gguf = GgufFile::open(path)?;
    DraftModel::check_vocabulary(&Tokenizer::from_gguf(&gguf)?, target)?;
    let model = LlamaModel::from_gguf(gguf, backend, args.threads)?;
    #[cfg(any(
        feature = "wgpu-backend",
        feature = "cubecl-wgpu",
        feature = "cubecl-cuda"
    ))]
    if !uses_gpu_if_asked(&model) {
        tracing::warn!("the draft model runs on the CPU: the GPU supports none of its weights");
    }
    let blocks = args.draft_kv_blocks.unwrap_or(args.kv_blocks);
    let kv_cfg = kv_config(args, model.config(), blocks, false)?;
    tracing::info!(
        "draft={} layers={} tokens={} kv_pool={}KB",
        model.config().model_name,
        model.config().n_layers,
        args.draft_tokens,
        kv_cfg.total_bytes() / 1024
    );
    Ok(DraftModel::new(
        model,
        PagedKvCache::new(kv_cfg),
        args.draft_tokens.into(),
    ))
}

#[tokio::main]
async fn main() -> ExitCode {
    match run().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("Error: {}", describe(err.as_ref()));
            ExitCode::FAILURE
        }
    }
}

async fn run() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let args = Args::parse();
    let api_key = api_key(args.api_key.as_deref())?;

    let quant_type = args.quant;
    let backend = args.backend;
    backend.check(CpuFeatures::detect())?;

    let gguf = if let Some(path) = &args.model {
        tracing::info!("loading GGUF model via mmap: {}", path.display());
        GgufFile::open(path)?
    } else {
        let cfg = (args.synthetic)(quant_type);
        tracing::info!(
            "generating synthetic Llama GGUF ({}, {quant_type})",
            cfg.name
        );
        let bytes = build_synthetic_llama_gguf(&cfg)?;
        GgufFile::from_bytes(bytes)?
    };

    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    let model = LlamaModel::from_gguf(gguf, backend, args.threads)?;
    let mc = model.config();
    #[cfg(any(
        feature = "wgpu-backend",
        feature = "cubecl-wgpu",
        feature = "cubecl-cuda"
    ))]
    if !uses_gpu_if_asked(&model) {
        return Err(
            "--backend wgpu supports none of this model's weights, so all of it would run \
                    on the CPU. Use --backend auto, or weights in Q8_0, Q4_0, Q4_K, Q5_K or Q6_K."
                .into(),
        );
    }

    let kv_cfg = kv_config(&args, mc, args.kv_blocks, !args.no_prefix_cache)?;
    let kv_bytes = kv_cfg.total_bytes();
    let kv_cache = PagedKvCache::new(kv_cfg);

    let sched_cfg = SchedulerConfig {
        max_num_seqs: args.max_seqs,
        max_num_batched_tokens: args.max_batch_tokens,
        prefill_chunk_size: args.prefill_chunk_size,
        enable_chunked_prefill: true,
        enable_prefix_cache: !args.no_prefix_cache,
    };

    tracing::info!(
        "model={} layers={} hidden={} heads={}/{} kv_pool={}KB backend={:?} prefix_cache={}",
        mc.model_name,
        mc.n_layers,
        mc.hidden_size,
        mc.n_heads,
        mc.n_kv_heads,
        kv_bytes / 1024,
        backend.effective_cpu_backend(),
        !args.no_prefix_cache
    );

    let draft = match &args.draft_model {
        Some(path) => Some(load_draft(&args, path, &tokenizer, backend)?),
        None => None,
    };
    let engine = InferenceEngine::spawn_with_draft(model, tokenizer, kv_cache, sched_cfg, draft)
        .with_queue_limit(args.max_queue);
    tracing::info!(
        "max_queue={} max_prompt_bytes={} api_key={}",
        args.max_queue,
        args.max_prompt_bytes,
        if api_key.is_some() { "required" } else { "off" }
    );
    let state = Arc::new(AppState {
        max_prompt_bytes: args.max_prompt_bytes,
        api_key,
        ..AppState::new(engine)
    });
    let app = build_router(state);

    let addr = format!("{}:{}", args.host, args.port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    tracing::info!("ferrite-serve listening on http://{addr}");
    axum::serve(listener, app).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_names_are_refused_with_the_valid_ones() {
        let error = |args: &[&str]| {
            let args = [&["ferrite-serve"], args].concat();
            Args::try_parse_from(args)
                .err()
                .map(|e| e.to_string())
                .unwrap_or_default()
        };
        assert!(error(&["--synthetic", "large"]).contains("tiny, small and medium"));
        assert!(error(&["--quant", "q4_k"]).contains("q8_0, q4_0, f16 and f32"));
        assert!(
            error(&["--backend", "cuda"])
                .contains("auto, scalar, avx2, wgpu, cubecl-wgpu and cubecl-cuda")
        );
        let wgpu = error(&["--backend", "wgpu"]);
        assert_eq!(
            wgpu.contains("--features wgpu-backend"),
            !cfg!(feature = "wgpu-backend")
        );
        for quant in ["q8_0", "Q4_0", "f16", "F32"] {
            assert_eq!(error(&["--quant", quant, "--backend", "AVX2"]), "");
        }
    }

    #[test]
    fn counts_that_would_block_the_server_are_refused() {
        let parse = |flag: &str, value: &str| {
            Args::try_parse_from(["ferrite-serve", "--model", "m", flag, value]).is_ok()
        };
        for flag in [
            "--max-seqs",
            "--kv-blocks",
            "--block-size",
            "--draft-kv-blocks",
        ] {
            assert!(!parse(flag, "0") && parse(flag, "1"), "{flag}");
        }
        // No queue is a valid choice.
        assert!(parse("--max-queue", "0"));
    }

    #[test]
    fn kv_pools_that_overflow_are_refused() -> Result<(), Box<dyn std::error::Error>> {
        let gguf = build_synthetic_llama_gguf(&SyntheticModelConfig::tiny(GgmlType::Q8_0))?;
        let mc = ModelConfig::from_gguf(&GgufFile::from_bytes(gguf)?)?;
        for (block_size, num_blocks, ok) in [
            ("16", 128, true),
            ("16", usize::MAX / 2, false),
            ("16", 1 << 33, false),
            ("9000000000000000000", 1, false),
        ] {
            let args = Args::try_parse_from(["ferrite-serve", "--block-size", block_size])?;
            let cfg = kv_config(&args, &mc, num_blocks, true);
            assert_eq!(cfg.is_ok(), ok, "{block_size} {num_blocks}");
        }
        Ok(())
    }

    #[test]
    fn synthetic_names_select_their_model() {
        for (args, name) in [
            (&["ferrite-serve"][..], "ferrite-synthetic-tiny"),
            (
                &["ferrite-serve", "--synthetic", "tiny"],
                "ferrite-synthetic-tiny",
            ),
            (
                &["ferrite-serve", "--synthetic", "Small"],
                "ferrite-synthetic-small",
            ),
            (
                &["ferrite-serve", "--synthetic", "medium"],
                "ferrite-synthetic-medium",
            ),
        ] {
            let model = Args::try_parse_from(args)
                .ok()
                .map(|a| (a.synthetic)(a.quant).name);
            assert_eq!(model.as_deref(), Some(name));
        }
    }

    #[test]
    fn missing_cpu_features_are_explained() {
        let old = CpuFeatures {
            avx2: true,
            fma: false,
        };
        let err = ComputeBackend::Avx2
            .check(old)
            .err()
            .map(|e| describe(&e))
            .unwrap_or_default();
        assert!(
            err.contains("has no FMA") && err.contains("--backend auto"),
            "{err}"
        );
    }

    #[cfg(feature = "wgpu-backend")]
    #[test]
    fn a_missing_gpu_is_explained() {
        let err: Box<dyn std::error::Error> = CoreError::NoGpu.into();
        assert!(describe(err.as_ref()).contains("--backend auto"));
    }
}
