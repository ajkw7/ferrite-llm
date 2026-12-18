#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::sync::Arc;

use clap::Parser;
use ferrite_core::{ComputeBackend, LlamaModel};
use ferrite_engine::{InferenceEngine, SchedulerConfig};
use ferrite_gguf::{
    GgmlType, GgufFile, SyntheticModelConfig, Tokenizer, build_synthetic_llama_gguf,
};
use ferrite_kv::{KvCacheConfig, KvDtype, PagedKvCache};
use ferrite_server::{AppState, build_router};

#[derive(Debug, Parser)]
#[command(name = "ferrite-serve", about = "Quantized LLM inference & paged KV-cache serving engine")]
struct Args {
    /// Path to a GGUF v2/v3 model file (Llama-3 / Qwen2.5 / SmolLM2).
    #[arg(long)]
    model: Option<PathBuf>,

    /// Run with a built-in synthetic Llama GGUF model (tiny | small | medium).
    #[arg(long, default_value = "tiny")]
    synthetic: String,

    /// Quantization format for synthetic models (q8_0 | q4_0 | f16 | f32).
    #[arg(long, default_value = "q8_0")]
    quant: String,

    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    #[arg(long, default_value_t = 8080)]
    port: u16,

    #[arg(long, default_value_t = 128)]
    kv_blocks: usize,

    #[arg(long, default_value_t = 16)]
    block_size: usize,

    #[arg(long, default_value_t = 128)]
    max_batch_tokens: usize,

    #[arg(long, default_value_t = 16)]
    max_seqs: usize,

    #[arg(long, default_value_t = 32)]
    prefill_chunk_size: usize,

    #[arg(long, default_value_t = 4)]
    threads: usize,

    /// Compute backend: auto | scalar | avx2.
    #[arg(long, default_value = "auto")]
    backend: String,

    #[arg(long, default_value_t = false)]
    no_prefix_cache: bool,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let args = Args::parse();

    let quant_type = match args.quant.to_ascii_lowercase().as_str() {
        "q4_0" => GgmlType::Q4_0,
        "f16" => GgmlType::F16,
        "f32" => GgmlType::F32,
        _ => GgmlType::Q8_0,
    };

    let gguf = if let Some(path) = &args.model {
        tracing::info!("loading GGUF model via mmap: {}", path.display());
        GgufFile::open(path)?
    } else {
        let cfg = match args.synthetic.to_ascii_lowercase().as_str() {
            "small" => SyntheticModelConfig::small(quant_type),
            "medium" => SyntheticModelConfig::medium(quant_type),
            _ => SyntheticModelConfig::tiny(quant_type),
        };
        tracing::info!("generating synthetic Llama GGUF ({}, {quant_type})", cfg.name);
        let bytes = build_synthetic_llama_gguf(&cfg)?;
        GgufFile::from_bytes(bytes)?
    };

    let backend = match args.backend.to_ascii_lowercase().as_str() {
        "scalar" => ComputeBackend::Scalar,
        "avx2" => ComputeBackend::Avx2,
        _ => ComputeBackend::Auto,
    };

    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    let model = LlamaModel::from_gguf(gguf, backend, args.threads)?;
    let mc = model.config();

    let kv_cfg = KvCacheConfig {
        n_layers: mc.n_layers,
        n_kv_heads: mc.n_kv_heads,
        head_dim: mc.head_dim,
        block_size: args.block_size,
        num_blocks: args.kv_blocks,
        dtype: KvDtype::F16,
        enable_prefix_cache: !args.no_prefix_cache,
    };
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

    let engine = InferenceEngine::spawn(model, tokenizer, kv_cache, sched_cfg);
    let state = Arc::new(AppState { engine });
    let app = build_router(state);

    let addr = format!("{}:{}", args.host, args.port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    tracing::info!("ferrite-serve listening on http://{addr}");
    axum::serve(listener, app).await?;
    Ok(())
}
