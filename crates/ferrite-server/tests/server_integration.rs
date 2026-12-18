use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use ferrite_core::{ComputeBackend, LlamaModel};
use ferrite_engine::{InferenceEngine, SchedulerConfig};
use ferrite_gguf::{
    GgmlType, GgufFile, SyntheticModelConfig, Tokenizer, build_synthetic_llama_gguf,
};
use ferrite_kv::{KvCacheConfig, KvDtype, PagedKvCache};
use ferrite_server::{AppState, build_router};
use futures_util::StreamExt;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

async fn spawn_test_server() -> Result<std::net::SocketAddr, Box<dyn std::error::Error>> {
    let bytes = build_synthetic_llama_gguf(&SyntheticModelConfig::tiny(GgmlType::Q8_0))?;
    let gguf = GgufFile::from_bytes(bytes)?;
    let tok = Tokenizer::from_gguf(&gguf)?;
    let model = LlamaModel::from_gguf(gguf, ComputeBackend::Auto, 1)?;
    let mc = model.config();

    let kv_cfg = KvCacheConfig {
        n_layers: mc.n_layers,
        n_kv_heads: mc.n_kv_heads,
        head_dim: mc.head_dim,
        block_size: 4,
        num_blocks: 64,
        dtype: KvDtype::F16,
        enable_prefix_cache: true,
    };
    let sched_cfg = SchedulerConfig {
        max_num_seqs: 8,
        max_num_batched_tokens: 32,
        prefill_chunk_size: 8,
        enable_chunked_prefill: true,
        enable_prefix_cache: true,
    };
    let engine = InferenceEngine::spawn(model, tok, PagedKvCache::new(kv_cfg), sched_cfg);
    let app = build_router(Arc::new(AppState { engine }));
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let addr = listener.local_addr()?;
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    Ok(addr)
}

async fn raw_http(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> Result<String, Box<dyn std::error::Error>> {
    let mut stream = TcpStream::connect(addr).await?;
    let payload = body.unwrap_or("");
    let req = if body.is_some() {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        )
    } else {
        format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
    };
    stream.write_all(req.as_bytes()).await?;
    let mut resp = String::new();
    stream.read_to_string(&mut resp).await?;
    Ok(resp)
}

#[tokio::test]
async fn server_endpoints_and_sse_streaming() -> Result<(), Box<dyn std::error::Error>> {
    let addr = spawn_test_server().await?;

    let health = raw_http(addr, "GET", "/health", None).await?;
    assert!(health.starts_with("HTTP/1.1 200"));
    assert!(health.contains("\"status\":\"ok\""));

    let models = raw_http(addr, "GET", "/v1/models", None).await?;
    assert!(models.contains("ferrite-synthetic-tiny"));

    let non_stream_body = serde_json::json!({
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 5,
        "temperature": 0.0,
        "stream": false
    })
    .to_string();
    let non_stream = raw_http(addr, "POST", "/v1/chat/completions", Some(&non_stream_body)).await?;
    assert!(non_stream.starts_with("HTTP/1.1 200"));
    assert!(non_stream.contains("\"object\":\"chat.completion\""));

    let sse_body = serde_json::json!({
        "messages": [{"role": "user", "content": "hello world"}],
        "max_tokens": 4,
        "stream": true
    })
    .to_string();
    let sse = raw_http(addr, "POST", "/v1/chat/completions", Some(&sse_body)).await?;
    assert!(sse.starts_with("HTTP/1.1 200"));
    assert!(sse.contains("chat.completion.chunk"));
    assert!(sse.contains("data: [DONE]"));

    let metrics = raw_http(addr, "GET", "/metrics", None).await?;
    assert!(metrics.contains("ferrite_requests_total"));
    assert!(metrics.contains("ferrite_ttft_seconds_bucket"));
    assert!(metrics.contains("ferrite_kv_cache_blocks_total"));

    // Keep imports clean
    let _ = (Body::empty(), Request::<()>::default(), StatusCode::OK, futures_util::stream::empty::<u8>().next().await);
    Ok(())
}
