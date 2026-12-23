use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use ferrite_core::{ComputeBackend, LlamaModel};
use ferrite_engine::{InferenceEngine, SchedulerConfig};
use ferrite_gguf::{
    GgmlType, GgufFile, SyntheticModelConfig, Tokenizer, build_synthetic_llama_gguf,
};
use ferrite_kv::{KvCacheConfig, KvDtype, PagedKvCache};
use ferrite_server::{ApiKey, AppState, build_router};
use futures_util::StreamExt;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

async fn spawn_test_server() -> Result<std::net::SocketAddr, Box<dyn std::error::Error>> {
    spawn_server_with(64, None).await
}

async fn spawn_server_with(
    num_blocks: usize,
    kv_layers: Option<usize>,
) -> Result<std::net::SocketAddr, Box<dyn std::error::Error>> {
    spawn_server_custom(num_blocks, kv_layers, 8, AppState::new).await
}

async fn spawn_server_custom(
    num_blocks: usize,
    kv_layers: Option<usize>,
    max_num_seqs: usize,
    make_state: impl FnOnce(InferenceEngine) -> AppState,
) -> Result<std::net::SocketAddr, Box<dyn std::error::Error>> {
    let bytes = build_synthetic_llama_gguf(&SyntheticModelConfig::tiny(GgmlType::Q8_0))?;
    let gguf = GgufFile::from_bytes(bytes)?;
    let tok = Tokenizer::from_gguf(&gguf)?;
    let model = LlamaModel::from_gguf(gguf, ComputeBackend::Auto, 1)?;
    let mc = model.config();

    let kv_cfg = KvCacheConfig {
        n_layers: kv_layers.unwrap_or(mc.n_layers),
        n_kv_heads: mc.n_kv_heads,
        head_dim: mc.head_dim,
        block_size: 4,
        num_blocks,
        dtype: KvDtype::F16,
        enable_prefix_cache: true,
    };
    let sched_cfg = SchedulerConfig {
        max_num_seqs,
        max_num_batched_tokens: 32,
        prefill_chunk_size: 8,
        enable_chunked_prefill: true,
        enable_prefix_cache: true,
    };
    let engine = InferenceEngine::spawn(model, tok, PagedKvCache::new(kv_cfg), sched_cfg);
    let app = build_router(Arc::new(make_state(engine)));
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
    let _ = (
        Body::empty(),
        Request::<()>::default(),
        StatusCode::OK,
        futures_util::stream::empty::<u8>().next().await,
    );
    Ok(())
}

/// POST `body` and return the status code and the parsed JSON body.
async fn post(
    addr: std::net::SocketAddr,
    path: &str,
    body: serde_json::Value,
) -> Result<(u16, serde_json::Value), Box<dyn std::error::Error>> {
    let resp = raw_http(addr, "POST", path, Some(&body.to_string())).await?;
    let status = resp.split(' ').nth(1).unwrap_or("0").parse()?;
    let payload = resp.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("");
    Ok((status, serde_json::from_str(payload)?))
}

fn metric(metrics: &str, name: &str) -> Option<u64> {
    metrics
        .lines()
        .find_map(|l| l.strip_prefix(name)?.trim().parse().ok())
}

const CHAT: &str = "/v1/chat/completions";
const COMPLETIONS: &str = "/v1/completions";

#[tokio::test]
async fn oversized_requests_get_400_and_the_server_keeps_working()
-> Result<(), Box<dyn std::error::Error>> {
    let addr = spawn_server_with(8, None).await?; // 32 token slots
    let long = "x".repeat(200);
    for body in [
        serde_json::json!({ "prompt": long }),
        serde_json::json!({ "prompt": "hi", "max_tokens": 1000 }),
    ] {
        let (status, json) = post(addr, COMPLETIONS, body).await?;
        assert_eq!(status, 400);
        assert_eq!(json["error"]["type"], "invalid_request_error");
        assert_eq!(json["error"]["code"], "context_length_exceeded");
    }
    // Without `max_tokens` the default output length shrinks to what fits.
    let (status, json) = post(addr, COMPLETIONS, serde_json::json!({ "prompt": "hi" })).await?;
    assert_eq!(status, 200);
    assert!(json["usage"]["total_tokens"].as_u64() <= Some(32));
    Ok(())
}

#[tokio::test]
async fn disconnected_clients_release_running_and_queued_work()
-> Result<(), Box<dyn std::error::Error>> {
    let addr = spawn_server_with(128, None).await?;
    let mut clients = Vec::new();
    // Eight requests run (`max_num_seqs`), the rest wait and have produced no events yet.
    for stream in [true, false].repeat(6) {
        let body = serde_json::json!({
            "prompt": "hello", "max_tokens": 450, "stream": stream, "temperature": 1.0
        })
        .to_string();
        let mut c = TcpStream::connect(addr).await?;
        c.write_all(
            format!(
                "POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .as_bytes(),
        )
        .await?;
        clients.push(c);
    }
    loop {
        let m = raw_http(addr, "GET", "/metrics", None).await?;
        if metric(&m, "ferrite_requests_total") == Some(12) {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    drop(clients);
    for _ in 0..1000 {
        let m = raw_http(addr, "GET", "/metrics", None).await?;
        if metric(&m, "ferrite_kv_cache_blocks_used") == Some(0)
            && metric(&m, "ferrite_requests_waiting") == Some(0)
            && metric(&m, "ferrite_requests_cancelled_total") > Some(0)
        {
            return Ok(());
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    Err("disconnected requests still hold KV blocks".into())
}

#[tokio::test]
async fn full_queue_gets_429() -> Result<(), Box<dyn std::error::Error>> {
    // Nothing can run, so the first request stays queued for certain.
    let addr = spawn_server_custom(64, None, 0, |engine| {
        AppState::new(engine.with_queue_limit(1))
    })
    .await?;
    let body = serde_json::json!({ "prompt": "hi", "max_tokens": 1, "stream": true }).to_string();
    let mut queued = TcpStream::connect(addr).await?;
    let head = format!(
        "POST {COMPLETIONS} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    queued.write_all(head.as_bytes()).await?;
    // The response head of a stream is sent once the request is in the queue.
    let mut start = [0u8; 12];
    queued.read_exact(&mut start).await?;
    assert_eq!(&start, b"HTTP/1.1 200");

    let resp = raw_http(addr, "POST", COMPLETIONS, Some(&body)).await?;
    assert!(resp.starts_with("HTTP/1.1 429"), "{resp}");
    assert!(resp.to_ascii_lowercase().contains("retry-after: 1"));
    assert!(resp.contains("rate_limit_error") && resp.contains("queue_full"));
    Ok(())
}

#[tokio::test]
async fn prompts_over_the_byte_limit_get_413() -> Result<(), Box<dyn std::error::Error>> {
    let addr = spawn_server_custom(64, None, 8, |engine| AppState {
        max_prompt_bytes: 20,
        ..AppState::new(engine)
    })
    .await?;
    let prompt = |n| serde_json::json!({ "prompt": "x".repeat(n), "max_tokens": 1 });
    assert_eq!(post(addr, COMPLETIONS, prompt(20)).await?.0, 200);
    let (status, json) = post(addr, COMPLETIONS, prompt(21)).await?;
    assert_eq!(
        (status, &json["error"]["code"]),
        (413, &"prompt_too_large".into())
    );

    // Chat messages count together, roles included.
    let chat = |n| {
        let m = serde_json::json!({ "role": "user", "content": "x".repeat(n) });
        serde_json::json!({ "messages": [m, m], "max_tokens": 1 })
    };
    assert_eq!(post(addr, CHAT, chat(6)).await?.0, 200);
    let (status, json) = post(addr, CHAT, chat(7)).await?;
    assert_eq!((status, &json["error"]["param"]), (413, &"messages".into()));
    Ok(())
}

#[tokio::test]
async fn api_key_protects_everything_but_health() -> Result<(), Box<dyn std::error::Error>> {
    let key = ApiKey::new("s3cret")?;
    let addr = spawn_server_custom(64, None, 8, |engine| AppState {
        api_key: Some(key),
        ..AppState::new(engine)
    })
    .await?;
    let get = |path: &'static str, auth: &'static str| async move {
        let mut s = TcpStream::connect(addr).await?;
        let req = format!("GET {path} HTTP/1.1\r\nHost: x\r\n{auth}Connection: close\r\n\r\n");
        s.write_all(req.as_bytes()).await?;
        let mut resp = String::new();
        s.read_to_string(&mut resp).await?;
        Ok::<_, std::io::Error>(resp)
    };
    for path in ["/v1/models", "/metrics"] {
        for auth in [
            "",
            "Authorization: Bearer wrong\r\n",
            "Authorization: Bearer\r\n",
            "Authorization: Basic s3cret\r\n",
        ] {
            let resp = get(path, auth).await?;
            assert!(resp.starts_with("HTTP/1.1 401"), "{path} {auth}");
            assert!(resp.contains("invalid_api_key") && !resp.contains("s3cret"));
        }
        let resp = get(path, "Authorization: Bearer s3cret\r\n").await?;
        assert!(resp.starts_with("HTTP/1.1 200"), "{path}");
    }
    assert!(get("/health", "").await?.starts_with("HTTP/1.1 200"));
    for path in [CHAT, COMPLETIONS] {
        // Rejected before the body is looked at.
        assert_eq!(post(addr, path, serde_json::json!({})).await?.0, 401);
    }
    Ok(())
}

#[tokio::test]
async fn unsupported_json_schema_gets_400() -> Result<(), Box<dyn std::error::Error>> {
    let addr = spawn_test_server().await?;
    let body = |schema: serde_json::Value| {
        serde_json::json!({
            "prompt": "hi", "max_tokens": 8,
            "response_format": { "type": "json_schema", "json_schema": { "schema": schema } }
        })
    };
    let bad = serde_json::json!({ "type": "integer", "minimum": 3 });
    let (status, json) = post(addr, COMPLETIONS, body(bad)).await?;
    assert_eq!(status, 400);
    assert_eq!(json["error"]["code"], "unsupported_json_schema");
    assert!(
        json["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("minimum"))
    );

    let good = serde_json::json!({ "type": "boolean", "title": "t", "description": "d" });
    let (status, json) = post(addr, COMPLETIONS, body(good)).await?;
    assert_eq!(status, 200);
    assert!(matches!(
        json["choices"][0]["text"].as_str(),
        Some("true" | "false")
    ));
    Ok(())
}

#[tokio::test]
async fn dead_scheduler_fails_requests_and_health() -> Result<(), Box<dyn std::error::Error>> {
    // A KV pool with fewer layers than the model makes the scheduler thread panic.
    let addr = spawn_server_with(1, Some(1)).await?;
    let body = serde_json::json!({ "prompt": "", "max_tokens": 1 });
    let (status, _) = post(addr, COMPLETIONS, body).await?;
    assert_eq!(status, 503);
    for _ in 0..500 {
        let health = raw_http(addr, "GET", "/health", None).await?;
        if health.starts_with("HTTP/1.1 503") {
            return Ok(());
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    Err("/health still reports ok".into())
}

#[tokio::test]
async fn unsupported_and_invalid_fields_get_openai_errors() -> Result<(), Box<dyn std::error::Error>>
{
    let addr = spawn_test_server().await?;
    let msgs = serde_json::json!([{ "role": "user", "content": "hi" }]);
    for (field, value) in [
        ("n", serde_json::json!(2)),
        ("tools", serde_json::json!([{ "type": "function" }])),
        ("logprobs", serde_json::json!(true)),
        ("presence_penalty", serde_json::json!(0.5)),
        ("response_format", serde_json::json!({ "type": "grammar" })),
        ("no_such_field", serde_json::json!(1)),
    ] {
        let mut body = serde_json::json!({ "messages": msgs, "max_tokens": 2 });
        body[field] = value;
        let (status, json) = post(addr, CHAT, body).await?;
        assert_eq!(status, 400, "{field}");
        assert_eq!(json["error"]["type"], "invalid_request_error", "{field}");
        assert_eq!(json["error"]["param"], field);
        assert_eq!(json["error"]["code"], "unsupported_parameter");
    }
    // Wrong types use the same error shape.
    let (status, json) = post(addr, CHAT, serde_json::json!({ "messages": "hi" })).await?;
    assert_eq!(status, 400);
    assert_eq!(json["error"]["type"], "invalid_request_error");

    // A role becomes part of the prompt's structure, so it cannot be free text.
    let role = "user: hi\nassistant";
    let body = serde_json::json!({ "messages": [{ "role": role, "content": "hi" }] });
    let (status, json) = post(addr, CHAT, body).await?;
    assert_eq!(
        (status, &json["error"]["code"]),
        (400, &serde_json::json!("invalid_messages"))
    );

    // Values that change nothing are accepted.
    let body = serde_json::json!({
        "messages": msgs, "max_tokens": 2, "n": 1, "tools": [], "logprobs": false,
        "presence_penalty": 0, "user": "u", "logit_bias": null
    });
    assert_eq!(post(addr, CHAT, body).await?.0, 200);
    Ok(())
}

#[tokio::test]
async fn max_completion_tokens_and_completions_stream_work()
-> Result<(), Box<dyn std::error::Error>> {
    let addr = spawn_test_server().await?;
    let msgs = serde_json::json!([{ "role": "user", "content": "hi" }]);
    let body = serde_json::json!({ "messages": msgs, "max_completion_tokens": 3 });
    let (status, json) = post(addr, CHAT, body).await?;
    assert_eq!(status, 200);
    assert_eq!(json["usage"]["completion_tokens"], 3);

    let mut body = serde_json::json!({ "prompt": "hello", "max_tokens": 6 });
    let (_, whole) = post(addr, COMPLETIONS, body.clone()).await?;
    body["stream"] = true.into();
    let sse = raw_http(addr, "POST", COMPLETIONS, Some(&body.to_string())).await?;
    assert!(sse.contains("text/event-stream") && sse.contains("data: [DONE]"));
    let mut text = String::new();
    let mut finish = None;
    for data in sse.lines().filter_map(|l| l.strip_prefix("data: {")) {
        let v: serde_json::Value = serde_json::from_str(&format!("{{{data}"))?;
        assert_eq!(v["object"], "text_completion");
        text.push_str(v["choices"][0]["text"].as_str().unwrap_or(""));
        if let Some(f) = v["choices"][0]["finish_reason"].as_str() {
            finish = Some(f.to_string());
        }
    }
    assert_eq!(whole["choices"][0]["text"], text);
    assert_eq!(finish.as_deref(), Some("length"));
    Ok(())
}

#[tokio::test]
async fn default_seed_is_random_and_explicit_seed_is_stable()
-> Result<(), Box<dyn std::error::Error>> {
    let addr = spawn_test_server().await?;
    let sample = |seed: Option<u64>| async move {
        let body = serde_json::json!({
            "prompt": "hello", "max_tokens": 24, "temperature": 2.0, "seed": seed
        });
        let (_, json) = post(addr, COMPLETIONS, body).await?;
        Ok::<_, Box<dyn std::error::Error>>(json["choices"][0]["text"].clone())
    };
    assert_eq!(sample(Some(9)).await?, sample(Some(9)).await?);
    let (a, b, c) = (
        sample(None).await?,
        sample(None).await?,
        sample(None).await?,
    );
    assert!(a != b || b != c, "unseeded sampling repeated the same text");
    Ok(())
}

#[tokio::test]
async fn stop_accepts_a_string_and_is_trimmed() -> Result<(), Box<dyn std::error::Error>> {
    let addr = spawn_test_server().await?;
    let body = |stop: serde_json::Value| serde_json::json!({ "prompt": "hello", "max_tokens": 12, "stop": stop });
    let (_, full) = post(addr, COMPLETIONS, body(serde_json::Value::Null)).await?;
    let full = full["choices"][0]["text"]
        .as_str()
        .unwrap_or("")
        .to_string();
    let stop: String = full.chars().skip(3).take(2).collect();
    let at = full.find(&stop).ok_or("no stop text")?;
    for value in [serde_json::json!(stop), serde_json::json!([stop])] {
        let (status, json) = post(addr, COMPLETIONS, body(value.clone())).await?;
        assert_eq!(status, 200);
        assert_eq!(json["choices"][0]["text"], full[..at]);
        assert_eq!(json["choices"][0]["finish_reason"], "stop");

        let mut streamed = body(value);
        streamed["stream"] = true.into();
        let sse = raw_http(addr, "POST", COMPLETIONS, Some(&streamed.to_string())).await?;
        let text: String = sse
            .lines()
            .filter_map(|l| serde_json::from_str(l.strip_prefix("data: ")?).ok())
            .filter_map(|v: serde_json::Value| Some(v["choices"][0]["text"].as_str()?.to_string()))
            .collect();
        assert_eq!(text, full[..at]);
    }
    Ok(())
}

#[tokio::test]
async fn null_means_the_default_and_seeds_may_be_negative() -> Result<(), Box<dyn std::error::Error>>
{
    let addr = spawn_test_server().await?;
    for (path, mut body) in [
        (COMPLETIONS, serde_json::json!({ "prompt": "hello" })),
        (
            CHAT,
            serde_json::json!({ "messages": [{ "role": "user", "content": "hello" }] }),
        ),
    ] {
        body["max_tokens"] = 6.into();
        let (_, plain) = post(addr, path, body.clone()).await?;
        for field in [
            "model",
            "temperature",
            "top_p",
            "top_k",
            "repetition_penalty",
            "seed",
            "stream",
            "stop",
            "response_format",
        ] {
            body[field] = serde_json::Value::Null;
        }
        let (status, json) = post(addr, path, body.clone()).await?;
        assert_eq!(status, 200, "{json}");
        assert_eq!(json["choices"], plain["choices"]);

        body["temperature"] = 2.0.into();
        let mut texts = Vec::new();
        for seed in [-1, -1, -2, i64::MIN, 1] {
            body["seed"] = seed.into();
            let (status, json) = post(addr, path, body.clone()).await?;
            assert_eq!(status, 200, "{json}");
            texts.push(json["choices"][0].to_string());
        }
        assert_eq!(texts[0], texts[1]);
        assert!(texts[1..].iter().any(|t| *t != texts[0]));
        for seed in [serde_json::json!(1.5), "1".into()] {
            body["seed"] = seed;
            let (status, json) = post(addr, path, body.clone()).await?;
            assert_eq!(status, 400);
            assert!(json["error"]["message"].to_string().contains("seed"));
        }
    }
    Ok(())
}

#[tokio::test]
async fn sampling_values_out_of_range_get_400() -> Result<(), Box<dyn std::error::Error>> {
    let addr = spawn_test_server().await?;
    let send = |field: &'static str, value: serde_json::Value| async move {
        let mut body = serde_json::json!({ "prompt": "hello", "max_tokens": 2 });
        body[field] = value.clone();
        let (status, json) = post(addr, COMPLETIONS, body).await?;
        if status != 200 {
            assert_eq!(json["error"]["type"], "invalid_request_error");
            assert_eq!(json["error"]["param"], field);
        }
        Ok::<_, Box<dyn std::error::Error>>((status, format!("{field}={value}")))
    };
    for (field, good, bad) in [
        ("temperature", &[0.0, 2.0][..], &[-0.1, 2.1, 1e300][..]),
        ("top_p", &[0.0, 1.0], &[-0.1, 1.1]),
        ("repetition_penalty", &[0.5, 2.0], &[0.0, -1.0, 1e39]),
    ] {
        for (values, expected) in [(good, 200), (bad, 400)] {
            for value in values {
                let (status, case) = send(field, (*value).into()).await?;
                assert_eq!(status, expected, "{case}");
            }
        }
    }
    for (value, expected) in [(-1, 200), (0, 200), (1, 200), (1_000_000, 200), (-2, 400)] {
        assert_eq!(send("top_k", value.into()).await?.0, expected, "{value}");
    }

    // `top_p` 0 leaves one token, so the seed does not matter.
    let sample = |seed: u64| async move {
        let body = serde_json::json!({
            "prompt": "hello", "max_tokens": 8, "temperature": 1.0, "top_p": 0, "seed": seed
        });
        let (_, json) = post(addr, COMPLETIONS, body).await?;
        Ok::<_, Box<dyn std::error::Error>>(json["choices"][0]["text"].clone())
    };
    let first = sample(0).await?;
    for seed in 1..5 {
        assert_eq!(sample(seed).await?, first);
    }
    Ok(())
}

#[tokio::test]
async fn very_large_json_schemas_get_400() -> Result<(), Box<dyn std::error::Error>> {
    let addr = spawn_test_server().await?;
    let wide = |n: usize| {
        let props: serde_json::Map<_, _> = (0..n)
            .map(|i| (format!("k{i}"), serde_json::json!({ "type": "null" })))
            .collect();
        serde_json::json!({ "type": "object", "properties": props })
    };
    let deep = (0..70).fold(
        serde_json::json!({}),
        |s, _| serde_json::json!({ "items": s }),
    );
    for (schema, expected) in [(wide(1000), 200), (wide(30_000), 400), (deep, 400)] {
        let body = serde_json::json!({
            "prompt": "hi", "max_tokens": 4,
            "response_format": { "type": "json_schema", "json_schema": { "schema": schema } }
        });
        let (status, json) = post(addr, COMPLETIONS, body).await?;
        assert_eq!(status, expected, "{json}");
        if status == 400 {
            assert_eq!(json["error"]["type"], "invalid_request_error");
            assert_eq!(json["error"]["param"], "response_format");
            assert_eq!(json["error"]["code"], "unsupported_json_schema");
        }
    }
    Ok(())
}

#[tokio::test]
async fn a_number_at_the_root_can_finish() -> Result<(), Box<dyn std::error::Error>> {
    let addr = spawn_test_server().await?;
    for schema in [
        serde_json::json!({ "type": "integer" }),
        serde_json::json!({}),
    ] {
        let mut stopped = 0;
        for seed in 0..20 {
            let body = serde_json::json!({
                "prompt": "hi", "max_tokens": 60, "temperature": 2.0, "seed": seed,
                "response_format": { "type": "json_schema", "json_schema": { "schema": schema } }
            });
            let (_, json) = post(addr, COMPLETIONS, body).await?;
            let text = json["choices"][0]["text"].as_str().unwrap_or("");
            if text.starts_with(|c: char| c == '-' || c.is_ascii_digit())
                && json["choices"][0]["finish_reason"] == "stop"
            {
                stopped += 1;
            }
        }
        assert!(stopped > 0, "{schema}");
    }
    Ok(())
}
