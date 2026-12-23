use std::convert::Infallible;
use std::ops::RangeInclusive;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::rejection::JsonRejection;
use axum::extract::{Request, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::middleware::{Next, from_fn_with_state};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use ferrite_engine::{EngineError, InferenceEngine, RequestHandle, SamplingParams, StreamEvent};
use ferrite_gguf::ChatError;
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::api::{
    ChatChoice, ChatChunkChoice, ChatCompletionChunk, ChatCompletionRequest,
    ChatCompletionResponse, ChatDelta, ChatResponseMessage, CompletionChoice, CompletionRequest,
    CompletionResponse, ModelEntry, ModelsResponse, ResponseFormat, Seed, Stop, Usage,
    find_unsupported,
};
use crate::auth::ApiKey;

/// Default for [`AppState::max_prompt_bytes`].
pub const DEFAULT_MAX_PROMPT_BYTES: usize = 64 * 1024;

/// Output length used when the request does not set one (shortened to fit the context).
const DEFAULT_MAX_TOKENS: usize = 64;

pub struct AppState {
    pub engine: InferenceEngine,
    /// Longest prompt (all chat messages together) that is tokenized; longer ones get a 413.
    pub max_prompt_bytes: usize,
    /// When set, every endpoint except `/health` requires `Authorization: Bearer <key>`.
    pub api_key: Option<ApiKey>,
}

impl AppState {
    /// Default limits and no API key.
    pub fn new(engine: InferenceEngine) -> Self {
        Self {
            engine,
            max_prompt_bytes: DEFAULT_MAX_PROMPT_BYTES,
            api_key: None,
        }
    }
}

pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/metrics", get(metrics))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route_layer(from_fn_with_state(Arc::clone(&state), require_api_key))
        .route("/health", get(health))
        .with_state(state)
}

/// Runs before the body is read, so a client without the key cannot make the server do work.
async fn require_api_key(State(state): State<Arc<AppState>>, req: Request, next: Next) -> Response {
    if let Some(key) = &state.api_key {
        let token = req
            .headers()
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.split_once(' '))
            .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer"))
            .map(|(_, token)| token.trim());
        if !token.is_some_and(|t| key.matches(t.as_bytes())) {
            let mut resp = error_response(
                StatusCode::UNAUTHORIZED,
                "missing or incorrect API key; send it as 'Authorization: Bearer <key>'",
                None,
                Some("invalid_api_key"),
            );
            resp.headers_mut()
                .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
            return resp;
        }
    }
    next.run(req).await
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

async fn health(State(state): State<Arc<AppState>>) -> Response {
    if state.engine.is_alive() {
        Json(serde_json::json!({ "status": "ok" })).into_response()
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({ "status": "error", "reason": "scheduler stopped" })),
        )
            .into_response()
    }
}

async fn metrics(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    (
        [(
            header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        state.engine.metrics_prometheus(),
    )
}

async fn list_models(State(state): State<Arc<AppState>>) -> Json<ModelsResponse> {
    Json(ModelsResponse {
        object: "list",
        data: vec![ModelEntry {
            id: state.engine.model_name().to_string(),
            object: "model",
            owned_by: "ferrite-llm",
        }],
    })
}

fn error_response(
    status: StatusCode,
    message: impl Into<String>,
    param: Option<&str>,
    code: Option<&str>,
) -> Response {
    (
        status,
        Json(error_body(status, &message.into(), param, code)),
    )
        .into_response()
}

fn error_body(
    status: StatusCode,
    message: &str,
    param: Option<&str>,
    code: Option<&str>,
) -> serde_json::Value {
    let kind = if status == StatusCode::TOO_MANY_REQUESTS {
        "rate_limit_error"
    } else if status.is_client_error() {
        "invalid_request_error"
    } else {
        "server_error"
    };
    serde_json::json!({
        "error": { "message": message, "type": kind, "param": param, "code": code }
    })
}

fn bad_request(message: impl Into<String>, param: Option<&str>, code: Option<&str>) -> Response {
    error_response(StatusCode::BAD_REQUEST, message, param, code)
}

fn unsupported(name: &str) -> Response {
    bad_request(
        format!("Unsupported parameter: '{name}' is not supported by this server with this value."),
        Some(name),
        Some("unsupported_parameter"),
    )
}

fn engine_error(err: &EngineError) -> Response {
    match err {
        EngineError::EmptyPrompt => bad_request(err.to_string(), Some("prompt"), None),
        EngineError::RequestTooLarge { .. } => {
            bad_request(err.to_string(), None, Some("context_length_exceeded"))
        }
        EngineError::QueueFull => {
            let status = StatusCode::TOO_MANY_REQUESTS;
            let mut resp = error_response(status, err.to_string(), None, Some("queue_full"));
            resp.headers_mut()
                .insert(header::RETRY_AFTER, HeaderValue::from_static("1"));
            resp
        }
        EngineError::EngineClosed => {
            error_response(StatusCode::SERVICE_UNAVAILABLE, err.to_string(), None, None)
        }
        _ => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            err.to_string(),
            None,
            None,
        ),
    }
}

fn chat_error(err: &ChatError) -> Response {
    match err {
        ChatError::UnknownRole(_) | ChatError::Rejected(_) => {
            bad_request(err.to_string(), Some("messages"), Some("invalid_messages"))
        }
        ChatError::Template(_) => {
            tracing::error!("{err}");
            let status = StatusCode::INTERNAL_SERVER_ERROR;
            error_response(status, err.to_string(), None, Some("chat_template_error"))
        }
    }
}

/// Reject a prompt of `len` bytes before the costly tokenization if it is over the limit.
#[allow(clippy::result_large_err)]
fn check_prompt_size(state: &AppState, len: usize, param: &str) -> Result<(), Response> {
    let limit = state.max_prompt_bytes;
    if len <= limit {
        return Ok(());
    }
    Err(error_response(
        StatusCode::PAYLOAD_TOO_LARGE,
        format!("the prompt has {len} bytes, but this server accepts at most {limit}"),
        Some(param),
        Some("prompt_too_large"),
    ))
}

// The `Err` is a finished HTTP response that is returned once per request.
#[allow(clippy::result_large_err)]
fn parse_body<T>(body: Result<Json<T>, JsonRejection>) -> Result<T, Response> {
    body.map(|Json(req)| req).map_err(|rej| {
        let status = match &rej {
            JsonRejection::JsonDataError(_) => StatusCode::BAD_REQUEST,
            other => other.status(),
        };
        error_response(status, rej.body_text(), None, None)
    })
}

/// Sampling fields shared by both completion endpoints.
struct Sampling {
    max_tokens: Option<usize>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<i64>,
    repetition_penalty: Option<f32>,
    seed: Option<Seed>,
    stop: Option<Stop>,
    response_format: Option<ResponseFormat>,
}

/// The value of a sampling field, or an error that names it if it is outside `range`.
#[allow(clippy::result_large_err)]
fn in_range(
    name: &str,
    value: Option<f32>,
    default: f32,
    range: RangeInclusive<f32>,
) -> Result<f32, Response> {
    let value = value.unwrap_or(default);
    // Also false for values that are not finite.
    if range.contains(&value) {
        return Ok(value);
    }
    let (min, max) = range.into_inner();
    Err(bad_request(
        format!("'{name}' must be between {min} and {max}"),
        Some(name),
        None,
    ))
}

#[allow(clippy::result_large_err)]
fn submit(
    engine: &InferenceEngine,
    prompt_tokens: Vec<u32>,
    s: Sampling,
) -> Result<RequestHandle, Response> {
    if let Some(rf) = &s.response_format
        && !rf.is_supported()
    {
        return Err(unsupported("response_format"));
    }
    let json_constraint = match s.response_format.map(|rf| rf.to_constraint()).transpose() {
        Ok(constraint) => constraint.flatten(),
        Err(e) => {
            return Err(bad_request(
                format!("unsupported JSON Schema in 'response_format': {e}"),
                Some("response_format"),
                Some("unsupported_json_schema"),
            ));
        }
    };
    // The ranges of `temperature` and `top_p` are those of the OpenAI API.
    let defaults = SamplingParams::default();
    let temperature = in_range(
        "temperature",
        s.temperature,
        defaults.temperature,
        0.0..=2.0,
    )?;
    let top_p = in_range("top_p", s.top_p, defaults.top_p, 0.0..=1.0)?;
    let repetition_penalty = in_range(
        "repetition_penalty",
        s.repetition_penalty,
        defaults.repetition_penalty,
        0.01..=10.0,
    )?;
    let top_k = match s.top_k {
        None => defaults.top_k,
        // As in vLLM and llama.cpp, whose clients turn the filter off this way.
        Some(-1) => 0,
        Some(k) => usize::try_from(k).map_err(|_| {
            bad_request(
                "'top_k' must be at least 1, or 0 or -1 to turn it off",
                Some("top_k"),
                None,
            )
        })?,
    };
    let room = engine
        .max_request_tokens()
        .saturating_sub(prompt_tokens.len());
    let params = SamplingParams {
        max_tokens: s
            .max_tokens
            .unwrap_or_else(|| DEFAULT_MAX_TOKENS.min(room))
            .max(1),
        temperature,
        top_p,
        top_k,
        repetition_penalty,
        seed: s
            .seed
            .map(|Seed(seed)| seed)
            .unwrap_or_else(|| uuid::Uuid::new_v4().as_u64_pair().0),
        stop_sequences: s.stop.map(Stop::into_vec).unwrap_or_default(),
        json_constraint,
    };
    engine
        .submit(prompt_tokens, params)
        .map_err(|e| engine_error(&e))
}

/// Stream a request as server-sent events. `make_chunk` renders one chunk from new text or,
/// at the end, a finish reason.
fn stream_response(
    mut handle: RequestHandle,
    first_chunk: Option<serde_json::Value>,
    make_chunk: impl Fn(Option<String>, Option<&'static str>) -> serde_json::Value + Send + 'static,
) -> Response {
    // The task owns `handle`, so ending it cancels the request in the scheduler.
    let (sse_tx, sse_rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
    tokio::spawn(async move {
        let send = |data: String| sse_tx.send(Ok(Event::default().data(data))).is_ok();
        if let Some(chunk) = first_chunk
            && !send(chunk.to_string())
        {
            return;
        }
        loop {
            // Notice a disconnect even while the request is queued and produces no events.
            let ev = tokio::select! {
                () = sse_tx.closed() => return,
                ev = handle.next_event() => ev,
            };
            let failure = match ev {
                Some(StreamEvent::Token { text, .. }) => {
                    if !text.is_empty() && !send(make_chunk(Some(text), None).to_string()) {
                        return;
                    }
                    continue;
                }
                Some(StreamEvent::Done { finish_reason, .. }) => {
                    send(make_chunk(None, Some(finish_reason.as_openai_str())).to_string());
                    send("[DONE]".to_string());
                    return;
                }
                Some(StreamEvent::Error(msg)) => msg,
                None => EngineError::EngineClosed.to_string(),
            };
            let status = StatusCode::INTERNAL_SERVER_ERROR;
            send(error_body(status, &failure, None, None).to_string());
            return;
        }
    });

    Sse::new(UnboundedReceiverStream::new(sse_rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}

/// Wait for a request to finish and return its text, finish reason and usage.
async fn collect(mut handle: RequestHandle) -> Result<(String, &'static str, Usage), Response> {
    let mut text_out = String::new();
    loop {
        match handle.next_event().await {
            Some(StreamEvent::Token { text, .. }) => text_out.push_str(&text),
            Some(StreamEvent::Done {
                finish_reason,
                prompt_tokens,
                cached_prompt_tokens,
                completion_tokens,
                ..
            }) => {
                let usage = Usage {
                    prompt_tokens,
                    completion_tokens,
                    total_tokens: prompt_tokens + completion_tokens,
                    prompt_tokens_cached: (cached_prompt_tokens > 0)
                        .then_some(cached_prompt_tokens),
                };
                return Ok((text_out, finish_reason.as_openai_str(), usage));
            }
            Some(StreamEvent::Error(msg)) => {
                return Err(error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    msg,
                    None,
                    None,
                ));
            }
            // The scheduler died; the text so far is not a complete answer.
            None => return Err(engine_error(&EngineError::EngineClosed)),
        }
    }
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    body: Result<Json<ChatCompletionRequest>, JsonRejection>,
) -> Response {
    let req = match parse_body(body) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    if let Some(name) = find_unsupported(&req.extra) {
        return unsupported(name);
    }
    if req.messages.is_empty() {
        return bad_request("'messages' must not be empty", Some("messages"), None);
    }
    for m in &req.messages {
        if let Some((name, _)) = m.extra.iter().find(|(k, v)| *k != "name" && !v.is_null()) {
            return unsupported(&format!("messages.{name}"));
        }
    }
    if req.max_tokens.is_some() && req.max_completion_tokens.is_some() {
        return bad_request(
            "set only one of 'max_tokens' and 'max_completion_tokens'",
            Some("max_tokens"),
            None,
        );
    }

    let msgs: Vec<(String, String)> = req
        .messages
        .into_iter()
        .map(|m| (m.role, m.content))
        .collect();
    let prompt_len = msgs
        .iter()
        .map(|(role, content)| role.len() + content.len())
        .sum();
    if let Err(resp) = check_prompt_size(&state, prompt_len, "messages") {
        return resp;
    }
    let prompt_tokens = match state.engine.tokenizer().encode_chat(&msgs) {
        Ok(tokens) => tokens,
        Err(err) => return chat_error(&err),
    };
    let model = req
        .model
        .unwrap_or_else(|| state.engine.model_name().to_string());

    let sampling = Sampling {
        max_tokens: req.max_completion_tokens.or(req.max_tokens),
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: req.top_k,
        repetition_penalty: req.repetition_penalty,
        seed: req.seed,
        stop: req.stop,
        response_format: req.response_format,
    };
    let handle = match submit(&state.engine, prompt_tokens, sampling) {
        Ok(h) => h,
        Err(resp) => return resp,
    };
    let id = handle.id.clone();
    let created = unix_now();

    if req.stream.unwrap_or(false) {
        let chunk = move |delta: ChatDelta, finish_reason: Option<&'static str>| {
            serde_json::json!(ChatCompletionChunk {
                id: id.clone(),
                object: "chat.completion.chunk",
                created,
                model: model.clone(),
                choices: vec![ChatChunkChoice {
                    index: 0,
                    delta,
                    finish_reason,
                }],
            })
        };
        let first = chunk(
            ChatDelta {
                role: Some("assistant"),
                content: None,
            },
            None,
        );
        return stream_response(handle, Some(first), move |content, finish_reason| {
            let delta = ChatDelta {
                role: None,
                content,
            };
            chunk(delta, finish_reason)
        });
    }

    let (content, finish_reason, usage) = match collect(handle).await {
        Ok(done) => done,
        Err(resp) => return resp,
    };
    Json(ChatCompletionResponse {
        id,
        object: "chat.completion",
        created,
        model,
        choices: vec![ChatChoice {
            index: 0,
            message: ChatResponseMessage {
                role: "assistant",
                content,
            },
            finish_reason,
        }],
        usage,
    })
    .into_response()
}

async fn completions(
    State(state): State<Arc<AppState>>,
    body: Result<Json<CompletionRequest>, JsonRejection>,
) -> Response {
    let req = match parse_body(body) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    if let Some(name) = find_unsupported(&req.extra) {
        return unsupported(name);
    }
    if let Err(resp) = check_prompt_size(&state, req.prompt.len(), "prompt") {
        return resp;
    }
    let prompt_tokens = state.engine.tokenizer().encode(&req.prompt, true);
    let model = req
        .model
        .unwrap_or_else(|| state.engine.model_name().to_string());

    let sampling = Sampling {
        max_tokens: req.max_tokens,
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: req.top_k,
        repetition_penalty: req.repetition_penalty,
        seed: req.seed,
        stop: req.stop,
        response_format: req.response_format,
    };
    let handle = match submit(&state.engine, prompt_tokens, sampling) {
        Ok(h) => h,
        Err(resp) => return resp,
    };
    let id = handle.id.clone();
    let created = unix_now();

    if req.stream.unwrap_or(false) {
        return stream_response(handle, None, move |text, finish_reason| {
            serde_json::json!({
                "id": id,
                "object": "text_completion",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "text": text.unwrap_or_default(),
                    "finish_reason": finish_reason,
                }],
            })
        });
    }

    let (text, finish_reason, usage) = match collect(handle).await {
        Ok(done) => done,
        Err(resp) => return resp,
    };
    Json(CompletionResponse {
        id,
        object: "text_completion",
        created,
        model,
        choices: vec![CompletionChoice {
            index: 0,
            text,
            finish_reason,
        }],
        usage,
    })
    .into_response()
}
