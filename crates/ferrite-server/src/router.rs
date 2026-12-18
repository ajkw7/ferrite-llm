use std::convert::Infallible;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::{StatusCode, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use ferrite_engine::{InferenceEngine, SamplingParams, StreamEvent};
use futures_util::stream::StreamExt;
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::api::{
    ChatChoice, ChatChunkChoice, ChatCompletionChunk, ChatCompletionRequest,
    ChatCompletionResponse, ChatDelta, ChatResponseMessage, CompletionChoice, CompletionRequest,
    CompletionResponse, ModelEntry, ModelsResponse, Usage,
};

pub struct AppState {
    pub engine: InferenceEngine,
}

pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .with_state(state)
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

async fn health() -> Json<serde_json::Value> {
    Json(serde_json::json!({ "status": "ok" }))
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

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    let msgs: Vec<(String, String)> = req
        .messages
        .into_iter()
        .map(|m| (m.role, m.content))
        .collect();
    let prompt = state.engine.tokenizer().format_chat(&msgs);
    let prompt_tokens = state.engine.tokenizer().encode(&prompt, true);
    let model_name = req
        .model
        .unwrap_or_else(|| state.engine.model_name().to_string());

    let params = SamplingParams {
        max_tokens: req.max_tokens.max(1),
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: req.top_k,
        repetition_penalty: req.repetition_penalty,
        seed: req.seed.unwrap_or(42),
        stop_sequences: req.stop,
        json_constraint: req.response_format.and_then(|rf| rf.to_constraint()),
    };

    let mut handle = match state.engine.submit(prompt_tokens, params) {
        Ok(h) => h,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "error": { "message": e.to_string() } })),
            )
                .into_response();
        }
    };

    if req.stream {
        let id = handle.id.clone();
        let created = unix_now();
        // Move `handle` into a proxy task/channel so dropping the HTTP stream drops `handle`
        // and triggers automatic request cancellation in the scheduler.
        let (sse_tx, sse_rx) = tokio::sync::mpsc::unbounded_channel::<Result<Event, Infallible>>();
        tokio::spawn(async move {
            let first_chunk = ChatCompletionChunk {
                id: id.clone(),
                object: "chat.completion.chunk",
                created,
                model: model_name.clone(),
                choices: vec![ChatChunkChoice {
                    index: 0,
                    delta: ChatDelta {
                        role: Some("assistant"),
                        content: None,
                    },
                    finish_reason: None,
                }],
            };
            if let Ok(json) = serde_json::to_string(&first_chunk) {
                let _ = sse_tx.send(Ok(Event::default().data(json)));
            }

            while let Some(ev) = handle.next_event().await {
                if sse_tx.is_closed() {
                    // Client disconnected; dropping `handle` cancels generation immediately.
                    drop(handle);
                    return;
                }
                match ev {
                    StreamEvent::Token { text, .. } => {
                        let chunk = ChatCompletionChunk {
                            id: id.clone(),
                            object: "chat.completion.chunk",
                            created,
                            model: model_name.clone(),
                            choices: vec![ChatChunkChoice {
                                index: 0,
                                delta: ChatDelta {
                                    role: None,
                                    content: Some(text),
                                },
                                finish_reason: None,
                            }],
                        };
                        if let Ok(json) = serde_json::to_string(&chunk)
                            && sse_tx.send(Ok(Event::default().data(json))).is_err()
                        {
                            drop(handle);
                            return;
                        }
                    }
                    StreamEvent::Done { finish_reason, .. } => {
                        let chunk = ChatCompletionChunk {
                            id: id.clone(),
                            object: "chat.completion.chunk",
                            created,
                            model: model_name.clone(),
                            choices: vec![ChatChunkChoice {
                                index: 0,
                                delta: ChatDelta {
                                    role: None,
                                    content: None,
                                },
                                finish_reason: Some(finish_reason.as_openai_str()),
                            }],
                        };
                        if let Ok(json) = serde_json::to_string(&chunk) {
                            let _ = sse_tx.send(Ok(Event::default().data(json)));
                        }
                        let _ = sse_tx.send(Ok(Event::default().data("[DONE]")));
                        break;
                    }
                    StreamEvent::Error(msg) => {
                        let _ = sse_tx.send(Ok(Event::default().data(
                            serde_json::json!({ "error": msg }).to_string(),
                        )));
                        break;
                    }
                }
            }
        });

        let stream = UnboundedReceiverStream::new(sse_rx).map(|r| r);
        return Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response();
    }

    let id = handle.id.clone();
    let created = unix_now();
    let mut content = String::new();
    let mut finish_reason = "stop";
    let mut prompt_tok = 0usize;
    let mut cached_tok = 0usize;
    let mut completion_tok = 0usize;

    while let Some(ev) = handle.next_event().await {
        match ev {
            StreamEvent::Token { text, .. } => content.push_str(&text),
            StreamEvent::Done {
                finish_reason: fr,
                prompt_tokens,
                cached_prompt_tokens,
                completion_tokens,
                ..
            } => {
                finish_reason = fr.as_openai_str();
                prompt_tok = prompt_tokens;
                cached_tok = cached_prompt_tokens;
                completion_tok = completion_tokens;
                break;
            }
            StreamEvent::Error(msg) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({ "error": { "message": msg } })),
                )
                    .into_response();
            }
        }
    }

    Json(ChatCompletionResponse {
        id,
        object: "chat.completion",
        created,
        model: model_name,
        choices: vec![ChatChoice {
            index: 0,
            message: ChatResponseMessage {
                role: "assistant",
                content,
            },
            finish_reason,
        }],
        usage: Usage {
            prompt_tokens: prompt_tok,
            completion_tokens: completion_tok,
            total_tokens: prompt_tok + completion_tok,
            prompt_tokens_cached: if cached_tok > 0 {
                Some(cached_tok)
            } else {
                None
            },
        },
    })
    .into_response()
}

async fn completions(
    State(state): State<Arc<AppState>>,
    Json(req): Json<CompletionRequest>,
) -> Response {
    let prompt_tokens = state.engine.tokenizer().encode(&req.prompt, true);
    let model_name = req
        .model
        .unwrap_or_else(|| state.engine.model_name().to_string());

    let params = SamplingParams {
        max_tokens: req.max_tokens.max(1),
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: req.top_k,
        repetition_penalty: req.repetition_penalty,
        seed: req.seed.unwrap_or(42),
        stop_sequences: req.stop,
        json_constraint: req.response_format.and_then(|rf| rf.to_constraint()),
    };

    let mut handle = match state.engine.submit(prompt_tokens, params) {
        Ok(h) => h,
        Err(e) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({ "error": { "message": e.to_string() } })),
            )
                .into_response();
        }
    };

    let id = handle.id.clone();
    let created = unix_now();
    let mut text_out = String::new();
    let mut finish_reason = "stop";
    let mut prompt_tok = 0usize;
    let mut cached_tok = 0usize;
    let mut completion_tok = 0usize;

    while let Some(ev) = handle.next_event().await {
        match ev {
            StreamEvent::Token { text, .. } => text_out.push_str(&text),
            StreamEvent::Done {
                finish_reason: fr,
                prompt_tokens,
                cached_prompt_tokens,
                completion_tokens,
                ..
            } => {
                finish_reason = fr.as_openai_str();
                prompt_tok = prompt_tokens;
                cached_tok = cached_prompt_tokens;
                completion_tok = completion_tokens;
                break;
            }
            StreamEvent::Error(msg) => {
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(serde_json::json!({ "error": { "message": msg } })),
                )
                    .into_response();
            }
        }
    }

    Json(CompletionResponse {
        id,
        object: "text_completion",
        created,
        model: model_name,
        choices: vec![CompletionChoice {
            index: 0,
            text: text_out,
            finish_reason,
        }],
        usage: Usage {
            prompt_tokens: prompt_tok,
            completion_tokens: completion_tok,
            total_tokens: prompt_tok + completion_tok,
            prompt_tokens_cached: if cached_tok > 0 {
                Some(cached_tok)
            } else {
                None
            },
        },
    })
    .into_response()
}
