use ferrite_grammar::{JsonConstraint, SchemaError, SchemaNode};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

#[derive(Debug, Clone, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// The OpenAI `stop` field: one string or a list of strings.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum Stop {
    One(String),
    Many(Vec<String>),
}

impl Stop {
    pub fn into_vec(self) -> Vec<String> {
        match self {
            Self::One(s) => vec![s],
            Self::Many(v) => v,
        }
    }
}

/// The OpenAI `seed` field: a signed 64-bit integer. Unsigned ones are accepted too.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(try_from = "serde_json::Number")]
pub struct Seed(pub u64);

impl TryFrom<serde_json::Number> for Seed {
    type Error = &'static str;

    fn try_from(n: serde_json::Number) -> Result<Self, Self::Error> {
        n.as_u64()
            // Distinct seeds stay distinct.
            .or_else(|| n.as_i64().map(i64::cast_unsigned))
            .map(Self)
            .ok_or("'seed' must be a 64-bit integer")
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ResponseFormat {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub json_schema: Option<JsonSchemaWrapper>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct JsonSchemaWrapper {
    #[serde(default)]
    pub schema: Option<serde_json::Value>,
}

impl ResponseFormat {
    pub fn is_supported(&self) -> bool {
        matches!(self.kind.as_str(), "text" | "json_object" | "json_schema")
    }

    pub fn to_constraint(&self) -> Result<Option<JsonConstraint>, SchemaError> {
        Ok(match self.kind.as_str() {
            "json_object" => Some(JsonConstraint::JsonObject),
            "json_schema" => {
                if let Some(schema_val) = self.json_schema.as_ref().and_then(|w| w.schema.as_ref())
                {
                    Some(JsonConstraint::JsonSchema(SchemaNode::from_json_schema(
                        schema_val,
                    )?))
                } else {
                    Some(JsonConstraint::AnyJson)
                }
            }
            _ => None,
        })
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<i64>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub seed: Option<Seed>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stop: Option<Stop>,
    #[serde(default)]
    pub response_format: Option<ResponseFormat>,
    /// Every field this server does not implement; see [`find_unsupported`].
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub prompt: String,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<i64>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub seed: Option<Seed>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stop: Option<Stop>,
    #[serde(default)]
    pub response_format: Option<ResponseFormat>,
    /// Every field this server does not implement; see [`find_unsupported`].
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Return the first request field that would change the result but is not implemented.
/// Known OpenAI fields set to a value that has no effect are accepted.
pub fn find_unsupported(extra: &Map<String, Value>) -> Option<&str> {
    extra
        .iter()
        .find(|(name, value)| !has_no_effect(name, value))
        .map(|(name, _)| name.as_str())
}

fn has_no_effect(name: &str, value: &Value) -> bool {
    if value.is_null() {
        return true;
    }
    match name {
        "n" | "best_of" => value.as_u64() == Some(1),
        "presence_penalty" | "frequency_penalty" | "top_logprobs" => value.as_f64() == Some(0.0),
        "logprobs" | "echo" | "store" => value.as_bool() == Some(false),
        "tools" | "functions" => value.as_array().is_some_and(Vec::is_empty),
        "tool_choice" | "function_call" => matches!(value.as_str(), Some("none" | "auto")),
        "logit_bias" => value.as_object().is_some_and(Map::is_empty),
        "suffix" => value.as_str() == Some(""),
        "service_tier" => matches!(value.as_str(), Some("auto" | "default")),
        "stream_options" => value.as_object().is_some_and(|o| {
            o.iter()
                .all(|(k, v)| k == "include_usage" && v.as_bool() == Some(false))
        }),
        // Only meaningful with tools, which are rejected above, or purely informational.
        "parallel_tool_calls" | "user" | "metadata" | "safety_identifier" | "prompt_cache_key" => {
            true
        }
        _ => false,
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_cached: Option<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: Usage,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatChoice {
    pub index: usize,
    pub message: ChatResponseMessage,
    pub finish_reason: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatResponseMessage {
    pub role: &'static str,
    pub content: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatChunkChoice>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatChunkChoice {
    pub index: usize,
    pub delta: ChatDelta,
    pub finish_reason: Option<&'static str>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub model: String,
    pub choices: Vec<CompletionChoice>,
    pub usage: Usage,
}

#[derive(Debug, Clone, Serialize)]
pub struct CompletionChoice {
    pub index: usize,
    pub text: String,
    pub finish_reason: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelsResponse {
    pub object: &'static str,
    pub data: Vec<ModelEntry>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelEntry {
    pub id: String,
    pub object: &'static str,
    pub owned_by: &'static str,
}
