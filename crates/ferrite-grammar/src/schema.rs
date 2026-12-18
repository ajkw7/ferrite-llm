use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Constraint applied during autoregressive decoding to guarantee valid JSON output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum JsonConstraint {
    AnyJson,
    JsonObject,
    JsonSchema(SchemaNode),
}

/// Supported subset of JSON Schema for constrained generation.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SchemaNode {
    Any,
    Null,
    Boolean,
    Integer,
    Number,
    String {
        enum_values: Option<Vec<String>>,
    },
    Array {
        items: Box<SchemaNode>,
    },
    Object {
        properties: BTreeMap<String, SchemaNode>,
        required: Vec<String>,
        additional_properties: bool,
    },
}

impl SchemaNode {
    /// Parse a standard JSON Schema document (`serde_json::Value`) into a `SchemaNode`.
    pub fn from_json_schema(val: &serde_json::Value) -> Self {
        if let Some(arr) = val.get("enum").and_then(|v| v.as_array()) {
            let vals: Vec<String> = arr
                .iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect();
            if !vals.is_empty() {
                return Self::String {
                    enum_values: Some(vals),
                };
            }
        }
        match val.get("type").and_then(|v| v.as_str()) {
            Some("null") => Self::Null,
            Some("boolean") => Self::Boolean,
            Some("integer") => Self::Integer,
            Some("number") => Self::Number,
            Some("string") => Self::String { enum_values: None },
            Some("array") => {
                let items = val
                    .get("items")
                    .map(Self::from_json_schema)
                    .unwrap_or(Self::Any);
                Self::Array {
                    items: Box::new(items),
                }
            }
            Some("object") => {
                let mut properties = BTreeMap::new();
                if let Some(props) = val.get("properties").and_then(|v| v.as_object()) {
                    for (k, v) in props {
                        properties.insert(k.clone(), Self::from_json_schema(v));
                    }
                }
                let required = val
                    .get("required")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_str().map(str::to_string))
                            .collect()
                    })
                    .unwrap_or_default();
                let additional_properties = val
                    .get("additionalProperties")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(properties.is_empty());
                Self::Object {
                    properties,
                    required,
                    additional_properties,
                }
            }
            _ => Self::Any,
        }
    }
}
