use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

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

/// Keywords that describe a schema without restricting the value. `$defs` and `definitions` only
/// matter through `$ref`, which is not supported.
const ANNOTATIONS: &[&str] = &[
    "$comment",
    "$defs",
    "$id",
    "$schema",
    "default",
    "definitions",
    "deprecated",
    "description",
    "examples",
    "readOnly",
    "title",
    "writeOnly",
];

/// Keywords that [`SchemaNode::from_json_schema`] enforces.
const CONSTRAINTS: &[&str] = &[
    "additionalProperties",
    "enum",
    "items",
    "properties",
    "required",
    "type",
];

/// Most subschemas, enum values and `required` entries together. All limits are well above those
/// of OpenAI: 5000 properties, 1000 enum values and 10 levels.
const MAX_ITEMS: usize = 20_000;

/// Most bytes in property names, `required` and enum values together.
const MAX_TEXT_BYTES: usize = 256 * 1024;

/// Most levels of schemas inside the root schema.
const MAX_DEPTH: usize = 64;

/// What is left of [`MAX_ITEMS`] and [`MAX_TEXT_BYTES`] while a schema is parsed.
struct Budget {
    items: usize,
    text_bytes: usize,
}

impl Budget {
    fn take(&mut self, items: usize, text_bytes: usize) -> Result<(), String> {
        let Some(items) = self.items.checked_sub(items) else {
            return Err(format!(
                "the schema is too large: this server accepts at most {MAX_ITEMS} subschemas, \
                 enum values and required keys"
            ));
        };
        let Some(text_bytes) = self.text_bytes.checked_sub(text_bytes) else {
            return Err(format!(
                "the schema is too large: this server accepts at most {MAX_TEXT_BYTES} bytes of \
                 property names and enum values"
            ));
        };
        *self = Self { items, text_bytes };
        Ok(())
    }

    fn take_strings(&mut self, strings: &[String]) -> Result<(), String> {
        self.take(strings.len(), strings.iter().map(String::len).sum())
    }
}

/// A JSON Schema that cannot be enforced during decoding.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{reason} (at {path})")]
pub struct SchemaError {
    /// JSON pointer to the offending schema, starting with `#`.
    pub path: String,
    pub reason: String,
}

impl SchemaError {
    fn new(reason: String) -> Self {
        Self {
            path: "#".to_string(),
            reason,
        }
    }

    /// The same error seen from the schema that holds the offending one under `key`. Paths are
    /// only built for errors, because long names could make them expensive.
    fn inside(mut self, key: &str) -> Self {
        self.path.insert_str(1, &format!("/{key}"));
        self
    }
}

impl SchemaNode {
    /// Parse a standard JSON Schema document (`serde_json::Value`) into a `SchemaNode`.
    ///
    /// Anything that cannot be enforced is an error, so output never silently breaks the schema.
    /// The output may be narrower than the schema: a schema with `properties` but no `type` gives
    /// an object, and undeclared properties are only generated if the schema asks for them.
    /// Very large and very deep schemas are errors too.
    pub fn from_json_schema(val: &Value) -> Result<Self, SchemaError> {
        let mut budget = Budget {
            items: MAX_ITEMS,
            text_bytes: MAX_TEXT_BYTES,
        };
        Self::parse(val, 0, &mut budget)
    }

    fn parse(val: &Value, depth: usize, budget: &mut Budget) -> Result<Self, SchemaError> {
        let err = SchemaError::new;
        if depth > MAX_DEPTH {
            return Err(err(format!(
                "the schema is nested too deeply: this server accepts at most {MAX_DEPTH} levels"
            )));
        }
        budget.take(1, 0).map_err(err)?;
        let schema = match val {
            Value::Bool(true) => return Ok(Self::Any),
            Value::Object(o) => o,
            _ => return Err(err("expected a schema object".to_string())),
        };
        if let Some(key) = schema
            .keys()
            .find(|k| !ANNOTATIONS.contains(&k.as_str()) && !CONSTRAINTS.contains(&k.as_str()))
        {
            return Err(err(format!("unsupported keyword '{key}'")));
        }
        let declared_type = match schema.get("type") {
            None => None,
            Some(Value::String(s)) => Some(s.as_str()),
            Some(_) => return Err(err("'type' must be a single type name".to_string())),
        };

        if let Some(values) = schema.get("enum") {
            if declared_type.is_some_and(|t| t != "string") {
                return Err(err("'enum' is only supported for strings".to_string()));
            }
            let values = string_list(values)
                .filter(|v| !v.is_empty())
                .ok_or_else(|| err("'enum' must be a non-empty list of strings".to_string()))?;
            budget.take_strings(&values).map_err(err)?;
            if let Some(v) = values.iter().find(|v| !is_expressible(v)) {
                return Err(err(format!("unsupported control character in {v:?}")));
            }
            return Ok(Self::String {
                enum_values: Some(values),
            });
        }

        let has = |keys: &[&str]| keys.iter().any(|k| schema.contains_key(*k));
        let type_name = match declared_type {
            Some(t) => t,
            None if has(&["properties", "required", "additionalProperties"]) => "object",
            None if has(&["items"]) => "array",
            None => return Ok(Self::Any),
        };
        match type_name {
            "null" => Ok(Self::Null),
            "boolean" => Ok(Self::Boolean),
            "integer" => Ok(Self::Integer),
            "number" => Ok(Self::Number),
            "string" => Ok(Self::String { enum_values: None }),
            "array" => {
                let items = match schema.get("items") {
                    Some(v) => Self::parse(v, depth + 1, budget).map_err(|e| e.inside("items"))?,
                    None => Self::Any,
                };
                Ok(Self::Array {
                    items: Box::new(items),
                })
            }
            "object" => {
                let mut properties = BTreeMap::new();
                match schema.get("properties") {
                    None => {}
                    Some(Value::Object(props)) => {
                        for (k, v) in props {
                            if !is_expressible(k) {
                                return Err(err(format!("unsupported control character in {k:?}")));
                            }
                            budget.take(0, k.len()).map_err(err)?;
                            let node = Self::parse(v, depth + 1, budget)
                                .map_err(|e| e.inside(k).inside("properties"))?;
                            properties.insert(k.clone(), node);
                        }
                    }
                    Some(_) => return Err(err("'properties' must be an object".to_string())),
                }
                let required = match schema.get("required") {
                    None => Vec::new(),
                    Some(v) => string_list(v)
                        .ok_or_else(|| err("'required' must be a list of strings".to_string()))?,
                };
                budget.take_strings(&required).map_err(err)?;
                if let Some(k) = required.iter().find(|k| !is_expressible(k)) {
                    return Err(err(format!("unsupported control character in {k:?}")));
                }
                let undeclared = required.iter().find(|k| !properties.contains_key(*k));
                let additional_properties = match schema.get("additionalProperties") {
                    None => properties.is_empty() || undeclared.is_some(),
                    Some(Value::Bool(b)) => *b,
                    Some(v) => match Self::parse(v, depth + 1, budget)
                        .map_err(|e| e.inside("additionalProperties"))?
                    {
                        Self::Any => true,
                        _ => {
                            return Err(err(
                                "'additionalProperties' must be true or false".to_string()
                            ));
                        }
                    },
                };
                if let Some(k) = undeclared.filter(|_| !additional_properties) {
                    return Err(err(format!(
                        "required property '{k}' is not declared, and 'additionalProperties' is false"
                    )));
                }
                Ok(Self::Object {
                    properties,
                    required,
                    additional_properties,
                })
            }
            other => Err(err(format!("unknown type '{other}'"))),
        }
    }
}

fn string_list(val: &Value) -> Option<Vec<String>> {
    val.as_array()?
        .iter()
        .map(|v| v.as_str().map(str::to_string))
        .collect()
}

/// Control characters without a short escape would need `\u`, which is never generated.
fn is_expressible(s: &str) -> bool {
    s.chars()
        .all(|c| c >= ' ' || matches!(c, '\u{8}' | '\u{c}' | '\n' | '\r' | '\t'))
}
