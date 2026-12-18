use std::collections::BTreeSet;
use std::hash::{Hash, Hasher};

use crate::schema::{JsonConstraint, SchemaNode};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Frame {
    Object {
        schema: SchemaNode,
        seen_keys: BTreeSet<String>,
        expect_key_or_end: bool,
        expect_colon: bool,
        expect_value: bool,
        expect_comma_or_end: bool,
        after_comma: bool,
        current_key: Option<String>,
    },
    Array {
        item_schema: SchemaNode,
        expect_value_or_end: bool,
        expect_comma_or_end: bool,
        after_comma: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ActiveToken {
    None,
    String {
        buf: String,
        escape: bool,
        is_key: bool,
        schema: SchemaNode,
    },
    Number {
        buf: String,
        integer_only: bool,
    },
    Literal {
        target: &'static [u8],
        pos: usize,
    },
}

/// Incremental byte-level JSON pushdown automaton with optional schema enforcement.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct JsonFsm {
    root_schema: SchemaNode,
    stack: Vec<Frame>,
    active: ActiveToken,
    started: bool,
    complete: bool,
}

impl JsonFsm {
    pub fn new(constraint: &JsonConstraint) -> Self {
        let root_schema = match constraint {
            JsonConstraint::AnyJson => SchemaNode::Any,
            JsonConstraint::JsonObject => SchemaNode::Object {
                properties: Default::default(),
                required: Default::default(),
                additional_properties: true,
            },
            JsonConstraint::JsonSchema(s) => s.clone(),
        };
        Self {
            root_schema,
            stack: Vec::new(),
            active: ActiveToken::None,
            started: false,
            complete: false,
        }
    }

    pub fn is_complete(&self) -> bool {
        self.complete && self.stack.is_empty() && matches!(self.active, ActiveToken::None)
    }

    /// Cheap state key for caching allowed-token masks in `GrammarMasker`.
    pub fn state_key(&self) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.hash(&mut h);
        h.finish()
    }

    pub fn can_accept_bytes(&self, bytes: &[u8]) -> bool {
        let mut clone = self.clone();
        clone.advance_bytes(bytes)
    }

    pub fn advance_bytes(&mut self, bytes: &[u8]) -> bool {
        for &b in bytes {
            if !self.step(b) {
                return false;
            }
        }
        true
    }

    fn current_value_schema(&self) -> Option<SchemaNode> {
        if !self.started {
            return Some(self.root_schema.clone());
        }
        match self.stack.last()? {
            Frame::Object {
                schema,
                expect_value,
                current_key,
                ..
            } if *expect_value => {
                if let (SchemaNode::Object { properties, .. }, Some(k)) = (schema, current_key) {
                    Some(properties.get(k).cloned().unwrap_or(SchemaNode::Any))
                } else {
                    Some(SchemaNode::Any)
                }
            }
            Frame::Array {
                item_schema,
                expect_value_or_end,
                ..
            } if *expect_value_or_end => Some(item_schema.clone()),
            _ => None,
        }
    }

    fn finish_value(&mut self) {
        if self.stack.is_empty() {
            self.complete = true;
            return;
        }
        if let Some(frame) = self.stack.last_mut() {
            match frame {
                Frame::Object {
                    expect_value,
                    expect_comma_or_end,
                    current_key,
                    ..
                } => {
                    *expect_value = false;
                    *expect_comma_or_end = true;
                    *current_key = None;
                }
                Frame::Array {
                    expect_value_or_end,
                    expect_comma_or_end,
                    ..
                } => {
                    *expect_value_or_end = false;
                    *expect_comma_or_end = true;
                }
            }
        }
    }

    fn can_close_object(schema: &SchemaNode, seen_keys: &BTreeSet<String>) -> bool {
        match schema {
            SchemaNode::Object { required, .. } => required.iter().all(|k| seen_keys.contains(k)),
            _ => true,
        }
    }

    fn has_remaining_keys(schema: &SchemaNode, seen_keys: &BTreeSet<String>) -> bool {
        match schema {
            SchemaNode::Object {
                properties,
                additional_properties,
                ..
            } => *additional_properties || properties.keys().any(|k| !seen_keys.contains(k)),
            _ => true,
        }
    }

    fn key_allowed(schema: &SchemaNode, seen_keys: &BTreeSet<String>, key: &str, final_key: bool) -> bool {
        if final_key && seen_keys.contains(key) {
            return false;
        }
        match schema {
            SchemaNode::Object {
                properties,
                additional_properties,
                ..
            } => {
                if properties.is_empty() && *additional_properties {
                    return true;
                }
                if final_key {
                    properties.contains_key(key) || *additional_properties
                } else {
                    *additional_properties
                        || properties
                            .keys()
                            .any(|pk| pk.starts_with(key) && !seen_keys.contains(pk))
                }
            }
            _ => true,
        }
    }

    fn string_value_allowed(schema: &SchemaNode, val: &str, final_str: bool) -> bool {
        if let SchemaNode::String {
            enum_values: Some(vals),
        } = schema
        {
            if final_str {
                vals.iter().any(|e| e == val)
            } else {
                vals.iter().any(|e| e.starts_with(val))
            }
        } else {
            true
        }
    }

    fn step(&mut self, b: u8) -> bool {
        // Handle active token continuation first.
        match std::mem::replace(&mut self.active, ActiveToken::None) {
            ActiveToken::String {
                mut buf,
                escape,
                is_key,
                schema,
            } => {
                if escape {
                    if matches!(b, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') {
                        buf.push('\\');
                        buf.push(b as char);
                        self.active = ActiveToken::String {
                            buf,
                            escape: false,
                            is_key,
                            schema,
                        };
                        return true;
                    }
                    return false;
                }
                if b == b'\\' {
                    let allow_escape = if is_key {
                        matches!(
                            self.stack.last(),
                            Some(Frame::Object {
                                schema: SchemaNode::Object {
                                    additional_properties: true,
                                    ..
                                },
                                ..
                            })
                        )
                    } else {
                        !matches!(
                            schema,
                            SchemaNode::String {
                                enum_values: Some(_)
                            }
                        )
                    };
                    if !allow_escape {
                        return false;
                    }
                    self.active = ActiveToken::String {
                        buf,
                        escape: true,
                        is_key,
                        schema,
                    };
                    return true;
                }
                if b == b'"' {
                    if is_key {
                        let Some(Frame::Object {
                            schema: obj_schema,
                            seen_keys,
                            expect_key_or_end,
                            expect_colon,
                            current_key,
                            ..
                        }) = self.stack.last_mut()
                        else {
                            return false;
                        };
                        if !Self::key_allowed(obj_schema, seen_keys, &buf, true) {
                            return false;
                        }
                        seen_keys.insert(buf.clone());
                        *current_key = Some(buf);
                        *expect_key_or_end = false;
                        *expect_colon = true;
                        return true;
                    }
                    if !Self::string_value_allowed(&schema, &buf, true) {
                        return false;
                    }
                    self.finish_value();
                    return true;
                }
                // Disallow raw ASCII control characters inside JSON strings.
                if !(0x20..=0x7E).contains(&b) {
                    return false;
                }
                buf.push(b as char);
                if is_key {
                    let Some(Frame::Object {
                        schema: obj_schema,
                        seen_keys,
                        ..
                    }) = self.stack.last()
                    else {
                        return false;
                    };
                    if !Self::key_allowed(obj_schema, seen_keys, &buf, false) {
                        return false;
                    }
                } else if !Self::string_value_allowed(&schema, &buf, false) {
                    return false;
                }
                self.active = ActiveToken::String {
                    buf,
                    escape: false,
                    is_key,
                    schema,
                };
                return true;
            }
            ActiveToken::Number {
                mut buf,
                integer_only,
            } => {
                let valid_cont = b.is_ascii_digit()
                    || (!integer_only && b == b'.' && !buf.contains('.') && !buf.contains('e') && !buf.contains('E'))
                    || (!integer_only && matches!(b, b'e' | b'E') && !buf.contains('e') && !buf.contains('E'))
                    || (!integer_only && matches!(b, b'+' | b'-') && buf.ends_with(['e', 'E']));

                if valid_cont {
                    // Reject leading zeros like "00" or "-00"
                    if (buf == "0" || buf == "-0") && b.is_ascii_digit() {
                        return false;
                    }
                    // Reject "-" followed immediately by non-digit
                    if buf == "-" && !b.is_ascii_digit() {
                        return false;
                    }
                    buf.push(b as char);
                    self.active = ActiveToken::Number { buf, integer_only };
                    return true;
                }

                // Close the number if it ends on a valid digit.
                if !buf.ends_with(|c: char| c.is_ascii_digit()) {
                    return false;
                }
                self.finish_value();
                // Fall through to process `b` in the parent context.
            }
            ActiveToken::Literal { target, pos } => {
                if target.get(pos) == Some(&b) {
                    if pos + 1 == target.len() {
                        self.finish_value();
                    } else {
                        self.active = ActiveToken::Literal {
                            target,
                            pos: pos + 1,
                        };
                    }
                    return true;
                }
                return false;
            }
            ActiveToken::None => {}
        }

        // Disallow insignificant whitespace outside active tokens so constrained
        // generation emits compact JSON without spinning on whitespace loops.
        if matches!(b, b' ' | b'\n' | b'\r' | b'\t') {
            return false;
        }

        if self.complete {
            return false;
        }

        // Context-specific structural transitions.
        if let Some(frame) = self.stack.last_mut() {
            match frame {
                Frame::Object {
                    schema,
                    seen_keys,
                    expect_key_or_end,
                    expect_colon,
                    expect_comma_or_end,
                    expect_value,
                    after_comma,
                    ..
                } => {
                    if *expect_colon {
                        if b == b':' {
                            *expect_colon = false;
                            *expect_value = true;
                            return true;
                        }
                        return false;
                    }
                    if *expect_key_or_end {
                        if b == b'"' && Self::has_remaining_keys(schema, seen_keys) {
                            *after_comma = false;
                            self.active = ActiveToken::String {
                                buf: String::new(),
                                escape: false,
                                is_key: true,
                                schema: SchemaNode::Any,
                            };
                            return true;
                        }
                        if b == b'}' && !*after_comma && Self::can_close_object(schema, seen_keys) {
                            self.stack.pop();
                            self.finish_value();
                            return true;
                        }
                        return false;
                    }
                    if *expect_comma_or_end {
                        if b == b',' && Self::has_remaining_keys(schema, seen_keys) {
                            *expect_comma_or_end = false;
                            *expect_key_or_end = true;
                            *after_comma = true;
                            return true;
                        }
                        if b == b'}' && Self::can_close_object(schema, seen_keys) {
                            self.stack.pop();
                            self.finish_value();
                            return true;
                        }
                        return false;
                    }
                }
                Frame::Array {
                    expect_value_or_end,
                    expect_comma_or_end,
                    after_comma,
                    ..
                } => {
                    if *expect_value_or_end && b == b']' && !*after_comma {
                        self.stack.pop();
                        self.finish_value();
                        return true;
                    }
                    if *expect_comma_or_end {
                        if b == b',' {
                            *expect_comma_or_end = false;
                            *expect_value_or_end = true;
                            *after_comma = true;
                            return true;
                        }
                        if b == b']' {
                            self.stack.pop();
                            self.finish_value();
                            return true;
                        }
                        return false;
                    }
                }
            }
        }

        // Start a value according to the active schema node.
        let Some(schema) = self.current_value_schema() else {
            return false;
        };
        self.started = true;

        match (b, &schema) {
            (b'{', SchemaNode::Any | SchemaNode::Object { .. }) => {
                self.stack.push(Frame::Object {
                    schema,
                    seen_keys: BTreeSet::new(),
                    expect_key_or_end: true,
                    expect_colon: false,
                    expect_value: false,
                    expect_comma_or_end: false,
                    after_comma: false,
                    current_key: None,
                });
                true
            }
            (b'[', SchemaNode::Any) => {
                self.stack.push(Frame::Array {
                    item_schema: SchemaNode::Any,
                    expect_value_or_end: true,
                    expect_comma_or_end: false,
                    after_comma: false,
                });
                true
            }
            (b'[', SchemaNode::Array { items }) => {
                self.stack.push(Frame::Array {
                    item_schema: (**items).clone(),
                    expect_value_or_end: true,
                    expect_comma_or_end: false,
                    after_comma: false,
                });
                true
            }
            (b'"', SchemaNode::Any | SchemaNode::String { .. }) => {
                self.active = ActiveToken::String {
                    buf: String::new(),
                    escape: false,
                    is_key: false,
                    schema,
                };
                true
            }
            (b'-' | b'0'..=b'9', SchemaNode::Any | SchemaNode::Number) => {
                self.active = ActiveToken::Number {
                    buf: (b as char).to_string(),
                    integer_only: false,
                };
                true
            }
            (b'-' | b'0'..=b'9', SchemaNode::Integer) => {
                self.active = ActiveToken::Number {
                    buf: (b as char).to_string(),
                    integer_only: true,
                };
                true
            }
            (b't', SchemaNode::Any | SchemaNode::Boolean) => {
                self.active = ActiveToken::Literal {
                    target: b"true",
                    pos: 1,
                };
                true
            }
            (b'f', SchemaNode::Any | SchemaNode::Boolean) => {
                self.active = ActiveToken::Literal {
                    target: b"false",
                    pos: 1,
                };
                true
            }
            (b'n', SchemaNode::Any | SchemaNode::Null) => {
                self.active = ActiveToken::Literal {
                    target: b"null",
                    pos: 1,
                };
                true
            }
            _ => false,
        }
    }
}
