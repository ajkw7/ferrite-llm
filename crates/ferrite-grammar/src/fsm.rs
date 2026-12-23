use std::collections::BTreeSet;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use sha2::{Digest, Sha256};

use crate::schema::{JsonConstraint, SchemaNode};

/// Escape letters accepted after a backslash and the byte each one stands for.
const ESCAPES: [(u8, u8); 8] = [
    (b'"', b'"'),
    (b'\\', b'\\'),
    (b'/', b'/'),
    (b'b', 0x08),
    (b'f', 0x0C),
    (b'n', b'\n'),
    (b'r', b'\r'),
    (b't', b'\t'),
];

/// Index into [`Grammar::nodes`].
type NodeId = usize;

/// The node of a value without constraints, in every grammar.
const ANY: NodeId = 0;

#[derive(Debug)]
enum Node {
    Any,
    Null,
    Boolean,
    Integer,
    Number,
    String {
        /// Sorted.
        enum_values: Option<Vec<String>>,
    },
    Array {
        items: NodeId,
    },
    Object {
        /// Sorted by name.
        properties: Vec<(String, NodeId)>,
        /// Sorted, without duplicates.
        required: Vec<String>,
        additional_properties: bool,
    },
}

/// A schema laid out for lookups. All states of a request share it.
#[derive(Debug)]
struct Grammar {
    nodes: Vec<Node>,
    root: NodeId,
    /// SHA-256 of the schema, so that comparing grammars does not walk them.
    digest: [u8; 32],
}

/// Feeds `Hash` implementations, which are unambiguous byte streams, to SHA-256.
struct DigestHasher(Sha256);

impl Hasher for DigestHasher {
    fn write(&mut self, bytes: &[u8]) {
        self.0.update(bytes);
    }

    /// Not used: the whole digest is taken instead.
    fn finish(&self) -> u64 {
        0
    }
}

impl Grammar {
    fn new(root_schema: &SchemaNode) -> Self {
        let mut hasher = DigestHasher(Sha256::new());
        root_schema.hash(&mut hasher);
        let mut grammar = Self {
            nodes: vec![Node::Any],
            root: ANY,
            digest: hasher.0.finalize().into(),
        };
        grammar.root = grammar.add(root_schema);
        grammar
    }

    fn add(&mut self, schema: &SchemaNode) -> NodeId {
        let node = match schema {
            SchemaNode::Any => return ANY,
            SchemaNode::Null => Node::Null,
            SchemaNode::Boolean => Node::Boolean,
            SchemaNode::Integer => Node::Integer,
            SchemaNode::Number => Node::Number,
            SchemaNode::String { enum_values } => Node::String {
                enum_values: enum_values.clone().map(|mut vals| {
                    vals.sort_unstable();
                    vals
                }),
            },
            SchemaNode::Array { items } => Node::Array {
                items: self.add(items),
            },
            SchemaNode::Object {
                properties,
                required,
                additional_properties,
            } => {
                let mut required = required.clone();
                required.sort_unstable();
                required.dedup();
                Node::Object {
                    // A `BTreeMap` iterates in order.
                    properties: properties
                        .iter()
                        .map(|(k, v)| (k.clone(), self.add(v)))
                        .collect(),
                    required,
                    additional_properties: *additional_properties,
                }
            }
        };
        self.nodes.push(node);
        self.nodes.len() - 1
    }

    fn enum_values(&self, node: NodeId) -> Option<&[String]> {
        match &self.nodes[node] {
            Node::String { enum_values } => enum_values.as_deref(),
            _ => None,
        }
    }

    /// Declared properties, required keys and whether other keys are allowed.
    fn object(&self, node: NodeId) -> (&[(String, NodeId)], &[String], bool) {
        match &self.nodes[node] {
            Node::Object {
                properties,
                required,
                additional_properties,
            } => (properties, required, *additional_properties),
            _ => (&[], &[], true),
        }
    }

    /// The schema of property `key` if it is declared.
    fn property(&self, object: NodeId, key: &str) -> Option<NodeId> {
        let (properties, _, _) = self.object(object);
        let at = properties
            .binary_search_by(|(k, _)| k.as_str().cmp(key))
            .ok()?;
        Some(properties[at].1)
    }
}

/// The part of the sorted `items` whose names are at least `prefix`; those that start with it
/// come first.
fn from_prefix<'a, T>(items: &'a [T], prefix: &[u8], name: impl Fn(&T) -> &str) -> &'a [T] {
    &items[items.partition_point(|i| name(i).as_bytes() < prefix)..]
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Frame {
    Object {
        schema: NodeId,
        /// Shared, because states are cloned for every token of the vocabulary.
        seen_keys: Arc<BTreeSet<String>>,
        /// Required keys that are not in `seen_keys`.
        missing_required: usize,
        /// Declared properties that are not in `seen_keys`.
        unseen_properties: usize,
        /// Schema of the value that belongs to the newest key, otherwise [`ANY`].
        value_schema: NodeId,
        expect_key_or_end: bool,
        expect_colon: bool,
        expect_value: bool,
        expect_comma_or_end: bool,
        after_comma: bool,
    },
    Array {
        item_schema: NodeId,
        expect_value_or_end: bool,
        expect_comma_or_end: bool,
        after_comma: bool,
    },
}

/// What a number consists of so far.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum NumberPart {
    Minus,
    /// A single leading zero, which no digit may follow.
    Zero,
    Integer,
    Point,
    Fraction,
    ExponentMark,
    ExponentSign,
    Exponent,
}

impl NumberPart {
    fn start(b: u8) -> Self {
        match b {
            b'-' => Self::Minus,
            b'0' => Self::Zero,
            _ => Self::Integer,
        }
    }

    /// The state after one more byte, or `None` if it cannot continue the number.
    fn next(self, b: u8, integer_only: bool) -> Option<Self> {
        match (self, b) {
            (Self::Minus, b'0') => Some(Self::Zero),
            (Self::Minus | Self::Integer, b'0'..=b'9') => Some(Self::Integer),
            (Self::Point | Self::Fraction, b'0'..=b'9') => Some(Self::Fraction),
            (Self::ExponentMark | Self::ExponentSign | Self::Exponent, b'0'..=b'9') => {
                Some(Self::Exponent)
            }
            _ if integer_only => None,
            (Self::Zero | Self::Integer, b'.') => Some(Self::Point),
            (Self::Zero | Self::Integer | Self::Fraction, b'e' | b'E') => Some(Self::ExponentMark),
            (Self::ExponentMark, b'+' | b'-') => Some(Self::ExponentSign),
            _ => None,
        }
    }

    /// True if the number may end here.
    fn is_whole(self) -> bool {
        matches!(
            self,
            Self::Zero | Self::Integer | Self::Fraction | Self::Exponent
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ActiveToken {
    None,
    String {
        /// Decoded contents so far; for a value that may be any string, only the bytes counted
        /// by `incomplete`.
        buf: Vec<u8>,
        /// Bytes at the end of `buf` that do not form a whole UTF-8 character yet.
        incomplete: usize,
        escape: bool,
        is_key: bool,
        /// The node of a value with an `enum`, otherwise [`ANY`].
        schema: NodeId,
    },
    Number {
        part: NumberPart,
        integer_only: bool,
    },
    Literal {
        target: &'static [u8],
        pos: usize,
    },
}

/// Everything about a position in a document that decides what may follow. It holds nothing else,
/// such as the text of a finished value, so that masks can be cached by it.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct State {
    stack: Vec<Frame>,
    active: ActiveToken,
    started: bool,
    complete: bool,
}

/// Key for caching allowed-token masks in `GrammarMasker`: equal keys allow the same tokens.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct StateKey {
    digest: [u8; 32],
    state: State,
}

impl StateKey {
    /// Approximate memory use, counting shared parts in full.
    pub(crate) fn bytes(&self) -> usize {
        // Per key: the `String` and its share of the tree.
        let seen = |keys: &BTreeSet<String>| keys.iter().map(|k| k.len() + 64).sum::<usize>();
        let stack: usize = self
            .state
            .stack
            .iter()
            .map(|frame| match frame {
                Frame::Object { seen_keys, .. } => seen(seen_keys),
                Frame::Array { .. } => 0,
            })
            .sum();
        let buf = match &self.state.active {
            ActiveToken::String { buf, .. } => buf.capacity(),
            _ => 0,
        };
        size_of::<Self>() + self.state.stack.capacity() * size_of::<Frame>() + stack + buf
    }
}

/// Incremental byte-level JSON pushdown automaton with optional schema enforcement.
#[derive(Debug, Clone)]
pub struct JsonFsm {
    grammar: Arc<Grammar>,
    state: State,
}

impl JsonFsm {
    pub fn new(constraint: &JsonConstraint) -> Self {
        let grammar = match constraint {
            JsonConstraint::AnyJson => Grammar::new(&SchemaNode::Any),
            JsonConstraint::JsonObject => Grammar::new(&SchemaNode::Object {
                properties: Default::default(),
                required: Default::default(),
                additional_properties: true,
            }),
            JsonConstraint::JsonSchema(s) => Grammar::new(s),
        };
        Self {
            grammar: Arc::new(grammar),
            state: State {
                stack: Vec::new(),
                active: ActiveToken::None,
                started: false,
                complete: false,
            },
        }
    }

    /// True if the document has ended and nothing can follow. A number at the root never gets
    /// here, because more digits could follow; see [`Self::can_end`].
    pub fn is_complete(&self) -> bool {
        self.state.is_complete()
    }

    /// True if the text so far is a whole document, even if it could go on.
    pub fn can_end(&self) -> bool {
        self.is_complete()
            || (self.state.stack.is_empty()
                && matches!(self.state.active, ActiveToken::Number { part, .. } if part.is_whole()))
    }

    pub(crate) fn state_key(&self) -> StateKey {
        StateKey {
            digest: self.grammar.digest,
            state: self.state.clone(),
        }
    }

    pub fn can_accept_bytes(&self, bytes: &[u8]) -> bool {
        // Each byte closes at most one level, so the outer ones of a deep document do not matter.
        let stack = &self.state.stack;
        let outer = stack.len().saturating_sub(bytes.len() + 1);
        let mut state = State {
            stack: stack[outer..].to_vec(),
            active: self.state.active.clone(),
            ..self.state
        };
        state.advance_bytes(&self.grammar, bytes)
    }

    pub fn advance_bytes(&mut self, bytes: &[u8]) -> bool {
        self.state.advance_bytes(&self.grammar, bytes)
    }
}

impl State {
    fn is_complete(&self) -> bool {
        self.complete && self.stack.is_empty() && matches!(self.active, ActiveToken::None)
    }

    fn advance_bytes(&mut self, grammar: &Grammar, bytes: &[u8]) -> bool {
        for &b in bytes {
            if !self.step(grammar, b) {
                return false;
            }
        }
        true
    }

    fn current_value_schema(&self, grammar: &Grammar) -> Option<NodeId> {
        if !self.started {
            return Some(grammar.root);
        }
        match self.stack.last()? {
            Frame::Object {
                value_schema,
                expect_value: true,
                ..
            } => Some(*value_schema),
            Frame::Array {
                item_schema,
                expect_value_or_end: true,
                ..
            } => Some(*item_schema),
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
                    value_schema,
                    ..
                } => {
                    *expect_value = false;
                    *expect_comma_or_end = true;
                    *value_schema = ANY;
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

    /// True if the string started with `buf` can still become an allowed key or value.
    /// `buf` may end inside a UTF-8 character.
    fn string_prefix_allowed(
        &self,
        grammar: &Grammar,
        schema: NodeId,
        is_key: bool,
        buf: &[u8],
    ) -> bool {
        if !is_key {
            return grammar.enum_values(schema).is_none_or(|vals| {
                from_prefix(vals, buf, String::as_str)
                    .first()
                    .is_some_and(|v| v.as_bytes().starts_with(buf))
            });
        }
        let Some(Frame::Object {
            schema, seen_keys, ..
        }) = self.stack.last()
        else {
            return false;
        };
        let (properties, _, additional_properties) = grammar.object(*schema);
        additional_properties
            || from_prefix(properties, buf, |(k, _)| k)
                .iter()
                .take_while(|(k, _)| k.as_bytes().starts_with(buf))
                .any(|(k, _)| !seen_keys.contains(k))
    }

    fn step(&mut self, grammar: &Grammar, b: u8) -> bool {
        // Handle active token continuation first.
        match std::mem::replace(&mut self.active, ActiveToken::None) {
            ActiveToken::String {
                mut buf,
                mut incomplete,
                escape,
                is_key,
                schema,
            } => {
                if escape {
                    let Some(&(_, decoded)) = ESCAPES.iter().find(|(e, _)| *e == b) else {
                        return false;
                    };
                    buf.push(decoded);
                } else if incomplete > 0 || !b.is_ascii() {
                    // A character may be split across tokens, so check it byte by byte.
                    buf.push(b);
                    let char_start = buf.len() - incomplete - 1;
                    incomplete = match std::str::from_utf8(&buf[char_start..]) {
                        Ok(_) => 0,
                        Err(e) if e.error_len().is_none() => incomplete + 1,
                        Err(_) => return false,
                    };
                } else if b == b'\\' {
                    // Only start an escape that can be finished.
                    let possible = ESCAPES.iter().any(|&(_, decoded)| {
                        let mut next = buf.clone();
                        next.push(decoded);
                        self.string_prefix_allowed(grammar, schema, is_key, &next)
                    });
                    if possible {
                        self.active = ActiveToken::String {
                            buf,
                            incomplete,
                            escape: true,
                            is_key,
                            schema,
                        };
                    }
                    return possible;
                } else if b == b'"' {
                    let Ok(text) = String::from_utf8(buf) else {
                        return false;
                    };
                    if is_key {
                        let Some(Frame::Object {
                            schema: obj_schema,
                            seen_keys,
                            missing_required,
                            unseen_properties,
                            value_schema,
                            expect_key_or_end,
                            expect_colon,
                            ..
                        }) = self.stack.last_mut()
                        else {
                            return false;
                        };
                        let (_, required, additional_properties) = grammar.object(*obj_schema);
                        let declared = grammar.property(*obj_schema, &text);
                        if seen_keys.contains(&text)
                            || (declared.is_none() && !additional_properties)
                        {
                            return false;
                        }
                        *missing_required -= usize::from(required.binary_search(&text).is_ok());
                        *unseen_properties -= usize::from(declared.is_some());
                        *value_schema = declared.unwrap_or(ANY);
                        Arc::make_mut(seen_keys).insert(text);
                        *expect_key_or_end = false;
                        *expect_colon = true;
                        return true;
                    }
                    if grammar
                        .enum_values(schema)
                        .is_some_and(|vals| vals.binary_search(&text).is_err())
                    {
                        return false;
                    }
                    self.finish_value();
                    return true;
                } else if b < b' ' {
                    // Raw control characters are not allowed inside JSON strings.
                    return false;
                } else {
                    buf.push(b);
                }
                if !self.string_prefix_allowed(grammar, schema, is_key, &buf) {
                    return false;
                }
                if !is_key && schema == ANY && incomplete == 0 {
                    buf.clear();
                }
                self.active = ActiveToken::String {
                    buf,
                    incomplete,
                    escape: false,
                    is_key,
                    schema,
                };
                return true;
            }
            ActiveToken::Number { part, integer_only } => {
                if let Some(part) = part.next(b, integer_only) {
                    self.active = ActiveToken::Number { part, integer_only };
                    return true;
                }
                if !part.is_whole() {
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
                    missing_required,
                    unseen_properties,
                    expect_key_or_end,
                    expect_colon,
                    expect_comma_or_end,
                    expect_value,
                    after_comma,
                    ..
                } => {
                    let (_, _, additional_properties) = grammar.object(*schema);
                    let has_remaining_keys = additional_properties || *unseen_properties > 0;
                    let can_close = *missing_required == 0;
                    if *expect_colon {
                        if b == b':' {
                            *expect_colon = false;
                            *expect_value = true;
                            return true;
                        }
                        return false;
                    }
                    if *expect_key_or_end {
                        if b == b'"' && has_remaining_keys {
                            *after_comma = false;
                            self.active = ActiveToken::String {
                                buf: Vec::new(),
                                incomplete: 0,
                                escape: false,
                                is_key: true,
                                schema: ANY,
                            };
                            return true;
                        }
                        if b == b'}' && !*after_comma && can_close {
                            self.stack.pop();
                            self.finish_value();
                            return true;
                        }
                        return false;
                    }
                    if *expect_comma_or_end {
                        if b == b',' && has_remaining_keys {
                            *expect_comma_or_end = false;
                            *expect_key_or_end = true;
                            *after_comma = true;
                            return true;
                        }
                        if b == b'}' && can_close {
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
        let Some(schema) = self.current_value_schema(grammar) else {
            return false;
        };
        self.started = true;

        match (b, &grammar.nodes[schema]) {
            (b'{', Node::Any | Node::Object { .. }) => {
                let (properties, required, _) = grammar.object(schema);
                self.stack.push(Frame::Object {
                    schema,
                    seen_keys: Arc::default(),
                    missing_required: required.len(),
                    unseen_properties: properties.len(),
                    value_schema: ANY,
                    expect_key_or_end: true,
                    expect_colon: false,
                    expect_value: false,
                    expect_comma_or_end: false,
                    after_comma: false,
                });
                true
            }
            (b'[', Node::Any) => {
                self.stack.push(Frame::Array {
                    item_schema: ANY,
                    expect_value_or_end: true,
                    expect_comma_or_end: false,
                    after_comma: false,
                });
                true
            }
            (b'[', Node::Array { items }) => {
                self.stack.push(Frame::Array {
                    item_schema: *items,
                    expect_value_or_end: true,
                    expect_comma_or_end: false,
                    after_comma: false,
                });
                true
            }
            (b'"', Node::Any | Node::String { .. }) => {
                let has_enum = grammar.enum_values(schema).is_some();
                self.active = ActiveToken::String {
                    buf: Vec::new(),
                    incomplete: 0,
                    escape: false,
                    is_key: false,
                    schema: if has_enum { schema } else { ANY },
                };
                true
            }
            (b'-' | b'0'..=b'9', Node::Any | Node::Number) => {
                self.active = ActiveToken::Number {
                    part: NumberPart::start(b),
                    integer_only: false,
                };
                true
            }
            (b'-' | b'0'..=b'9', Node::Integer) => {
                self.active = ActiveToken::Number {
                    part: NumberPart::start(b),
                    integer_only: true,
                };
                true
            }
            (b't', Node::Any | Node::Boolean) => {
                self.active = ActiveToken::Literal {
                    target: b"true",
                    pos: 1,
                };
                true
            }
            (b'f', Node::Any | Node::Boolean) => {
                self.active = ActiveToken::Literal {
                    target: b"false",
                    pos: 1,
                };
                true
            }
            (b'n', Node::Any | Node::Null) => {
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
