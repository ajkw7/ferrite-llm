//! Closes the gap in the template engine's budget: it does not charge for lists and dicts that
//! share their parts. `x + x` or `[x, x]` in a loop doubles a value for the price of a few
//! instructions, and the time and memory are spent when something walks over the result.
//!
//! [`rewrite`] therefore passes the operands of `+` and of comparisons and literal lists, dicts and
//! tuples through a function, [`charge_value`], that returns its argument unchanged and charges for
//! all of it. Finding a character of a text by its index takes time proportional to the length, so
//! what is indexed goes through [`charge_text_value`].
//!
//! Values can also be nested so deeply that printing, comparing or dropping them overflows the
//! stack, which ends the process. Two things keep them flat. Only a namespace carries a value from
//! one pass of a loop to the next, so what is stored there goes through [`settle_value`], which
//! limits its depth and makes sure that no namespace contains itself. Outside loops, a value gets
//! no deeper than the template is long, which [`MAX_TOKENS`] limits.

use std::cmp::Reverse;
use std::collections::BTreeMap;

use minijinja::machinery::{Span, Token, tokenize};
use minijinja::syntax::SyntaxConfig;
use minijinja::value::{Tuple, ValueKind};
use minijinja::{Error, ErrorKind, State, Value};

pub(crate) const GUARD: &str = "__ferrite_charge";
pub(crate) const STORE_GUARD: &str = "__ferrite_charge_store";
pub(crate) const TEXT_GUARD: &str = "__ferrite_charge_text";

/// Most tokens inside tags. The compiler recurses about once per token for templates like
/// `a+a+a...`, so the stack in `chat.rs` must have room for this. The largest templates in use
/// have a few thousand.
const MAX_TOKENS: usize = 20_000;
/// Most tokens in one tag; the time to compile an expression grows with the square of its length.
const MAX_TAG_TOKENS: usize = 4_000;
/// Deepest nesting of a literal or stored value.
const MAX_DEPTH: usize = 100;

fn too_deep() -> Error {
    Error::new(ErrorKind::InvalidOperation, "a value is nested too deeply")
}

fn charge_text(state: &State, value: &Value) -> Result<(), Error> {
    state.consume_fuel(1 + value.as_str().map_or(0, str::len) as u64 / 64)
}

/// Charges for `value` if it is a text and returns it.
pub(crate) fn charge_text_value(state: &State, value: Value) -> Result<Value, Error> {
    charge_text(state, &value)?;
    Ok(value)
}

/// Charges one unit of fuel for every element and 64 bytes of text in `value`, however deep.
pub(crate) fn charge_value(state: &State, value: Value) -> Result<Value, Error> {
    // A namespace can contain itself, so this neither recurses nor assumes an end.
    let mut iters = Vec::new();
    let mut next = Some(value.clone());
    loop {
        if let Some(v) = next.take() {
            charge_text(state, &v)?;
            if iters.len() > MAX_DEPTH {
                return Err(too_deep());
            }
            match v.kind() {
                ValueKind::Map => iters.push((v.try_iter()?, Some(v))),
                // Values without a length may be streams that can be read only once.
                ValueKind::Seq | ValueKind::Iterable if v.len().is_some() => {
                    iters.push((v.try_iter()?, None));
                }
                _ => {}
            }
        }
        let Some((iter, map)) = iters.last_mut() else {
            return Ok(value);
        };
        match iter.next() {
            Some(item) => {
                next = Some(match map {
                    Some(map) => {
                        charge_text(state, &item)?;
                        map.get_item(&item)?
                    }
                    None => item,
                });
            }
            None => {
                iters.pop();
            }
        }
    }
}

/// The value to store for `value`: equal to it, but without lazy parts, which could wrap each other
/// without end, and without anything that could refer back to the namespace it is stored in.
pub(crate) fn settle_value(state: &State, value: Value) -> Result<Value, Error> {
    settle(state, &value, 0)
}

fn settle(state: &State, value: &Value, depth: usize) -> Result<Value, Error> {
    charge_text(state, value)?;
    if depth > MAX_DEPTH {
        return Err(too_deep());
    }
    let refuse = |what| {
        let message = format!("a namespace cannot hold {what}");
        Err(Error::new(ErrorKind::InvalidOperation, message))
    };
    match value.kind() {
        ValueKind::Seq | ValueKind::Iterable => {
            let mut items = Vec::new();
            for item in value.try_iter()? {
                items.push(settle(state, &item, depth + 1)?);
            }
            Ok(if value.is_tuple() {
                Value::from(Tuple::new(items))
            } else {
                Value::from(items)
            })
        }
        ValueKind::Map => {
            let type_name = value.as_object().map_or("", |o| o.type_name());
            if type_name.contains("Namespace") {
                return refuse("a namespace");
            }
            if type_name.contains("Macro") {
                return refuse("a macro");
            }
            let mut map = BTreeMap::new();
            for key in value.try_iter()? {
                let item = settle(state, &value.get_item(&key)?, depth + 1)?;
                map.insert(settle(state, &key, depth + 1)?, item);
            }
            Ok(Value::from(map))
        }
        _ if value.as_object().is_some() => refuse("a function"),
        _ => Ok(value.clone()),
    }
}

/// An open bracket, or a whole tag at the bottom of the stack.
#[derive(Default)]
struct Group {
    /// Where to wrap the bracket if it turns out to be a literal.
    literal: Option<usize>,
    /// `(...)`, which is a literal only with a comma in it.
    needs_comma: bool,
    /// Operands since the last token that binds weaker than comparisons.
    operands: Vec<(usize, usize)>,
    current: Option<(usize, usize)>,
    /// Start of the name, literal or bracket that an index would apply to.
    primary: Option<usize>,
    guarded: bool,
}

impl Group {
    fn end_operand(&mut self) {
        self.operands.extend(self.current.take());
    }

    fn end_run(&mut self, edits: &mut Edits) {
        self.end_operand();
        if self.guarded {
            for &(start, end) in &self.operands {
                edits.wrap(start, end);
            }
        }
        self.operands.clear();
        self.guarded = false;
    }

    fn extend(&mut self, span: Span) {
        let end = span.end_offset as usize;
        self.current
            .get_or_insert((span.start_offset as usize, end))
            .1 = end;
    }
}

#[derive(Default)]
struct Edits {
    /// Where to insert which text, and the offset of the closing bracket.
    opens: Vec<(usize, usize, &'static str)>,
    closes: Vec<usize>,
}

impl Edits {
    fn wrap(&mut self, start: usize, end: usize) {
        self.opens.push((start, end, "__ferrite_charge("));
        self.closes.push(end);
    }

    fn wrap_text(&mut self, start: usize, end: usize) {
        self.opens.push((start, end, "__ferrite_charge_text("));
        self.closes.push(end);
    }

    /// The value may be `a, b`, which needs brackets of its own.
    fn wrap_store(&mut self, start: usize, end: usize) {
        self.opens.push((start, end, "__ferrite_charge_store(("));
        self.closes.extend([end, end]);
    }

    fn apply(mut self, source: &str) -> String {
        // The longest part goes outside, and the store guard outside a guard of the same part.
        self.opens
            .sort_unstable_by_key(|&(at, end, text)| (at, Reverse(end), Reverse(text.len())));
        self.closes.sort_unstable();
        let mut out = String::with_capacity(source.len() + 24 * self.opens.len());
        let (mut opens, mut closes) = (
            self.opens.into_iter().peekable(),
            self.closes.into_iter().peekable(),
        );
        let mut pos = 0;
        while let Some(at) = opens
            .peek()
            .map(|open| &open.0)
            .into_iter()
            .chain(closes.peek())
            .min()
            .copied()
        {
            out.push_str(source.get(pos..at).unwrap_or_default());
            pos = at;
            while closes.next_if_eq(&at).is_some() {
                out.push(')');
            }
            while let Some((_, _, text)) = opens.next_if(|open| open.0 == at) {
                out.push_str(text);
            }
        }
        out.push_str(source.get(pos..).unwrap_or_default());
        out
    }
}

pub(crate) fn rewrite(source: &str, syntax: SyntaxConfig) -> Result<String, String> {
    // A template that defines the name itself could switch the guard off.
    if source.contains(GUARD) {
        return Err(format!("it uses the reserved name {GUARD}"));
    }
    let mut edits = Edits::default();
    let mut stack: Vec<Group> = Vec::new();
    let mut tag = "";
    // Inside the names that `for` or `set` assigns to, which are not expressions.
    let mut target = false;
    let mut stores_attribute = false;
    let mut store: Option<usize> = None;
    let mut prev: Option<Token<'_>> = None;
    // Whether an operand can end at the previous token, so that `-` is binary and `[` an index.
    let mut after_operand = false;
    let mut dict_call: Option<usize> = None;
    let (mut tokens, mut tag_tokens) = (0, 0);

    for item in tokenize(source, false, syntax) {
        let (token, span) = item.map_err(|e| e.to_string())?;
        if !matches!(token, Token::TemplateData(_)) {
            tokens += 1;
            tag_tokens += 1;
        }
        if tokens > MAX_TOKENS || tag_tokens > MAX_TAG_TOKENS {
            return Err(format!(
                "it has more than {MAX_TOKENS} tokens, or more than {MAX_TAG_TOKENS} in one tag"
            ));
        }
        let (start, end) = (span.start_offset as usize, span.end_offset as usize);
        let called_dict = dict_call.take();
        let was_operand = std::mem::replace(&mut after_operand, false);
        if matches!(token, Token::VariableStart | Token::BlockStart) {
            stack = vec![Group::default()];
            tag_tokens = 0;
            (tag, target, stores_attribute, store) = ("", false, false, None);
            prev = Some(token);
            continue;
        }
        let depth = stack.len();
        let Some(group) = stack.last_mut() else {
            continue;
        };
        match &token {
            Token::VariableEnd | Token::BlockEnd => {
                group.end_run(&mut edits);
                if let Some(from) = store {
                    let len = source.get(from..start).map_or(0, |s| s.trim_end().len());
                    edits.wrap_store(from, from + len);
                }
                stack.clear();
            }
            Token::Ident(name) if matches!(prev, Some(Token::BlockStart)) => {
                tag = name;
                target = matches!(tag, "for" | "set");
                after_operand = tag == "call";
            }
            // Names of attributes, filters and tests, whatever they look like.
            Token::Ident(_) if matches!(prev, Some(Token::Dot | Token::Pipe)) => {
                group.extend(span);
                after_operand = true;
            }
            Token::Ident(name) if matches!(prev, Some(Token::Ident("is"))) => {
                group.extend(span);
                group.primary = None;
                after_operand = *name != "not";
                if *name == "not" {
                    // Keeps the name of the test from being read as an operator.
                    prev = Some(Token::Ident("is"));
                    continue;
                }
            }
            Token::Ident("in") if target && depth == 1 => {
                target = false;
                *group = Group::default();
            }
            Token::Ident("is") => group.extend(span),
            // `a not in b`
            Token::Ident("not") if was_operand => group.end_operand(),
            Token::Ident("and" | "or" | "not" | "if" | "else") | Token::Colon => {
                group.end_run(&mut edits);
            }
            Token::Comma => {
                group.end_run(&mut edits);
                group.needs_comma = false;
            }
            Token::Assign => {
                if depth == 1 && target {
                    target = false;
                    *group = Group::default();
                    if stores_attribute {
                        store = Some(
                            end + source
                                .get(end..)
                                .map_or(0, |s| s.len() - s.trim_start().len()),
                        );
                    }
                } else {
                    // The name of an argument.
                    group.current = None;
                    group.end_run(&mut edits);
                }
            }
            Token::Plus
            | Token::Eq
            | Token::Ne
            | Token::Lt
            | Token::Lte
            | Token::Gt
            | Token::Gte
            | Token::Ident("in") => {
                group.end_operand();
                group.guarded = true;
            }
            Token::Minus if was_operand => group.end_operand(),
            // `*args` and `**kwargs`
            Token::Mul | Token::Pow if !was_operand => group.end_run(&mut edits),
            Token::BracketOpen | Token::BraceOpen | Token::ParenOpen => {
                group.extend(span);
                if !was_operand {
                    group.primary = Some(start);
                } else if let (Token::BracketOpen, Some(from)) = (&token, group.primary) {
                    edits.wrap_text(from, start);
                }
                let paren = matches!(token, Token::ParenOpen);
                let literal = if was_operand {
                    called_dict
                } else {
                    Some(start)
                };
                stack.push(Group {
                    literal: literal.filter(|_| !target),
                    needs_comma: paren && called_dict.is_none(),
                    ..Group::default()
                });
            }
            Token::BracketClose | Token::BraceClose | Token::ParenClose => {
                group.end_run(&mut edits);
                if let Some(from) = group.literal.filter(|_| !group.needs_comma) {
                    edits.wrap(from, end);
                }
                stack.pop();
                if let Some(outer) = stack.last_mut() {
                    outer.extend(span);
                }
                after_operand = true;
            }
            Token::Pipe if target && stores_attribute => {
                return Err("it stores a filtered block in a namespace".to_string());
            }
            Token::Dot => {
                stores_attribute |= target;
                group.extend(span);
            }
            Token::Ident(name) => {
                group.extend(span);
                group.primary = Some(start);
                after_operand = true;
                if matches!(*name, "dict" | "namespace") && tag != "macro" {
                    dict_call = Some(start);
                }
            }
            Token::Str(_)
            | Token::String(_)
            | Token::Int(_)
            | Token::Int128(_)
            | Token::Float(_) => {
                group.extend(span);
                group.primary = Some(start);
                after_operand = true;
            }
            _ => group.extend(span),
        }
        prev = Some(token);
    }
    Ok(edits.apply(source))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rewritten(source: &str) -> Result<String, String> {
        Ok(rewrite(source, SyntaxConfig::default())?
            .replace(STORE_GUARD, "S")
            .replace(TEXT_GUARD, "T")
            .replace(GUARD, "G"))
    }

    #[test]
    fn operands_and_literals_are_wrapped() -> Result<(), String> {
        for (source, expected) in [
            ("a + b {{ a }}", "a + b {{ a }}"),
            ("{{ a + b*c - d }}", "{{ G(a) + G(b*c) - G(d) }}"),
            ("{{ a * -b + -c }}", "{{ G(a * -b) + G(-c) }}"),
            ("{{ a * -b.c[0][1] }}", "{{ a * -T(T(b.c)[0])[1] }}"),
            (
                "{{ f(x)[0] + (a)[1:] }}",
                "{{ G(T(f(x))[0]) + G(T((a))[1:]) }}",
            ),
            ("{{ a - b }}", "{{ a - b }}"),
            (
                "{{ not a.in + b[1:2] and c }}",
                "{{ not G(a.in) + G(T(b)[1:2]) and c }}",
            ),
            ("{{ a not in b }}", "{{ G(a) not in G(b) }}"),
            (
                "{{ a is not none and b == 1 }}",
                "{{ a is not none and G(b) == G(1) }}",
            ),
            (
                "{{ f(a + b, k=c + d)|g(e) + 1 }}",
                "{{ G(f(G(a) + G(b), k=G(c) + G(d))|g(e)) + G(1) }}",
            ),
            (
                "{{ (a, b) }}{{ (a) }}{{ {'k': [x]} }}",
                "{{ G((a, b)) }}{{ (a) }}{{ G({'k': G([x])}) }}",
            ),
            (
                "{%- for (a, b) in c + d if e -%}",
                "{%- for (a, b) in G(c) + G(d) if e -%}",
            ),
            ("{% set a = b + c %}", "{% set a = G(b) + G(c) %}"),
            (
                "{% set n.a = b if c else d %}",
                "{% set n.a = S((b if c else d)) %}",
            ),
            (
                "{% set n.a, b = c + d, e %}",
                "{% set n.a, b = S((G(c) + G(d), e)) %}",
            ),
            ("{% set (n.a, b) = c %}", "{% set (n.a, b) = S((c)) %}"),
            (
                "{% set n = namespace(a=x) %}",
                "{% set n = G(namespace(a=x)) %}",
            ),
            ("{% macro m(a, b=[]) %}", "{% macro m(a, b=G([])) %}"),
            ("{% call(a, b) m() %}", "{% call(a, b) m() %}"),
            (
                "{% raw %}{{ a + b }}{% endraw %}{# a + b #}",
                "{% raw %}{{ a + b }}{% endraw %}{# a + b #}",
            ),
        ] {
            assert_eq!(rewritten(source)?, expected);
        }
        assert!(rewritten("{% set n.a | default(n) %}{% endset %}").is_err());
        assert!(rewritten("{% set a | trim %}{% endset %}").is_ok());
        assert!(rewrite("{% macro __ferrite_charge(x) %}", SyntaxConfig::default()).is_err());
        Ok(())
    }
}
