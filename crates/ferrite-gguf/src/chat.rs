//! Turns chat messages into a prompt, with the model's own Jinja template if it has one.
//!
//! The template comes from the model file and the messages from clients; neither is trusted.
//! Rendering has a budget for time and memory and a limit for the size of the result, and
//! [`MARK`] keeps message text from being read as the template's control tokens.

use std::borrow::Cow;
use std::fmt;

use minijinja::syntax::SyntaxConfig;
use minijinja::value::{Kwargs, StringInput};
use minijinja::{Environment, Error, ErrorKind, State, Value, context};
use minijinja_contrib::pycompat;
use thiserror::Error as ThisError;

use crate::chat_guard::{
    self, GUARD, STORE_GUARD, TEXT_GUARD, charge_text_value, charge_value, settle_value,
};

/// Unicode noncharacter put around and into message text before a template sees it, and removed
/// after the control tokens of the result have been found. A control token that would include
/// message text contains a mark and so is not recognised.
pub(crate) const MARK: char = '\u{FDD0}';

/// Longest accepted template; the largest ones in use have about 30 KB.
const MAX_SOURCE_BYTES: usize = 256 * 1024;
/// Budget of one rendering. One unit pays for one instruction or 64 bytes of data, so the base
/// allows about 32 MB. More messages and text add to it.
const BASE_FUEL: u64 = 500_000;
const FUEL_PER_MESSAGE: u64 = 1_000;
/// The result may have this many bytes plus four times the size of the messages.
const BASE_OUTPUT_BYTES: usize = 256 * 1024;

/// Stack for compiling and rendering. Both recurse, and an overflow would end the process, so this
/// does not depend on the caller's stack. It has room for the deepest template and value that the
/// limits here and in `chat_guard.rs` allow; only the part in use takes memory.
const STACK_BYTES: usize = 256 * 1024 * 1024;

const ROLES: &[&str] = &[
    "system",
    "developer",
    "user",
    "assistant",
    "tool",
    "function",
];

#[derive(Debug, Clone, PartialEq, Eq, ThisError)]
pub enum ChatError {
    #[error(
        "unknown message role '{0}' (supported: system, developer, user, assistant, tool, function)"
    )]
    UnknownRole(String),

    /// The template called `raise_exception`.
    #[error("the model's chat template does not accept these messages: {0}")]
    Rejected(String),

    #[error("the model's chat template cannot be used: {0}")]
    Template(String),
}

/// How a model wants its chat prompts written.
#[derive(Debug)]
pub(crate) enum ChatFormat {
    Template(Box<ChatTemplate>),
    /// The model has a template that does not compile.
    Unusable(String),
    /// The model has no template: `role: text` lines.
    Plain,
}

impl ChatFormat {
    pub(crate) fn new(source: Option<&str>) -> Self {
        let Some(source) = source else {
            tracing::info!("the model has no chat template, chats use plain 'role: text' lines");
            return Self::Plain;
        };
        match on_own_stack(|| ChatTemplate::compile(source)).and_then(|result| result) {
            Ok(template) => Self::Template(Box::new(template)),
            Err(reason) => {
                tracing::warn!("chat requests will fail, the chat template is unusable: {reason}");
                Self::Unusable(reason)
            }
        }
    }
}

/// Run `f` on a thread with [`STACK_BYTES`] of stack.
fn on_own_stack<T: Send>(f: impl FnOnce() -> T + Send) -> Result<T, String> {
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .name("ferrite-chat-template".to_string())
            .stack_size(STACK_BYTES)
            .spawn_scoped(scope, f)
            .map_err(|e| format!("cannot start a thread for it: {e}"))?
            .join()
            .map_err(|_| "the template engine panicked".to_string())
    })
}

/// Roles become part of the prompt's structure, so only the well-known ones are accepted.
pub(crate) fn check_roles(messages: &[(String, String)]) -> Result<(), ChatError> {
    match messages
        .iter()
        .find(|(role, _)| !ROLES.contains(&role.as_str()))
    {
        Some((role, _)) => Err(ChatError::UnknownRole(role.chars().take(64).collect())),
        None => Ok(()),
    }
}

/// Prompt for a model without a template. Continued lines of a message are indented, so only a
/// real turn can have its role at the start of a line.
pub(crate) fn plain_prompt(messages: &[(String, String)]) -> String {
    let mut prompt = String::new();
    for (role, content) in messages {
        prompt.push_str(role);
        prompt.push_str(": ");
        let mut chars = content.chars().peekable();
        while let Some(ch) = chars.next() {
            prompt.push(ch);
            let line_end = matches!(
                ch,
                '\n' | '\r' | '\u{B}' | '\u{C}' | '\u{85}' | '\u{2028}' | '\u{2029}'
            );
            if line_end && !(ch == '\r' && chars.peek() == Some(&'\n')) {
                prompt.push_str("  ");
            }
        }
        prompt.push('\n');
    }
    prompt.push_str("assistant: ");
    prompt
}

pub(crate) struct ChatTemplate {
    env: Environment<'static>,
    knows_developer: bool,
}

impl fmt::Debug for ChatTemplate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChatTemplate").finish_non_exhaustive()
    }
}

type Compare = fn(&Value, &Value) -> bool;
type TextTest = fn(&str, &str) -> bool;

/// The built-in tests that compare whole values and do not charge for it.
const COMPARISONS: &[(&[&str], Compare)] = &[
    (&["eq", "equalto", "=="], |a, b| a == b),
    (&["ne", "!="], |a, b| a != b),
    (&["lt", "lessthan", "<"], |a, b| a < b),
    (&["le", "<="], |a, b| a <= b),
    (&["gt", "greaterthan", ">"], |a, b| a > b),
    (&["ge", ">="], |a, b| a >= b),
];

/// The built-in tests that read a whole text and do not charge for it.
const TEXT_TESTS: &[(&str, TextTest)] = &[
    ("startingwith", |text, other| text.starts_with(other)),
    ("endingwith", |text, other| text.ends_with(other)),
];

const NAME: &str = "chat_template";

impl ChatTemplate {
    fn compile(source: &str) -> Result<Self, String> {
        if source.len() > MAX_SOURCE_BYTES {
            return Err(format!(
                "it has {} bytes (at most {MAX_SOURCE_BYTES})",
                source.len()
            ));
        }
        let mut env = Environment::new();
        // The settings of `apply_chat_template` in Hugging Face transformers.
        let syntax = SyntaxConfig::builder()
            .trim_blocks(true)
            .lstrip_blocks(true)
            .build();
        let syntax = syntax.map_err(|e| e.to_string())?;
        let guarded = chat_guard::rewrite(source, syntax.clone())?;
        env.set_syntax(syntax);
        env.set_recursion_limit(100);
        env.set_unknown_method_callback(python_method);
        env.add_filter("trim", trim);
        env.add_function(GUARD, charge_value);
        env.add_function(STORE_GUARD, settle_value);
        env.add_function(TEXT_GUARD, charge_text_value);
        env.add_filter("sum", sum);
        for (names, compare) in COMPARISONS {
            for name in *names {
                env.add_test(*name, move |state: &State, a: Value, b: Value| {
                    Ok::<_, Error>(compare(&charge_value(state, a)?, &charge_value(state, b)?))
                });
            }
        }
        for (name, test) in TEXT_TESTS {
            env.add_test(
                *name,
                move |state: &State, text: Cow<'_, str>, other: Cow<'_, str>| {
                    charge(state, text.len() as u64)?;
                    Ok::<_, Error>(test(&text, &other))
                },
            );
        }
        env.add_test("lower", |state: &State, text: Value| {
            Ok::<_, Error>(minijinja::tests::is_lower(&charge_text_value(state, text)?))
        });
        env.add_test("upper", |state: &State, text: Value| {
            Ok::<_, Error>(minijinja::tests::is_upper(&charge_text_value(state, text)?))
        });
        env.add_filter("attr", |state: &State, value: Value, key: Value| {
            minijinja::filters::attr(&charge_text_value(state, value)?, &key)
        });
        env.add_test("in", |state: &State, item: Value, container: Value| {
            let container = charge_value(state, container)?;
            minijinja::tests::is_in(state, &charge_value(state, item)?, &container)
        });
        // Not in Jinja2, and joins lists without charging for them.
        env.remove_filter("chain");
        env.add_function(
            "raise_exception",
            |message: String| -> Result<Value, Error> {
                Err(Error::new(ErrorKind::InvalidOperation, "raise_exception")
                    .with_source(Raised(message)))
            },
        );
        env.add_template_owned(NAME, guarded)
            .map_err(|e| e.to_string())?;
        Ok(Self {
            env,
            knows_developer: source.contains("developer"),
        })
    }

    pub(crate) fn render(
        &self,
        messages: &[(String, String)],
        bos_token: &str,
        eos_token: &str,
    ) -> Result<String, ChatError> {
        on_own_stack(|| self.render_here(messages, bos_token, eos_token))
            .map_err(ChatError::Template)?
    }

    fn render_here(
        &self,
        messages: &[(String, String)],
        bos_token: &str,
        eos_token: &str,
    ) -> Result<String, ChatError> {
        let fail = |e: Error| match raised(&e) {
            Some(Raised(message)) => ChatError::Rejected(message.replace(MARK, "")),
            None => ChatError::Template(e.to_string().replace(MARK, "")),
        };
        let size: usize = messages
            .iter()
            .map(|(role, text)| role.len() + text.len())
            .sum();
        let fuel = BASE_FUEL + size as u64 + messages.len() as u64 * FUEL_PER_MESSAGE;
        let mut env = self.env.clone();
        env.set_fuel(Some(fuel));

        let messages: Vec<Value> = messages
            .iter()
            .map(|(role, content)| {
                // Templates skip roles they do not know; this one is a newer name for `system`.
                let role = match role.as_str() {
                    "developer" if !self.knows_developer => "system",
                    role => role,
                };
                context! { role, content }
            })
            .collect();
        let prompt = env
            .get_template(NAME)
            .and_then(|t| {
                t.render(context! {
                    messages, bos_token, eos_token,
                    add_generation_prompt => true,
                    tools => (),
                    documents => (),
                })
            })
            .map_err(fail)?;
        let limit = BASE_OUTPUT_BYTES + 4 * size;
        if prompt.len() > limit {
            return Err(ChatError::Template(format!(
                "it wrote {} bytes for {size} bytes of messages (at most {limit})",
                prompt.len()
            )));
        }
        Ok(prompt)
    }
}

/// Message of `raise_exception`, which templates call for conversations they do not support.
#[derive(Debug)]
struct Raised(String);

impl fmt::Display for Raised {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Raised {}

fn raised(err: &Error) -> Option<&Raised> {
    let mut source = std::error::Error::source(err);
    while let Some(e) = source {
        if let Some(raised) = e.downcast_ref() {
            return Some(raised);
        }
        source = e.source();
    }
    None
}

/// Methods of Python strings, lists and dicts, which templates written for Jinja2 use. The engine
/// charges for their results only, so this charges for reading their input.
fn python_method(
    state: &mut State,
    value: &Value,
    method: &str,
    args: &[Value],
) -> Result<Value, Error> {
    let len = |v: &Value| v.as_str().map_or(0, str::len) as u64;
    match (value.as_str(), method) {
        // Can ask for padding of any width.
        (Some(_), "format") => return Err(Error::from(ErrorKind::UnknownMethod)),
        // Compares every character with every character.
        (Some(_), "strip" | "lstrip" | "rstrip") => {
            charge(state, len(value) * args.first().map_or(1, len).max(1))?;
        }
        // Compares all elements of a list.
        (None, "count") => {
            charge_value(state, value.clone())?;
        }
        _ => charge(state, len(value) + args.iter().map(len).sum::<u64>())?,
    }
    pycompat::unknown_method_callback(state, value, method, args)
}

/// The built-in filter, which does not charge for the number of `chars`.
fn trim(
    state: &State,
    value: StringInput<'_>,
    chars: Option<Cow<'_, str>>,
) -> Result<Value, Error> {
    let chars_len = chars.as_ref().map_or(1, |c| c.len().max(1));
    charge(state, value.as_str().len() as u64 * chars_len as u64)?;
    Ok(minijinja::filters::trim(value, chars))
}

/// The built-in filter, which does not charge for the lists it joins.
fn sum(
    state: &State,
    values: Value,
    attribute: Option<&str>,
    start: Option<Value>,
    kwargs: Kwargs,
) -> Result<Value, Error> {
    let values = charge_value(state, values)?;
    minijinja::filters::sum(state, values, attribute, start, kwargs)
}

fn charge(state: &State, bytes: u64) -> Result<(), Error> {
    state.consume_fuel(bytes / 64)
}
