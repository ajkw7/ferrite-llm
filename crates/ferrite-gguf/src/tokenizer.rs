use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::sync::Arc;

use crate::chat::{self, ChatError, ChatFormat, MARK};
use crate::error::GgufError;
use crate::pretokenizer::PreTokenizer;
use crate::reader::GgufFile;
use crate::types::MetadataValue;

/// `tokenizer.ggml.token_type` values that need special handling.
const TOKEN_TYPE_NORMAL: u32 = 1;
const TOKEN_TYPE_UNKNOWN: u32 = 2;
const TOKEN_TYPE_CONTROL: u32 = 3;
const TOKEN_TYPE_USER_DEFINED: u32 = 4;
const TOKEN_TYPE_BYTE: u32 = 6;

/// Tokens that end generation whenever the vocabulary has them (subset of llama.cpp's list).
const STOP_TOKEN_NAMES: &[&str] = &[
    "<|eot_id|>",
    "<|eom_id|>",
    "<|end_of_text|>",
    "<|im_end|>",
    "<|endoftext|>",
    "</s>",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerKind {
    SentencePiece,
    Gpt2Bpe,
}

/// Where SentencePiece vocabularies get an extra leading space (`tokenizer.ggml.add_space_prefix`
/// and `metaspace_prepend_scheme`; `llama_vocab::impl::tokenize` in llama.cpp).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpacePrefix {
    Never,
    /// At the start of the text, unless it already starts with a space.
    First,
    /// At the start of the text and after every special token.
    EachFragment,
}

/// Self-contained tokenizer loaded from GGUF metadata.
/// Supports both SentencePiece (`llama` with `▁` + `<0xHH>` byte fallback)
/// and GPT-2 byte-level BPE (`gpt2` used by Llama-3, Qwen2.5, SmolLM2).
#[derive(Debug, Clone)]
pub struct Tokenizer {
    kind: TokenizerKind,
    vocab: Vec<String>,
    token_to_id: HashMap<String, u32>,
    scores: Vec<f32>,
    /// Rank of each merge, keyed by its line in the file: both parts with a space between them.
    merges: HashMap<String, i64>,
    /// Word splitter of GPT-2 vocabularies.
    pre: PreTokenizer,
    space_prefix: SpacePrefix,
    bos_token_id: u32,
    eos_token_id: u32,
    byte_tokens: [Option<u32>; 256],
    /// GPT-2 byte-to-unicode tables; `None` for vocabularies that store raw text.
    byte_map: Option<ByteMap>,
    token_types: Vec<u32>,
    /// Control, unknown and user-defined tokens by first character, longest first.
    special_tokens: HashMap<char, Vec<(String, u32)>>,
    /// Tokens that produce no text: control tokens, BOS and every stop token.
    hidden: HashSet<u32>,
    stop_token_ids: Vec<u32>,
    add_bos_token: bool,
    chat: Arc<ChatFormat>,
}

/// Which special tokens written out in a text are recognised.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Specials {
    All,
    /// Only user-defined ones, which are ordinary units of text.
    UserDefined,
    /// All of them, in a rendered chat template with [`MARK`]s, which are left out.
    Marked,
}

/// GPT-2 stores each byte as a printable character: printable Latin-1 bytes map to themselves
/// and the other 68 bytes to U+0100 onwards (space becomes `Ġ`).
#[derive(Debug, Clone)]
struct ByteMap {
    to_char: Vec<char>,
    to_byte: HashMap<char, u8>,
}

impl ByteMap {
    fn new() -> Self {
        let mut next = 0x100u32;
        let to_char: Vec<char> = (0..=255u8)
            .map(|b| match b {
                b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF => char::from(b),
                _ => {
                    let c = char::from_u32(next).unwrap_or(char::REPLACEMENT_CHARACTER);
                    next += 1;
                    c
                }
            })
            .collect();
        let to_byte = (0..=255u8).map(|b| (to_char[b as usize], b)).collect();
        Self { to_char, to_byte }
    }
}

impl Tokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, GgufError> {
        let model_kind = match gguf
            .get_metadata("tokenizer.ggml.model")
            .and_then(MetadataValue::as_str)
            .unwrap_or("llama")
        {
            "gpt2" => TokenizerKind::Gpt2Bpe,
            _ => TokenizerKind::SentencePiece,
        };

        let raw_tokens = gguf
            .get_metadata("tokenizer.ggml.tokens")
            .and_then(MetadataValue::as_array)
            .ok_or_else(|| GgufError::MissingMetadata("tokenizer.ggml.tokens".to_string()))?;

        let mut vocab = Vec::with_capacity(raw_tokens.len());
        let mut token_to_id = HashMap::with_capacity(raw_tokens.len());
        let mut byte_tokens = [None; 256];

        for (idx, val) in raw_tokens.iter().enumerate() {
            let s = val.as_str().ok_or_else(|| GgufError::InvalidMetadata {
                key: "tokenizer.ggml.tokens".to_string(),
                reason: format!("token at index {idx} is not a string"),
            })?;
            let id = u32::try_from(idx).map_err(|_| GgufError::Overflow("vocab id"))?;
            token_to_id.insert(s.to_string(), id);
            if let Some(byte) = parse_byte_token(s) {
                byte_tokens[byte as usize] = Some(id);
            }
            vocab.push(s.to_string());
        }

        let scores = gguf
            .get_metadata("tokenizer.ggml.scores")
            .and_then(MetadataValue::as_array)
            .map(|arr| {
                arr.iter()
                    .map(|v| v.as_f32().unwrap_or(0.0))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_else(|| vec![0.0; vocab.len()]);

        let pre_name = gguf
            .get_metadata("tokenizer.ggml.pre")
            .and_then(MetadataValue::as_str)
            .filter(|_| model_kind == TokenizerKind::Gpt2Bpe);
        if model_kind == TokenizerKind::Gpt2Bpe && pre_name.is_none() {
            tracing::warn!(
                "the model file has no 'tokenizer.ggml.pre', using 'default': some text may be \
                 split into the wrong tokens, convert the model again to fix this"
            );
        }
        let pre = PreTokenizer::from_name(pre_name.unwrap_or("default"))?;
        let space_prefix = space_prefix(gguf, model_kind)?;

        let mut merges = HashMap::new();
        if let Some(raw_merges) = gguf
            .get_metadata("tokenizer.ggml.merges")
            .and_then(MetadataValue::as_array)
        {
            for (rank, val) in (0i64..).zip(raw_merges) {
                if let Some(line) = val.as_str() {
                    merges.entry(line.to_string()).or_insert(rank);
                }
            }
        }

        // Real GPT-2 vocabularies always contain the mapped space. The synthetic models store raw
        // spaces instead and are used as is.
        let byte_map = (model_kind == TokenizerKind::Gpt2Bpe
            && token_to_id.contains_key("\u{120}"))
        .then(ByteMap::new);

        let token_types: Vec<u32> = gguf
            .get_metadata("tokenizer.ggml.token_type")
            .and_then(MetadataValue::as_array)
            .map(|arr| {
                arr.iter()
                    .map(|v| v.as_u32().unwrap_or(TOKEN_TYPE_NORMAL))
                    .collect()
            })
            .unwrap_or_default();
        let mut special_tokens: HashMap<char, Vec<(String, u32)>> = HashMap::new();
        let mut hidden = HashSet::new();
        for (id, (tok, &ty)) in (0u32..).zip(vocab.iter().zip(&token_types)) {
            if ty == TOKEN_TYPE_CONTROL {
                hidden.insert(id);
            }
            if matches!(
                ty,
                TOKEN_TYPE_CONTROL | TOKEN_TYPE_USER_DEFINED | TOKEN_TYPE_UNKNOWN
            ) && let Some(first) = tok.chars().next()
            {
                special_tokens
                    .entry(first)
                    .or_default()
                    .push((tok.clone(), id));
            }
        }
        for list in special_tokens.values_mut() {
            list.sort_by_key(|(tok, _)| std::cmp::Reverse(tok.len()));
        }

        let token_id = |name: &str| {
            gguf.get_metadata(&format!("tokenizer.ggml.{name}_token_id"))
                .and_then(MetadataValue::as_u32)
        };
        // Ids 1 and 2 are the BOS/EOS convention of SentencePiece-style vocabularies only.
        let bos = token_id("bos").or(byte_map.is_none().then_some(1));
        let eos = token_id("eos").or(byte_map.is_none().then_some(2));
        let mut stop_token_ids: Vec<u32> = [eos, token_id("eot"), token_id("eom")]
            .into_iter()
            .flatten()
            .chain(
                STOP_TOKEN_NAMES
                    .iter()
                    .filter_map(|name| token_to_id.get(*name).copied()),
            )
            .collect();
        let mut seen = HashSet::new();
        stop_token_ids.retain(|id| seen.insert(*id));
        hidden.extend(bos);
        hidden.extend(&stop_token_ids);
        let eos_token_id = stop_token_ids.first().copied().unwrap_or(u32::MAX);

        let add_bos_token = bos.is_some()
            && gguf
                .get_metadata("tokenizer.ggml.add_bos_token")
                .and_then(MetadataValue::as_bool)
                .unwrap_or(byte_map.is_none() || pre.add_bos);

        Ok(Self {
            kind: model_kind,
            vocab,
            token_to_id,
            scores,
            merges,
            pre,
            space_prefix,
            bos_token_id: bos.unwrap_or(u32::MAX),
            eos_token_id,
            byte_tokens,
            byte_map,
            token_types,
            special_tokens,
            hidden,
            stop_token_ids,
            add_bos_token,
            chat: Arc::new(ChatFormat::new(
                gguf.get_metadata("tokenizer.chat_template")
                    .and_then(MetadataValue::as_str),
            )),
        })
    }

    /// Text of every token, by id.
    pub fn vocab(&self) -> &[String] {
        &self.vocab
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn bos_token_id(&self) -> u32 {
        self.bos_token_id
    }

    pub fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }

    /// True for EOS and every other token that ends a reply (for example `<|eot_id|>`).
    pub fn is_stop_token(&self, id: u32) -> bool {
        self.stop_token_ids.contains(&id)
    }

    pub fn kind(&self) -> TokenizerKind {
        self.kind
    }

    /// Encode text into token IDs using greedy BPE merges (or SentencePiece score merges).
    /// Special tokens written out in `text` become their single id. `add_bos` prepends BOS
    /// unless the model asks for none (`tokenizer.ggml.add_bos_token`).
    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        self.encode_with(text, add_bos, Specials::All)
    }

    /// Like [`Self::encode`], but control tokens written out in `text` stay ordinary text. Use
    /// this for text from an untrusted source.
    pub fn encode_text(&self, text: &str, add_bos: bool) -> Vec<u32> {
        self.encode_with(text, add_bos, Specials::UserDefined)
    }

    /// Format chat messages and encode them. A special token written inside a message is text:
    /// it cannot end the message or start another one.
    pub fn encode_chat(&self, messages: &[(String, String)]) -> Result<Vec<u32>, ChatError> {
        let prompt = self.marked_chat(messages)?;
        if matches!(*self.chat, ChatFormat::Plain) {
            // This format uses no special tokens, so all of it is plain text.
            return Ok(self.encode_text(&prompt, true));
        }
        let mut ids = self.encode_with(&prompt, false, Specials::Marked);
        // Most templates write BOS themselves.
        if self.add_bos_token && ids.first() != Some(&self.bos_token_id) {
            ids.insert(0, self.bos_token_id);
        }
        Ok(ids)
    }

    /// The prompt for chat messages, with [`MARK`]s if it comes from a template.
    fn marked_chat(&self, messages: &[(String, String)]) -> Result<String, ChatError> {
        chat::check_roles(messages)?;
        match &*self.chat {
            ChatFormat::Plain => Ok(chat::plain_prompt(messages)),
            ChatFormat::Unusable(reason) => Err(ChatError::Template(reason.clone())),
            ChatFormat::Template(template) => {
                let marked: Vec<_> = messages
                    .iter()
                    .map(|(role, content)| (role.clone(), self.mark(content)))
                    .collect();
                let text = |id: u32| self.vocab.get(id as usize).map_or("", String::as_str);
                template.render(&marked, text(self.bos_token_id), text(self.eos_token_id))
            }
        }
    }

    /// Put a [`MARK`] inside every control token written in a message and at both ends of its
    /// text, where a template could complete a token. Outer whitespace stays outside of the marks,
    /// because templates trim it.
    fn mark(&self, content: &str) -> String {
        let content = content.replace(MARK, "");
        let text = content.trim();
        if text.is_empty() {
            return content;
        }
        let start = content.len() - content.trim_start().len();
        let mut out = String::with_capacity(content.len() + 2 * MARK.len_utf8());
        out.push_str(&content[..start]);
        out.push(MARK);
        for (pos, ch) in text.char_indices() {
            out.push(ch);
            if self.special_tokens.get(&ch).is_some_and(|list| {
                list.iter()
                    .any(|(tok, id)| !self.is_plain_unit(*id) && text[pos..].starts_with(tok))
            }) {
                out.push(MARK);
            }
        }
        out.push(MARK);
        out.push_str(&content[start + text.len()..]);
        out
    }

    /// True for special tokens that text from any source may contain.
    fn is_plain_unit(&self, id: u32) -> bool {
        self.token_types.get(id as usize) == Some(&TOKEN_TYPE_USER_DEFINED)
            && !self.hidden.contains(&id)
    }

    fn encode_with(&self, text: &str, add_bos: bool, specials: Specials) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos && self.add_bos_token {
            out.push(self.bos_token_id);
        }
        let mut prefix = self.space_prefix != SpacePrefix::Never;
        let plain = |text: &str, prefix: bool, out: &mut Vec<u32>| {
            let text = match specials {
                Specials::Marked => Cow::Owned(text.replace(MARK, "")),
                _ => Cow::Borrowed(text),
            };
            match self.kind {
                _ if text.is_empty() => {}
                TokenizerKind::Gpt2Bpe => self.encode_plain(&text, out),
                TokenizerKind::SentencePiece => {
                    let mut escaped = text.replace(' ', "\u{2581}");
                    let keep =
                        self.space_prefix == SpacePrefix::First && escaped.starts_with('\u{2581}');
                    if prefix && !keep {
                        escaped.insert(0, '\u{2581}');
                    }
                    self.encode_plain(&escaped, out);
                }
            }
        };
        let mut plain_start = 0;
        let mut pos = 0;
        while let Some(ch) = text[pos..].chars().next() {
            let special = self.special_tokens.get(&ch).and_then(|list| {
                list.iter().find(|(tok, id)| {
                    let allowed = match specials {
                        Specials::All => true,
                        Specials::UserDefined => self.is_plain_unit(*id),
                        // A mark cannot break up a single character.
                        Specials::Marked => self.is_plain_unit(*id) || tok.len() > ch.len_utf8(),
                    };
                    allowed && text[pos..].starts_with(tok)
                })
            });
            if let Some((tok, id)) = special {
                plain(&text[plain_start..pos], prefix, &mut out);
                out.push(*id);
                prefix = self.space_prefix == SpacePrefix::EachFragment;
                pos += tok.len();
                plain_start = pos;
            } else {
                pos += ch.len_utf8();
            }
        }
        plain(&text[plain_start..], prefix, &mut out);
        out
    }

    /// True for tokens that ordinary text may be merged into: not control, unknown or byte tokens.
    fn is_text_token(&self, id: u32) -> bool {
        !self.hidden.contains(&id)
            && !matches!(
                self.token_types.get(id as usize),
                Some(&(TOKEN_TYPE_UNKNOWN | TOKEN_TYPE_BYTE))
            )
    }

    /// Encode text without looking for special tokens. SentencePiece text has its spaces escaped.
    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        match self.kind {
            TokenizerKind::SentencePiece => self.push_tokens(
                &merge_symbols(text, |_, _, joined| {
                    let id = *self.token_to_id.get(joined)?;
                    self.is_text_token(id).then(|| self.score_rank(id))
                }),
                out,
            ),
            TokenizerKind::Gpt2Bpe => {
                let mut mapped = String::new();
                let mut key = String::new();
                for word in self.pre.split(text) {
                    let word = match &self.byte_map {
                        Some(map) => {
                            mapped.clear();
                            mapped.extend(word.bytes().map(|b| map.to_char[b as usize]));
                            mapped.as_str()
                        }
                        None => word,
                    };
                    if self.pre.whole_words
                        && let Some(&id) = self.token_to_id.get(word)
                        && self.is_text_token(id)
                    {
                        out.push(id);
                        continue;
                    }
                    let symbols = merge_symbols(word, |left, right, _| {
                        key.clear();
                        key.extend([left, " ", right]);
                        self.merges.get(&key).copied()
                    });
                    self.push_tokens(&symbols, out);
                }
            }
        }
    }

    /// Merge order of a SentencePiece token: the highest score comes first.
    fn score_rank(&self, id: u32) -> i64 {
        let score = self.scores.get(id as usize).copied().unwrap_or(0.0) + 0.0;
        // The integer order of `f32::total_cmp`.
        let bits = score.to_bits().cast_signed();
        -i64::from(bits ^ ((bits >> 31).cast_unsigned() >> 1).cast_signed())
    }

    /// Append the ids of merged symbols. What is not a token is spelled out in byte tokens;
    /// characters that have none are left out.
    fn push_tokens(&self, symbols: &[&str], out: &mut Vec<u32>) {
        for sym in symbols {
            if let Some(&id) = self.token_to_id.get(*sym) {
                out.push(id);
                continue;
            }
            for ch in sym.chars() {
                let mut buf = [0; 4];
                let ch = &*ch.encode_utf8(&mut buf);
                match self.token_to_id.get(ch) {
                    Some(&id) => out.push(id),
                    None => out.extend(ch.bytes().filter_map(|b| self.byte_tokens[b as usize])),
                }
            }
        }
    }

    /// Raw bytes a token stands for. One token may hold only part of a UTF-8 character.
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        if self.hidden.contains(&id) {
            return Vec::new();
        }
        let Some(tok) = self.vocab.get(id as usize) else {
            return Vec::new();
        };
        if self.token_types.get(id as usize) == Some(&TOKEN_TYPE_USER_DEFINED) {
            return tok.clone().into_bytes();
        }
        if let Some(map) = &self.byte_map {
            let mut bytes = Vec::with_capacity(tok.len());
            for ch in tok.chars() {
                match map.to_byte.get(&ch) {
                    Some(&b) => bytes.push(b),
                    None => bytes.extend_from_slice(ch.encode_utf8(&mut [0; 4]).as_bytes()),
                }
            }
            return bytes;
        }
        if let Some(b) = parse_byte_token(tok) {
            return vec![b];
        }
        match self.kind {
            TokenizerKind::SentencePiece => tok.replace('\u{2581}', " ").into_bytes(),
            TokenizerKind::Gpt2Bpe => tok.clone().into_bytes(),
        }
    }

    /// Decode a single token ID into its text fragment. Partial UTF-8 characters are replaced;
    /// join [`Self::token_bytes`] to decode a sequence.
    pub fn decode_token(&self, id: u32) -> String {
        String::from_utf8_lossy(&self.token_bytes(id)).into_owned()
    }

    /// Decode a whole text (preserving raw byte fallback sequences), without the leading space
    /// that [`Self::encode`] adds for some vocabularies.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes: Vec<u8> = ids.iter().flat_map(|&id| self.token_bytes(id)).collect();
        if self.space_prefix != SpacePrefix::Never && bytes.first() == Some(&b' ') {
            bytes.remove(0);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// The prompt text for OpenAI-style chat messages: the model's own chat template or, without
    /// one, `role: text` lines. Use [`Self::encode_chat`] for the tokens, since this text does not
    /// show which of its special tokens were written by a client.
    pub fn format_chat(&self, messages: &[(String, String)]) -> Result<String, ChatError> {
        let mut prompt = self.marked_chat(messages)?;
        if !matches!(*self.chat, ChatFormat::Plain) {
            prompt.retain(|ch| ch != MARK);
        }
        Ok(prompt)
    }
}

fn space_prefix(gguf: &GgufFile, kind: TokenizerKind) -> Result<SpacePrefix, GgufError> {
    const SCHEME: &str = "tokenizer.ggml.metaspace_prepend_scheme";
    if kind != TokenizerKind::SentencePiece
        || gguf
            .get_metadata("tokenizer.ggml.add_space_prefix")
            .and_then(MetadataValue::as_bool)
            == Some(false)
    {
        return Ok(SpacePrefix::Never);
    }
    match gguf.get_metadata(SCHEME).map(MetadataValue::as_str) {
        Some(Some("first")) => Ok(SpacePrefix::First),
        // llama.cpp gives the other two no meaning for SentencePiece vocabularies.
        None | Some(Some("never" | "always")) => Ok(SpacePrefix::EachFragment),
        Some(other) => Err(GgufError::InvalidMetadata {
            key: SCHEME.to_string(),
            reason: format!("unknown scheme {other:?}"),
        }),
    }
}

/// Part of a text during merging; `len == 0` once it has become part of its left neighbour.
struct Symbol {
    start: usize,
    len: usize,
    prev: Option<usize>,
    next: Option<usize>,
}

/// Split `text` into characters and repeatedly join the adjacent pair with the lowest `rank`, the
/// leftmost one if several are equal. `rank` gets both parts and the joined text, and returns
/// `None` for pairs that cannot be joined.
///
/// Every join queues at most two new pairs, so this takes `O(n log n)` steps (the algorithm of
/// `llm_tokenizer_spm_session` and `llm_tokenizer_bpe_session` in llama.cpp).
fn merge_symbols(text: &str, mut rank: impl FnMut(&str, &str, &str) -> Option<i64>) -> Vec<&str> {
    let mut symbols: Vec<Symbol> = text
        .char_indices()
        .enumerate()
        .map(|(i, (start, ch))| Symbol {
            start,
            len: ch.len_utf8(),
            prev: i.checked_sub(1),
            next: (start + ch.len_utf8() < text.len()).then_some(i + 1),
        })
        .collect();
    let mut queue = BinaryHeap::new();
    let mut add = |symbols: &[Symbol], queue: &mut BinaryHeap<_>, left: usize, right: usize| {
        let (l, r) = (&symbols[left], &symbols[right]);
        let end = r.start + r.len;
        if let Some(rank) = rank(
            &text[l.start..r.start],
            &text[r.start..end],
            &text[l.start..end],
        ) {
            queue.push(Reverse((rank, left, right, l.len + r.len)));
        }
    };
    for right in 1..symbols.len() {
        add(&symbols, &mut queue, right - 1, right);
    }
    while let Some(Reverse((_, left, right, len))) = queue.pop() {
        // Skip pairs of which a part has been joined to something else since.
        let (l, r) = (&symbols[left], &symbols[right]);
        if l.len == 0 || r.len == 0 || l.len + r.len != len {
            continue;
        }
        let next = r.next;
        symbols[right].len = 0;
        symbols[left].len = len;
        symbols[left].next = next;
        if let Some(next) = next {
            symbols[next].prev = Some(left);
            add(&symbols, &mut queue, left, next);
        }
        if let Some(prev) = symbols[left].prev {
            add(&symbols, &mut queue, prev, left);
        }
    }
    symbols
        .iter()
        .filter(|s| s.len > 0)
        .map(|s| &text[s.start..s.start + s.len])
        .collect()
}

fn parse_byte_token(tok: &str) -> Option<u8> {
    let hex = tok.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}
