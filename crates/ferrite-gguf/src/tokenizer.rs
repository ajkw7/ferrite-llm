use std::collections::HashMap;

use crate::error::GgufError;
use crate::reader::GgufFile;
use crate::types::MetadataValue;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenizerKind {
    SentencePiece,
    Gpt2Bpe,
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
    merges: HashMap<(String, String), usize>,
    bos_token_id: u32,
    eos_token_id: u32,
    byte_tokens: [Option<u32>; 256],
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

        let mut merges = HashMap::new();
        if let Some(raw_merges) = gguf
            .get_metadata("tokenizer.ggml.merges")
            .and_then(MetadataValue::as_array)
        {
            for (rank, val) in raw_merges.iter().enumerate() {
                if let Some(line) = val.as_str()
                    && let Some((a, b)) = line.split_once(' ')
                {
                    merges.insert((a.to_string(), b.to_string()), rank);
                }
            }
        }

        let bos_token_id = gguf
            .get_metadata("tokenizer.ggml.bos_token_id")
            .and_then(MetadataValue::as_u32)
            .unwrap_or(1);
        let eos_token_id = gguf
            .get_metadata("tokenizer.ggml.eos_token_id")
            .and_then(MetadataValue::as_u32)
            .unwrap_or(2);

        Ok(Self {
            kind: model_kind,
            vocab,
            token_to_id,
            scores,
            merges,
            bos_token_id,
            eos_token_id,
            byte_tokens,
        })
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

    pub fn kind(&self) -> TokenizerKind {
        self.kind
    }

    /// Encode text into token IDs using greedy BPE merges (or SentencePiece score merges).
    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos {
            out.push(self.bos_token_id);
        }
        if text.is_empty() {
            return out;
        }

        let normalized = match self.kind {
            TokenizerKind::SentencePiece => text.replace(' ', "\u{2581}"),
            TokenizerKind::Gpt2Bpe => text.to_string(),
        };

        // Start with finest known symbols: single chars if in vocab, otherwise byte fallback.
        let mut symbols: Vec<String> = Vec::with_capacity(normalized.len());
        for ch in normalized.chars() {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            if self.token_to_id.contains_key(s) {
                symbols.push(s.to_string());
            } else {
                for &b in s.as_bytes() {
                    let bt = format!("<0x{b:02X}>");
                    if self.token_to_id.contains_key(&bt) {
                        symbols.push(bt);
                    } else if let Some(id) = self.byte_tokens[b as usize] {
                        symbols.push(self.vocab[id as usize].clone());
                    } else {
                        symbols.push(s.to_string());
                        break;
                    }
                }
            }
        }

        // Iteratively merge the best adjacent pair.
        if !self.merges.is_empty() {
            while symbols.len() >= 2 {
                let mut best_idx = None;
                let mut best_rank = usize::MAX;
                for i in 0..(symbols.len() - 1) {
                    let key = (symbols[i].clone(), symbols[i + 1].clone());
                    if let Some(&rank) = self.merges.get(&key)
                        && rank < best_rank
                    {
                        best_rank = rank;
                        best_idx = Some(i);
                    }
                }
                let Some(idx) = best_idx else {
                    break;
                };
                let merged = format!("{}{}", symbols[idx], symbols[idx + 1]);
                if self.token_to_id.contains_key(&merged) {
                    symbols[idx] = merged;
                    symbols.remove(idx + 1);
                } else {
                    break;
                }
            }
        } else {
            // SentencePiece score-based merge.
            while symbols.len() >= 2 {
                let mut best_idx = None;
                let mut best_score = f32::NEG_INFINITY;
                for i in 0..(symbols.len() - 1) {
                    let candidate = format!("{}{}", symbols[i], symbols[i + 1]);
                    if let Some(&id) = self.token_to_id.get(&candidate) {
                        let score = self.scores.get(id as usize).copied().unwrap_or(0.0);
                        if score > best_score {
                            best_score = score;
                            best_idx = Some(i);
                        }
                    }
                }
                let Some(idx) = best_idx else {
                    break;
                };
                let merged = format!("{}{}", symbols[idx], symbols[idx + 1]);
                symbols[idx] = merged;
                symbols.remove(idx + 1);
            }
        }

        for sym in symbols {
            if let Some(&id) = self.token_to_id.get(&sym) {
                out.push(id);
            }
        }
        out
    }

    /// Decode a single token ID into its raw text fragment.
    pub fn decode_token(&self, id: u32) -> String {
        if id == self.bos_token_id || id == self.eos_token_id {
            return String::new();
        }
        let Some(tok) = self.vocab.get(id as usize) else {
            return String::new();
        };
        if let Some(b) = parse_byte_token(tok) {
            return String::from_utf8_lossy(&[b]).into_owned();
        }
        match self.kind {
            TokenizerKind::SentencePiece => tok.replace('\u{2581}', " "),
            TokenizerKind::Gpt2Bpe => tok.clone(),
        }
    }

    /// Decode a sequence of token IDs into a UTF-8 string (preserving raw byte fallback sequences).
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if id == self.bos_token_id || id == self.eos_token_id {
                continue;
            }
            let Some(tok) = self.vocab.get(id as usize) else {
                continue;
            };
            if let Some(b) = parse_byte_token(tok) {
                bytes.push(b);
            } else {
                let s = match self.kind {
                    TokenizerKind::SentencePiece => tok.replace('\u{2581}', " "),
                    TokenizerKind::Gpt2Bpe => tok.clone(),
                };
                bytes.extend_from_slice(s.as_bytes());
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Format OpenAI-style chat messages into a clean prompt string.
    pub fn format_chat(&self, messages: &[(String, String)]) -> String {
        let mut prompt = String::new();
        for (role, content) in messages {
            prompt.push_str(role);
            prompt.push_str(": ");
            prompt.push_str(content);
            prompt.push('\n');
        }
        prompt.push_str("assistant: ");
        prompt
    }
}

fn parse_byte_token(tok: &str) -> Option<u8> {
    let hex = tok.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}
