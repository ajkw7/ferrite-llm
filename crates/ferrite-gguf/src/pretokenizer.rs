//! Word splitting that GPT-2 style vocabularies apply before any BPE merge.
//!
//! The converter records which one a model was trained with in `tokenizer.ggml.pre`. Names,
//! patterns and flags follow llama.cpp at commit 532f04b (`llama_vocab_get_bpe_pre` and
//! `llama_vocab::impl::load` in `src/llama-vocab.cpp`), which takes the patterns from each model's
//! `tokenizer.json`: <https://github.com/ggml-org/llama.cpp/blob/532f04bf68004eaa515dc6bce28000dec8f8a065/src/llama-vocab.cpp>.
//!
//! The `regex` crate runs in linear time but has no lookahead, so `\s+(?!\S)|\s+` is written as
//! the capture group `(\s+)`; [`PreTokenizer::split`] gives back the last space of such a match.

use regex::Regex;

use crate::error::GgufError;

/// `\s*[\r\n]+|\s+(?!\S)|\s+`
const SPACES: &str = r"\s*[\r\n]+|(\s+)";
const CONTRACTIONS: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)";
const GPT2: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|(\s+)";
const DIGIT: &str = r"\p{N}";
const THREE_ASCII_DIGITS: &str = "[0-9][0-9][0-9]";
const CJK_AND_OTHERS: &str = r"[\u{4e00}-\u{9fa5}\u{800}-\u{4e00}\u{ac00}-\u{d7ff}]+";

/// The letters DeepSeek LLM lists one by one.
const DEEPSEEK_LETTERS: &[&str] = &[
    r"A-Za-z\u{b5}\u{c0}-\u{d6}\u{d8}-\u{f6}\u{f8}-\u{1ba}\u{1bc}-\u{1bf}\u{1c4}-\u{293}",
    r"\u{295}-\u{2af}\u{370}-\u{373}\u{376}\u{377}\u{37b}-\u{37d}\u{37f}\u{386}\u{388}-\u{38a}",
    r"\u{38c}\u{38e}-\u{3a1}\u{3a3}-\u{3f5}\u{3f7}-\u{481}\u{48a}-\u{52f}\u{531}-\u{556}",
    r"\u{10a0}-\u{10c5}\u{13a0}-\u{13f5}\u{13f8}-\u{13fd}\u{1c90}-\u{1cba}\u{1cbd}-\u{1cbf}",
    r"\u{1d00}-\u{1d2b}\u{1d6b}-\u{1d77}\u{1d79}-\u{1d9a}\u{1e00}-\u{1f15}\u{1f18}-\u{1f1d}",
    r"\u{1f20}-\u{1f45}\u{1f48}-\u{1f4d}\u{1f50}-\u{1f57}\u{1f59}\u{1f5b}\u{1f5d}",
    r"\u{1f5f}-\u{1f7d}\u{1f80}-\u{1fb4}\u{1fb6}-\u{1fbc}\u{1fbe}\u{1fc2}-\u{1fc4}",
    r"\u{1fc6}-\u{1fcc}\u{1fd0}-\u{1fd3}\u{1fd6}-\u{1fdb}\u{1fe0}-\u{1fec}\u{1ff2}-\u{1ff4}",
    r"\u{1ff6}-\u{1ffc}\u{2102}\u{2107}\u{210a}-\u{2113}\u{2115}\u{2119}-\u{211d}\u{2124}",
    r"\u{2126}\u{2128}\u{212a}-\u{212d}\u{212f}-\u{2134}\u{2139}\u{213c}-\u{213f}",
    r"\u{2145}-\u{2149}\u{214e}\u{2183}\u{2184}\u{2c00}-\u{2c7b}\u{2c7e}-\u{2ce4}",
    r"\u{2ceb}-\u{2cee}\u{2cf2}\u{2cf3}\u{a640}-\u{a66d}\u{a680}-\u{a69b}\u{a722}-\u{a76f}",
    r"\u{a771}-\u{a787}\u{a78b}-\u{a78e}\u{ab70}-\u{abbf}\u{fb00}-\u{fb06}\u{fb13}-\u{fb17}",
    r"\u{ff21}-\u{ff3a}\u{ff41}-\u{ff5a}\u{10400}-\u{1044f}\u{104b0}-\u{104d3}",
    r"\u{104d8}-\u{104fb}\u{10c80}-\u{10cb2}\u{10cc0}-\u{10cf2}\u{118a0}-\u{118df}",
    r"\u{1e900}-\u{1e943}",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Family {
    Default,
    Llama3,
    Gpt2,
    /// GPT-2 with every digit on its own.
    DigitsGpt2,
    Qwen2,
    Falcon,
    DeepseekLlm,
    DeepseekCoder,
    DeepseekV3,
    Tekken,
    Gpt4o,
}

impl Family {
    fn patterns(self) -> Vec<String> {
        // Llama 3 and Qwen2 differ only in how many digits form a word.
        let llama3 = |digits: &str| {
            format!(
                r"{CONTRACTIONS}|[^\r\n\p{{L}}\p{{N}}]?\p{{L}}+|{digits}| ?[^\s\p{{L}}\p{{N}}]+[\r\n]*|{SPACES}"
            )
        };
        // Words that also split where the case changes, each followed by `suffix`.
        let cased = |suffix: &str, digits: &str| {
            let upper = r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]";
            let lower = r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]";
            let prefix = r"[^\r\n\p{L}\p{N}]?";
            format!(
                r"{prefix}{upper}*{lower}+{suffix}|{prefix}{upper}+{lower}*{suffix}|{digits}| ?[^\s\p{{L}}\p{{N}}]+[\r\n/]*|{SPACES}"
            )
        };
        match self {
            Self::Default => vec![
                r"[\p{P}\$\+<=>\^~\|]+".into(),
                GPT2.into(),
                r"\p{N}+".into(),
                THREE_ASCII_DIGITS.into(),
            ],
            Self::Llama3 => vec![llama3(r"\p{N}{1,3}")],
            Self::Gpt2 => vec![GPT2.into()],
            Self::DigitsGpt2 => vec![DIGIT.into(), GPT2.into()],
            Self::Qwen2 => vec![llama3(DIGIT)],
            Self::Falcon => vec![
                r"[\p{P}\$\+<=>\^~\|`]+".into(),
                GPT2.into(),
                THREE_ASCII_DIGITS.into(),
            ],
            Self::DeepseekLlm => vec![
                r"[\r\n]".into(),
                format!(r"\s?[{}]+", DEEPSEEK_LETTERS.concat()),
                r"\s?[!-/:-~\u{ff01}-\u{ff0f}\u{ff1a}-\u{ff5e}\u{2018}-\u{201f}\u{3000}-\u{3002}]+"
                    .into(),
                r"\s+$".into(),
                CJK_AND_OTHERS.into(),
                DIGIT.into(),
            ],
            Self::DeepseekCoder => vec![
                r"[\r\n]".into(),
                r"\s?\p{L}+".into(),
                r"\s?\p{P}+".into(),
                CJK_AND_OTHERS.into(),
                DIGIT.into(),
            ],
            Self::DeepseekV3 => vec![
                r"\p{N}{1,3}".into(),
                r"[\u{4e00}-\u{9fa5}\u{3040}-\u{309f}\u{30a0}-\u{30ff}]+".into(),
                format!(
                    r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{{|}}~][A-Za-z]+|[^\r\n\p{{L}}\p{{P}}\p{{S}}]?[\p{{L}}\p{{M}}]+| ?[\p{{P}}\p{{S}}]+[\r\n]*|{SPACES}"##
                ),
            ],
            Self::Tekken => vec![cased("", DIGIT)],
            Self::Gpt4o => vec![cased(&format!("{CONTRACTIONS}?"), r"\p{N}{1,3}")],
        }
    }
}

/// `(name, family, a word that is a token skips the merges, BOS is added by default)`.
const KNOWN: &[(&str, Family, bool, bool)] = &[
    ("default", Family::Default, false, false),
    ("llama3", Family::Llama3, true, true),
    ("llama-v3", Family::Llama3, true, true),
    ("llama-bpe", Family::Llama3, true, true),
    ("falcon3", Family::Llama3, true, true),
    ("falcon-h1", Family::Llama3, true, true),
    ("midm-2.0", Family::Llama3, true, true),
    ("lfm2", Family::Llama3, true, true),
    ("smaug-bpe", Family::Llama3, false, false),
    ("dbrx", Family::Llama3, false, false),
    ("chatglm-bpe", Family::Llama3, false, false),
    ("glm4", Family::Llama3, true, false),
    ("gpt-2", Family::Gpt2, false, false),
    ("phi-2", Family::Gpt2, false, false),
    ("gigachat", Family::Gpt2, false, false),
    ("a.x-4.0", Family::Gpt2, false, false),
    ("mellum", Family::Gpt2, false, false),
    ("mpt", Family::Gpt2, false, false),
    ("olmo", Family::Gpt2, false, false),
    ("jais", Family::Gpt2, false, false),
    ("trillion", Family::Gpt2, false, false),
    ("exaone4", Family::Gpt2, false, false),
    ("granite-docling", Family::Gpt2, false, false),
    ("smollm", Family::DigitsGpt2, false, false),
    ("starcoder", Family::DigitsGpt2, false, false),
    ("refact", Family::DigitsGpt2, false, false),
    ("command-r", Family::DigitsGpt2, false, false),
    ("codeshell", Family::DigitsGpt2, false, false),
    ("exaone", Family::DigitsGpt2, false, false),
    ("minerva-7b", Family::DigitsGpt2, false, false),
    ("mellum2", Family::DigitsGpt2, false, false),
    ("qwen2", Family::Qwen2, false, false),
    ("deepseek-r1-qwen", Family::Qwen2, false, false),
    ("kormo", Family::Qwen2, false, false),
    ("f2llmv2", Family::Qwen2, false, false),
    ("domyn-edge", Family::Qwen2, false, false),
    ("megrez", Family::Qwen2, false, false),
    ("stablelm2", Family::Qwen2, false, false),
    ("hunyuan", Family::Qwen2, false, false),
    ("solar-open", Family::Qwen2, false, false),
    ("grok-2", Family::Qwen2, false, false),
    ("falcon", Family::Falcon, false, false),
    ("deepseek-llm", Family::DeepseekLlm, false, false),
    ("deepseek-coder", Family::DeepseekCoder, false, false),
    ("deepseek-v3", Family::DeepseekV3, false, false),
    ("hunyuan-dense", Family::DeepseekV3, false, false),
    ("joyai-llm", Family::DeepseekV3, false, false),
    ("tekken", Family::Tekken, true, true),
    ("pixtral", Family::Tekken, true, true),
    ("gpt-4o", Family::Gpt4o, false, false),
    ("llama4", Family::Gpt4o, false, false),
    ("kanana2", Family::Gpt4o, false, false),
    ("talkie", Family::Gpt4o, false, false),
    ("minimax-m2", Family::Gpt4o, false, false),
];

#[derive(Debug, Clone)]
pub(crate) struct PreTokenizer {
    /// Applied one after the other, each to the pieces the previous one left.
    regexes: Vec<Regex>,
    /// A word that is itself a token is used as it is (`ignore_merges` in llama.cpp).
    pub(crate) whole_words: bool,
    pub(crate) add_bos: bool,
}

impl PreTokenizer {
    /// An unknown name is an error, as in llama.cpp: a wrong split degrades the output without
    /// any other sign.
    pub(crate) fn from_name(name: &str) -> Result<Self, GgufError> {
        let &(_, family, whole_words, add_bos) = KNOWN
            .iter()
            .find(|(known, ..)| *known == name)
            .ok_or_else(|| GgufError::UnsupportedPreTokenizer(name.to_string()))?;
        let regexes = family
            .patterns()
            .iter()
            .map(|p| Regex::new(p))
            .collect::<Result<_, _>>()
            .map_err(|e| GgufError::UnsupportedPreTokenizer(format!("{name}: {e}")))?;
        Ok(Self {
            regexes,
            whole_words,
            add_bos,
        })
    }

    /// Split `text` into words. Text that a pattern does not match forms words of its own, so
    /// nothing is lost.
    pub(crate) fn split<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let mut words = vec![text];
        for regex in &self.regexes {
            let mut next = Vec::with_capacity(words.len());
            for word in words {
                split_word(regex, word, &mut next);
            }
            words = next;
        }
        words
    }
}

fn split_word<'a>(regex: &Regex, text: &'a str, out: &mut Vec<&'a str>) {
    let mut caps = regex.capture_locations();
    let mut pos = 0; // start of the text not yet in `out`
    let mut from = 0;
    while let Some(m) = regex.captures_read_at(&mut caps, text, from) {
        let mut end = m.end();
        if caps.len() > 1 && caps.get(1).is_some() && end < text.len() {
            // `\s+(?!\S)`: the last space of a run belongs to the word after it, if any is left.
            let last = m.as_str().chars().next_back().map_or(0, char::len_utf8);
            if end - last > m.start() {
                end -= last;
            }
        }
        if m.start() > pos {
            out.push(&text[pos..m.start()]);
        }
        out.push(&text[m.start()..end]);
        pos = end;
        from = end;
    }
    if pos < text.len() {
        out.push(&text[pos..]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_match_a_lookahead_regex_engine() -> Result<(), Box<dyn std::error::Error>> {
        let data: serde_json::Value =
            serde_json::from_str(include_str!("../tests/data/tokenizer_vectors.json"))?;
        let inputs: Vec<String> = serde_json::from_value(data["inputs"].clone())?;
        let splits = data["splits"].as_object().ok_or("no splits")?;
        for (_, family, ..) in KNOWN {
            let covered =
                |(name, _): (&String, _)| KNOWN.iter().any(|(n, f, ..)| n == name && f == family);
            assert!(splits.iter().any(covered), "no vectors for {family:?}");
        }
        for (name, expected) in splits {
            let expected: Vec<Vec<usize>> = serde_json::from_value(expected.clone())?;
            let pre = PreTokenizer::from_name(name)?;
            assert_eq!(inputs.len(), expected.len());
            for (text, lengths) in inputs.iter().zip(expected) {
                let words = pre.split(text);
                let got: Vec<usize> = words.iter().map(|w| w.chars().count()).collect();
                assert_eq!(got, lengths, "{name}: {text:?} became {words:?}");
                assert_eq!(words.concat(), *text);
            }
        }
        Ok(())
    }

    #[test]
    fn every_known_name_loads_and_others_are_errors() -> Result<(), GgufError> {
        for (name, ..) in KNOWN {
            PreTokenizer::from_name(name)?;
        }
        for name in ["", "kimi-k2", "LLAMA3"] {
            let err = PreTokenizer::from_name(name);
            assert!(matches!(err, Err(GgufError::UnsupportedPreTokenizer(n)) if n == name));
        }
        Ok(())
    }
}
