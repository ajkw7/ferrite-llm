use std::collections::HashMap;

use ferrite_gguf::Tokenizer;

use crate::fsm::{JsonFsm, StateKey};

/// Default for [`GrammarMasker::max_cache_bytes`]: thousands of masks for a vocabulary of 128k
/// tokens, which take 16 KB each.
const DEFAULT_MAX_CACHE_BYTES: usize = 64 * 1024 * 1024;

/// Vocabulary token masker that caches valid-token sets per FSM state
/// to guarantee constrained JSON output with minimal per-token overhead.
pub struct GrammarMasker {
    token_bytes: Vec<Vec<u8>>,
    /// One bit per token. EOS is not part of it.
    mask_cache: HashMap<StateKey, Vec<u64>>,
    /// Memory used by `mask_cache`, approximately.
    cache_bytes: usize,
    /// The cache is emptied when it would grow beyond this.
    pub(crate) max_cache_bytes: usize,
}

impl GrammarMasker {
    pub fn from_tokenizer(tokenizer: &Tokenizer) -> Self {
        let vocab_size = tokenizer.vocab_size();
        let mut token_bytes = Vec::with_capacity(vocab_size);
        for id in 0..vocab_size {
            token_bytes.push(tokenizer.token_bytes(id as u32));
        }
        Self {
            token_bytes,
            mask_cache: HashMap::new(),
            cache_bytes: 0,
            max_cache_bytes: DEFAULT_MAX_CACHE_BYTES,
        }
    }

    /// Mask disallowed tokens in `logits` by setting them to `f32::NEG_INFINITY`.
    /// `eos_id` is allowed if and only if `fsm.can_end()`.
    pub fn apply_mask(&mut self, fsm: &JsonFsm, eos_id: u32, logits: &mut [f32]) {
        let key = fsm.state_key();
        if let Some(cached) = self.mask_cache.get(&key) {
            mask_logits(cached, fsm, eos_id, logits);
            return;
        }
        let mut allowed = vec![0u64; self.token_bytes.len().div_ceil(64)];
        for (id, bytes) in self.token_bytes.iter().enumerate() {
            if !bytes.is_empty() && fsm.can_accept_bytes(bytes) {
                allowed[id / 64] |= 1 << (id % 64);
            }
        }
        mask_logits(&allowed, fsm, eos_id, logits);

        // Twice the key, because the table has free slots.
        let bytes = 2 * key.bytes() + allowed.len() * size_of::<u64>();
        if self.cache_bytes + bytes > self.max_cache_bytes {
            self.mask_cache = HashMap::new();
            self.cache_bytes = 0;
        }
        if bytes <= self.max_cache_bytes {
            self.mask_cache.insert(key, allowed);
            self.cache_bytes += bytes;
        }
    }

    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.token_bytes
            .get(id as usize)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    #[cfg(test)]
    pub(crate) fn cache_usage(&self) -> (usize, usize) {
        (self.mask_cache.len(), self.cache_bytes)
    }
}

fn mask_logits(allowed: &[u64], fsm: &JsonFsm, eos_id: u32, logits: &mut [f32]) {
    for (id, logit) in logits.iter_mut().enumerate() {
        let ok = if id == eos_id as usize {
            fsm.can_end()
        } else {
            allowed
                .get(id / 64)
                .is_some_and(|w| w >> (id % 64) & 1 == 1)
        };
        if !ok {
            *logit = f32::NEG_INFINITY;
        }
    }
}
