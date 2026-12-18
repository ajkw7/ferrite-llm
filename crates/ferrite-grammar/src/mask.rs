use std::collections::HashMap;

use ferrite_gguf::Tokenizer;

use crate::fsm::JsonFsm;

/// Vocabulary token masker that caches valid-token lists per FSM state key
/// to guarantee constrained JSON output with minimal per-token overhead.
pub struct GrammarMasker {
    token_bytes: Vec<Vec<u8>>,
    mask_cache: HashMap<u64, Vec<u32>>,
    max_cache_entries: usize,
}

impl GrammarMasker {
    pub fn from_tokenizer(tokenizer: &Tokenizer) -> Self {
        let vocab_size = tokenizer.vocab_size();
        let mut token_bytes = Vec::with_capacity(vocab_size);
        for id in 0..vocab_size {
            token_bytes.push(tokenizer.decode_token(id as u32).into_bytes());
        }
        Self {
            token_bytes,
            mask_cache: HashMap::new(),
            max_cache_entries: 4096,
        }
    }

    /// Mask disallowed tokens in `logits` by setting them to `f32::NEG_INFINITY`.
    /// `eos_id` is allowed if and only if `fsm.is_complete()`.
    pub fn apply_mask(&mut self, fsm: &JsonFsm, eos_id: u32, logits: &mut [f32]) {
        let key = fsm.state_key();
        let allowed = if let Some(cached) = self.mask_cache.get(&key) {
            cached
        } else {
            if self.mask_cache.len() >= self.max_cache_entries {
                self.mask_cache.clear();
            }
            let mut valid = Vec::new();
            for (id, bytes) in self.token_bytes.iter().enumerate() {
                let tid = id as u32;
                if tid == eos_id {
                    if fsm.is_complete() {
                        valid.push(tid);
                    }
                    continue;
                }
                if bytes.is_empty() {
                    continue;
                }
                if fsm.can_accept_bytes(bytes) {
                    valid.push(tid);
                }
            }
            self.mask_cache.entry(key).or_insert(valid)
        };

        let mut keep = vec![false; logits.len()];
        for &tid in allowed {
            if let Some(slot) = keep.get_mut(tid as usize) {
                *slot = true;
            }
        }
        if fsm.is_complete()
            && let Some(slot) = keep.get_mut(eos_id as usize)
        {
            *slot = true;
        }
        for (logit, ok) in logits.iter_mut().zip(keep) {
            if !ok {
                *logit = f32::NEG_INFINITY;
            }
        }
    }

    pub fn token_bytes(&self, id: u32) -> &[u8] {
        self.token_bytes
            .get(id as usize)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }
}
