//! Speculative decoding inside the scheduler: a small draft model proposes tokens for a running
//! request, and the target model checks all of them in one pass.

use ferrite_core::{BatchToken, CoreError, LlamaModel};
use ferrite_gguf::Tokenizer;
use ferrite_grammar::{GrammarMasker, JsonFsm};
use ferrite_kv::{BlockTable, KvCacheError, PagedKvCache};

use crate::sampler::{Rng, SamplingParams, logits_to_probs, sample_from_probs};
use crate::scheduler::{EngineError, Sequence};

/// Models of one family may pad their vocabularies differently; llama.cpp accepts the same
/// difference (`SPEC_VOCAB_MAX_SIZE_DIFFERENCE` in `common/speculative.cpp`).
const MAX_VOCAB_DIFFERENCE: usize = 128;

/// A draft model with its own KV pool.
pub struct DraftModel {
    model: LlamaModel,
    kv_cache: PagedKvCache,
    max_tokens: usize,
}

/// The state of one request in the draft model.
#[derive(Debug, Default)]
pub struct DraftState {
    table: BlockTable,
    num_computed: usize,
    /// Set after an error; the request goes on without speculation.
    disabled: bool,
}

/// Proposed tokens and the distributions they were drawn from.
pub(crate) struct Proposal {
    pub tokens: Vec<u32>,
    probs: Vec<Vec<f32>>,
}

/// What a request samples with, apart from the logits.
pub(crate) struct SamplingState<'a> {
    pub params: &'a SamplingParams,
    pub history: Vec<u32>,
    pub fsm: Option<JsonFsm>,
}

impl<'a> SamplingState<'a> {
    pub(crate) fn of(seq: &'a Sequence) -> Self {
        Self {
            params: &seq.params,
            history: seq.output_tokens.clone(),
            fsm: seq.fsm.clone(),
        }
    }

    fn probs(
        &self,
        logits: &mut [f32],
        masker: &mut Option<GrammarMasker>,
        tokenizer: &Tokenizer,
    ) -> Vec<f32> {
        mask_logits(self.fsm.as_ref(), logits, masker, tokenizer);
        logits_to_probs(logits, self.params, &self.history)
    }

    /// Take over a token. False if the request ends with it.
    fn push(&mut self, token: u32, tokenizer: &Tokenizer) -> bool {
        self.history.push(token);
        if let Some(fsm) = &mut self.fsm {
            let _ = fsm.advance_bytes(&tokenizer.token_bytes(token));
            if fsm.is_complete() {
                return false;
            }
        }
        !tokenizer.is_stop_token(token)
    }
}

pub(crate) fn mask_logits(
    fsm: Option<&JsonFsm>,
    logits: &mut [f32],
    masker: &mut Option<GrammarMasker>,
    tokenizer: &Tokenizer,
) {
    if let Some(fsm) = fsm {
        masker
            .get_or_insert_with(|| GrammarMasker::from_tokenizer(tokenizer))
            .apply_mask(fsm, tokenizer.eos_token_id(), logits);
    }
}

impl DraftModel {
    /// `max_tokens` is the largest number of tokens proposed at once.
    pub fn new(model: LlamaModel, kv_cache: PagedKvCache, max_tokens: usize) -> Self {
        Self {
            model,
            kv_cache,
            max_tokens,
        }
    }

    /// Token ids must mean the same in both models.
    pub fn check_vocabulary(draft: &Tokenizer, target: &Tokenizer) -> Result<(), EngineError> {
        let (d, t) = (draft.vocab(), target.vocab());
        let reason = if d.len().abs_diff(t.len()) > MAX_VOCAB_DIFFERENCE {
            format!("it has {} tokens and the model has {}", d.len(), t.len())
        } else if let Some(id) = d.iter().zip(t).position(|(a, b)| a != b) {
            format!("token {id} is {:?} and {:?} in the model", d[id], t[id])
        } else {
            return Ok(());
        };
        Err(EngineError::DraftVocabulary(reason))
    }

    pub fn kv_cache(&self) -> &PagedKvCache {
        &self.kv_cache
    }

    pub(crate) fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    pub(crate) fn release(&mut self, state: &mut DraftState) {
        self.kv_cache.free_table(&mut state.table);
        state.num_computed = 0;
    }

    /// Compute up to `limit` known tokens of the request that the draft model has not seen, except
    /// the newest one. True if none are left.
    pub(crate) fn catch_up(&mut self, seq: &mut Sequence, limit: usize) -> bool {
        let known = seq.num_computed_tokens.min(seq.total_tokens() - 1);
        let to = known.min(seq.draft.num_computed.saturating_add(limit));
        while !seq.draft.disabled && seq.draft.num_computed < to {
            let pos = seq.draft.num_computed;
            let token = seq.token_at(pos);
            if self.feed(&mut seq.draft, token, pos, false).is_none() {
                return false;
            }
        }
        !seq.draft.disabled && seq.draft.num_computed == known
    }

    /// Compute one token. `None` without a free block, for a token this model does not know and
    /// after an error, which only costs the request its speculation.
    fn feed(
        &mut self,
        state: &mut DraftState,
        token_id: u32,
        pos: usize,
        compute_logits: bool,
    ) -> Option<Vec<f32>> {
        if pos >= self.model.config().max_seq_len {
            return None;
        }
        let result = self
            .kv_cache
            .ensure_capacity(&mut state.table, pos + 1)
            .map_err(CoreError::from)
            .and_then(|()| {
                let mut batch = [BatchToken {
                    token_id,
                    pos,
                    block_table: &mut state.table,
                    compute_logits,
                }];
                self.model.forward_batch(&mut batch, &mut self.kv_cache)
            });
        match result {
            Ok(out) => {
                state.num_computed = pos + 1;
                Some(out.into_iter().next().flatten().unwrap_or_default())
            }
            Err(CoreError::KvCache(KvCacheError::OutOfBlocks { .. })) => None,
            Err(err) => {
                tracing::warn!("a request goes on without speculative decoding: {err}");
                self.release(state);
                state.disabled = true;
                None
            }
        }
    }

    /// Propose up to `limit` tokens to follow the newest one. The draft model must have seen all
    /// tokens before that one.
    pub(crate) fn propose(
        &mut self,
        seq: &mut Sequence,
        limit: usize,
        masker: &mut Option<GrammarMasker>,
        tokenizer: &Tokenizer,
    ) -> Proposal {
        let mut proposal = Proposal {
            tokens: Vec::new(),
            probs: Vec::new(),
        };
        let mut pos = seq.total_tokens() - 1;
        let mut token = seq.token_at(pos);
        // Not `SamplingState::of`, which would borrow the whole sequence.
        let mut sampling = SamplingState {
            params: &seq.params,
            history: seq.output_tokens.clone(),
            fsm: seq.fsm.clone(),
        };
        while proposal.tokens.len() < limit {
            let Some(mut logits) = self.feed(&mut seq.draft, token, pos, true) else {
                break;
            };
            // The target model cannot compute tokens that only the draft model has.
            logits.truncate(tokenizer.vocab_size());
            let probs = sampling.probs(&mut logits, masker, tokenizer);
            token = sample_from_probs(&probs, &mut seq.rng);
            pos += 1;
            proposal.tokens.push(token);
            proposal.probs.push(probs);
            if !sampling.push(token, tokenizer) {
                break;
            }
        }
        proposal
    }

    /// Forget everything after the first `len` tokens of the request.
    pub(crate) fn truncate(&mut self, state: &mut DraftState, len: usize) {
        self.kv_cache.truncate(&mut state.table, len);
        state.num_computed = state.num_computed.min(len);
    }
}

impl Proposal {
    /// Choose the next tokens from the target model's logits after the newest token and after each
    /// proposed one: the accepted proposals and one token more. Returns the tokens and how many of
    /// them were proposals.
    pub(crate) fn verify(
        &self,
        target_logits: Vec<Vec<f32>>,
        mut sampling: SamplingState<'_>,
        rng: &mut Rng,
        masker: &mut Option<GrammarMasker>,
        tokenizer: &Tokenizer,
    ) -> (Vec<u32>, usize) {
        let mut tokens = Vec::with_capacity(target_logits.len());
        for (i, mut logits) in target_logits.into_iter().enumerate() {
            let p = sampling.probs(&mut logits, masker, tokenizer);
            let (Some(&proposed), Some(q)) = (self.tokens.get(i), self.probs.get(i)) else {
                tokens.push(sample_from_probs(&p, rng));
                return (tokens, i);
            };
            match accept_or_replace(&p, q, proposed, rng) {
                Ok(()) => tokens.push(proposed),
                Err(replacement) => {
                    tokens.push(replacement);
                    return (tokens, i);
                }
            }
            if !sampling.push(proposed, tokenizer) {
                return (tokens, i + 1);
            }
        }
        let accepted = tokens.len();
        (tokens, accepted)
    }
}

/// Rejection sampling of Leviathan et al. 2023 (arXiv 2211.17192), algorithm 1: keeps a token drawn
/// from `q` or returns another one, so that the result is distributed as `p`.
pub(crate) fn accept_or_replace(
    p: &[f32],
    q: &[f32],
    token: u32,
    rng: &mut Rng,
) -> Result<(), u32> {
    let at = |probs: &[f32], i: usize| probs.get(i).copied().unwrap_or(0.0);
    let (p_x, q_x) = (at(p, token as usize), at(q, token as usize));
    // Strictly less: the random number can be 0, and a token with p = 0 must never pass.
    if rng.next_f32() < p_x / q_x.max(1e-12) {
        return Ok(());
    }
    let mut residual: Vec<f32> = (0..p.len())
        .map(|i| (at(p, i) - at(q, i)).max(0.0))
        .collect();
    let sum: f32 = residual.iter().sum();
    if sum <= 0.0 {
        return Err(sample_from_probs(p, rng));
    }
    residual.iter_mut().for_each(|r| *r /= sum);
    Err(sample_from_probs(&residual, rng))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Proposals from `q` must come out distributed as `p`, whatever the two are.
    #[test]
    fn accepted_and_replaced_tokens_follow_the_target() {
        const N: u32 = 100_000;
        let mut rng = Rng::new(5);
        for (p, q) in [
            ([0.5, 0.3, 0.2, 0.0], [0.1, 0.2, 0.3, 0.4]),
            ([0.0, 0.1, 0.1, 0.8], [0.7, 0.1, 0.2, 0.0]),
            ([0.4, 0.3, 0.2, 0.1], [0.4, 0.3, 0.2, 0.1]),
        ] {
            let mut counts = [0u32; 4];
            for _ in 0..N {
                let proposed = sample_from_probs(&q, &mut rng);
                let token = accept_or_replace(&p, &q, proposed, &mut rng)
                    .err()
                    .unwrap_or(proposed);
                counts[token as usize] += 1;
            }
            for (count, p) in counts.into_iter().zip(p) {
                // Five standard deviations at most.
                let got = f64::from(count) / f64::from(N);
                assert!((got - f64::from(p)).abs() < 0.008, "{counts:?} for {p}");
                assert!(p > 0.0 || count == 0, "{counts:?}");
            }
        }
    }
}
