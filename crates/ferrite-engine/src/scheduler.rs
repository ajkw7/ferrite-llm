use std::collections::{HashSet, VecDeque};
use std::sync::atomic::Ordering;
use std::time::Instant;

use ferrite_core::{BatchToken, CoreError, LlamaModel};
use ferrite_gguf::Tokenizer;
use ferrite_grammar::{GrammarMasker, JsonFsm};
use ferrite_kv::{BlockTable, KvCacheError, PagedKvCache, PrefixMatch};
use thiserror::Error;
use tokio::sync::{OwnedSemaphorePermit, mpsc};

use crate::draft::{DraftModel, DraftState, SamplingState, mask_logits};
use crate::metrics::MetricsRegistry;
use crate::output::OutputText;
use crate::sampler::{Rng, SamplingParams, sample_token};

pub type RequestId = String;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    Cancelled,
}

impl FinishReason {
    pub fn as_openai_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::Cancelled => "stop",
        }
    }
}

#[derive(Debug, Clone)]
pub enum StreamEvent {
    Token {
        token_id: u32,
        text: String,
    },
    Done {
        finish_reason: FinishReason,
        prompt_tokens: usize,
        cached_prompt_tokens: usize,
        completion_tokens: usize,
        ttft_ms: f64,
        total_ms: f64,
    },
    Error(String),
}

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("core error: {0}")]
    Core(#[from] CoreError),

    #[error("KV-cache error: {0}")]
    KvCache(#[from] KvCacheError),

    #[error("prompt is empty")]
    EmptyPrompt,

    #[error(
        "this server can process at most {limit} tokens per request, but the request needs {requested} (prompt plus max_tokens)"
    )]
    RequestTooLarge { requested: usize, limit: usize },

    #[error("the server is busy: its request queue is full, try again later")]
    QueueFull,

    #[error("the draft model does not fit the model: {0}")]
    DraftVocabulary(String),

    #[error("engine scheduler channel closed")]
    EngineClosed,
}

#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    pub max_num_seqs: usize,
    pub max_num_batched_tokens: usize,
    pub prefill_chunk_size: usize,
    pub enable_chunked_prefill: bool,
    pub enable_prefix_cache: bool,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_num_seqs: 16,
            max_num_batched_tokens: 128,
            prefill_chunk_size: 32,
            enable_chunked_prefill: true,
            enable_prefix_cache: true,
        }
    }
}

pub struct Sequence {
    pub id: RequestId,
    pub prompt_tokens: Vec<u32>,
    pub output_tokens: Vec<u32>,
    pub output_text: OutputText,
    pub num_computed_tokens: usize,
    pub cached_prompt_tokens: usize,
    pub params: SamplingParams,
    pub rng: Rng,
    pub block_table: BlockTable,
    pub draft: DraftState,
    pub fsm: Option<JsonFsm>,
    pub tx: mpsc::UnboundedSender<StreamEvent>,
    pub created_at: Instant,
    pub first_token_at: Option<Instant>,
    pub last_token_at: Option<Instant>,
    pub preemptions: u32,
    /// Place in the engine's bounded queue; given back just before the final event is sent.
    pub queue_slot: Option<OwnedSemaphorePermit>,
}

impl Sequence {
    pub fn new(
        id: RequestId,
        prompt_tokens: Vec<u32>,
        params: SamplingParams,
        tx: mpsc::UnboundedSender<StreamEvent>,
    ) -> Self {
        let rng = Rng::new(params.seed);
        let fsm = params.json_constraint.as_ref().map(JsonFsm::new);
        Self {
            id,
            prompt_tokens,
            output_tokens: Vec::new(),
            output_text: OutputText::default(),
            num_computed_tokens: 0,
            cached_prompt_tokens: 0,
            params,
            rng,
            block_table: BlockTable::new(),
            draft: DraftState::default(),
            fsm,
            tx,
            created_at: Instant::now(),
            first_token_at: None,
            last_token_at: None,
            preemptions: 0,
            queue_slot: None,
        }
    }

    pub fn total_tokens(&self) -> usize {
        self.prompt_tokens.len() + self.output_tokens.len()
    }

    pub fn token_at(&self, pos: usize) -> u32 {
        if pos < self.prompt_tokens.len() {
            self.prompt_tokens[pos]
        } else {
            self.output_tokens[pos - self.prompt_tokens.len()]
        }
    }

    /// True while more than the newest token still has to be computed. A preempted request
    /// re-enters prefill over its prompt *and* the tokens it already generated.
    pub fn is_prefill(&self) -> bool {
        if self.output_tokens.is_empty() {
            self.num_computed_tokens < self.prompt_tokens.len()
        } else {
            self.num_computed_tokens + 1 < self.total_tokens()
        }
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct StepSummary {
    pub scheduled_tokens: usize,
    pub decode_tokens: usize,
    pub prefill_tokens: usize,
    pub preempted: usize,
    pub completed: usize,
    pub cancelled: usize,
    pub failed: usize,
    pub running_after: usize,
    pub waiting_after: usize,
}

/// Check that a request can be computed within `limit` tokens.
pub(crate) fn check_request_size(
    prompt_tokens: usize,
    max_tokens: usize,
    limit: usize,
) -> Result<(), EngineError> {
    if prompt_tokens == 0 {
        return Err(EngineError::EmptyPrompt);
    }
    let requested = prompt_tokens.saturating_add(max_tokens);
    if requested > limit {
        return Err(EngineError::RequestTooLarge { requested, limit });
    }
    Ok(())
}

/// Return everything a request holds, then report the error to its client.
fn fail_sequence(kv_cache: &mut PagedKvCache, seq: &mut Sequence, message: &str) {
    tracing::error!("request {} failed: {message}", seq.id);
    kv_cache.free_table(&mut seq.block_table);
    seq.queue_slot = None;
    let _ = seq.tx.send(StreamEvent::Error(message.to_string()));
}

/// Append a sampled token to a request and send it to the client, with the final event if the
/// request ends with it. Returns true in that case. `remaining` counts this token and those that
/// follow it from the same step.
fn emit_token(
    seq: &mut Sequence,
    next_tok: u32,
    remaining: usize,
    tokenizer: &Tokenizer,
    metrics: &MetricsRegistry,
) -> bool {
    let now = Instant::now();
    let is_first = seq.first_token_at.is_none();
    if is_first {
        seq.first_token_at = Some(now);
        seq.last_token_at = Some(now);
        metrics.observe_ttft(now.duration_since(seq.created_at).as_secs_f64());
    } else if let Some(prev) = seq.last_token_at {
        // Tokens found in one step share the time since the last one.
        let interval = now.duration_since(prev) / remaining as u32;
        metrics.observe_tpot(interval.as_secs_f64());
        seq.last_token_at = Some(prev + interval);
    }

    let mut finish_reason: Option<FinishReason> = None;

    if tokenizer.is_stop_token(next_tok) {
        finish_reason = Some(FinishReason::Stop);
        let text = seq.output_text.finish();
        if !text.is_empty() {
            let _ = seq.tx.send(StreamEvent::Token {
                token_id: next_tok,
                text,
            });
        }
    } else {
        let bytes = tokenizer.token_bytes(next_tok);
        if let Some(fsm) = &mut seq.fsm {
            let _ = fsm.advance_bytes(&bytes);
            if fsm.is_complete() {
                finish_reason = Some(FinishReason::Stop);
            }
        }
        seq.output_tokens.push(next_tok);
        metrics
            .tokens_generated_total
            .fetch_add(1, Ordering::Relaxed);

        let (mut text, stopped) = seq.output_text.push(&bytes, &seq.params.stop_sequences);
        if stopped {
            finish_reason = Some(FinishReason::Stop);
        }
        if finish_reason.is_none() && seq.output_tokens.len() >= seq.params.max_tokens {
            finish_reason = Some(FinishReason::Length);
        }
        if finish_reason.is_some() && !stopped {
            text.push_str(&seq.output_text.finish());
        }
        // One event per token; its text may be empty while characters are held back.
        let _ = seq.tx.send(StreamEvent::Token {
            token_id: next_tok,
            text,
        });
    }

    if let Some(reason) = finish_reason {
        let ttft_ms = seq
            .first_token_at
            .map(|t| t.duration_since(seq.created_at).as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        let total_ms = now.duration_since(seq.created_at).as_secs_f64() * 1000.0;
        // A client that has seen `Done` can count on the slot being free.
        seq.queue_slot = None;
        let _ = seq.tx.send(StreamEvent::Done {
            finish_reason: reason,
            prompt_tokens: seq.prompt_tokens.len(),
            cached_prompt_tokens: seq.cached_prompt_tokens,
            completion_tokens: seq.output_tokens.len(),
            ttft_ms,
            total_ms,
        });
    }
    finish_reason.is_some()
}

/// Continuous / iteration-level batching scheduler with chunked prefill,
/// automatic prefix caching, preemption under KV-cache pressure, and cancellation.
pub struct Scheduler {
    cfg: SchedulerConfig,
    pub waiting: VecDeque<Sequence>,
    pub running: Vec<Sequence>,
    cancelled: HashSet<RequestId>,
    pub kv_cache: PagedKvCache,
    masker: Option<GrammarMasker>,
    draft: Option<DraftModel>,
}

impl Scheduler {
    pub fn new(cfg: SchedulerConfig, kv_cache: PagedKvCache) -> Self {
        Self {
            cfg,
            waiting: VecDeque::new(),
            running: Vec::new(),
            cancelled: HashSet::new(),
            kv_cache,
            masker: None,
            draft: None,
        }
    }

    /// Use speculative decoding with this draft model.
    pub fn with_draft(mut self, draft: Option<DraftModel>) -> Self {
        self.draft = draft;
        self
    }

    pub fn draft(&self) -> Option<&DraftModel> {
        self.draft.as_ref()
    }

    /// Return the blocks a request holds in both KV pools.
    fn release(&mut self, seq: &mut Sequence) {
        self.kv_cache.free_table(&mut seq.block_table);
        if let Some(draft) = &mut self.draft {
            draft.release(&mut seq.draft);
        }
    }

    pub fn add_request(&mut self, mut seq: Sequence, metrics: &MetricsRegistry) {
        metrics.requests_total.fetch_add(1, Ordering::Relaxed);
        // A request that can never fit would block the queue forever.
        let limit = self.kv_cache.config().total_token_slots();
        if let Err(err) = check_request_size(seq.prompt_tokens.len(), seq.params.max_tokens, limit)
        {
            fail_sequence(&mut self.kv_cache, &mut seq, &err.to_string());
            return;
        }
        self.waiting.push_back(seq);
    }

    /// Fail every running request and return its KV blocks. For an error that belongs to no single
    /// request; [`Self::step`] itself fails only the request that caused an error.
    pub fn fail_running(&mut self, message: &str) {
        for mut seq in std::mem::take(&mut self.running) {
            self.release(&mut seq);
            fail_sequence(&mut self.kv_cache, &mut seq, message);
        }
    }

    /// Fail one running request while a step is being planned, keeping `scheduled` in line with
    /// the shifted `running` indices.
    fn fail_at(&mut self, idx: usize, message: &str, scheduled: &mut Vec<(usize, usize, bool)>) {
        let mut seq = self.running.remove(idx);
        self.release(&mut seq);
        fail_sequence(&mut self.kv_cache, &mut seq, message);
        scheduled.retain(|s| s.0 != idx);
        for s in scheduled.iter_mut().filter(|s| s.0 > idx) {
            s.0 -= 1;
        }
    }

    pub fn cancel_request(&mut self, id: &str) {
        self.cancelled.insert(id.to_string());
    }

    pub fn has_pending(&self) -> bool {
        !self.waiting.is_empty() || !self.running.is_empty()
    }

    /// Return the newest running request to the front of the queue and release its KV blocks.
    fn preempt_newest(&mut self, summary: &mut StepSummary, metrics: &MetricsRegistry) {
        let Some(mut victim) = self.running.pop() else {
            return;
        };
        self.release(&mut victim);
        victim.num_computed_tokens = 0;
        victim.cached_prompt_tokens = 0;
        victim.preemptions += 1;
        self.waiting.push_front(victim);
        summary.preempted += 1;
        metrics
            .requests_preempted_total
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Execute one scheduler iteration (prefill/decode interleaving). An error caused by one
    /// request is sent to that request only; the others go on.
    pub fn step(
        &mut self,
        model: &LlamaModel,
        tokenizer: &Tokenizer,
        metrics: &MetricsRegistry,
    ) -> Result<StepSummary, EngineError> {
        let mut summary = StepSummary::default();
        let bs = self.kv_cache.config().block_size;

        // 1. Reclaim cancelled requests and those whose receiver was dropped, queued or running.
        // In place: the queue can be long, and this runs for every token.
        let queued = self.waiting.len();
        let cancelled = &self.cancelled;
        self.waiting
            .retain(|seq| !cancelled.contains(&seq.id) && !seq.tx.is_closed());
        summary.cancelled += queued - self.waiting.len();

        let mut kept_running = Vec::with_capacity(self.running.len());
        for mut seq in std::mem::take(&mut self.running) {
            if self.cancelled.contains(&seq.id) || seq.tx.is_closed() {
                self.release(&mut seq);
                summary.cancelled += 1;
            } else {
                kept_running.push(seq);
            }
        }
        self.running = kept_running;
        self.cancelled.clear();
        metrics
            .requests_cancelled_total
            .fetch_add(summary.cancelled as u64, Ordering::Relaxed);

        // 2. Admit waiting requests up to `max_num_seqs` when capacity permits.
        while self.running.len() < self.cfg.max_num_seqs {
            let Some(mut seq) = self.waiting.pop_front() else {
                break;
            };
            let mut m = PrefixMatch::default();
            if self.cfg.enable_prefix_cache && self.kv_cache.config().enable_prefix_cache {
                // At least one token must be computed to get logits, so a fully cached prompt is
                // matched without its last block, unless generated tokens follow it (preemption).
                let limit = seq
                    .prompt_tokens
                    .len()
                    .min(seq.total_tokens().saturating_sub(1));
                m = self.kv_cache.match_prefix(&seq.prompt_tokens[..limit]);
            }
            let initial_need = m.num_cached_tokens + 1;
            if self
                .kv_cache
                .ensure_capacity(&mut m.table, initial_need)
                .is_err()
            {
                // Cannot admit yet — put back at front and break.
                self.kv_cache.undo_match(m);
                self.waiting.push_front(seq);
                break;
            }
            seq.block_table = m.table;
            seq.num_computed_tokens = m.num_cached_tokens;
            seq.cached_prompt_tokens = m.num_cached_tokens;
            self.running.push(seq);
        }

        if self.running.is_empty() {
            metrics.update_kv_stats(&self.kv_cache.stats(), 0, self.waiting.len());
            return Ok(summary);
        }

        // 3. Build token budget plan: decode tokens first, then chunked prefill.
        let mut budget = self.cfg.max_num_batched_tokens.max(1);
        let mut scheduled_indices: Vec<(usize, usize, bool)> = Vec::new(); // (run_idx, count, is_decode)

        // Pass A: Reserve 1 decode token per ready running sequence; preempt if out of KV blocks.
        let mut i = 0;
        while i < self.running.len() && budget > 0 {
            if !self.running[i].is_prefill() {
                let needed = self.running[i].total_tokens();
                match self
                    .kv_cache
                    .ensure_capacity(&mut self.running[i].block_table, needed)
                {
                    Ok(()) => {
                        scheduled_indices.push((i, 1, true));
                        budget -= 1;
                        i += 1;
                    }
                    Err(KvCacheError::OutOfBlocks { .. }) => {
                        // Preempt the newest running sequence to relieve KV pressure.
                        if self.running.len() > 1 {
                            self.preempt_newest(&mut summary, metrics);
                            continue;
                        }
                        break;
                    }
                    Err(e) => {
                        self.fail_at(i, &e.to_string(), &mut scheduled_indices);
                        summary.failed += 1;
                    }
                }
            } else {
                i += 1;
            }
        }

        // Pass B: Chunked prefill for running sequences still in prefill.
        let mut prefill_i = 0;
        while prefill_i < self.running.len() && budget > 0 {
            if self.running[prefill_i].is_prefill() {
                let remaining = self.running[prefill_i].total_tokens()
                    - self.running[prefill_i].num_computed_tokens;
                let max_chunk = if self.cfg.enable_chunked_prefill {
                    self.cfg.prefill_chunk_size.max(1).min(budget)
                } else {
                    remaining.min(budget)
                };
                let chunk = remaining.min(max_chunk);
                let needed = self.running[prefill_i].num_computed_tokens + chunk;
                match self
                    .kv_cache
                    .ensure_capacity(&mut self.running[prefill_i].block_table, needed)
                {
                    Ok(()) => {
                        scheduled_indices.push((prefill_i, chunk, false));
                        budget -= chunk;
                    }
                    Err(KvCacheError::OutOfBlocks { .. }) => {
                        // Older requests take blocks from the newest one, so the oldest always
                        // progresses. The newest itself just waits for blocks.
                        let newest = self.running.len() - 1;
                        if prefill_i == newest {
                            break;
                        }
                        self.preempt_newest(&mut summary, metrics);
                        // Only the last index was removed; drop its slot if it had one.
                        scheduled_indices.retain(|&(idx, count, _)| {
                            if idx == newest {
                                budget += count;
                            }
                            idx != newest
                        });
                        continue;
                    }
                    Err(e) => {
                        self.fail_at(prefill_i, &e.to_string(), &mut scheduled_indices);
                        summary.failed += 1;
                        continue;
                    }
                }
            }
            prefill_i += 1;
        }

        // 4. Execute forward pass for each scheduled slice and collect emitted tokens.
        let mut completed_ids = Vec::new();
        let mut failed_ids: HashSet<RequestId> = HashSet::new();

        'scheduled: for (run_idx, count, is_decode) in scheduled_indices {
            let seq = &mut self.running[run_idx];
            let start_pos = seq.num_computed_tokens;
            let mut produced_logits: Option<Vec<f32>> = None;

            if is_decode && let Some(draft) = &mut self.draft {
                let limit = draft
                    .max_tokens()
                    .min(budget)
                    // The target model adds a token to the accepted ones.
                    .min(
                        seq.params
                            .max_tokens
                            .saturating_sub(seq.output_tokens.len() + 1),
                    );
                if draft.catch_up(seq, self.cfg.prefill_chunk_size.max(1)) && limit > 0 {
                    let known = seq.total_tokens();
                    let proposal = draft.propose(seq, limit, &mut self.masker, tokenizer);
                    let count = 1 + proposal.tokens.len();
                    // Speculation takes free blocks only, never those of another request.
                    let missing = (start_pos + count)
                        .div_ceil(bs)
                        .saturating_sub(seq.block_table.blocks.len());
                    let stats = self.kv_cache.stats();
                    let fits = missing <= stats.free_blocks + stats.cached_evictable_blocks;
                    if count > 1 && fits {
                        let mut fed = vec![seq.token_at(start_pos)];
                        fed.extend(&proposal.tokens);
                        let result = self
                            .kv_cache
                            .ensure_capacity(&mut seq.block_table, start_pos + count)
                            .map_err(EngineError::from)
                            .and_then(|()| {
                                let table = &mut seq.block_table;
                                Ok(model.forward_sequence(
                                    &fed,
                                    start_pos,
                                    table,
                                    &mut self.kv_cache,
                                )?)
                            });
                        let logits = match result {
                            Ok(logits) => logits,
                            Err(err) => {
                                draft.release(&mut seq.draft);
                                fail_sequence(&mut self.kv_cache, seq, &err.to_string());
                                failed_ids.insert(seq.id.clone());
                                summary.failed += 1;
                                continue 'scheduled;
                            }
                        };
                        let mut rng = seq.rng.clone();
                        let sampling = SamplingState::of(seq);
                        let (tokens, accepted) = proposal.verify(
                            logits,
                            sampling,
                            &mut rng,
                            &mut self.masker,
                            tokenizer,
                        );
                        seq.rng = rng;
                        self.kv_cache
                            .truncate(&mut seq.block_table, known + accepted);
                        draft.truncate(&mut seq.draft, known + accepted);
                        seq.num_computed_tokens = known + accepted;
                        budget -= proposal.tokens.len();
                        summary.scheduled_tokens += count;
                        summary.decode_tokens += count;
                        metrics
                            .speculative_proposed_tokens_total
                            .fetch_add(proposal.tokens.len() as u64, Ordering::Relaxed);
                        metrics
                            .speculative_accepted_tokens_total
                            .fetch_add(accepted as u64, Ordering::Relaxed);
                        for (i, token) in tokens.iter().enumerate() {
                            if emit_token(seq, *token, tokens.len() - i, tokenizer, metrics) {
                                completed_ids.push(seq.id.clone());
                                break;
                            }
                        }
                        continue 'scheduled;
                    }
                    draft.truncate(&mut seq.draft, known - 1);
                }
            }

            for step_off in 0..count {
                let pos = start_pos + step_off;
                let tok = seq.token_at(pos);
                let need_logits = pos + 1 == seq.total_tokens();

                let mut batch = [BatchToken {
                    token_id: tok,
                    pos,
                    block_table: &mut seq.block_table,
                    compute_logits: need_logits,
                }];
                let outs = match model.forward_batch(&mut batch, &mut self.kv_cache) {
                    Ok(outs) => outs,
                    Err(err) => {
                        let message = EngineError::from(err).to_string();
                        if let Some(draft) = &mut self.draft {
                            draft.release(&mut seq.draft);
                        }
                        fail_sequence(&mut self.kv_cache, seq, &message);
                        failed_ids.insert(seq.id.clone());
                        summary.failed += 1;
                        continue 'scheduled;
                    }
                };
                if let Some(logits) = outs.into_iter().next().flatten() {
                    produced_logits = Some(logits);
                }

                // Seal newly completed full blocks into the prefix cache.
                let next_pos = pos + 1;
                if self.cfg.enable_prefix_cache
                    && !is_decode
                    && next_pos.is_multiple_of(bs)
                    && next_pos <= seq.prompt_tokens.len()
                {
                    let block_idx = next_pos / bs - 1;
                    let chunk_start = block_idx * bs;
                    let _ = self.kv_cache.seal_block(
                        &mut seq.block_table,
                        block_idx,
                        &seq.prompt_tokens[chunk_start..chunk_start + bs],
                    );
                }
            }

            seq.num_computed_tokens += count;
            if !is_decode && let Some(draft) = &mut self.draft {
                draft.catch_up(seq, count);
            }
            summary.scheduled_tokens += count;
            if is_decode {
                summary.decode_tokens += count;
            } else {
                summary.prefill_tokens += count;
                metrics
                    .tokens_prefilled_total
                    .fetch_add(count as u64, Ordering::Relaxed);
            }

            // Sample next token if logits were produced.
            if let Some(mut logits) = produced_logits {
                mask_logits(seq.fsm.as_ref(), &mut logits, &mut self.masker, tokenizer);
                let (token, _) =
                    sample_token(&mut logits, &seq.params, &seq.output_tokens, &mut seq.rng);
                let tokens = [token];
                for (i, token) in tokens.iter().enumerate() {
                    if emit_token(seq, *token, tokens.len() - i, tokenizer, metrics) {
                        completed_ids.push(seq.id.clone());
                        break;
                    }
                }
            }
        }

        // 5. Free KV blocks for completed sequences and drop failed ones, which hold none.
        if !completed_ids.is_empty() || !failed_ids.is_empty() {
            let done_set: HashSet<String> = completed_ids.into_iter().collect();
            let mut still_running = Vec::with_capacity(self.running.len());
            for mut seq in std::mem::take(&mut self.running) {
                if done_set.contains(&seq.id) {
                    self.release(&mut seq);
                    summary.completed += 1;
                } else if !failed_ids.contains(&seq.id) {
                    still_running.push(seq);
                }
            }
            self.running = still_running;
        }

        summary.running_after = self.running.len();
        summary.waiting_after = self.waiting.len();
        metrics.update_kv_stats(
            &self.kv_cache.stats(),
            self.running.len(),
            self.waiting.len(),
        );
        Ok(summary)
    }
}
