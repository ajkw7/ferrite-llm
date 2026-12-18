use std::collections::{HashSet, VecDeque};
use std::sync::atomic::Ordering;
use std::time::Instant;

use ferrite_core::{BatchToken, CoreError, LlamaModel};
use ferrite_gguf::Tokenizer;
use ferrite_grammar::{GrammarMasker, JsonFsm};
use ferrite_kv::{BlockTable, KvCacheError, PagedKvCache};
use thiserror::Error;
use tokio::sync::mpsc;

use crate::metrics::MetricsRegistry;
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
    pub output_text: String,
    pub num_computed_tokens: usize,
    pub cached_prompt_tokens: usize,
    pub params: SamplingParams,
    pub rng: Rng,
    pub block_table: BlockTable,
    pub fsm: Option<JsonFsm>,
    pub tx: mpsc::UnboundedSender<StreamEvent>,
    pub created_at: Instant,
    pub first_token_at: Option<Instant>,
    pub last_token_at: Option<Instant>,
    pub preemptions: u32,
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
            output_text: String::new(),
            num_computed_tokens: 0,
            cached_prompt_tokens: 0,
            params,
            rng,
            block_table: BlockTable::new(),
            fsm,
            tx,
            created_at: Instant::now(),
            first_token_at: None,
            last_token_at: None,
            preemptions: 0,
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

    pub fn is_prefill(&self) -> bool {
        self.num_computed_tokens < self.prompt_tokens.len()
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
    pub running_after: usize,
    pub waiting_after: usize,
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
        }
    }

    pub fn add_request(&mut self, seq: Sequence, metrics: &MetricsRegistry) {
        metrics.requests_total.fetch_add(1, Ordering::Relaxed);
        self.waiting.push_back(seq);
    }

    pub fn cancel_request(&mut self, id: &str) {
        self.cancelled.insert(id.to_string());
    }

    pub fn has_pending(&self) -> bool {
        !self.waiting.is_empty() || !self.running.is_empty()
    }

    /// Execute one scheduler iteration (prefill/decode interleaving).
    pub fn step(
        &mut self,
        model: &LlamaModel,
        tokenizer: &Tokenizer,
        metrics: &MetricsRegistry,
    ) -> Result<StepSummary, EngineError> {
        let mut summary = StepSummary::default();
        let bs = self.kv_cache.config().block_size;

        // 1. Reclaim cancelled requests immediately.
        if !self.cancelled.is_empty() {
            let mut kept_waiting = VecDeque::with_capacity(self.waiting.len());
            while let Some(seq) = self.waiting.pop_front() {
                if self.cancelled.remove(&seq.id) {
                    summary.cancelled += 1;
                    metrics
                        .requests_cancelled_total
                        .fetch_add(1, Ordering::Relaxed);
                } else {
                    kept_waiting.push_back(seq);
                }
            }
            self.waiting = kept_waiting;

            let mut kept_running = Vec::with_capacity(self.running.len());
            for mut seq in self.running.drain(..) {
                if self.cancelled.remove(&seq.id) {
                    self.kv_cache.free_table(&mut seq.block_table);
                    summary.cancelled += 1;
                    metrics
                        .requests_cancelled_total
                        .fetch_add(1, Ordering::Relaxed);
                } else {
                    kept_running.push(seq);
                }
            }
            self.running = kept_running;
        }

        // Also drop any running/waiting sequence whose receiver was dropped.
        let mut kept_running = Vec::with_capacity(self.running.len());
        for mut seq in self.running.drain(..) {
            if seq.tx.is_closed() {
                self.kv_cache.free_table(&mut seq.block_table);
                summary.cancelled += 1;
                metrics
                    .requests_cancelled_total
                    .fetch_add(1, Ordering::Relaxed);
            } else {
                kept_running.push(seq);
            }
        }
        self.running = kept_running;

        // 2. Admit waiting requests up to `max_num_seqs` when capacity permits.
        while self.running.len() < self.cfg.max_num_seqs {
            let Some(mut seq) = self.waiting.pop_front() else {
                break;
            };
            if seq.tx.is_closed() {
                summary.cancelled += 1;
                metrics
                    .requests_cancelled_total
                    .fetch_add(1, Ordering::Relaxed);
                continue;
            }
            if self.cfg.enable_prefix_cache && self.kv_cache.config().enable_prefix_cache {
                let m = self.kv_cache.match_prefix(&seq.prompt_tokens);
                // Keep at least 1 token un-cached so we always compute logits for the first output token.
                if m.num_cached_tokens < seq.prompt_tokens.len() && m.num_cached_tokens > 0 {
                    seq.block_table = m.table;
                    seq.num_computed_tokens = m.num_cached_tokens;
                    seq.cached_prompt_tokens = m.num_cached_tokens;
                } else {
                    let mut tmp = m.table;
                    self.kv_cache.free_table(&mut tmp);
                }
            }
            let initial_need = seq.num_computed_tokens + 1;
            if self
                .kv_cache
                .ensure_capacity(&mut seq.block_table, initial_need)
                .is_err()
            {
                // Cannot admit yet — put back at front and break.
                self.kv_cache.free_table(&mut seq.block_table);
                seq.num_computed_tokens = 0;
                seq.cached_prompt_tokens = 0;
                self.waiting.push_front(seq);
                break;
            }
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
                            let victim_idx = self.running.len() - 1;
                            let mut victim = self.running.remove(victim_idx);
                            self.kv_cache.free_table(&mut victim.block_table);
                            victim.num_computed_tokens = 0;
                            victim.cached_prompt_tokens = 0;
                            victim.preemptions += 1;
                            self.waiting.push_front(victim);
                            summary.preempted += 1;
                            metrics
                                .requests_preempted_total
                                .fetch_add(1, Ordering::Relaxed);
                            if victim_idx < i {
                                i = i.saturating_sub(1);
                            }
                            continue;
                        }
                        break;
                    }
                    Err(e) => return Err(e.into()),
                }
            } else {
                i += 1;
            }
        }

        // Pass B: Chunked prefill for running sequences still in prefill.
        let mut prefill_i = 0;
        while prefill_i < self.running.len() && budget > 0 {
            if self.running[prefill_i].is_prefill() {
                let remaining =
                    self.running[prefill_i].prompt_tokens.len() - self.running[prefill_i].num_computed_tokens;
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
                        if self.running.len() > 1 && prefill_i > 0 {
                            let mut victim = self.running.remove(prefill_i);
                            self.kv_cache.free_table(&mut victim.block_table);
                            victim.num_computed_tokens = 0;
                            victim.cached_prompt_tokens = 0;
                            victim.preemptions += 1;
                            self.waiting.push_front(victim);
                            summary.preempted += 1;
                            metrics
                                .requests_preempted_total
                                .fetch_add(1, Ordering::Relaxed);
                            continue;
                        }
                        break;
                    }
                    Err(e) => return Err(e.into()),
                }
            }
            prefill_i += 1;
        }

        // 4. Execute forward pass for each scheduled slice and collect emitted tokens.
        let mut completed_ids = Vec::new();
        let eos_id = tokenizer.eos_token_id();

        for (run_idx, count, is_decode) in scheduled_indices {
            if run_idx >= self.running.len() {
                continue;
            }
            let seq = &mut self.running[run_idx];
            let start_pos = seq.num_computed_tokens;
            let mut produced_logits: Option<Vec<f32>> = None;

            for step_off in 0..count {
                let pos = start_pos + step_off;
                let tok = seq.token_at(pos);
                let is_last_prompt = !is_decode && pos + 1 == seq.prompt_tokens.len();
                let need_logits = is_decode || is_last_prompt;

                let mut batch = [BatchToken {
                    token_id: tok,
                    pos,
                    block_table: &mut seq.block_table,
                    compute_logits: need_logits,
                }];
                let outs = model.forward_batch(&mut batch, &mut self.kv_cache)?;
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
                if let Some(fsm) = &seq.fsm {
                    let masker = self
                        .masker
                        .get_or_insert_with(|| GrammarMasker::from_tokenizer(tokenizer));
                    masker.apply_mask(fsm, eos_id, &mut logits);
                }

                let (next_tok, _) =
                    sample_token(&mut logits, &seq.params, &seq.output_tokens, &mut seq.rng);
                let now = Instant::now();
                let is_first = seq.first_token_at.is_none();
                if is_first {
                    seq.first_token_at = Some(now);
                    metrics.observe_ttft(now.duration_since(seq.created_at).as_secs_f64());
                } else if let Some(prev) = seq.last_token_at {
                    metrics.observe_tpot(now.duration_since(prev).as_secs_f64());
                }
                seq.last_token_at = Some(now);

                let piece = tokenizer.decode_token(next_tok);
                let mut finish_reason: Option<FinishReason> = None;

                if next_tok == eos_id {
                    finish_reason = Some(FinishReason::Stop);
                } else {
                    if let Some(fsm) = &mut seq.fsm {
                        let _ = fsm.advance_bytes(piece.as_bytes());
                        if fsm.is_complete() {
                            finish_reason = Some(FinishReason::Stop);
                        }
                    }
                    seq.output_tokens.push(next_tok);
                    seq.output_text.push_str(&piece);
                    metrics
                        .tokens_generated_total
                        .fetch_add(1, Ordering::Relaxed);
                    let _ = seq.tx.send(StreamEvent::Token {
                        token_id: next_tok,
                        text: piece,
                    });

                    if finish_reason.is_none()
                        && seq
                            .params
                            .stop_sequences
                            .iter()
                            .any(|s| !s.is_empty() && seq.output_text.ends_with(s))
                    {
                        finish_reason = Some(FinishReason::Stop);
                    }
                    if finish_reason.is_none() && seq.output_tokens.len() >= seq.params.max_tokens {
                        finish_reason = Some(FinishReason::Length);
                    }
                }

                if let Some(reason) = finish_reason {
                    let ttft_ms = seq
                        .first_token_at
                        .map(|t| t.duration_since(seq.created_at).as_secs_f64() * 1000.0)
                        .unwrap_or(0.0);
                    let total_ms = now.duration_since(seq.created_at).as_secs_f64() * 1000.0;
                    let _ = seq.tx.send(StreamEvent::Done {
                        finish_reason: reason,
                        prompt_tokens: seq.prompt_tokens.len(),
                        cached_prompt_tokens: seq.cached_prompt_tokens,
                        completion_tokens: seq.output_tokens.len(),
                        ttft_ms,
                        total_ms,
                    });
                    completed_ids.push(seq.id.clone());
                }
            }
        }

        // 5. Free KV blocks for completed sequences.
        if !completed_ids.is_empty() {
            let done_set: HashSet<String> = completed_ids.into_iter().collect();
            let mut still_running = Vec::with_capacity(self.running.len());
            for mut seq in self.running.drain(..) {
                if done_set.contains(&seq.id) {
                    self.kv_cache.free_table(&mut seq.block_table);
                    summary.completed += 1;
                } else {
                    still_running.push(seq);
                }
            }
            self.running = still_running;
        }

        summary.running_after = self.running.len();
        summary.waiting_after = self.waiting.len();
        metrics.update_kv_stats(&self.kv_cache.stats(), self.running.len(), self.waiting.len());
        Ok(summary)
    }
}
