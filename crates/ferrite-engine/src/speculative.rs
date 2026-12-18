use std::sync::atomic::Ordering;

use ferrite_core::{BatchToken, CoreError, LlamaModel};
use ferrite_kv::{BlockTable, KvCacheError, PagedKvCache};

use crate::metrics::MetricsRegistry;
use crate::sampler::{Rng, SamplingParams, logits_to_probs, sample_from_probs};

#[derive(Debug, Clone)]
pub struct SpeculativeResult {
    pub tokens: Vec<u32>,
    pub proposed_tokens: usize,
    pub accepted_tokens: usize,
    pub target_steps: usize,
}

impl SpeculativeResult {
    pub fn acceptance_rate(&self) -> f64 {
        if self.proposed_tokens == 0 {
            0.0
        } else {
            self.accepted_tokens as f64 / self.proposed_tokens as f64
        }
    }

    pub fn tokens_per_target_step(&self) -> f64 {
        if self.target_steps == 0 {
            0.0
        } else {
            self.tokens.len() as f64 / self.target_steps as f64
        }
    }
}

/// Exact Leviathan/Chen speculative decoding loop using two models (`draft` + `target`)
/// backed by independent `PagedKvCache` pools with `truncate` rollback on rejection.
#[allow(clippy::too_many_arguments)]
pub fn speculative_generate(
    draft_model: &LlamaModel,
    draft_kv: &mut PagedKvCache,
    target_model: &LlamaModel,
    target_kv: &mut PagedKvCache,
    prompt: &[u32],
    max_new_tokens: usize,
    lookahead_k: usize,
    params: &SamplingParams,
    metrics: Option<&MetricsRegistry>,
) -> Result<SpeculativeResult, Box<dyn std::error::Error>> {
    let mut draft_table = BlockTable::new();
    let mut target_table = BlockTable::new();
    let mut rng = Rng::new(params.seed);

    let mut tokens = prompt.to_vec();
    let mut generated = Vec::with_capacity(max_new_tokens);
    let mut proposed_total = 0usize;
    let mut accepted_total = 0usize;
    let mut target_steps = 0usize;

    // Prefill both models on the prompt (excluding the final token, which starts step 0).
    let mut last_draft_logits = prefill_model(draft_model, draft_kv, &mut draft_table, prompt)?;
    let mut last_target_logits = prefill_model(target_model, target_kv, &mut target_table, prompt)?;

    while generated.len() < max_new_tokens {
        let k = lookahead_k.min(max_new_tokens - generated.len()).max(1);

        // 1. Draft proposes `k` tokens sequentially.
        let base_pos = tokens.len();
        let mut draft_tokens = Vec::with_capacity(k);
        let mut draft_probs = Vec::with_capacity(k);
        let mut cur_draft_logits = last_draft_logits.clone();

        for i in 0..k {
            let q = logits_to_probs(&mut cur_draft_logits, params, &generated);
            let x = sample_from_probs(&q, &mut rng);
            draft_tokens.push(x);
            draft_probs.push(q);
            proposed_total += 1;

            if i + 1 < k {
                let pos = base_pos + i;
                draft_kv.ensure_capacity(&mut draft_table, pos + 1)?;
                let mut batch = [BatchToken {
                    token_id: x,
                    pos,
                    block_table: &mut draft_table,
                    compute_logits: true,
                }];
                let out = draft_model.forward_batch(&mut batch, draft_kv)?;
                if let Some(l) = out.into_iter().next().flatten() {
                    cur_draft_logits = l;
                }
            }
        }

        // 2. Target verifies all `k` draft tokens and yields `k + 1` distributions.
        let mut target_logits_seq: Vec<Vec<f32>> = Vec::with_capacity(k + 1);
        target_logits_seq.push(last_target_logits.clone());

        for (i, &dt) in draft_tokens.iter().enumerate() {
            let pos = base_pos + i;
            target_kv.ensure_capacity(&mut target_table, pos + 1)?;
            let mut batch = [BatchToken {
                token_id: dt,
                pos,
                block_table: &mut target_table,
                compute_logits: true,
            }];
            let out = target_model.forward_batch(&mut batch, target_kv)?;
            if let Some(l) = out.into_iter().next().flatten() {
                target_logits_seq.push(l);
            }
        }
        target_steps += 1;

        // 3. Rejection sampling verification.
        let mut n_accepted = 0usize;
        let mut bonus_or_corrected = None;
        for i in 0..k {
            let x = draft_tokens[i];
            let p = logits_to_probs(&mut target_logits_seq[i], params, &generated);
            let q = &draft_probs[i];
            let p_x = p[x as usize];
            let q_x = q[x as usize].max(1e-12);
            let accept_prob = (p_x / q_x).min(1.0);

            if rng.next_f32() <= accept_prob {
                tokens.push(x);
                generated.push(x);
                n_accepted += 1;
                accepted_total += 1;
                if generated.len() >= max_new_tokens {
                    break;
                }
            } else {
                // Sample corrected token from residual norm(max(0, p - q)).
                let mut residual: Vec<f32> = p
                    .iter()
                    .zip(q.iter())
                    .map(|(&pv, &qv)| (pv - qv).max(0.0))
                    .collect();
                let r_sum: f32 = residual.iter().sum();
                if r_sum > 0.0 {
                    for rv in &mut residual {
                        *rv /= r_sum;
                    }
                    bonus_or_corrected = Some(sample_from_probs(&residual, &mut rng));
                } else {
                    bonus_or_corrected = Some(sample_from_probs(&p, &mut rng));
                }
                break;
            }
        }

        // 4. Roll back KV caches to the exact accepted length and advance with the final token.
        let accepted_len = base_pos + n_accepted;
        draft_kv.truncate(&mut draft_table, accepted_len);
        target_kv.truncate(&mut target_table, accepted_len);

        if generated.len() >= max_new_tokens {
            break;
        }

        let next_tok = if let Some(corr) = bonus_or_corrected {
            corr
        } else {
            let p_bonus = logits_to_probs(&mut target_logits_seq[k], params, &generated);
            sample_from_probs(&p_bonus, &mut rng)
        };

        tokens.push(next_tok);
        generated.push(next_tok);

        // Advance both KV caches through the bonus/corrected token so they stay synchronized.
        let next_pos = tokens.len() - 1;
        draft_kv.ensure_capacity(&mut draft_table, next_pos + 1)?;
        target_kv.ensure_capacity(&mut target_table, next_pos + 1)?;

        // If draft stopped earlier than accepted_len (because draft never fed its last token),
        // feed the last accepted draft token into draft_kv first.
        if n_accepted == k && k > 0 {
            let last_dt_pos = base_pos + k - 1;
            let last_dt = draft_tokens[k - 1];
            let mut db = [BatchToken {
                token_id: last_dt,
                pos: last_dt_pos,
                block_table: &mut draft_table,
                compute_logits: false,
            }];
            let _ = draft_model.forward_batch(&mut db, draft_kv)?;
        }

        let mut d_batch = [BatchToken {
            token_id: next_tok,
            pos: next_pos,
            block_table: &mut draft_table,
            compute_logits: true,
        }];
        if let Some(l) = draft_model
            .forward_batch(&mut d_batch, draft_kv)?
            .into_iter()
            .next()
            .flatten()
        {
            last_draft_logits = l;
        }

        let mut t_batch = [BatchToken {
            token_id: next_tok,
            pos: next_pos,
            block_table: &mut target_table,
            compute_logits: true,
        }];
        if let Some(l) = target_model
            .forward_batch(&mut t_batch, target_kv)?
            .into_iter()
            .next()
            .flatten()
        {
            last_target_logits = l;
        }
    }

    draft_kv.free_table(&mut draft_table);
    target_kv.free_table(&mut target_table);

    if let Some(m) = metrics {
        m.speculative_proposed_tokens_total
            .fetch_add(proposed_total as u64, Ordering::Relaxed);
        m.speculative_accepted_tokens_total
            .fetch_add(accepted_total as u64, Ordering::Relaxed);
    }

    Ok(SpeculativeResult {
        tokens: generated,
        proposed_tokens: proposed_total,
        accepted_tokens: accepted_total,
        target_steps,
    })
}

fn prefill_model(
    model: &LlamaModel,
    kv: &mut PagedKvCache,
    table: &mut BlockTable,
    prompt: &[u32],
) -> Result<Vec<f32>, SpecErr> {
    kv.ensure_capacity(table, prompt.len())?;
    let mut last_logits = Vec::new();
    for (pos, &tok) in prompt.iter().enumerate() {
        let mut batch = [BatchToken {
            token_id: tok,
            pos,
            block_table: table,
            compute_logits: pos + 1 == prompt.len(),
        }];
        let out = model.forward_batch(&mut batch, kv)?;
        if let Some(l) = out.into_iter().next().flatten() {
            last_logits = l;
        }
    }
    Ok(last_logits)
}

#[derive(Debug)]
enum SpecErr {
    Core(CoreError),
    Kv(KvCacheError),
}

impl From<CoreError> for SpecErr {
    fn from(e: CoreError) -> Self {
        Self::Core(e)
    }
}

impl From<KvCacheError> for SpecErr {
    fn from(e: KvCacheError) -> Self {
        Self::Kv(e)
    }
}

impl std::fmt::Display for SpecErr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Core(e) => write!(f, "{e}"),
            Self::Kv(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for SpecErr {}
