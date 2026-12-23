use std::collections::HashSet;

use ferrite_grammar::JsonConstraint;

/// Deterministic SplitMix64 PRNG for reproducible token sampling and speculative decoding.
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9e37_79b9_7f4a_7c15))
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / ((1u64 << 24) as f32)
    }
}

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub max_tokens: usize,
    /// 0 always takes the most likely token.
    pub temperature: f32,
    pub top_p: f32,
    /// 0 turns the filter off.
    pub top_k: usize,
    pub repetition_penalty: f32,
    pub seed: u64,
    pub stop_sequences: Vec<String>,
    pub json_constraint: Option<JsonConstraint>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_tokens: 64,
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            repetition_penalty: 1.0,
            seed: 42,
            stop_sequences: Vec::new(),
            json_constraint: None,
        }
    }
}

/// Convert raw logits to a normalized probability distribution (with temperature,
/// top-k, top-p, and repetition penalty applied). The penalty applies once to each distinct token
/// in `history`; callers pass the generated tokens, without the prompt.
pub fn logits_to_probs(logits: &mut [f32], params: &SamplingParams, history: &[u32]) -> Vec<f32> {
    if (params.repetition_penalty - 1.0).abs() > 1e-6 {
        let mut seen = HashSet::new();
        for &tok in history {
            if seen.insert(tok)
                && let Some(l) = logits.get_mut(tok as usize)
                && l.is_finite()
            {
                if *l > 0.0 {
                    *l /= params.repetition_penalty;
                } else {
                    *l *= params.repetition_penalty;
                }
            }
        }
    }

    let n = logits.len();
    if params.temperature <= 1e-6 {
        let mut probs = vec![0.0f32; n];
        let best = logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i)
            .unwrap_or(0);
        if let Some(p) = probs.get_mut(best) {
            *p = 1.0;
        }
        return probs;
    }

    let inv_t = 1.0 / params.temperature;
    let mut indexed: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_finite())
        .map(|(i, &v)| (i, v * inv_t))
        .collect();

    if indexed.is_empty() {
        let mut probs = vec![0.0f32; n];
        if let Some(p) = probs.get_mut(0) {
            *p = 1.0;
        }
        return probs;
    }

    indexed.sort_by(|a, b| b.1.total_cmp(&a.1));

    if params.top_k > 0 && params.top_k < indexed.len() {
        indexed.truncate(params.top_k);
    }

    let max_l = indexed[0].1;
    let mut exps: Vec<(usize, f32)> = indexed
        .iter()
        .map(|&(i, l)| (i, (l - max_l).exp()))
        .collect();
    let sum_all: f32 = exps.iter().map(|(_, e)| *e).sum();
    if sum_all > 0.0 {
        for (_, e) in &mut exps {
            *e /= sum_all;
        }
    }

    // At least the top token is kept, also with `top_p` 0.
    if params.top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, p) in &exps {
            cum += p;
            keep += 1;
            if cum >= params.top_p {
                break;
            }
        }
        exps.truncate(keep.max(1));
        let sum_kept: f32 = exps.iter().map(|(_, p)| *p).sum();
        if sum_kept > 0.0 {
            for (_, p) in &mut exps {
                *p /= sum_kept;
            }
        }
    }

    let mut probs = vec![0.0f32; n];
    for (i, p) in exps {
        probs[i] = p;
    }
    probs
}

/// Sample a single token ID from `probs`.
pub fn sample_from_probs(probs: &[f32], rng: &mut Rng) -> u32 {
    let r = rng.next_f32();
    let mut acc = 0.0f32;
    let mut last_nonzero = 0u32;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_nonzero = i as u32;
            acc += p;
            if r <= acc {
                return i as u32;
            }
        }
    }
    last_nonzero
}

/// Sample a token from raw logits, returning `(token_id, probs)`.
pub fn sample_token(
    logits: &mut [f32],
    params: &SamplingParams,
    history: &[u32],
    rng: &mut Rng,
) -> (u32, Vec<f32>) {
    if params.temperature <= 1e-6 {
        let probs = logits_to_probs(logits, params, history);
        let best = probs
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
        return (best, probs);
    }
    let probs = logits_to_probs(logits, params, history);
    let token = sample_from_probs(&probs, rng);
    (token, probs)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn probs(params: &SamplingParams, history: &[u32]) -> Vec<f32> {
        logits_to_probs(&mut [10.0, 9.0, -1.0, -1.05], params, history)
    }

    #[test]
    fn repetition_penalty_counts_each_token_once() {
        let params = SamplingParams {
            temperature: 1.0,
            repetition_penalty: 1.1,
            ..Default::default()
        };
        let once = probs(&params, &[0, 2]);
        assert_eq!(once, probs(&params, &[0, 2, 0, 0, 2, 0]));
        // 10 / 1.1 is still above 9, and -1 * 1.1 is below -1.05.
        assert!(once[0] > once[1] && once[2] < once[3]);
    }

    #[test]
    fn top_p_zero_keeps_only_the_top_token() {
        for top_p in [0.0, 1e-6] {
            let params = SamplingParams {
                temperature: 1.0,
                top_p,
                ..Default::default()
            };
            assert_eq!(probs(&params, &[]), [1.0, 0.0, 0.0, 0.0]);
        }
    }
}
