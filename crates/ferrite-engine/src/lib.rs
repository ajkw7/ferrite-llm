#![forbid(unsafe_code)]

pub mod engine;
pub mod metrics;
pub mod sampler;
pub mod scheduler;
pub mod speculative;

pub use engine::{InferenceEngine, RequestHandle};
pub use metrics::MetricsRegistry;
pub use sampler::{Rng, SamplingParams, logits_to_probs, sample_from_probs, sample_token};
pub use scheduler::{
    EngineError, FinishReason, RequestId, Scheduler, SchedulerConfig, Sequence, StepSummary,
    StreamEvent,
};
pub use speculative::{SpeculativeResult, speculative_generate};

#[cfg(test)]
mod tests {
    use super::*;
    use ferrite_core::{ComputeBackend, LlamaModel};
    use ferrite_gguf::{GgmlType, GgufFile, SyntheticModelConfig, Tokenizer, build_synthetic_llama_gguf};
    use ferrite_kv::{KvCacheConfig, KvDtype, PagedKvCache};
    use tokio::sync::mpsc;

    fn build_tiny_model_and_tok() -> Result<(LlamaModel, Tokenizer), Box<dyn std::error::Error>> {
        let bytes = build_synthetic_llama_gguf(&SyntheticModelConfig::tiny(GgmlType::Q8_0))?;
        let gguf = GgufFile::from_bytes(bytes)?;
        let tok = Tokenizer::from_gguf(&gguf)?;
        let model = LlamaModel::from_gguf(gguf, ComputeBackend::Auto, 1)?;
        Ok((model, tok))
    }

    #[test]
    fn chunked_prefill_interleaves_with_decode_and_prefix_cache_hits()
    -> Result<(), Box<dyn std::error::Error>> {
        let (model, tok) = build_tiny_model_and_tok()?;
        let mc = model.config();
        let kv_cfg = KvCacheConfig {
            n_layers: mc.n_layers,
            n_kv_heads: mc.n_kv_heads,
            head_dim: mc.head_dim,
            block_size: 4,
            num_blocks: 64,
            dtype: KvDtype::F32,
            enable_prefix_cache: true,
        };
        let sched_cfg = SchedulerConfig {
            max_num_seqs: 4,
            max_num_batched_tokens: 16,
            prefill_chunk_size: 4,
            enable_chunked_prefill: true,
            enable_prefix_cache: true,
        };
        let mut sched = Scheduler::new(sched_cfg, PagedKvCache::new(kv_cfg));
        let metrics = MetricsRegistry::new();

        let shared_prefix = tok.encode("system: you are a helpful rust assistant.\n", true);
        let p1: Vec<u32> = shared_prefix
            .iter()
            .copied()
            .chain(tok.encode("user: hello\nassistant: ", false))
            .collect();
        let p2: Vec<u32> = shared_prefix
            .iter()
            .copied()
            .chain(tok.encode("user: world\nassistant: ", false))
            .collect();

        let (tx1, _rx1) = mpsc::unbounded_channel();
        sched.add_request(
            Sequence::new(
                "r1".into(),
                p1,
                SamplingParams {
                    max_tokens: 4,
                    ..Default::default()
                },
                tx1,
            ),
            &metrics,
        );

        while sched.has_pending() {
            sched.step(&model, &tok, &metrics)?;
        }
        assert_eq!(sched.kv_cache.stats().used_blocks, 0);

        let (tx2, mut rx2) = mpsc::unbounded_channel();
        sched.add_request(
            Sequence::new(
                "r2".into(),
                p2,
                SamplingParams {
                    max_tokens: 4,
                    ..Default::default()
                },
                tx2,
            ),
            &metrics,
        );
        while sched.has_pending() {
            sched.step(&model, &tok, &metrics)?;
        }
        assert!(sched.kv_cache.stats().prefix_hits > 0, "expected prefix cache hits");
        assert_eq!(sched.kv_cache.stats().used_blocks, 0);

        let mut saw_cached = false;
        while let Ok(ev) = rx2.try_recv() {
            if let StreamEvent::Done {
                cached_prompt_tokens,
                ..
            } = ev
            {
                saw_cached = cached_prompt_tokens > 0;
            }
        }
        assert!(saw_cached, "expected cached_prompt_tokens > 0 on second request");
        Ok(())
    }

    #[test]
    fn preemption_recovers_with_zero_block_leaks() -> Result<(), Box<dyn std::error::Error>> {
        let (model, tok) = build_tiny_model_and_tok()?;
        let mc = model.config();
        let kv_cfg = KvCacheConfig {
            n_layers: mc.n_layers,
            n_kv_heads: mc.n_kv_heads,
            head_dim: mc.head_dim,
            block_size: 4,
            num_blocks: 6, // intentionally tight
            dtype: KvDtype::F32,
            enable_prefix_cache: false,
        };
        let sched_cfg = SchedulerConfig {
            max_num_seqs: 4,
            max_num_batched_tokens: 32,
            prefill_chunk_size: 4,
            enable_chunked_prefill: true,
            enable_prefix_cache: false,
        };
        let mut sched = Scheduler::new(sched_cfg, PagedKvCache::new(kv_cfg));
        let metrics = MetricsRegistry::new();

        let (tx1, _rx1) = mpsc::unbounded_channel();
        let (tx2, _rx2) = mpsc::unbounded_channel();
        sched.add_request(
            Sequence::new(
                "r1".into(),
                vec![1, 4, 5, 6, 7, 8, 9, 10],
                SamplingParams {
                    max_tokens: 6,
                    ..Default::default()
                },
                tx1,
            ),
            &metrics,
        );
        sched.add_request(
            Sequence::new(
                "r2".into(),
                vec![1, 11, 12, 13, 14, 15, 16, 17],
                SamplingParams {
                    max_tokens: 6,
                    ..Default::default()
                },
                tx2,
            ),
            &metrics,
        );

        let mut steps = 0usize;
        while sched.has_pending() && steps < 100 {
            sched.step(&model, &tok, &metrics)?;
            steps += 1;
        }
        assert!(!sched.has_pending());
        assert_eq!(sched.kv_cache.stats().used_blocks, 0);
        Ok(())
    }

    #[test]
    fn speculative_decoding_identical_draft_has_100pct_acceptance()
    -> Result<(), Box<dyn std::error::Error>> {
        let (draft, _) = build_tiny_model_and_tok()?;
        let (target, _) = build_tiny_model_and_tok()?;
        let mc = target.config();
        let kv_cfg = KvCacheConfig {
            n_layers: mc.n_layers,
            n_kv_heads: mc.n_kv_heads,
            head_dim: mc.head_dim,
            block_size: 4,
            num_blocks: 32,
            dtype: KvDtype::F32,
            enable_prefix_cache: false,
        };
        let mut draft_kv = PagedKvCache::new(kv_cfg.clone());
        let mut target_kv = PagedKvCache::new(kv_cfg);
        let params = SamplingParams {
            temperature: 0.0,
            max_tokens: 10,
            ..Default::default()
        };
        let res = speculative_generate(
            &draft,
            &mut draft_kv,
            &target,
            &mut target_kv,
            &[1, 5, 9, 13],
            10,
            3,
            &params,
            None,
        )?;
        assert_eq!(res.tokens.len(), 10);
        assert_eq!(res.accepted_tokens, res.proposed_tokens);
        assert!(res.acceptance_rate() > 0.99);
        assert_eq!(draft_kv.stats().used_blocks, 0);
        assert_eq!(target_kv.stats().used_blocks, 0);
        Ok(())
    }
}
