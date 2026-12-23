#![forbid(unsafe_code)]

pub mod draft;
pub mod engine;
pub mod metrics;
pub mod output;
pub mod sampler;
pub mod scheduler;
pub mod speculative;

pub use draft::DraftModel;
pub use engine::{InferenceEngine, RequestHandle};
pub use metrics::MetricsRegistry;
pub use output::OutputText;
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
    use ferrite_gguf::{
        GgmlType, GgufFile, SyntheticModelConfig, Tokenizer, build_synthetic_llama_gguf,
    };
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
        assert!(
            sched.kv_cache.stats().prefix_hits > 0,
            "expected prefix cache hits"
        );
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
        assert!(
            saw_cached,
            "expected cached_prompt_tokens > 0 on second request"
        );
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

    fn sched_with_blocks(
        model: &LlamaModel,
        num_blocks: usize,
        prefix_cache: bool,
        cfg: SchedulerConfig,
    ) -> Scheduler {
        let mc = model.config();
        Scheduler::new(
            cfg,
            PagedKvCache::new(KvCacheConfig {
                n_layers: mc.n_layers,
                n_kv_heads: mc.n_kv_heads,
                head_dim: mc.head_dim,
                block_size: 4,
                num_blocks,
                dtype: KvDtype::F32,
                enable_prefix_cache: prefix_cache,
            }),
        )
    }

    fn small_step_cfg(prefix_cache: bool) -> SchedulerConfig {
        SchedulerConfig {
            max_num_seqs: 4,
            max_num_batched_tokens: 32,
            prefill_chunk_size: 4,
            enable_chunked_prefill: true,
            enable_prefix_cache: prefix_cache,
        }
    }

    fn add(
        sched: &mut Scheduler,
        metrics: &MetricsRegistry,
        id: &str,
        prompt: Vec<u32>,
        max_tokens: usize,
    ) -> mpsc::UnboundedReceiver<StreamEvent> {
        let (tx, rx) = mpsc::unbounded_channel();
        let params = SamplingParams {
            max_tokens,
            ..Default::default()
        };
        sched.add_request(Sequence::new(id.into(), prompt, params, tx), metrics);
        rx
    }

    /// Drain a receiver into `(token ids, text, saw Done, error)`.
    fn drain(
        rx: &mut mpsc::UnboundedReceiver<StreamEvent>,
    ) -> (Vec<u32>, String, bool, Option<String>) {
        let (mut ids, mut out, mut done, mut err) = (Vec::new(), String::new(), false, None);
        while let Ok(ev) = rx.try_recv() {
            match ev {
                StreamEvent::Token { token_id, text } => {
                    ids.push(token_id);
                    out.push_str(&text);
                }
                StreamEvent::Done { .. } => done = true,
                StreamEvent::Error(e) => err = Some(e),
            }
        }
        (ids, out, done, err)
    }

    #[test]
    fn preempted_greedy_output_equals_unpreempted() -> Result<(), Box<dyn std::error::Error>> {
        let (model, tok) = build_tiny_model_and_tok()?;
        let prompts = [
            vec![1, 4, 5, 6, 7, 8, 9, 10],
            vec![1, 11, 12, 13, 14, 15, 16, 17],
        ];
        for prefix_cache in [false, true] {
            let mut expected = Vec::new();
            for p in &prompts {
                let metrics = MetricsRegistry::new();
                let mut s = sched_with_blocks(&model, 32, false, small_step_cfg(false));
                let mut rx = add(&mut s, &metrics, "solo", p.clone(), 14);
                while s.has_pending() {
                    s.step(&model, &tok, &metrics)?;
                }
                let (ids, text, done, _) = drain(&mut rx);
                assert!(done);
                expected.push((ids, text));
            }

            let metrics = MetricsRegistry::new();
            let mut s = sched_with_blocks(&model, 7, prefix_cache, small_step_cfg(prefix_cache));
            let mut rxs: Vec<_> = prompts
                .iter()
                .enumerate()
                .map(|(i, p)| add(&mut s, &metrics, &format!("r{i}"), p.clone(), 14))
                .collect();
            let mut steps = 0;
            while s.has_pending() && steps < 1000 {
                s.step(&model, &tok, &metrics)?;
                steps += 1;
            }
            assert!(!s.has_pending());
            let preempted = metrics
                .requests_preempted_total
                .load(std::sync::atomic::Ordering::Relaxed);
            assert!(preempted > 0, "the pool must be tight enough to preempt");
            for (rx, want) in rxs.iter_mut().zip(&expected) {
                let (ids, text, done, _) = drain(rx);
                assert!(done);
                assert_eq!((ids, text), *want, "prefix_cache={prefix_cache}");
            }
            assert_eq!(s.kv_cache.stats().used_blocks, 0);
        }
        Ok(())
    }

    /// Run one request alone and return its token ids and the prompt tokens it took from the cache.
    fn run_one(
        s: &mut Scheduler,
        model: &LlamaModel,
        tok: &Tokenizer,
        prompt: &[u32],
    ) -> Result<(Vec<u32>, usize), Box<dyn std::error::Error>> {
        let metrics = MetricsRegistry::new();
        let mut rx = add(s, &metrics, "one", prompt.to_vec(), 6);
        while s.has_pending() {
            s.step(model, tok, &metrics)?;
        }
        let (mut ids, mut cached) = (Vec::new(), None);
        while let Ok(ev) = rx.try_recv() {
            match ev {
                StreamEvent::Token { token_id, .. } => ids.push(token_id),
                StreamEvent::Done {
                    cached_prompt_tokens,
                    ..
                } => cached = Some(cached_prompt_tokens),
                StreamEvent::Error(e) => return Err(e.into()),
            }
        }
        let cached = cached.ok_or("the request did not finish")?;
        let prefilled = metrics
            .tokens_prefilled_total
            .load(std::sync::atomic::Ordering::Relaxed);
        assert_eq!(prefilled as usize, prompt.len() - cached);
        assert_eq!(s.kv_cache.stats().used_blocks, 0);
        assert_eq!(s.kv_cache.stats().active_tokens, 0);
        Ok((ids, cached))
    }

    #[test]
    fn fully_cached_prompt_recomputes_only_its_last_block() -> Result<(), Box<dyn std::error::Error>>
    {
        let (model, tok) = build_tiny_model_and_tok()?;
        let solo = |prompt: &[u32]| {
            let mut s = sched_with_blocks(&model, 32, false, small_step_cfg(false));
            run_one(&mut s, &model, &tok, prompt).map(|(ids, _)| ids)
        };
        let prompt: Vec<u32> = (4..16).collect(); // exactly three blocks
        let want = solo(&prompt)?;

        let mut s = sched_with_blocks(&model, 32, true, small_step_cfg(true));
        assert_eq!(run_one(&mut s, &model, &tok, &prompt)?, (want.clone(), 0));
        let before = s.kv_cache.stats();
        assert_eq!(before.cached_evictable_blocks, 3);
        assert_eq!(run_one(&mut s, &model, &tok, &prompt)?, (want.clone(), 8));
        let after = s.kv_cache.stats();
        // Only reused blocks count as hits, and the recomputed one is not cached twice.
        assert_eq!(after.prefix_hits - before.prefix_hits, 2);
        assert_eq!(after.prefix_misses, before.prefix_misses);
        assert_eq!(after.cached_evictable_blocks, 3);
        assert_eq!(after.free_blocks, before.free_blocks);

        // The last block was sealed as a continuation, not as the start of a prompt.
        let tail: Vec<u32> = (12..18).collect();
        assert_eq!(run_one(&mut s, &model, &tok, &tail)?, (solo(&tail)?, 0));

        // A prompt of one block has nothing to keep.
        for _ in 0..2 {
            let one = &prompt[..4];
            assert_eq!(run_one(&mut s, &model, &tok, one)?, (solo(one)?, 0));
        }

        // The blocks are shared with a request that is still using them.
        let metrics = MetricsRegistry::new();
        let mut rx1 = add(&mut s, &metrics, "r1", prompt.clone(), 6);
        while s.running.first().is_none_or(|seq| seq.is_prefill()) {
            s.step(&model, &tok, &metrics)?;
        }
        let mut rx2 = add(&mut s, &metrics, "r2", prompt.clone(), 6);
        while s.has_pending() {
            s.step(&model, &tok, &metrics)?;
        }
        for rx in [&mut rx1, &mut rx2] {
            let (ids, _, done, _) = drain(rx);
            assert!(done);
            assert_eq!(ids, want);
        }
        assert_eq!(s.kv_cache.stats().used_blocks, 0);
        Ok(())
    }

    #[test]
    fn readmitted_request_keeps_its_fully_cached_prompt() -> Result<(), Box<dyn std::error::Error>>
    {
        let (model, tok) = build_tiny_model_and_tok()?;
        let prompt: Vec<u32> = (4..12).collect(); // exactly two blocks
        for generated in [1, 3] {
            let mut s = sched_with_blocks(&model, 32, true, small_step_cfg(true));
            let (want, _) = run_one(&mut s, &model, &tok, &prompt)?;
            assert!(want.len() > generated);

            // As a preempted request waits in the queue: with the tokens it already generated,
            // which leave something to compute even when the whole prompt is cached.
            let metrics = MetricsRegistry::new();
            let mut rx = add(&mut s, &metrics, "again", prompt.clone(), 6);
            s.waiting[0].output_tokens = want[..generated].to_vec();
            let first = s.step(&model, &tok, &metrics)?;
            assert_eq!(first.scheduled_tokens, generated);
            while s.has_pending() {
                s.step(&model, &tok, &metrics)?;
            }
            let (ids, _, done, _) = drain(&mut rx);
            assert!(done);
            assert_eq!(ids, want[generated..]);
            assert_eq!(s.kv_cache.stats().used_blocks, 0);
        }
        Ok(())
    }

    #[test]
    fn waiting_for_room_counts_one_prefix_lookup() -> Result<(), Box<dyn std::error::Error>> {
        let (model, tok) = build_tiny_model_and_tok()?;
        let metrics = MetricsRegistry::new();
        let mut s = sched_with_blocks(&model, 4, true, small_step_cfg(true));
        let _rx1 = add(&mut s, &metrics, "holder", (4..17).collect(), 3);
        while s.kv_cache.stats().used_blocks < 4 {
            s.step(&model, &tok, &metrics)?;
        }
        let before = s.kv_cache.stats();

        // Shares its first block with the holder, but there is no room for its second one.
        let prompt = vec![4, 5, 6, 7, 40, 41, 42, 43, 44, 45];
        let mut rx2 = add(&mut s, &metrics, "waiting", prompt, 2);
        let mut waited = 0;
        loop {
            s.step(&model, &tok, &metrics)?;
            if s.waiting.is_empty() {
                break;
            }
            waited += 1;
            let stats = s.kv_cache.stats();
            assert_eq!(stats.prefix_hits, before.prefix_hits);
            assert_eq!(stats.prefix_misses, before.prefix_misses);
        }
        assert!(waited > 1, "the request must wait for several steps");
        while s.has_pending() {
            s.step(&model, &tok, &metrics)?;
        }
        assert!(drain(&mut rx2).2);
        let after = s.kv_cache.stats();
        assert_eq!(after.prefix_hits - before.prefix_hits, 1);
        assert_eq!(after.prefix_misses - before.prefix_misses, 1);
        assert_eq!(after.used_blocks, 0);
        assert_eq!(after.active_tokens, 0);
        Ok(())
    }

    #[test]
    fn two_prompts_that_each_fit_do_not_deadlock() -> Result<(), Box<dyn std::error::Error>> {
        let (model, tok) = build_tiny_model_and_tok()?;
        let metrics = MetricsRegistry::new();
        let mut s = sched_with_blocks(&model, 6, false, small_step_cfg(false));
        let mut rx1 = add(&mut s, &metrics, "a", (4..24).collect(), 4);
        let mut rx2 = add(&mut s, &metrics, "b", (30..50).collect(), 4);
        let mut steps = 0;
        while s.has_pending() && steps < 500 {
            s.step(&model, &tok, &metrics)?;
            steps += 1;
        }
        assert!(!s.has_pending(), "scheduler made no progress");
        assert!(drain(&mut rx1).2 && drain(&mut rx2).2);
        assert_eq!(s.kv_cache.stats().used_blocks, 0);
        Ok(())
    }

    #[test]
    fn removal_during_prefill_keeps_scheduled_indices_valid()
    -> Result<(), Box<dyn std::error::Error>> {
        let (model, tok) = build_tiny_model_and_tok()?;
        let prompts: [Vec<u32>; 4] = [
            (4..12).collect(),
            (14..22).collect(),
            vec![5],
            (24..32).collect(),
        ];
        let metrics = MetricsRegistry::new();
        // Four one-block admissions plus one spare block: in step 2 the second request runs out of
        // blocks while the third (decoding) is already scheduled.
        let mut s = sched_with_blocks(&model, 5, false, small_step_cfg(false));
        let mut rxs: Vec<_> = prompts
            .iter()
            .enumerate()
            .map(|(i, p)| add(&mut s, &metrics, &format!("r{i}"), p.clone(), 4))
            .collect();
        let mut steps = 0;
        while s.has_pending() && steps < 500 {
            s.step(&model, &tok, &metrics)?;
            steps += 1;
        }
        assert!(!s.has_pending());
        for (p, rx) in prompts.iter().zip(rxs.iter_mut()) {
            let mut solo = sched_with_blocks(&model, 32, false, small_step_cfg(false));
            let mut want = add(&mut solo, &metrics, "solo", p.clone(), 4);
            while solo.has_pending() {
                solo.step(&model, &tok, &metrics)?;
            }
            assert_eq!(drain(rx), drain(&mut want));
        }
        Ok(())
    }

    #[test]
    fn mixed_load_under_memory_pressure_matches_solo_runs() -> Result<(), Box<dyn std::error::Error>>
    {
        let (model, tok) = build_tiny_model_and_tok()?;
        let mut rng = Rng::new(7);
        for round in 0..4 {
            let reqs: Vec<(Vec<u32>, usize)> = (0..5)
                .map(|_| {
                    let len = 1 + rng.next_u64() as usize % 20;
                    let prompt = (0..len).map(|_| 3 + (rng.next_u64() % 90) as u32).collect();
                    (prompt, 1 + rng.next_u64() as usize % 12)
                })
                .collect();
            let metrics = MetricsRegistry::new();
            let mut s = sched_with_blocks(&model, 9, false, small_step_cfg(false));
            let mut rxs: Vec<_> = reqs
                .iter()
                .enumerate()
                .map(|(i, (p, n))| add(&mut s, &metrics, &format!("r{i}"), p.clone(), *n))
                .collect();
            let mut steps = 0;
            while s.has_pending() && steps < 2000 {
                s.step(&model, &tok, &metrics)?;
                steps += 1;
            }
            assert!(!s.has_pending(), "round {round} made no progress");
            assert_eq!(s.kv_cache.stats().used_blocks, 0);

            for (i, (p, n)) in reqs.iter().enumerate() {
                let mut solo = sched_with_blocks(&model, 32, false, small_step_cfg(false));
                let mut rx = add(&mut solo, &metrics, "solo", p.clone(), *n);
                while solo.has_pending() {
                    solo.step(&model, &tok, &metrics)?;
                }
                assert_eq!(
                    drain(&mut rxs[i]),
                    drain(&mut rx),
                    "round {round} request {i}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn oversized_request_errors_and_dropped_client_frees_its_slot()
    -> Result<(), Box<dyn std::error::Error>> {
        let (model, tok) = build_tiny_model_and_tok()?;
        let metrics = MetricsRegistry::new();
        let mut s = sched_with_blocks(&model, 4, false, small_step_cfg(false));

        let mut big = add(&mut s, &metrics, "big", (4..30).collect(), 4);
        assert!(
            !s.has_pending(),
            "a request larger than the pool must not be queued"
        );
        assert!(drain(&mut big).3.is_some());

        let rx1 = add(&mut s, &metrics, "one", (4..12).collect(), 8);
        s.step(&model, &tok, &metrics)?;
        assert!(s.kv_cache.stats().used_blocks > 0);
        // Fill `running` so that the last request is still waiting when its client leaves.
        let keep: Vec<_> = (0..3)
            .map(|i| add(&mut s, &metrics, &format!("k{i}"), vec![5, 6], 1))
            .collect();
        let rx_waiting = add(&mut s, &metrics, "waiting", vec![5, 6], 1);
        drop(rx1);
        drop(rx_waiting);
        s.step(&model, &tok, &metrics)?;
        assert!(s.waiting.iter().all(|q| q.id != "waiting"));
        while s.has_pending() {
            s.step(&model, &tok, &metrics)?;
        }
        assert_eq!(s.kv_cache.stats().used_blocks, 0);
        drop(keep);
        Ok(())
    }

    fn engine_with(
        kv_layers: Option<usize>,
        num_blocks: usize,
    ) -> Result<InferenceEngine, Box<dyn std::error::Error>> {
        let (model, tok) = build_tiny_model_and_tok()?;
        let mc = model.config();
        let kv = PagedKvCache::new(KvCacheConfig {
            n_layers: kv_layers.unwrap_or(mc.n_layers),
            n_kv_heads: mc.n_kv_heads,
            head_dim: mc.head_dim,
            block_size: 4,
            num_blocks,
            dtype: KvDtype::F32,
            enable_prefix_cache: false,
        });
        Ok(InferenceEngine::spawn(
            model,
            tok,
            kv,
            small_step_cfg(false),
        ))
    }

    #[tokio::test]
    async fn submit_rejects_requests_that_can_never_run() -> Result<(), Box<dyn std::error::Error>>
    {
        let params = |max_tokens| SamplingParams {
            max_tokens,
            ..Default::default()
        };
        let small_pool = engine_with(None, 4)?;
        assert_eq!(small_pool.max_request_tokens(), 16);
        let too_big = small_pool.submit(vec![5; 14], params(3));
        assert!(matches!(
            too_big,
            Err(EngineError::RequestTooLarge { limit: 16, .. })
        ));
        assert!(matches!(
            small_pool.submit(vec![5], params(usize::MAX)),
            Err(EngineError::RequestTooLarge { .. })
        ));
        assert!(matches!(
            small_pool.submit(vec![], params(1)),
            Err(EngineError::EmptyPrompt)
        ));
        assert!(small_pool.submit(vec![5; 14], params(2)).is_ok());

        // The synthetic model's context is 512 tokens, below this pool's 1024 slots.
        assert_eq!(engine_with(None, 256)?.max_request_tokens(), 512);
        Ok(())
    }

    #[tokio::test]
    async fn step_errors_release_kv_blocks() -> Result<(), Box<dyn std::error::Error>> {
        let engine = engine_with(None, 4)?;
        let params = SamplingParams {
            max_tokens: 2,
            ..Default::default()
        };
        // Each failure used to strand the blocks of the failed request.
        for _ in 0..6 {
            let mut h = engine.submit(vec![5, 6, 7, 8, 9, 999_999], params.clone())?;
            assert!(matches!(h.next_event().await, Some(StreamEvent::Error(_))));
        }
        let mut h = engine.submit(vec![5; 12], params)?;
        let run = async {
            loop {
                match h.next_event().await {
                    Some(StreamEvent::Token { .. }) => {}
                    other => return matches!(other, Some(StreamEvent::Done { .. })),
                }
            }
        };
        let ok = tokio::time::timeout(std::time::Duration::from_secs(20), run).await?;
        assert!(ok);
        assert!(engine.is_alive());
        Ok(())
    }

    #[test]
    fn a_failing_request_does_not_disturb_the_others() -> Result<(), Box<dyn std::error::Error>> {
        let (model, tok) = build_tiny_model_and_tok()?;
        let good: [Vec<u32>; 3] = [vec![5, 6, 7], (4..16).collect(), (20..30).collect()];
        for prefix_cache in [false, true] {
            let metrics = MetricsRegistry::new();
            let mut s = sched_with_blocks(&model, 32, prefix_cache, small_step_cfg(prefix_cache));
            let mut rx0 = add(&mut s, &metrics, "g0", good[0].clone(), 8);
            s.step(&model, &tok, &metrics)?; // now decoding
            let mut rx1 = add(&mut s, &metrics, "g1", good[1].clone(), 8);
            // Fails in the middle of its second chunk, between two healthy requests.
            let mut bad = add(&mut s, &metrics, "bad", vec![5, 6, 7, 8, 9, 999_999, 10], 8);
            let mut rx2 = add(&mut s, &metrics, "g2", good[2].clone(), 8);
            let mut failed = 0;
            while s.has_pending() {
                let summary = s.step(&model, &tok, &metrics)?;
                failed += summary.failed;
                if summary.failed > 0 {
                    assert_eq!(
                        summary.running_after, 3,
                        "the failed request keeps its slot"
                    );
                }
            }
            assert_eq!(failed, 1);
            let (ids, _, done, err) = drain(&mut bad);
            assert!(ids.is_empty() && !done && err.is_some_and(|e| e.contains("999999")));
            assert_eq!(s.kv_cache.stats().used_blocks, 0);

            for (prompt, rx) in good.iter().zip([&mut rx0, &mut rx1, &mut rx2]) {
                let mut solo = sched_with_blocks(&model, 32, false, small_step_cfg(false));
                let mut want = add(&mut solo, &metrics, "solo", prompt.clone(), 8);
                while solo.has_pending() {
                    solo.step(&model, &tok, &metrics)?;
                }
                let got = drain(rx);
                assert!(got.2, "{got:?}");
                assert_eq!(got, drain(&mut want));
            }
        }
        Ok(())
    }

    #[tokio::test]
    async fn queue_limit_rejects_and_recovers() -> Result<(), Box<dyn std::error::Error>> {
        let params = || SamplingParams {
            max_tokens: 1,
            ..Default::default()
        };
        let engine_with_seqs = |max_num_seqs| -> Result<_, Box<dyn std::error::Error>> {
            let (model, tok) = build_tiny_model_and_tok()?;
            let mc = model.config();
            let kv = PagedKvCache::new(KvCacheConfig {
                n_layers: mc.n_layers,
                n_kv_heads: mc.n_kv_heads,
                head_dim: mc.head_dim,
                block_size: 4,
                num_blocks: 8,
                dtype: KvDtype::F32,
                enable_prefix_cache: false,
            });
            let cfg = SchedulerConfig {
                max_num_seqs,
                ..small_step_cfg(false)
            };
            Ok(InferenceEngine::spawn(model, tok, kv, cfg))
        };

        // Nothing can run, so accepted requests stay queued for certain.
        let stuck = engine_with_seqs(0)?.with_queue_limit(2);
        let first = stuck.submit(vec![5], params())?;
        let _second = stuck.submit(vec![5], params())?;
        assert!(matches!(
            stuck.submit(vec![5], params()),
            Err(EngineError::QueueFull)
        ));
        // A cancelled request gives its place back once the scheduler has seen the cancellation.
        drop(first);
        let _third = loop {
            match stuck.submit(vec![5], params()) {
                Err(EngineError::QueueFull) => tokio::task::yield_now().await,
                other => break other?,
            }
        };

        // With room for one request, the next may follow as soon as the last event has arrived.
        let single = engine_with_seqs(1)?.with_queue_limit(0);
        for i in 0..20 {
            let token = if i % 2 == 0 { 5 } else { 999_999 };
            let mut h = single.submit(vec![token], params())?;
            while matches!(h.next_event().await, Some(StreamEvent::Token { .. })) {}
        }
        Ok(())
    }

    #[tokio::test]
    async fn dead_scheduler_is_reported() -> Result<(), Box<dyn std::error::Error>> {
        // A KV pool with fewer layers than the model makes the scheduler thread panic.
        let engine = engine_with(Some(1), 1)?;
        assert!(engine.is_alive());
        let mut h = engine.submit(
            vec![5],
            SamplingParams {
                max_tokens: 1,
                ..Default::default()
            },
        )?;
        assert!(h.next_event().await.is_none());
        // The thread drops the request before its command channel while unwinding.
        for _ in 0..500 {
            if !engine.is_alive() {
                return Ok(());
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        Err("the dead scheduler still reports as alive".into())
    }

    /// The tiny model's tokens and text for a fixed prompt, cut by `stops`.
    fn generate(
        model: &LlamaModel,
        tok: &Tokenizer,
        stops: &[&str],
    ) -> Result<(Vec<u32>, String), Box<dyn std::error::Error>> {
        let metrics = MetricsRegistry::new();
        let mut s = sched_with_blocks(model, 32, false, small_step_cfg(false));
        let (tx, mut rx) = mpsc::unbounded_channel();
        let params = SamplingParams {
            max_tokens: 8,
            stop_sequences: stops.iter().map(|s| (*s).to_string()).collect(),
            ..Default::default()
        };
        let prompt = vec![1, 4, 5, 6, 7, 8, 9, 10];
        s.add_request(Sequence::new("r".into(), prompt, params, tx), &metrics);
        while s.has_pending() {
            s.step(model, tok, &metrics)?;
        }
        let (ids, text, done, _) = drain(&mut rx);
        assert!(done);
        Ok((ids, text))
    }

    #[test]
    fn stop_text_is_trimmed_from_generated_output() -> Result<(), Box<dyn std::error::Error>> {
        let (model, tok) = build_tiny_model_and_tok()?;
        let (ids, full) = generate(&model, &tok, &[])?;
        // One character on each side of a token boundary.
        let boundary = tok.decode(&ids[..4]).len();
        let stop = &full[boundary - 1..boundary + 1];
        let at = full.find(stop).ok_or("stop text not in output")?;
        assert_eq!(generate(&model, &tok, &[stop])?.1, full[..at]);
        Ok(())
    }

    #[test]
    fn characters_split_over_tokens_are_whole_and_eot_stops()
    -> Result<(), Box<dyn std::error::Error>> {
        // Same weights, but two tokens the model picks in a row now spell one character.
        let (model, tok) = build_tiny_model_and_tok()?;
        let (ids, _) = generate(&model, &tok, &[])?;
        let at = (1..ids.len())
            .find(|&i| ids[i] != ids[i - 1])
            .ok_or("need two different tokens in a row")?;
        let vocab_with = |pairs: &[(u32, &str)]| -> Result<Tokenizer, Box<dyn std::error::Error>> {
            let (mut vocab, _) = ferrite_gguf::synthetic_vocab();
            for (id, text) in pairs {
                vocab[*id as usize] = (*text).to_string();
            }
            let vocab = vocab.into_iter().map(ferrite_gguf::MetadataValue::String);
            let mut w = ferrite_gguf::GgufWriter::default();
            w.add_metadata(
                "tokenizer.ggml.tokens",
                ferrite_gguf::MetadataValue::Array(vocab.collect()),
            );
            Ok(Tokenizer::from_gguf(&GgufFile::from_bytes(w.to_bytes()?)?)?)
        };

        let split = vocab_with(&[(ids[at - 1], "<0xC3>"), (ids[at], "<0xA9>")])?;
        let text = generate(&model, &split, &[])?.1;
        assert!(text.contains('\u{e9}'), "{text:?}");

        let eot = vocab_with(&[(ids[at], "<|eot_id|>")])?;
        assert_eq!(generate(&model, &eot, &[])?.0, ids[..at]);
        Ok(())
    }
}
