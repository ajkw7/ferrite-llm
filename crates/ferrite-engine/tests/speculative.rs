//! Speculative decoding in the scheduler: a draft model must change the speed only.

use ferrite_core::{ComputeBackend, LlamaModel};
use ferrite_engine::{
    DraftModel, MetricsRegistry, Rng, SamplingParams, Scheduler, SchedulerConfig, Sequence,
    StreamEvent, speculative_generate,
};
use ferrite_gguf::{
    GgmlType, GgufFile, SyntheticModelConfig, Tokenizer, build_synthetic_llama_gguf,
};
use ferrite_grammar::{JsonConstraint, SchemaNode};
use ferrite_kv::{KvCacheConfig, KvDtype, PagedKvCache};
use std::error::Error;
use std::sync::atomic::Ordering;
use tokio::sync::mpsc;

type Outcome = (Vec<u32>, String, Option<(&'static str, usize)>);

/// Seed of the weights and their type.
type ModelId = (u64, GgmlType);

const TARGET: ModelId = (42, GgmlType::Q8_0);
/// The target's weights with less precision: the two often agree, but not always.
const SIMILAR: ModelId = (42, GgmlType::Q4_0);
/// Shares nothing with the target; almost all its proposals are rejected.
const OTHER: ModelId = (43, GgmlType::Q8_0);

/// As small as possible: the tests run tens of thousands of tokens in a debug build.
fn gguf((seed, quant): ModelId) -> Result<GgufFile, Box<dyn Error>> {
    let cfg = SyntheticModelConfig {
        seed,
        hidden_size: 32,
        n_heads: 2,
        n_kv_heads: 1,
        intermediate_size: 64,
        ..SyntheticModelConfig::tiny(quant)
    };
    Ok(GgufFile::from_bytes(build_synthetic_llama_gguf(&cfg)?)?)
}

fn model(id: ModelId) -> Result<LlamaModel, Box<dyn Error>> {
    Ok(LlamaModel::from_gguf(gguf(id)?, ComputeBackend::Auto, 1)?)
}

fn pool(model: &LlamaModel, num_blocks: usize, enable_prefix_cache: bool) -> PagedKvCache {
    let mc = model.config();
    PagedKvCache::new(KvCacheConfig {
        n_layers: mc.n_layers,
        n_kv_heads: mc.n_kv_heads,
        head_dim: mc.head_dim,
        block_size: 4,
        num_blocks,
        dtype: KvDtype::F32,
        enable_prefix_cache,
    })
}

struct Setup {
    /// The draft model, its pool and tokens per step.
    draft: Option<(ModelId, usize, usize)>,
    blocks: usize,
    prefix_cache: bool,
}

fn run(
    setup: &Setup,
    requests: &[(Vec<u32>, SamplingParams)],
    metrics: &MetricsRegistry,
) -> Result<(Vec<Outcome>, usize), Box<dyn Error>> {
    let target = model(TARGET)?;
    let tok = Tokenizer::from_gguf(&gguf(TARGET)?)?;
    let cfg = SchedulerConfig {
        max_num_seqs: 4,
        max_num_batched_tokens: 32,
        prefill_chunk_size: 4,
        enable_chunked_prefill: true,
        enable_prefix_cache: setup.prefix_cache,
    };
    let draft = match setup.draft {
        Some((id, blocks, k)) => {
            let m = model(id)?;
            let kv = pool(&m, blocks, false);
            Some(DraftModel::new(m, kv, k))
        }
        None => None,
    };
    let kv = pool(&target, setup.blocks, setup.prefix_cache);
    let mut sched = Scheduler::new(cfg, kv).with_draft(draft);
    let mut rxs = Vec::new();
    for (i, (prompt, params)) in requests.iter().enumerate() {
        let (tx, rx) = mpsc::unbounded_channel();
        let seq = Sequence::new(format!("r{i}"), prompt.clone(), params.clone(), tx);
        sched.add_request(seq, metrics);
        rxs.push(rx);
    }
    let mut steps = 0;
    while sched.has_pending() {
        sched.step(&target, &tok, metrics)?;
        steps += 1;
        assert!(steps < 5000, "no progress");
    }
    assert_eq!(sched.kv_cache.stats().used_blocks, 0);
    if let Some(draft) = sched.draft() {
        assert_eq!(draft.kv_cache().stats().used_blocks, 0);
    }
    let mut outcomes = Vec::new();
    for rx in &mut rxs {
        let (mut ids, mut text, mut end) = (Vec::new(), String::new(), None);
        while let Ok(event) = rx.try_recv() {
            match event {
                StreamEvent::Token { token_id, text: t } => {
                    ids.push(token_id);
                    text.push_str(&t);
                }
                StreamEvent::Done {
                    finish_reason,
                    completion_tokens,
                    ..
                } => {
                    end = Some((finish_reason.as_openai_str(), completion_tokens));
                }
                StreamEvent::Error(e) => return Err(e.into()),
            }
        }
        outcomes.push((ids, text, end));
    }
    Ok((outcomes, steps))
}

fn greedy(max_tokens: usize) -> SamplingParams {
    SamplingParams {
        max_tokens,
        ..Default::default()
    }
}

#[test]
fn an_identical_draft_saves_steps() -> Result<(), Box<dyn Error>> {
    let requests = [(vec![1, 4, 5, 6, 7, 8, 9, 10], greedy(21))];
    let mut setup = Setup {
        draft: None,
        blocks: 32,
        prefix_cache: false,
    };
    let (expected, plain_steps) = run(&setup, &requests, &MetricsRegistry::new())?;
    setup.draft = Some((TARGET, 32, 4));
    let metrics = MetricsRegistry::new();
    let (got, steps) = run(&setup, &requests, &metrics)?;
    assert_eq!(got, expected);
    let proposed = metrics
        .speculative_proposed_tokens_total
        .load(Ordering::Relaxed);
    assert_eq!(
        proposed,
        metrics
            .speculative_accepted_tokens_total
            .load(Ordering::Relaxed)
    );
    // Two steps for the prompt, the second with the first token, then five tokens each.
    assert_eq!((plain_steps, steps, proposed), (22, 6, 16));
    Ok(())
}

/// Other drafts, stop texts, JSON, penalties, little memory and prefix hits: always the same output.
#[test]
fn greedy_output_does_not_depend_on_the_draft() -> Result<(), Box<dyn Error>> {
    let mut rng = Rng::new(7);
    for round in 0..4 {
        let shared: Vec<u32> = (0..8).map(|_| 3 + (rng.next_u64() % 90) as u32).collect();
        let requests: Vec<_> = (0..5)
            .map(|i| {
                let mut prompt = shared[..if i % 2 == 0 { 8 } else { 1 }].to_vec();
                prompt.extend((0..rng.next_u64() % 12).map(|_| 3 + (rng.next_u64() % 90) as u32));
                let mut params = greedy(1 + rng.next_u64() as usize % 12);
                match i {
                    1 => params.json_constraint = Some(JsonConstraint::AnyJson),
                    2 => params.repetition_penalty = 1.3,
                    3 => params.stop_sequences = vec!["e".into(), "a".into()],
                    _ => {}
                }
                (prompt, params)
            })
            .collect();
        for prefix_cache in [false, true] {
            let plain = Setup {
                draft: None,
                blocks: 64,
                prefix_cache,
            };
            let (expected, _) = run(&plain, &requests, &MetricsRegistry::new())?;
            for (id, draft_blocks) in [
                (TARGET, 64),
                (SIMILAR, 64),
                (OTHER, 64),
                (SIMILAR, 9),
                (TARGET, 3),
            ] {
                for blocks in [64, 9] {
                    let setup = Setup {
                        draft: Some((id, draft_blocks, 3)),
                        blocks,
                        prefix_cache,
                    };
                    let (got, _) = run(&setup, &requests, &MetricsRegistry::new())?;
                    assert_eq!(
                        got, expected,
                        "round {round} draft {id:?}/{draft_blocks} blocks {blocks}"
                    );
                }
            }
        }
    }
    Ok(())
}

/// The second and third token of many short samples have the same distribution with a draft
/// that is often wrong.
#[test]
fn sampled_output_keeps_its_distribution() -> Result<(), Box<dyn Error>> {
    const N: u64 = 1200;
    let requests: Vec<_> = (0..N)
        .map(|seed| {
            let params = SamplingParams {
                max_tokens: 4,
                temperature: 1.0,
                top_k: 3,
                seed: seed.wrapping_mul(0x9e37_79b9),
                ..Default::default()
            };
            (vec![1, 4, 5, 6], params)
        })
        .collect();
    assert_same_distribution(&requests)
}

/// The same with a penalty that is strong enough to change most tokens.
#[test]
fn penalized_output_keeps_its_distribution() -> Result<(), Box<dyn Error>> {
    let requests: Vec<_> = (0..1200u64)
        .map(|seed| {
            let params = SamplingParams {
                max_tokens: 6,
                temperature: 1.0,
                top_k: 3,
                repetition_penalty: 3.0,
                seed: seed.wrapping_mul(0x9e37_79b9),
                ..Default::default()
            };
            (vec![1, 4, 5, 6], params)
        })
        .collect();
    assert_same_distribution(&requests)
}

/// A number at the root ends with EOS or `max_tokens`, with and without a draft.
#[test]
fn root_numbers_end_the_same_with_a_draft() -> Result<(), Box<dyn Error>> {
    let requests: Vec<_> = (0..40u64)
        .map(|seed| {
            let params = SamplingParams {
                max_tokens: 12,
                temperature: if seed == 0 { 0.0 } else { 2.0 },
                seed,
                json_constraint: Some(if seed % 2 == 0 {
                    JsonConstraint::JsonSchema(SchemaNode::Integer)
                } else {
                    JsonConstraint::JsonSchema(SchemaNode::Number)
                }),
                ..Default::default()
            };
            (vec![1, 4, 5, 6], params)
        })
        .collect();
    let mut greedy_outcomes = Vec::new();
    for draft in [None, Some((TARGET, 64, 3)), Some((OTHER, 64, 3))] {
        let setup = Setup {
            draft,
            blocks: 64,
            prefix_cache: false,
        };
        let (outcomes, _) = run(&setup, &requests, &MetricsRegistry::new())?;
        let (mut stopped, mut several_digits) = (0, 0);
        for (_, text, end) in &outcomes {
            match end {
                Some(("stop", _)) => {
                    stopped += 1;
                    several_digits += usize::from(text.len() > 2);
                    let syntax = serde_json::from_str::<serde::de::IgnoredAny>(text);
                    assert!(syntax.is_ok(), "{text:?}");
                }
                other => assert_eq!(*other, Some(("length", 12)), "{text:?}"),
            }
        }
        assert!(stopped > 5 && several_digits > 0, "{outcomes:?}");
        greedy_outcomes.push(outcomes[0].clone());
    }
    assert_eq!(greedy_outcomes[0], greedy_outcomes[1]);
    assert_eq!(greedy_outcomes[0], greedy_outcomes[2]);
    Ok(())
}

/// Compare the first tokens of many samples with and without a draft that is often wrong.
fn assert_same_distribution(requests: &[(Vec<u32>, SamplingParams)]) -> Result<(), Box<dyn Error>> {
    let mut setup = Setup {
        draft: None,
        blocks: 64,
        prefix_cache: true,
    };
    let (plain, _) = run(&setup, requests, &MetricsRegistry::new())?;
    setup.draft = Some((SIMILAR, 64, 3));
    let metrics = MetricsRegistry::new();
    let (drafted, _) = run(&setup, requests, &metrics)?;
    let proposed = metrics
        .speculative_proposed_tokens_total
        .load(Ordering::Relaxed);
    let accepted = metrics
        .speculative_accepted_tokens_total
        .load(Ordering::Relaxed);
    // Both ways to get a token need many samples.
    assert!(
        accepted > 500 && proposed - accepted > 500,
        "{accepted} of {proposed}"
    );

    for prefix in [2, 3] {
        let count = |outcomes: &[Outcome]| {
            let mut counts = std::collections::BTreeMap::<Vec<u32>, f64>::new();
            for (ids, _, _) in outcomes {
                *counts
                    .entry(ids.iter().take(prefix).copied().collect())
                    .or_default() += 1.0;
            }
            counts
        };
        let (a, b) = (count(&plain), count(&drafted));
        // Two-sample chi-squared statistic, with its mean and standard deviation.
        let keys: std::collections::BTreeSet<_> = a.keys().chain(b.keys()).collect();
        let at = |m: &std::collections::BTreeMap<Vec<u32>, f64>, k: &Vec<u32>| {
            m.get(k).copied().unwrap_or(0.0)
        };
        let chi2: f64 = keys
            .iter()
            .map(|k| (at(&a, k) - at(&b, k)).powi(2) / (at(&a, k) + at(&b, k)))
            .sum();
        let df = keys.len() as f64 - 1.0;
        assert!(
            chi2 < df + 4.0 * (2.0 * df).sqrt(),
            "prefix {prefix}: chi2 {chi2} df {df}"
        );
    }
    Ok(())
}

#[test]
fn a_draft_with_other_tokens_is_refused() -> Result<(), Box<dyn Error>> {
    use ferrite_gguf::{GgufWriter, MetadataValue};
    let target = Tokenizer::from_gguf(&gguf(TARGET)?)?;
    assert!(DraftModel::check_vocabulary(&target, &target).is_ok());
    let tokens = |edit: fn(&mut Vec<String>)| -> Result<Tokenizer, Box<dyn Error>> {
        let mut vocab = target.vocab().to_vec();
        edit(&mut vocab);
        let mut w = GgufWriter::default();
        for (k, v) in gguf(TARGET)?.metadata() {
            let v = if k == "tokenizer.ggml.tokens" {
                MetadataValue::Array(vocab.iter().cloned().map(MetadataValue::String).collect())
            } else {
                v.clone()
            };
            w.add_metadata(k, v);
        }
        Ok(Tokenizer::from_gguf(&GgufFile::from_bytes(w.to_bytes()?)?)?)
    };
    let swapped = tokens(|v| v.swap(20, 21))?;
    assert!(DraftModel::check_vocabulary(&swapped, &target).is_err());
    // Padding at the end is common and harmless.
    let padded = tokens(|v| v.extend((0..100).map(|i| format!("<pad{i}>"))))?;
    assert!(DraftModel::check_vocabulary(&padded, &target).is_ok());
    let longer = tokens(|v| v.extend((0..200).map(|i| format!("<pad{i}>"))))?;
    assert!(DraftModel::check_vocabulary(&longer, &target).is_err());
    Ok(())
}

/// The target model must never be asked to compute a token that only the draft model has.
#[test]
fn a_draft_with_more_tokens_does_not_fail_requests() -> Result<(), Box<dyn Error>> {
    use ferrite_gguf::{GgufWriter, MetadataValue};
    const EXTRA: usize = 100;
    let source = gguf(TARGET)?;
    let mut w = GgufWriter::default();
    for (k, v) in source.metadata() {
        let v = match v {
            MetadataValue::Array(tokens) if k == "tokenizer.ggml.tokens" => {
                let more = (0..EXTRA).map(|i| MetadataValue::String(format!("<pad{i}>")));
                MetadataValue::Array(tokens.iter().cloned().chain(more).collect())
            }
            v => v.clone(),
        };
        w.add_metadata(k, v);
    }
    for t in source.tensors() {
        let (mut dims, mut data) = (t.dims.clone(), source.tensor_data(&t.name)?.to_vec());
        if matches!(t.name.as_str(), "token_embd.weight" | "output.weight") {
            // The weights of the first tokens again, which makes the new ones as likely.
            let row = data.len() / usize::try_from(dims[1])?;
            data.extend_from_within(..row * EXTRA);
            dims[1] += EXTRA as u64;
        }
        w.add_tensor(&t.name, dims, t.ggml_type, data);
    }
    let bytes = w.to_bytes()?;
    let draft = || -> Result<LlamaModel, Box<dyn Error>> {
        let file = GgufFile::from_bytes(bytes.clone())?;
        Ok(LlamaModel::from_gguf(file, ComputeBackend::Auto, 1)?)
    };
    let target = model(TARGET)?;
    let tok = Tokenizer::from_gguf(&source)?;
    let padded = Tokenizer::from_gguf(&GgufFile::from_bytes(bytes.clone())?)?;
    assert!(DraftModel::check_vocabulary(&padded, &tok).is_ok());

    for (seed, temperature) in [(1, 0.0), (1, 1.0), (2, 1.0), (3, 1.0)] {
        let params = SamplingParams {
            temperature,
            seed,
            ..greedy(16)
        };
        let m = draft()?;
        let kv = pool(&m, 32, false);
        let mut sched = Scheduler::new(SchedulerConfig::default(), pool(&target, 32, false))
            .with_draft(Some(DraftModel::new(m, kv, 4)));
        let metrics = MetricsRegistry::new();
        let (tx, mut rx) = mpsc::unbounded_channel();
        let seq = Sequence::new("r".to_string(), vec![5, 6, 7], params.clone(), tx);
        sched.add_request(seq, &metrics);
        while sched.has_pending() {
            sched.step(&target, &tok, &metrics)?;
        }
        while let Ok(event) = rx.try_recv() {
            if let StreamEvent::Error(e) = event {
                return Err(e.into());
            }
        }

        let m = draft()?;
        let (mut draft_kv, mut target_kv) = (pool(&m, 32, false), pool(&target, 32, false));
        speculative_generate(
            &m,
            &mut draft_kv,
            &target,
            &mut target_kv,
            &[5, 6, 7],
            16,
            4,
            &params,
            None,
        )?;
    }
    Ok(())
}
