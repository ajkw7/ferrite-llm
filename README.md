# `ferrite-llm`

From-scratch Rust quantized LLM inference runtime and serving engine built around a **vLLM-style paged KV-cache**, **automatic prefix caching**, **continuous batching with chunked prefill**, **constrained JSON Schema decoding**, **speculative decoding**, and an **OpenAI-compatible SSE streaming server** with Prometheus metrics.

```mermaid
flowchart LR
    Client["OpenAI Client / verity-eval"] --> Server["ferrite-server (Axum SSE + /metrics)"]
    Server --> Engine["ferrite-engine (Continuous Batching Scheduler)"]
    Engine --> Grammar["ferrite-grammar (JSON / Schema FSM Masker)"]
    Engine --> Spec["Speculative Decoding (Draft + Verify + Rollback)"]
    Engine --> Core["ferrite-core (Scalar / AVX2+FMA / wgpu WGSL)"]
    Engine --> KV["ferrite-kv (Paged Block Pool + Prefix Cache + GQA)"]
    Core --> GGUF["ferrite-gguf (GGUF v2/v3 mmap + BPE Tokenizer)"]
```

## Workspace Crates

| Crate | Purpose | `unsafe` |
| --- | --- | --- |
| `ferrite-gguf` | GGUF v2/v3 parser, `memmap2` zero-copy loader, GGUF v3 writer, SentencePiece & GPT-2 BPE tokenizer, synthetic Llama generator | Isolated `Mmap::map` only |
| `ferrite-kv` | Pre-allocated physical block pool (`F16`/`F32`), content-addressed SHA-256 prefix caching with CoW & LRU eviction, paged GQA attention, static contiguous baseline | `#![forbid(unsafe_code)]` |
| `ferrite-core` | `Q8_0`/`Q4_0`/`F16`/`F32` matvec kernels (scalar, AVX2+FMA, optional `wgpu-backend` WGSL compute shaders), Llama/Qwen2.5/SmolLM2 forward pass | Isolated AVX2 intrinsics only |
| `ferrite-grammar` | Incremental byte-level JSON pushdown automaton supporting `json_object` and JSON Schema (`properties`, `required`, `enum`, `additionalProperties`, types) + cached vocab masker | `#![forbid(unsafe_code)]` |
| `ferrite-engine` | Iteration-level continuous batching scheduler (chunked prefill, decode interleaving, preemption, `Drop`-based cancellation), sampler, speculative decoding, Prometheus metrics | `#![forbid(unsafe_code)]` |
| `ferrite-server` | `ferrite-serve` OpenAI-compatible HTTP/SSE server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/metrics`) | `#![forbid(unsafe_code)]` |
| `ferrite-bench` | Reproducible benchmark suite covering matmul SIMD, continuous batching, paged KV memory, prefix caching, grammar masking, and speculative decoding | `#![forbid(unsafe_code)]` |

## Quickstart

### Run immediately with the built-in synthetic Llama GGUF (no downloads)

```sh
cargo run --release --bin ferrite-serve -- --synthetic tiny --quant q8_0 --port 8080
```

### Run with a real GGUF model (Llama-3 / Qwen2.5 / SmolLM2)

```sh
cargo run --release --bin ferrite-serve -- \
  --model path/to/smollm2-1.7b-instruct-q8_0.gguf \
  --quant q8_0 \
  --kv-blocks 512 \
  --block-size 16 \
  --port 8080
```

### Optional `wgpu` GPU shader compilation check

```sh
cargo check -p ferrite-core --features wgpu-backend
```

## OpenAI-Compatible API Examples

Streaming chat completion (SSE):

```sh
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello"}],"max_tokens":16,"stream":true}'
```

Constrained JSON output:

```sh
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Return status"}],"max_tokens":32,"response_format":{"type":"json_object"}}'
```

Prometheus metrics:

```sh
curl http://127.0.0.1:8080/metrics
```

Exports: `ferrite_requests_total`, `ferrite_requests_running`, `ferrite_requests_waiting`, `ferrite_requests_preempted_total`, `ferrite_requests_cancelled_total`, `ferrite_kv_cache_blocks_total`, `ferrite_kv_cache_blocks_used`, `ferrite_kv_cache_blocks_cached`, `ferrite_kv_cache_utilization_ratio`, `ferrite_prefix_cache_hits_total`, `ferrite_prefix_cache_misses_total`, `ferrite_tokens_prefilled_total`, `ferrite_tokens_generated_total`, `ferrite_speculative_proposed_tokens_total`, `ferrite_speculative_accepted_tokens_total`, `ferrite_ttft_seconds`, and `ferrite_tpot_seconds`.

## Benchmark Highlights

See [BENCHMARKS.md](./BENCHMARKS.md) for full tables measured via `cargo run --release -p ferrite-bench`:

- **AVX2+FMA Matmul**: **3.20x–6.52x** speedup over scalar (`9.53 GB/s` on `Q8_0` `1024×1024`).
- **Paged KV-Cache**: **95.8%** utilization (**4.2%** fragmentation) vs **23.3%** (**76.7%** fragmentation) for static contiguous allocation — **32** concurrent sequences vs **7** in a `47,808 KB` budget.
- **Automatic Prefix Caching**: **6.61x** faster total time and **7.23x** lower mean TTFT (`398.19 ms → 55.11 ms`) on shared 128-token system prompts.
- **Grammar Masking**: `0.18 µs/token` cached state masking overhead.

## Testing & Verification

```sh
cargo clippy --workspace --all-targets
cargo test --workspace
cargo run --release -p ferrite-bench
```

## License

Apache-2.0
