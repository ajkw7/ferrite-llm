# `ferrite-llm`

Quantized LLM inference runtime and OpenAI-compatible HTTP/SSE server in Rust (GGUF v2/v3, paged KV cache, prefix caching, continuous batching with chunked prefill, JSON Schema decoding, speculative decoding, Prometheus `/metrics`).

- `ferrite-gguf` — GGUF v2/v3 mmap loader/writer, SentencePiece & GPT-2 BPE tokenizer, synthetic Llama generator.
- `ferrite-kv` — paged physical block pool (`F16`/`F32`), SHA-256 prefix cache with CoW/LRU eviction, paged GQA attention.
- `ferrite-core` — `Q8_0`/`Q4_0`/`F16`/`F32` matvec kernels (scalar, AVX2+FMA, optional `wgpu-backend`), Llama/Qwen2.5/SmolLM2 forward pass.
- `ferrite-grammar` — incremental JSON / JSON Schema pushdown masker.
- `ferrite-engine` — continuous batching scheduler, sampler, speculative decoding, Prometheus metrics.
- `ferrite-server` — `ferrite-serve` (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/metrics`).
- `ferrite-bench` — benchmark suite (see [BENCHMARKS.md](BENCHMARKS.md)).

```sh
cargo run --release --bin ferrite-serve -- --synthetic tiny --quant q8_0 --port 8080
cargo run --release --bin ferrite-serve -- --model path/to/model.gguf --quant q8_0 --kv-blocks 512 --block-size 16 --port 8080
cargo check -p ferrite-core --features wgpu-backend
```

```sh
cargo clippy --workspace --all-targets
cargo test --workspace
cargo run --release -p ferrite-bench
```
