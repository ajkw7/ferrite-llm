# ferrite-llm

Quantized LLM inference runtime and OpenAI-compatible HTTP/SSE server in Rust (GGUF v2/v3, paged KV cache, prefix caching, continuous batching with chunked prefill, JSON Schema decoding, speculative decoding, Prometheus `/metrics`).

## Quick start

```sh
cargo run --release --bin ferrite-serve -- --synthetic tiny --quant q8_0 --port 8080
cargo run --release --bin ferrite-serve -- --model path/to/model.gguf --quant q8_0 --kv-blocks 512 --block-size 16 --port 8080
cargo run --release --bin ferrite-serve -- --model big.gguf --draft-model small.gguf
cargo run --release --bin ferrite-serve --features wgpu-backend -- --model path/to/model.gguf --backend wgpu
cargo run --release --bin ferrite-serve --features cubecl-wgpu -- --model path/to/model.gguf --backend cubecl-wgpu
cargo run --release --bin ferrite-serve --features cubecl-cuda -- --model path/to/model.gguf --backend cubecl-cuda
```

## Options

Flags of `ferrite-serve`. The defaults suit local use.

| Flag | Default | Effect |
| --- | --- | --- |
| `--max-queue N` | `256` | Requests that may wait beyond the `--max-seqs` running ones. Further ones get `429` with `Retry-After`. |
| `--max-prompt-bytes N` | `65536` | Longest prompt, all chat messages together. Longer ones get `413` before they are tokenized. |
| `--api-key KEY` or `FERRITE_API_KEY` | off | Require `Authorization: Bearer KEY` on every endpoint except `/health`. Prefer the variable: command lines are visible to other local users. |
| `--draft-model FILE` | off | Speculative decoding: a smaller model with the same vocabulary proposes tokens and `--model` checks them. |
| `--draft-tokens N` | `4` | Most tokens proposed at once. |
| `--draft-kv-blocks N` | as `--kv-blocks` | KV blocks of the draft model, in addition to those of the model. |
| `--backend NAME` | `auto` | `auto`, `scalar`, `avx2`, `wgpu` (`--features wgpu-backend`), `cubecl-wgpu` (`--features cubecl-wgpu`), or `cubecl-cuda` (`--features cubecl-cuda`). Other names are refused, as for `--quant` (`q8_0`, `q4_0`, `f16`, `f32`) and `--synthetic` (`tiny`, `small`, `medium`). `avx2` is refused on a CPU without AVX2 and FMA; `auto` uses scalar code there. |

## Behaviour and limits

- **RoPE scaling:** `linear` and the Llama 3.1 `rope_freqs.weight` tensor are applied. Models that need another kind (YaRN, LongRoPE) are refused at load time.
- **JSON Schema:** `type` (one name), `properties`, `required`, `additionalProperties` (true or false), `items` and string `enum` are enforced. Annotations such as `title` and `description` are ignored; any other keyword gives a `400`. So does a schema with more than 20,000 subschemas, enum values and `required` entries, more than 256 KiB of names and enum values, or more than 64 levels.
- **Sampling:** `temperature` (0 to 2) defaults to 0, the most likely token, while OpenAI's default is 1. `top_p` (0 to 1) of 0 keeps only the most likely token. `top_k` is off by default and with 0 or -1. `repetition_penalty` (0.01 to 10, default 1) applies once to each distinct token generated so far; the prompt does not count. Other values give a `400`, and `null` means the default.
- **Quantization:** `Q4_K` (`Q4_K_S`, `Q4_K_M` files), `Q5_K`, `Q6_K`, `Q8_0`, `Q4_0`, `Q5_0`, `Q5_1`, `F16` and `F32`. `Q5_K`, `Q5_0`, `Q5_1` and `F16` have no AVX2 kernel and are slow. Other types are refused.
- **Tokenizer:** the splitter named by `tokenizer.ggml.pre` is applied. A model with an unknown one is refused; one without the key gets a warning and the `default` splitter.
- **Chat template:** `/v1/chat/completions` uses the model's own `tokenizer.chat_template`, or plain `role: text` lines without one. Roles are limited to `system`, `developer`, `user`, `assistant`, `tool` and `function`. Unknown roles, and conversations the template refuses, get a `400`. A template that does not compile, or that exceeds its budget of time, memory and output, gives a `500`. `strftime_now` is not provided.
- **Special tokens:** in `/v1/chat/completions`, special tokens written inside a message are ordinary text. `/v1/completions` takes a raw prompt and still recognises them.
- **Speculative decoding:** at temperature 0 the output is the same as without a draft model. Sampled output has the same distribution, but a fixed `seed` gives other text. The gain depends on how often proposals are accepted (`ferrite_speculative_accepted_tokens_total` in `/metrics`).
- **GPU:** with `--features wgpu-backend` (`--backend wgpu`), matrix products of `Q8_0`, `Q4_0`, `Q4_K`, `Q5_K` and `Q6_K` weights run on the GPU while attention and other types stay on the CPU. With `--features cubecl-wgpu` (`--backend cubecl-wgpu`) or `--features cubecl-cuda` (`--backend cubecl-cuda`), the device-resident CubeCL forward pass runs quantized matmul, RMSNorm, RoPE, SiLU, and paged GQA attention on the GPU. For profiling `--features cubecl-cuda` with NVIDIA Nsight Systems (`nsys`) and Nsight Compute (`ncu`), see [docs/NSIGHT_PROFILING.md](docs/NSIGHT_PROFILING.md).

## Layout

- `ferrite-gguf` — GGUF v2/v3 mmap loader/writer, SentencePiece & GPT-2 BPE tokenizer, synthetic Llama generator.
- `ferrite-kv` — paged physical block pool (`F16`/`F32`), SHA-256 prefix cache with CoW/LRU eviction, paged GQA attention.
- `ferrite-cubecl` — pure-Rust CubeCL GPU kernels (`wgpu` and `cuda` backends) and device-resident paged KV-cache executor.
- `ferrite-core` — `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`Q4_0`/`Q5_0`/`Q5_1`/`F16`/`F32` matvec kernels (scalar, AVX2+FMA, optional `wgpu-backend`, `cubecl-wgpu`, and `cubecl-cuda`), Llama/Qwen2.5/SmolLM2 forward pass.
- `ferrite-grammar` — incremental JSON / JSON Schema pushdown masker.
- `ferrite-engine` — continuous batching scheduler, sampler, speculative decoding, Prometheus metrics.
- `ferrite-server` — `ferrite-serve` (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/metrics`).
- `ferrite-bench` — benchmark suite (see [BENCHMARKS.md](BENCHMARKS.md)).

## Benchmarks

```sh
cargo run --release -p ferrite-bench
cargo run --release -p ferrite-bench --features cubecl-wgpu
cargo run --release -p ferrite-bench --features cubecl-cuda
./benchmarks/compare_llama_cpp.sh
```

Measured CPU AVX2, paged KV-cache, prefix caching, CubeCL `wgpu`/`cuda` (batched matmul `n=1`/`n=32` and whole-model prefill/decode), and `llama.cpp` (`llama-bench`) comparison harness details are in [BENCHMARKS.md](BENCHMARKS.md) and [`.github/workflows/benchmarks.yml`](.github/workflows/benchmarks.yml). See [docs/NSIGHT_PROFILING.md](docs/NSIGHT_PROFILING.md) for NVIDIA Nsight (`nsys`/`ncu`) profiling commands.

## Testing

```sh
cargo clippy --workspace --all-targets
cargo test --workspace
cargo check -p ferrite-core --features wgpu-backend
cargo test -p ferrite-cubecl --features wgpu
cargo test -p ferrite-core --features cubecl-wgpu --test cubecl
cargo test -p ferrite-cubecl --features cuda
cargo test -p ferrite-core --features cubecl-cuda --test cubecl
cargo run --release -p ferrite-bench
```

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
