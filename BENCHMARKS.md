# `ferrite-llm` Benchmarks

All numbers below were measured directly by running:

```sh
cargo run --offline --release -p ferrite-bench
```

Environment: Windows (`x86_64`), release profile (`--release`), AVX2+FMA available: `true`.

## 1. Quantized Matmul Microbenchmark (Scalar vs AVX2+FMA)

| Format | Shape (rows x cols) | Scalar (ms) | AVX2 (ms) | Speedup | Bandwidth (GB/s) |
| --- | --- | ---: | ---: | ---: | ---: |
| Q8_0 | 1024 x 1024 | 0.767 | 0.118 | 6.52x | 9.53 |
| Q4_0 | 1024 x 1024 | 0.431 | 0.135 | 3.20x | 4.44 |
| Q8_0 | 2048 x 2048 | 2.779 | 0.497 | 5.59x | 9.00 |
| Q4_0 | 2048 x 2048 | 1.757 | 0.391 | 4.49x | 6.07 |
| Q8_0 | 2048 x 5632 | 8.435 | 1.639 | 5.15x | 7.49 |
| Q4_0 | 2048 x 5632 | 5.316 | 1.007 | 5.28x | 6.48 |

## 2. Continuous Batching + Chunked Prefill vs Sequential Baseline

| Mode | Concurrency | Total (ms) | Throughput (tok/s) | TTFT p50 (ms) | TTFT p99 (ms) | E2E p99 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential (max_seqs=1) | 4 | 520.7 | 92.2 | 422.6 | 491.5 | 520.6 |
| Continuous + Chunked | 4 | 555.5 | 86.4 | 443.4 | 480.5 | 555.5 |
| Sequential (max_seqs=1) | 8 | 1079.9 | 103.7 | 686.9 | 1046.6 | 1079.8 |
| Continuous + Chunked | 8 | 1139.8 | 98.3 | 709.8 | 1002.1 | 1139.8 |
| Sequential (max_seqs=1) | 16 | 2305.0 | 104.1 | 1350.0 | 2274.8 | 2304.9 |
| Continuous + Chunked | 16 | 2224.7 | 107.9 | 1233.5 | 2040.0 | 2224.7 |

## 3. Paged KV-Cache vs Static Contiguous KV Allocation

32 concurrent variable-length sequences (lengths 16..512, `max_seq_len = 512`, `block_size = 16`, F16):

| Allocator | Allocated Slots | Used Tokens | Utilization | Internal Frag. | Allocated Bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Static Contiguous | 16384 | 3816 | 23.3% | 76.7% | 196608 KB |
| Paged KV-Cache | 3984 | 3816 | 95.8% | 4.2% | 47808 KB |

- Under a `47808 KB` KV memory budget, static contiguous allocation supports **7** worst-case sequences while paged allocation holds all **32** active sequences simultaneously.

## 4. Automatic Prefix Caching (APC)

16 requests sharing a 128-token system prompt + 16-token unique query:

| Prefix Cache | Total (ms) | Mean TTFT (ms) | Prefill Tokens Computed | Cached Tokens Skipped | Cache Hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| OFF | 6475.1 | 398.19 | 2304 | 0 | 0 |
| ON | 979.6 | 55.11 | 384 | 1920 | 120 |

## 5. Constrained JSON Decoding & Speculative Decoding

- **JSON Schema Grammar Masking Overhead** (cached state): `0.18 µs/token`
- **Speculative Decoding** (identical draft/target, `K=4`, 24 tokens): acceptance `100.0%` (`20/20`), `4.80` tokens/target-step

## Key Takeaways

- **AVX2+FMA SIMD**: `Q8_0` and `Q4_0` matvec kernels are **3.20x–6.52x faster** than the safe scalar reference, reaching `9.53 GB/s` on single-threaded `Q8_0` `1024 x 1024`.
- **Paged KV-Cache**: Cuts internal fragmentation from **76.7% to 4.2%** (`4.11x` less memory allocated, `95.8%` utilization vs `23.3%`), holding **32** concurrent sequences in a budget that only fits **7** static contiguous sequences.
- **Automatic Prefix Caching**: On a shared 128-token system prompt workload across 16 requests, skips **1,920 / 2,304** prefill tokens (`83.3%`), cutting total wall time by **6.61x** and mean TTFT by **7.23x** (`398.19 ms -> 55.11 ms`).
- **Continuous Batching & Chunked Prefill**: Reduces p99 TTFT at every concurrency level (`4`, `8`, `16`) and improves both p50 TTFT (`1350.0 -> 1233.5 ms`) and throughput (`104.1 -> 107.9 tok/s`) at concurrency `16`.
- **Grammar Masking & Speculative Decoding**: Cached JSON Schema FSM masking adds only `0.18 µs/token`; Leviathan/Chen speculative decoding achieves `100.0%` acceptance (`4.80` tokens/target-step at `K=4`) when draft matches target.

## 6. Head-to-Head Run (Updated Local CPU Release + CubeCL & `llama.cpp` Harness)

Measured directly on Windows (`x86_64`, AVX2+FMA `true`, `--release`):

| Format | Shape (rows x cols) | Scalar (ms) | AVX2 (ms) | Speedup | Bandwidth (GB/s) |
| --- | --- | ---: | ---: | ---: | ---: |
| Q8_0 | 1024 x 1024 | 0.597 | 0.087 | 6.86x | 12.89 |
| Q4_0 | 1024 x 1024 | 0.330 | 0.084 | 3.92x | 7.10 |
| Q8_0 | 2048 x 2048 | 3.012 | 0.386 | 7.81x | 11.59 |
| Q4_0 | 2048 x 2048 | 1.491 | 0.390 | 3.83x | 6.10 |
| Q8_0 | 2048 x 5632 | 6.828 | 1.652 | 4.13x | 7.44 |
| Q4_0 | 2048 x 5632 | 4.113 | 1.064 | 3.86x | 6.12 |

- **Continuous Batching + Chunked Prefill (conc=16)**: `141.1 tok/s`, TTFT p50 `889.1 ms` vs `986.8 ms` sequential (`136.4 tok/s`).
- **Automatic Prefix Caching (16 reqs, 128-tok shared prefix)**: `792.2 ms` vs `3,662.0 ms` (**4.62x** wall time, **5.15x** mean TTFT: `224.10 ms -> 43.55 ms`).
- **JSON Schema Grammar Masking Overhead**: `0.19 µs/token` (cached state).

### CubeCL GPU (`wgpu` & `cuda`) & `llama.cpp` Comparison Harness

Measured via `cargo run --release -p ferrite-bench --features cubecl-wgpu` on Windows (`x86_64`, AVX2+FMA `true`, device `cubecl-wgpu (Intel(R) Arc(TM) 140V GPU (16GB), IntegratedGpu, Vulkan)`; GPU matmul timing includes kernel launch + host readback):

#### Quantized Matmul on CubeCL `wgpu` (Decode `n=1` & Prefill `n=32`)

| Format | Shape (rows x cols) | n_tokens | Scalar (ms) | AVX2 (ms) | GPU (ms) | GPU vs AVX2 | GPU BW (GB/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q8_0 | 1024 x 1024 | 1 | 0.644 | 0.142 | 0.385 | 0.37x | 2.92 |
| Q8_0 | 1024 x 1024 | 32 | 22.118 | 2.755 | 3.822 | 0.72x | 0.36 |
| Q4_0 | 1024 x 1024 | 1 | 0.346 | 0.088 | 0.504 | 0.17x | 1.19 |
| Q4_0 | 1024 x 1024 | 32 | 12.169 | 2.927 | 3.647 | 0.80x | 0.23 |
| Q8_0 | 2048 x 2048 | 1 | 2.436 | 0.332 | 0.833 | 0.40x | 5.37 |
| Q8_0 | 2048 x 2048 | 32 | 80.056 | 11.609 | 8.372 | 1.39x | 0.59 |
| Q4_0 | 2048 x 2048 | 1 | 1.571 | 0.472 | 0.262 | 1.80x | 9.08 |
| Q4_0 | 2048 x 2048 | 32 | 44.961 | 11.748 | 5.091 | 2.31x | 0.57 |
| Q8_0 | 2048 x 5632 | 1 | 6.880 | 1.022 | 1.140 | 0.90x | 10.78 |
| Q8_0 | 2048 x 5632 | 32 | 236.331 | 38.207 | 8.353 | 4.57x | 1.58 |
| Q4_0 | 2048 x 5632 | 1 | 3.888 | 1.022 | 0.677 | 1.51x | 9.63 |
| Q4_0 | 2048 x 5632 | 32 | 129.984 | 35.165 | 13.790 | 2.55x | 0.54 |
| Q5_0 | 2048 x 5632 | 1 | 13.848 | 13.774 | 1.277 | 10.79x | 6.23 |
| Q5_0 | 2048 x 5632 | 32 | 433.165 | 451.055 | 10.176 | 44.33x | 0.88 |
| Q5_1 | 2048 x 5632 | 1 | 13.984 | 13.539 | 0.615 | 22.01x | 14.11 |
| Q5_1 | 2048 x 5632 | 32 | 443.006 | 474.505 | 10.329 | 45.94x | 0.93 |
| Q4_K | 2048 x 5632 | 1 | 8.889 | 1.019 | 1.031 | 0.99x | 6.32 |
| Q4_K | 2048 x 5632 | 32 | 291.038 | 30.931 | 25.324 | 1.22x | 0.30 |
| Q5_K | 2048 x 5632 | 1 | 8.198 | 8.328 | 1.869 | 4.46x | 4.26 |
| Q5_K | 2048 x 5632 | 32 | 262.825 | 270.839 | 8.597 | 31.50x | 1.04 |
| Q6_K | 2048 x 5632 | 1 | 23.905 | 1.058 | 0.823 | 1.29x | 11.54 |
| Q6_K | 2048 x 5632 | 32 | 781.188 | 35.399 | 10.630 | 3.33x | 0.98 |

#### Whole-Model Prefill & Decode on CubeCL `wgpu` (Synthetic `small`, `prompt=64`, `decode=32`)

| Format | Backend | Prefill (tok/s) | Decode (tok/s) | TTFT (ms) |
| --- | --- | ---: | ---: | ---: |
| Q8_0 | CPU Auto | 4662.9 | 196.2 | 13.73 |
| Q8_0 | CubeCL wgpu | 2527.5 | 300.8 | 25.32 |
| Q4_0 | CPU Auto | 4189.2 | 170.3 | 15.28 |
| Q4_0 | CubeCL wgpu | 6852.8 | 320.7 | 9.34 |
| Q4_K_M | CPU Auto | 1819.5 | 196.5 | 35.17 |
| Q4_K_M | CubeCL wgpu | 7989.7 | 340.6 | 8.01 |

#### Pre-Removal Comparison: Removed `wgpu-backend` vs CubeCL `wgpu` (`Q4_K_M` Synthetic `medium`)

Measured on `Intel(R) Arc(TM) 140V GPU (16GB)` (Vulkan, release; 6 layers, `hidden=512`, `intermediate=1024`, mixing `Q4K`/`Q6K`/`Q5_0`; `prompt=32`, `decode=16`) before removing `wgpu-backend` in `MU 2653`:

| Metric | Removed `wgpu-backend` (`37/43` on GPU) | CubeCL `wgpu` (`43/43` on GPU) | Speedup |
| --- | ---: | ---: | ---: |
| Load time | `2966.45 ms` | `599.88 ms` | 4.94x |
| Prefill (32 tokens) | `110.80 ms` (`288.8 tok/s`) | `37.33 ms` (`857.2 tok/s`) | 2.97x |
| Decode (16 tokens) | `7543.15 ms` (`2.1 tok/s`) | `117.43 ms` (`136.3 tok/s`) | 64.24x |

Logit agreement across all 206 output logits: `max_abs_diff = 1.535e-5` (`max_mag = 5.1899`).

- **CubeCL `wgpu` / `cuda` benchmarks**: `ferrite-bench` supports both `--features cubecl-wgpu` and `--features cubecl-cuda` (automatically skipping with a clear message if no usable GPU/CUDA adapter is available):
  ```sh
  cargo run --release -p ferrite-bench --features cubecl-wgpu
  cargo run --release -p ferrite-bench --features cubecl-cuda
  ```
- **NVIDIA Nsight profiling (`cubecl-cuda`)**: See [docs/NSIGHT_PROFILING.md](docs/NSIGHT_PROFILING.md) for `nsys` timeline and `ncu` kernel bandwidth/occupancy profiling workflows.
- **CubeCL parity tests**:
  ```sh
  cargo test -p ferrite-cubecl --features wgpu
  cargo test -p ferrite-core --features cubecl-wgpu --test cubecl
  cargo test -p ferrite-cubecl --features cuda
  cargo test -p ferrite-core --features cubecl-cuda --test cubecl
  ```
- **`llama.cpp` (`llama-bench`)**: `llama-bench` was not installed on this local Windows machine. Run the reproducible comparison scripts or the GitHub Actions workflow [`.github/workflows/benchmarks.yml`](.github/workflows/benchmarks.yml) (`workflow_dispatch`):
  ```sh
  ./benchmarks/compare_llama_cpp.sh
  ```
  ```powershell
  powershell -ExecutionPolicy Bypass -File benchmarks/compare_llama_cpp.ps1
  ```
