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

Measured via `cargo run --release -p ferrite-bench --features cubecl-wgpu` on Windows (`x86_64`, AVX2+FMA `true`, device `cubecl-wgpu (wgpu<wgsl>)`; GPU matmul timing includes kernel launch + host readback):

#### Quantized Matmul on CubeCL `wgpu` (Decode `n=1` & Prefill `n=32`)

| Format | Shape (rows x cols) | n_tokens | Scalar (ms) | AVX2 (ms) | GPU (ms) | GPU vs AVX2 | GPU BW (GB/s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q8_0 | 1024 x 1024 | 1 | 0.660 | 0.116 | 0.423 | 0.27x | 2.65 |
| Q8_0 | 1024 x 1024 | 32 | 22.346 | 3.108 | 4.118 | 0.75x | 0.33 |
| Q4_0 | 1024 x 1024 | 1 | 0.731 | 0.193 | 0.567 | 0.34x | 1.05 |
| Q4_0 | 1024 x 1024 | 32 | 13.671 | 4.092 | 4.445 | 0.92x | 0.19 |
| Q8_0 | 2048 x 2048 | 1 | 2.902 | 0.646 | 1.210 | 0.53x | 3.70 |
| Q8_0 | 2048 x 2048 | 32 | 91.205 | 15.531 | 6.104 | 2.54x | 0.82 |
| Q4_0 | 2048 x 2048 | 1 | 1.819 | 0.661 | 0.500 | 1.32x | 4.76 |
| Q4_0 | 2048 x 2048 | 32 | 54.652 | 15.909 | 3.205 | 4.96x | 0.90 |
| Q8_0 | 2048 x 5632 | 1 | 7.080 | 1.228 | 0.922 | 1.33x | 13.32 |
| Q8_0 | 2048 x 5632 | 32 | 244.681 | 43.522 | 13.559 | 3.21x | 0.98 |
| Q4_0 | 2048 x 5632 | 1 | 4.391 | 1.219 | 0.645 | 1.89x | 10.11 |
| Q4_0 | 2048 x 5632 | 32 | 141.412 | 44.335 | 10.948 | 4.05x | 0.68 |

#### Whole-Model Prefill & Decode on CubeCL `wgpu` (Synthetic `small`, `prompt=64`, `decode=32`)

| Format | Backend | Prefill (tok/s) | Decode (tok/s) | TTFT (ms) |
| --- | --- | ---: | ---: | ---: |
| Q8_0 | CPU Auto | 3054.0 | 152.4 | 20.96 |
| Q8_0 | CubeCL wgpu | 6608.8 | 236.8 | 9.68 |
| Q4_0 | CPU Auto | 3869.8 | 168.0 | 16.54 |
| Q4_0 | CubeCL wgpu | 8406.0 | 318.4 | 7.61 |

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
