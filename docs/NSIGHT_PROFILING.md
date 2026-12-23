# NVIDIA Nsight Profiling Guide (`cubecl-cuda`)

This guide covers profiling `ferrite-llm`'s CubeCL CUDA backend with **NVIDIA Nsight Systems** (`nsys`) and **NVIDIA Nsight Compute** (`ncu`).

## Prerequisites

- Linux or Windows host with an NVIDIA GPU and compatible CUDA Toolkit installed (`nvcc`, `libcuda`).
- `nsys` (Nsight Systems) and `ncu` (Nsight Compute) on `PATH`.
- Build with `--release` so Rust host overhead and CubeCL launch paths match production.

## 1. Build with `cubecl-cuda`

```sh
cargo build --release -p ferrite-bench --features cubecl-cuda
cargo build --release --bin ferrite-serve --features cubecl-cuda
```

Optional sanity check that CUDA tests compile and run against device 0:

```sh
cargo test -p ferrite-cubecl --features cuda --release
cargo test -p ferrite-core --features cubecl-cuda --test cubecl --release
```

## 2. System Timeline Profiling with Nsight Systems (`nsys`)

Use `nsys` first to capture the end-to-end CPU/CUDA timeline, kernel launch gaps, API calls, and host-device synchronization overhead.

### Profiling `ferrite-bench`

```sh
nsys profile \
  --trace=cuda,osrt \
  --sample=cpu \
  --output=ferrite_bench_cuda \
  --force-overwrite=true \
  ./target/release/ferrite-bench
```

Summarize CUDA API time, GPU kernel durations, and memory copies:

```sh
nsys stats --report cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum \
  ferrite_bench_cuda.nsys-rep
```

### Profiling `ferrite-serve`

Start `ferrite-serve` under `nsys` with a short delay or bounded duration, send a few representative prompts, and shut down cleanly (`Ctrl+C` or `SIGINT`):

```sh
nsys profile \
  --trace=cuda,osrt \
  --duration=30 \
  --output=ferrite_serve_cuda \
  --force-overwrite=true \
  ./target/release/ferrite-serve \
    --model path/to/model.gguf \
    --backend cubecl-cuda \
    --port 8080
```

In another terminal, trigger both prefill-heavy and decode-heavy requests against `http://127.0.0.1:8080/v1/completions`.

Open the resulting `.nsys-rep` file in Nsight Systems GUI to inspect:
- Gaps between consecutive CUDA kernels during autoregressive decode (`n_tokens = 1`).
- Time spent in `cuMemcpyDtoH` / stream synchronization after each layer or step.
- Overlap between HTTP/scheduler work and GPU execution.

## 3. Kernel-Level Profiling with Nsight Compute (`ncu`)

Once `nsys` identifies the hottest kernels (typically quantized matmul and paged GQA attention), inspect hardware efficiency with `ncu`.

### Quantized Matmul Bandwidth & Occupancy

```sh
ncu \
  --set full \
  --kernel-name-base demangled \
  --kernel-name "regex:.*matmul.*" \
  --launch-skip 10 \
  --launch-count 20 \
  --export ferrite_matmul \
  --force-overwrite \
  ./target/release/ferrite-bench
```

Key metrics to inspect:
- **`gpu__time_duration.sum`**: actual device execution time excluding host launch overhead.
- **`dram__throughput.avg.pct_of_peak_sustained_elapsed`**: for decode (`n_tokens = 1`), quantized matmul is strongly memory-bandwidth bound; look for high DRAM % of peak.
- **`sm__warps_active.avg.pct_of_peak_sustained_active`**: achieved occupancy.
- **L2 hit rate** (`lts__t_sector_hit_rate.pct`): important for batched prefill (`n_tokens = 32`) where quantized weights are reused across tokens.
- **Register usage per thread** and **shared memory per block**: check whether register pressure caps occupancy.

### Paged GQA Attention Kernel Efficiency

```sh
ncu \
  --set full \
  --kernel-name-base demangled \
  --kernel-name "regex:.*paged.*|.*attn.*" \
  --launch-skip 5 \
  --launch-count 20 \
  --export ferrite_attn \
  --force-overwrite \
  ./target/release/ferrite-bench
```

Key metrics to inspect:
- **Global memory coalescing / sector efficiency**: verify block-table-indexed KV reads across `head_dim` are coalesced within each warp.
- **Warp divergence**: check online-softmax and causal mask branches across uneven sequence lengths.
- **SM throughput vs DRAM throughput**: short contexts are often latency/launch bound; longer contexts shift toward DRAM bandwidth bound.

For quick CLI summaries without generating a full report:

```sh
ncu --metrics \
  gpu__time_duration.sum,\
  dram__throughput.avg.pct_of_peak_sustained_elapsed,\
  sm__warps_active.avg.pct_of_peak_sustained_active,\
  launch__registers_per_thread \
  ./target/release/ferrite-bench
```

## 4. Common Bottlenecks to Look For

| Symptom | Where It Shows Up | Likely Cause & Next Step |
| --- | --- | --- |
| Large idle gaps between decode kernels | `nsys` timeline | Host-side kernel launch overhead or synchronous readback (`read_all`) inside a token step. |
| High `cuda_api_sum` in `cuMemcpyDtoH` / `cuStreamSynchronize` | `nsys stats` | Unnecessary device-to-host syncs; keep activations and KV cache device-resident until final logits readback. |
| Low DRAM % of peak on `n_tokens = 1` matmul | `ncu` Speed of Light | Uncoalesced weight loads, under-utilized warps, or too few blocks launching for the GPU SM count. |
| Low achieved occupancy + high register count | `ncu` Occupancy / Details | Register spilling in unrolled dequantization loops; tune tile size, cube dimension, or accumulator layout. |
| Prefill (`n_tokens = 32`) scales poorly vs decode (`n_tokens = 1`) | `ferrite-bench` section `1b` | Weights re-read per token instead of reused in shared memory / registers across the token batch. |
| High tail latency in paged attention at long context | `ncu` Memory Workload | Scattered KV block reads across `block_size` boundaries or low parallelism over sequence chunks. |
