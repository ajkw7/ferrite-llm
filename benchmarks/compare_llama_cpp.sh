#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

OUTPUT_FILE="${OUTPUT_FILE:-${SCRIPT_DIR}/comparison_summary.md}"
ENABLE_WGPU="${ENABLE_WGPU:-0}"
MODEL_Q4_0="${MODEL_Q4_0:-}"
MODEL_Q8_0="${MODEL_Q8_0:-}"
LLAMA_BENCH_BIN="${LLAMA_BENCH_BIN:-$(command -v llama-bench || true)}"
PROMPT_TOKENS="${PROMPT_TOKENS:-128}"
GEN_TOKENS="${GEN_TOKENS:-128}"
THREADS="${THREADS:-$(nproc 2>/dev/null || echo 4)}"

mkdir -p "$(dirname "${OUTPUT_FILE}")"

{
  echo "# ferrite-llm vs llama.cpp Benchmark Summary"
  echo
  echo "- Date (UTC): \`$(date -u +"%Y-%m-%dT%H:%M:%SZ")\`"
  echo "- Host: \`$(uname -srm)\`"
  echo "- Threads: \`${THREADS}\`"
  echo "- CubeCL wgpu enabled: \`${ENABLE_WGPU}\`"
  echo
  echo "## ferrite-bench (CPU Release)"
  echo
} > "${OUTPUT_FILE}"

FERRITE_BIN="${REPO_ROOT}/target/release/ferrite-bench"
if [[ -x "${FERRITE_BIN}" ]]; then
  "${FERRITE_BIN}" >> "${OUTPUT_FILE}"
else
  cargo run --release --manifest-path "${REPO_ROOT}/Cargo.toml" -p ferrite-bench >> "${OUTPUT_FILE}"
fi

if [[ "${ENABLE_WGPU}" == "1" ]]; then
  {
    echo
    echo "## ferrite-bench (CubeCL wgpu)"
    echo
  } >> "${OUTPUT_FILE}"
  if cargo run --release --manifest-path "${REPO_ROOT}/Cargo.toml" -p ferrite-bench --features cubecl-wgpu >> "${OUTPUT_FILE}" 2>&1; then
    true
  else
    echo "CubeCL wgpu run failed or unavailable on this host." >> "${OUTPUT_FILE}"
  fi
fi

{
  echo
  echo "## llama.cpp (llama-bench)"
  echo
} >> "${OUTPUT_FILE}"

run_llama_bench() {
  local label="$1"
  local model_path="$2"
  echo "### ${label}" >> "${OUTPUT_FILE}"
  echo >> "${OUTPUT_FILE}"
  echo "\`\`\`text" >> "${OUTPUT_FILE}"
  "${LLAMA_BENCH_BIN}" -m "${model_path}" -p "${PROMPT_TOKENS}" -n "${GEN_TOKENS}" -t "${THREADS}" -o md >> "${OUTPUT_FILE}" 2>&1 || true
  echo "\`\`\`" >> "${OUTPUT_FILE}"
  echo >> "${OUTPUT_FILE}"
}

if [[ -z "${LLAMA_BENCH_BIN}" || ! -x "${LLAMA_BENCH_BIN}" ]]; then
  echo "Skipped: \`llama-bench\` was not found on \`PATH\` (set \`LLAMA_BENCH_BIN\` to override)." >> "${OUTPUT_FILE}"
elif [[ -z "${MODEL_Q4_0}" && -z "${MODEL_Q8_0}" ]]; then
  echo "\`llama-bench\` found at \`${LLAMA_BENCH_BIN}\`, but no \`MODEL_Q4_0\` or \`MODEL_Q8_0\` GGUF path was provided." >> "${OUTPUT_FILE}"
  echo >> "${OUTPUT_FILE}"
  echo "To run matching Q4_0 / Q8_0 workloads:" >> "${OUTPUT_FILE}"
  echo "\`\`\`bash" >> "${OUTPUT_FILE}"
  echo "MODEL_Q4_0=/path/to/model-q4_0.gguf MODEL_Q8_0=/path/to/model-q8_0.gguf bash benchmarks/compare_llama_cpp.sh" >> "${OUTPUT_FILE}"
  echo "\`\`\`" >> "${OUTPUT_FILE}"
else
  if [[ -n "${MODEL_Q4_0}" ]]; then
    run_llama_bench "Q4_0" "${MODEL_Q4_0}"
  fi
  if [[ -n "${MODEL_Q8_0}" ]]; then
    run_llama_bench "Q8_0" "${MODEL_Q8_0}"
  fi
fi

cat "${OUTPUT_FILE}"
