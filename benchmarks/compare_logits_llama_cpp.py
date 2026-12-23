#!/usr/bin/env python3
"""Compare final-step logits between ferrite-llm (`dump_logits`) and llama.cpp.

Usage:
  python benchmarks/compare_logits_llama_cpp.py \
    --smollm2 path/to/smollm2.gguf \
    --qwen25 path/to/qwen2.5.gguf \
    --prompt "The capital of France is" \
    --backend scalar \
    --top-k 10
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def compute_metrics(a: List[float], b: List[float]) -> Dict[str, object]:
    if len(a) != len(b) or not a:
        raise ValueError(f"logit length mismatch: {len(a)} vs {len(b)}")

    max_abs = 0.0
    sum_abs = 0.0
    sum_sq = 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0

    for va, vb in zip(a, b):
        diff = abs(va - vb)
        if diff > max_abs:
            max_abs = diff
        d = va - vb
        sum_abs += diff
        sum_sq += d * d
        dot += va * vb
        norm_a += va * va
        norm_b += vb * vb

    n = float(len(a))
    denom = max(math.sqrt(norm_a) * math.sqrt(norm_b), 1e-12)
    top5_a = [i for i, _ in sorted(enumerate(a), key=lambda x: x[1], reverse=True)[:5]]
    top5_b = [i for i, _ in sorted(enumerate(b), key=lambda x: x[1], reverse=True)[:5]]
    overlap = len(set(top5_a).intersection(top5_b))

    return {
        "vocab_size": len(a),
        "max_abs_diff": max_abs,
        "mean_abs_diff": sum_abs / n,
        "rmse": math.sqrt(sum_sq / n),
        "cosine_similarity": dot / denom,
        "top1_match": top5_a[0] == top5_b[0],
        "top1_a": top5_a[0],
        "top1_b": top5_b[0],
        "top5_agreement": overlap / 5.0,
        "top5_a": top5_a,
        "top5_b": top5_b,
    }


def find_llama_cpp_bin(explicit: Optional[str]) -> Optional[str]:
    if explicit:
        return explicit if Path(explicit).is_file() else None
    for candidate in ("llama-logits", "llama-completion", "llama-cli"):
        found = shutil.which(candidate)
        if found:
            return found
    return None


def run_ferrite_dump(
    repo_root: Path,
    model_path: Path,
    prompt: Optional[str],
    tokens: Optional[str],
    backend: str,
    top_k: int,
    threads: int,
    decode_steps: int,
    out_path: Path,
) -> Dict[str, object]:
    cmd = [
        "cargo",
        "run",
        "--release",
        "--manifest-path",
        str(repo_root / "Cargo.toml"),
        "-p",
        "ferrite-core",
        "--example",
        "dump_logits",
    ]
    if backend == "wgpu":
        cmd += ["--features", "wgpu-backend"]
    elif backend == "cubecl-wgpu":
        cmd += ["--features", "cubecl-wgpu"]
    elif backend == "cubecl-cuda":
        cmd += ["--features", "cubecl-cuda"]
    cmd += [
        "--",
        "--model",
        str(model_path),
        "--backend",
        backend,
        "--top-k",
        str(top_k),
        "--threads",
        str(threads),
        "--decode-steps",
        str(decode_steps),
        "--out",
        str(out_path),
    ]
    if prompt is not None:
        cmd += ["--prompt", prompt]
    elif tokens is not None:
        cmd += ["--tokens", tokens]

    res = subprocess.run(cmd, text=True, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f"ferrite dump_logits failed:\n{res.stderr}")
    return json.loads(out_path.read_text(encoding="utf-8"))


def parse_llama_cpp_logits(stdout: str) -> Optional[List[float]]:
    """Parse raw JSON or whitespace-separated floats emitted by a logits binary."""
    text = stdout.strip()
    if not text:
        return None
    if text.startswith("{"):
        data = json.loads(text)
        if isinstance(data.get("logits"), list):
            return [float(x) for x in data["logits"]]
    if text.startswith("["):
        data = json.loads(text)
        if isinstance(data, list) and data and isinstance(data[0], (int, float)):
            return [float(x) for x in data]
    vals: List[float] = []
    for tok in text.split():
        try:
            vals.append(float(tok))
        except ValueError:
            return None
    return vals if vals else None


def run_llama_cpp(
    llama_bin: str,
    model_path: Path,
    prompt: Optional[str],
    threads: int,
) -> Tuple[Optional[List[float]], str]:
    name = Path(llama_bin).name.lower()
    if "logits" in name:
        cmd = [llama_bin, "-m", str(model_path), "-t", str(threads)]
        if prompt is not None:
            cmd += ["-p", prompt]
        res = subprocess.run(cmd, text=True, capture_output=True)
        if res.returncode == 0:
            parsed = parse_llama_cpp_logits(res.stdout)
            if parsed is not None:
                return parsed, "ok"
        return None, f"llama-logits exited with {res.returncode}: {res.stderr.strip()[:240]}"
    return (
        None,
        f"'{name}' does not emit raw float logits directly. "
        "Supply --ref-logits <json> or a llama-logits binary.",
    )


def compare_one(
    label: str,
    model_path: Path,
    args: argparse.Namespace,
    repo_root: Path,
    llama_bin: Optional[str],
    ref_logits_path: Optional[Path],
    work_dir: Path,
) -> Dict[str, object]:
    if not model_path.is_file():
        return {"model": label, "status": "skipped", "reason": f"missing GGUF: {model_path}"}

    ferrite_out = work_dir / f"{label}_ferrite.json"
    ferrite_data = run_ferrite_dump(
        repo_root=repo_root,
        model_path=model_path,
        prompt=args.prompt,
        tokens=args.tokens,
        backend=args.backend,
        top_k=args.top_k,
        threads=args.threads,
        decode_steps=args.decode_steps,
        out_path=ferrite_out,
    )
    ferrite_logits = [float(x) for x in ferrite_data["logits"]]
    result: Dict[str, object] = {
        "model": label,
        "path": str(model_path),
        "backend": args.backend,
        "prompt_tokens": ferrite_data.get("prompt_tokens"),
        "ferrite_top_k": ferrite_data.get("top_k"),
    }

    if ref_logits_path is not None:
        if not ref_logits_path.is_file():
            result["status"] = "missing_ref_logits"
            result["reason"] = f"reference logits file not found: {ref_logits_path}"
            return result
        ref_data = json.loads(ref_logits_path.read_text(encoding="utf-8"))
        ref_logits = [float(x) for x in ref_data["logits"]]
        result["status"] = "compared"
        result["reference"] = str(ref_logits_path)
        result["metrics"] = compute_metrics(ferrite_logits, ref_logits)
        return result

    if llama_bin is None:
        result["status"] = "ferrite_only"
        result["reason"] = (
            "llama.cpp binary not found on PATH (pass --llama-cpp-bin or --ref-logits)."
        )
        return result

    llama_logits, note = run_llama_cpp(llama_bin, model_path, args.prompt, args.threads)
    if llama_logits is None:
        result["status"] = "ferrite_only"
        result["reason"] = note
        return result

    result["status"] = "compared"
    result["reference"] = llama_bin
    result["metrics"] = compute_metrics(ferrite_logits, llama_logits)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare ferrite-llm vs llama.cpp logits.")
    parser.add_argument("--smollm2", type=Path, help="Path to SmolLM2 GGUF model.")
    parser.add_argument("--qwen25", type=Path, help="Path to Qwen2.5 GGUF model.")
    parser.add_argument("--smollm2-ref-logits", type=Path, help="Optional reference JSON for SmolLM2.")
    parser.add_argument("--qwen25-ref-logits", type=Path, help="Optional reference JSON for Qwen2.5.")
    parser.add_argument("--prompt", default="The capital of France is", help="Prompt text.")
    parser.add_argument("--tokens", default=None, help="Explicit comma-separated token IDs.")
    parser.add_argument("--backend", default="scalar", help="Backend: auto|scalar|avx2|wgpu|cubecl-wgpu|cubecl-cuda")
    parser.add_argument("--top-k", type=int, default=10, help="Top-k logits to record.")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads for matvec.")
    parser.add_argument("--decode-steps", type=int, default=0, help="Greedy decode steps after prefill.")
    parser.add_argument("--llama-cpp-bin", default=None, help="Path to llama.cpp binary.")
    parser.add_argument("--out", type=Path, default=None, help="Optional output JSON summary path.")
    args = parser.parse_args()

    if args.tokens is not None:
        args.prompt = None

    if args.smollm2 is None and args.qwen25 is None:
        print(
            "No GGUF models provided. Usage:\n"
            "  python benchmarks/compare_logits_llama_cpp.py "
            "--smollm2 C:\\path\\to\\smollm2.gguf --qwen25 C:\\path\\to\\qwen2.5.gguf\n"
            "Optionally pass --llama-cpp-bin <path> or --smollm2-ref-logits / --qwen25-ref-logits.",
            file=sys.stderr,
        )
        return 0

    repo_root = Path(__file__).resolve().parent.parent
    llama_bin = find_llama_cpp_bin(args.llama_cpp_bin)
    if llama_bin is None:
        print(
            "Note: llama.cpp binary not found on PATH; will run ferrite-llm dump_logits only "
            "unless --ref-logits is provided.",
            file=sys.stderr,
        )

    results: List[Dict[str, object]] = []
    with tempfile.TemporaryDirectory(prefix="ferrite_logits_") as tmp:
        work_dir = Path(tmp)
        if args.smollm2 is not None:
            results.append(
                compare_one(
                    "smollm2",
                    args.smollm2,
                    args,
                    repo_root,
                    llama_bin,
                    args.smollm2_ref_logits,
                    work_dir,
                )
            )
        if args.qwen25 is not None:
            results.append(
                compare_one(
                    "qwen25",
                    args.qwen25,
                    args,
                    repo_root,
                    llama_bin,
                    args.qwen25_ref_logits,
                    work_dir,
                )
            )

    summary = {"results": results}
    text = json.dumps(summary, indent=2)
    if args.out is not None:
        args.out.write_text(text, encoding="utf-8")
        print(f"Wrote logit comparison summary to {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
