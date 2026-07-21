"""Reusable capability-evaluation orchestration for any model view.

The same function evaluates the untouched dense model and, later, any binary
candidate view (progressive / sign / reloaded export) on the *identical* frozen
corpus and the *identical* deterministic benchmark item subsets, so every number
is paired and comparable. This module is binarization-agnostic: the caller sets
the model's active representation before calling in.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from . import benchmarks as bench
from . import evaluate as lm_eval
from .data import PackedCorpus
from .paths import output_root as _output_root

DEFAULT_OUTPUT_ROOT = str(_output_root())

DEFAULT_BENCHMARKS = (
    "arc_easy",
    "arc_challenge",
    "hellaswag",
    "piqa",
    "winogrande",
    "openbookqa",
)


def evaluate_model_capability(
    model: Any,
    tokenizer: Any,
    device: Any,
    corpus: PackedCorpus,
    *,
    tag: str,
    ppl_split: str = "blind",
    ppl_batch_size: int = 4,
    benchmark_names: Sequence[str] = DEFAULT_BENCHMARKS,
    bench_limit: int | None = 200,
    bench_seed: int = 0,
    bench_batch_size: int = 16,
    out_root: str = DEFAULT_OUTPUT_ROOT,
    experiment: str = "minicpm5-1b",
) -> dict[str, Any]:
    """Evaluate one model view: frozen-corpus perplexity + benchmark subset.

    Returns a bundle dict with the perplexity result, per-benchmark results
    (full records kept so views can be paired later), a compact summary, and
    timing. All evidence JSONL/JSON is written under ``out_root/experiment``.
    """

    out_dir = Path(out_root) / experiment
    out_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    if hasattr(model, "eval"):
        model.eval()

    # 1) Frozen-corpus language-modeling perplexity/loss.
    ppl = lm_eval.evaluate_language_modeling(
        model,
        corpus.iter_batches(ppl_split, batch_size=ppl_batch_size),
        device,
        seed=bench_seed,
        sequence_length=corpus.policy.sequence_length,
    )

    # 2) Real benchmark subsets (deterministic item selection).
    bench_results: dict[str, dict[str, Any]] = {}
    summary: dict[str, Any] = {}
    for name in benchmark_names:
        spec = bench.get_benchmark(name)
        result = bench.evaluate_benchmark(
            spec,
            model,
            tokenizer,
            device,
            limit=bench_limit,
            seed=bench_seed,
            batch_size=bench_batch_size,
            out_dir=str(out_dir),
            tag=tag,
        )
        bench_results[name] = result
        summary[name] = {
            "primary_metric": result["primary_metric"],
            "acc": result["acc"],
            "acc_norm": result["acc_norm"],
            "n_items": result["n_items"],
        }

    elapsed = time.time() - started
    peak_mem_gb = (
        torch.cuda.max_memory_allocated() / 1e9
        if isinstance(device, str)
        and device.startswith("cuda")
        or getattr(device, "type", "") == "cuda"
        else 0.0
    )

    bundle = {
        "tag": tag,
        "experiment": experiment,
        "perplexity": ppl,
        "benchmarks": {
            k: {kk: vv for kk, vv in v.items() if kk != "records"} for k, v in bench_results.items()
        },
        "benchmark_summary": summary,
        "bench_limit": bench_limit,
        "bench_seed": bench_seed,
        "ppl_split": ppl_split,
        "elapsed_seconds": elapsed,
        "peak_gpu_gb": peak_mem_gb,
    }
    # Keep the full per-item records available in-process for paired_compare.
    bundle["_bench_full"] = bench_results
    return bundle


def persist_bundle(
    bundle: dict[str, Any],
    *,
    name: str,
    out_root: str = DEFAULT_OUTPUT_ROOT,
    experiment: str = "minicpm5-1b",
) -> str:
    """Write the capability bundle (minus bulky per-item records) to JSON."""

    out_dir = Path(out_root) / experiment
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.json"
    persistable = {k: v for k, v in bundle.items() if k != "_bench_full"}
    path.write_text(
        json.dumps(persistable, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )
    return str(path)


__all__ = ["DEFAULT_BENCHMARKS", "evaluate_model_capability", "persist_bundle"]
