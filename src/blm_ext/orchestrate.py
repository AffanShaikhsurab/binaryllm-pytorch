"""End-to-end Stage 1 + Stage 2 orchestration WITH capability evaluation.

This is the research loop the project actually cares about: convert the dense
MiniCPM5-1B into the BinaryLLM representation, then measure -- at every stage --
what happens to real capability (frozen-corpus perplexity + real multiple-choice
benchmarks), always paired against the sealed dense baseline.

Design principles
-----------------
* **Measure before you claim.** We evaluate the untrained sign view first (the
  "why we must train" degradation), then after Stage 1, at every Stage-2 phase
  boundary, and on the final sign view. Perplexity is the cheap per-phase signal;
  the full benchmark suite is run at the expensive checkpoints (start/end).
* **Everything is evidence.** Each stage's numbers, the config hash, the data
  manifest hash, seeds, timing and GPU memory are persisted to JSON under the
  experiment output dir. Nothing is hidden; failures are recorded, not smoothed.
* **Retention is dense-relative.** For higher-is-better benchmark metrics we
  report ``binary / dense``; for perplexity/loss we report a dense-relative
  degradation ratio and never call it "accuracy".

Nothing here is a paper-reproduction claim. It produces development evidence on
a bounded budget so we can do first-principles analysis and iterate.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from binary_llm.adapters.contracts import ActiveRepresentation

from . import benchmarks as bench
from . import evaluate as lm_eval
from . import train as trainmod
from .data import PackedCorpus
from .paths import output_root as _output_root

DEFAULT_OUTPUT_ROOT = str(_output_root())


# --------------------------------------------------------------------------- #
# Training-batch factory over the sealed corpus train split
# --------------------------------------------------------------------------- #


def make_train_batch_factory(
    corpus: PackedCorpus,
    *,
    seq_len: int,
    microbatch: int,
    max_chunks: int,
    split: str = "train",
) -> Callable[[], Iterator[dict[str, torch.Tensor]]]:
    """Return a deterministic factory yielding fixed micro-batches.

    The sealed corpus is packed at its own sequence length (e.g. 1024). To bound
    training memory we optionally slice each packed chunk to ``seq_len`` and use
    only the first ``max_chunks`` chunks (a fixed, deterministic pool). Each call
    to the factory replays the identical pool in the identical order, so the
    training stream is fully reproducible.
    """

    chunks = corpus.chunks(split)[:max_chunks]
    sliced = [c[:seq_len] for c in chunks]
    if not sliced:
        raise ValueError("training pool is empty; check corpus/split/max_chunks")

    def factory() -> Iterator[dict[str, torch.Tensor]]:
        for start in range(0, len(sliced), microbatch):
            window = sliced[start : start + microbatch]
            if not window:
                continue
            ids = torch.tensor(window, dtype=torch.long)
            yield {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    return factory


# --------------------------------------------------------------------------- #
# Capability probes
# --------------------------------------------------------------------------- #


def perplexity_probe(
    model: nn.Module,
    corpus: PackedCorpus,
    device: Any,
    *,
    split: str,
    batch_size: int,
    max_chunks: int | None,
) -> dict[str, Any]:
    """Frozen-corpus perplexity over (optionally) a capped number of chunks."""

    all_chunks = corpus.chunks(split)
    chunks = all_chunks if max_chunks is None else all_chunks[:max_chunks]

    def batches() -> Iterator[dict[str, torch.Tensor]]:
        for start in range(0, len(chunks), batch_size):
            window = chunks[start : start + batch_size]
            ids = torch.tensor(window, dtype=torch.long)
            yield {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    return lm_eval.evaluate_language_modeling(
        model, batches(), device, sequence_length=corpus.policy.sequence_length
    )


def benchmark_probe(
    model: nn.Module,
    tokenizer: Any,
    device: Any,
    *,
    names: Sequence[str],
    limit: int,
    seed: int,
    batch_size: int,
    out_dir: str,
    tag: str,
) -> dict[str, dict[str, Any]]:
    """Run a set of MC benchmarks; return full results keyed by name."""

    results: dict[str, dict[str, Any]] = {}
    for name in names:
        spec = bench.get_benchmark(name)
        results[name] = bench.evaluate_benchmark(
            spec,
            model,
            tokenizer,
            device,
            limit=limit,
            seed=seed,
            batch_size=batch_size,
            out_dir=out_dir,
            tag=tag,
        )
    return results


# --------------------------------------------------------------------------- #
# Orchestration config + result
# --------------------------------------------------------------------------- #


@dataclass
class OrchestrationConfig:
    experiment: str = "minicpm5-1b"
    out_root: str = DEFAULT_OUTPUT_ROOT
    # training-batch shaping
    train_seq_len: int = 512
    train_microbatch: int = 1
    train_max_chunks: int = 64
    # per-phase perplexity probe
    ppl_probe_split: str = "dev"
    ppl_probe_batch_size: int = 2
    ppl_probe_max_chunks: int = 24
    # final perplexity (fuller)
    final_ppl_split: str = "blind"
    final_ppl_batch_size: int = 4
    final_ppl_max_chunks: int | None = None
    # benchmark probes
    quick_bench_names: tuple[str, ...] = ("arc_easy", "hellaswag")
    quick_bench_limit: int = 100
    # per-phase-boundary benchmark trajectory (cheap probe; empty tuple disables)
    phase_bench_names: tuple[str, ...] = ("arc_easy",)
    phase_bench_limit: int = 100
    full_bench_names: tuple[str, ...] = (
        "arc_easy",
        "arc_challenge",
        "hellaswag",
        "piqa",
        "winogrande",
        "openbookqa",
    )
    full_bench_limit: int = 200
    bench_seed: int = 0
    bench_batch_size: int = 16


@dataclass
class StageCapability:
    stage: str
    perplexity: dict[str, Any] = field(default_factory=dict)
    benchmarks: dict[str, Any] = field(default_factory=dict)


def _bench_summary(results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {
        name: {
            "primary_metric": r["primary_metric"],
            "acc": r["acc"],
            "acc_norm": r["acc_norm"],
            "primary_value": r["acc"] if r["primary_metric"] == "acc" else r["acc_norm"],
            "n_items": r["n_items"],
        }
        for name, r in results.items()
    }


def load_dense_baseline(cfg: OrchestrationConfig) -> dict[str, Any] | None:
    path = Path(cfg.out_root) / cfg.experiment / "dense-baseline.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def compute_retention(
    dense_baseline: dict[str, Any] | None,
    final_bench_summary: dict[str, Any],
    final_ppl: dict[str, Any],
) -> dict[str, Any]:
    """Retention = binary_primary / dense_primary per benchmark; ppl degradation."""

    out: dict[str, Any] = {"benchmarks": {}, "perplexity": {}}
    if dense_baseline is not None:
        dense_bench = dense_baseline.get("benchmark_summary", {})
        for name, s in final_bench_summary.items():
            d = dense_bench.get(name)
            if not d:
                continue
            metric = s["primary_metric"]
            dense_primary = d["acc"] if metric == "acc" else d["acc_norm"]
            binary_primary = s["primary_value"]
            out["benchmarks"][name] = {
                "primary_metric": metric,
                "dense": dense_primary,
                "binary": binary_primary,
                "retention": (binary_primary / dense_primary) if dense_primary else float("nan"),
                "target_0p90": 0.90 * dense_primary,
                "passes_0p90": binary_primary >= 0.90 * dense_primary if dense_primary else False,
            }
        dense_ppl = dense_baseline.get("perplexity", {})
        if dense_ppl:
            out["perplexity"] = lm_eval.paired_lm_compare(dense_ppl, final_ppl)
    return out


def run_end_to_end(
    model: nn.Module,
    adapter: Any,
    tokenizer: Any,
    corpus: PackedCorpus,
    device: Any,
    train_cfg: trainmod.TrainConfig,
    orch: OrchestrationConfig,
    *,
    checkpoint_dir: Path | None = None,
) -> dict[str, Any]:
    """Convert, evaluate untrained, train Stage1+Stage2, evaluate at each stage."""

    out_dir = Path(orch.out_root) / orch.experiment
    out_dir.mkdir(parents=True, exist_ok=True)
    stages: list[StageCapability] = []
    started = time.time()

    # ---- 0) convert dense -> binary body -------------------------------- #
    trainmod.convert_model(model, adapter, train_cfg)

    # ---- 1) UNTRAINED sign view: the "why train" degradation ------------ #
    adapter.set_active_representation(model, ActiveRepresentation.SIGN)
    untrained = StageCapability(stage="untrained_sign")
    untrained.perplexity = perplexity_probe(
        model,
        corpus,
        device,
        split=orch.ppl_probe_split,
        batch_size=orch.ppl_probe_batch_size,
        max_chunks=orch.ppl_probe_max_chunks,
    )
    untrained.benchmarks = _bench_summary(
        benchmark_probe(
            model,
            tokenizer,
            device,
            names=orch.quick_bench_names,
            limit=orch.quick_bench_limit,
            seed=orch.bench_seed,
            batch_size=orch.bench_batch_size,
            out_dir=str(out_dir),
            tag="untrained_sign",
        )
    )
    stages.append(untrained)

    # ---- 2) training with per-phase perplexity + benchmark trajectory --- #
    train_factory = make_train_batch_factory(
        corpus,
        seq_len=orch.train_seq_len,
        microbatch=orch.train_microbatch,
        max_chunks=orch.train_max_chunks,
    )

    phase_trajectory: list[dict[str, Any]] = []

    def _current_t(m: nn.Module) -> float | None:
        for module in m.modules():
            pp = getattr(module, "progression_parameter", None)
            if pp is not None:
                return float(pp)
        return None

    def eval_fn(m: nn.Module) -> float:
        probe = perplexity_probe(
            m,
            corpus,
            device,
            split=orch.ppl_probe_split,
            batch_size=orch.ppl_probe_batch_size,
            max_chunks=orch.ppl_probe_max_chunks,
        )
        record: dict[str, Any] = {
            "t": _current_t(m),
            "ppl_loss": float(probe["loss"]),
            "ppl": float(probe["perplexity"]),
        }
        if orch.phase_bench_names:
            qb = benchmark_probe(
                m,
                tokenizer,
                device,
                names=orch.phase_bench_names,
                limit=orch.phase_bench_limit,
                seed=orch.bench_seed,
                batch_size=orch.bench_batch_size,
                out_dir=str(out_dir),
                tag=f"phase_t{record['t']:.3f}" if record["t"] is not None else "phase",
            )
            record["benchmarks"] = _bench_summary(qb)
        phase_trajectory.append(record)
        return float(probe["loss"])

    training_result = trainmod.run_training(
        model,
        adapter,
        train_factory,
        train_cfg,
        device,
        eval_fn=eval_fn,
        checkpoint_dir=checkpoint_dir,
    )

    # ---- 3) post-Stage-1 capability (already switched away; recompute) --- #
    # Note: run_training ends in the SIGN view. We evaluate that final view now.
    final_stage = StageCapability(stage="final_sign")
    final_stage.perplexity = perplexity_probe(
        model,
        corpus,
        device,
        split=orch.final_ppl_split,
        batch_size=orch.final_ppl_batch_size,
        max_chunks=orch.final_ppl_max_chunks,
    )
    final_bench = benchmark_probe(
        model,
        tokenizer,
        device,
        names=orch.full_bench_names,
        limit=orch.full_bench_limit,
        seed=orch.bench_seed,
        batch_size=orch.bench_batch_size,
        out_dir=str(out_dir),
        tag="final_sign",
    )
    final_stage.benchmarks = _bench_summary(final_bench)
    stages.append(final_stage)

    # ---- 4) retention vs sealed dense baseline -------------------------- #
    dense_baseline = load_dense_baseline(orch)
    retention = compute_retention(dense_baseline, final_stage.benchmarks, final_stage.perplexity)

    elapsed = time.time() - started
    peak_gpu = (
        torch.cuda.max_memory_allocated() / 1e9
        if (getattr(device, "type", "") == "cuda" or str(device).startswith("cuda"))
        else 0.0
    )

    bundle = {
        "experiment": orch.experiment,
        "train_config": train_cfg.to_dict(),
        "train_config_hash": train_cfg.config_hash(),
        "orchestration_config": asdict(orch),
        "phase_ts": training_result.phase_ts,
        "stage_capability": [asdict(s) for s in stages],
        "phase_trajectory": phase_trajectory,
        "boundary_losses": training_result.boundary_losses,
        "stage1_final_loss": training_result.stage1_logs[-1]["loss"]
        if training_result.stage1_logs
        else None,
        "stage2_phase_final_losses": {
            str(k): (v[-1]["loss"] if v else None) for k, v in training_result.stage2_logs.items()
        },
        "checkpoints": training_result.checkpoints,
        "retention": retention,
        "elapsed_seconds": elapsed,
        "training_elapsed_seconds": training_result.elapsed_seconds,
        "peak_gpu_gb": peak_gpu,
    }
    return bundle


def persist_orchestration(bundle: dict[str, Any], *, name: str, cfg: OrchestrationConfig) -> str:
    out_dir = Path(cfg.out_root) / cfg.experiment
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.json"
    path.write_text(json.dumps(bundle, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return str(path)


__all__ = [
    "OrchestrationConfig",
    "StageCapability",
    "benchmark_probe",
    "compute_retention",
    "load_dense_baseline",
    "make_train_batch_factory",
    "perplexity_probe",
    "persist_orchestration",
    "run_end_to_end",
]
