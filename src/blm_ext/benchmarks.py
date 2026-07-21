"""Deterministic, likelihood-based multiple-choice benchmark harness.

This module implements the standard *log-likelihood scoring* method for
multiple-choice capability measurement (the same idea used by
``lm-evaluation-harness``):

    For a question with ``N`` answer choices we build ``N`` (context, choice)
    sequences, run a causal LM once per sequence, and sum the per-token
    log-probabilities of the *choice continuation* tokens under the standard
    shifted-by-one causal alignment (the token at position ``p`` is predicted by
    the logits at position ``p - 1``). Padding never contributes because it is
    masked out and lies strictly after the scored tokens under a causal mask.
    The predicted answer is ``argmax`` of the per-choice score.

Two scores are produced per choice:

* **raw** — the plain sum of continuation log-probabilities (``acc``).
* **norm** — the length-normalised per-token mean (``acc_norm``).

The harness is deliberately ignorant of binarization: it scores whatever
causal model it is handed *in its current state*. The caller is responsible for
setting the active representation / view (dense, sign, progressive, ...) before
calling :func:`evaluate_benchmark`.

The module is import-side-effect free: no dataset is downloaded and no model is
touched at import time. Datasets are loaded lazily inside :func:`select_items`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from binary_llm.adapters.contracts import extract_causal_logits

from .paths import output_root as _output_root

# ---------------------------------------------------------------------------
# Output location
# ---------------------------------------------------------------------------

DEFAULT_OUTPUT_DIR = Path(os.environ.get("BLM_OUTPUT_DIR", str(_output_root())))

# Unit separator used when hashing a stable content id for datasets that ship
# no natural example id. Chosen so it cannot appear inside natural-language
# fields.
_US = "\x1f"


# ---------------------------------------------------------------------------
# Benchmark specification
# ---------------------------------------------------------------------------

FormatFn = Callable[[dict[str, Any]], tuple[str, list[str], int]]
IdFn = Callable[[dict[str, Any]], str]


@dataclass(frozen=True, slots=True)
class BenchmarkSpec:
    """Declarative description of a likelihood-scored MC benchmark.

    Attributes
    ----------
    name:
        Registry key / human label (e.g. ``"arc_easy"``).
    dataset_id, config, split:
        Exact Hugging Face ``datasets`` coordinates. ``config`` may be ``None``.
    format_fn:
        Pure function mapping a raw example to
        ``(context_str, [choice_str, ...], gold_index)``. Each ``choice_str``
        must already contain any required leading delimiter (e.g. a leading
        space) so the harness can score ``context_str + choice_str`` by plain
        concatenation with no hidden delimiter injection.
    id_fn:
        Optional function returning a stable per-example id. When ``None`` the
        harness derives a stable id by hashing the formatted content.
    primary_metric:
        Either ``"acc"`` or ``"acc_norm"`` — the metric this benchmark is
        conventionally reported on. Both are always computed.
    requires_trust_remote_code:
        Recorded for provenance; specs in the shipped registry are all
        ``False`` (datasets that would need it are deliberately avoided).
    """

    name: str
    dataset_id: str
    config: str | None
    split: str
    format_fn: FormatFn
    id_fn: IdFn | None = None
    primary_metric: str = "acc"
    requires_trust_remote_code: bool = False

    def stable_id(self, example: dict[str, Any]) -> str:
        """Return a deterministic, content-stable id for ``example``."""

        if self.id_fn is not None:
            return str(self.id_fn(example))
        context, choices, _ = self.format_fn(example)
        payload = context + _US + _US.join(choices)
        return "h:" + hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Formatters for the real benchmarks (field names verified by inspection)
# ---------------------------------------------------------------------------


def _hellaswag_preprocess(text: str) -> str:
    """Standard HellaSwag text normalisation (mirrors lm-eval-harness)."""

    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    text = text.replace("  ", " ")
    return text


def _arc_format(example: dict[str, Any]) -> tuple[str, list[str], int]:
    # allenai/ai2_arc fields: question(str), choices{text:[...], label:[...]},
    # answerKey(str). answerKey is a member of choices["label"].
    labels = list(example["choices"]["label"])
    texts = list(example["choices"]["text"])
    context = f"Question: {example['question']}\nAnswer:"
    choices = [f" {t}" for t in texts]
    gold = labels.index(example["answerKey"])
    return context, choices, gold


def _hellaswag_format(example: dict[str, Any]) -> tuple[str, list[str], int]:
    # Rowan/hellaswag fields: ctx_a, ctx_b, activity_label, endings(list), label.
    ctx = example["ctx_a"] + " " + example["ctx_b"].capitalize()
    context = _hellaswag_preprocess(f"{example['activity_label']}: {ctx}")
    choices = [f" {_hellaswag_preprocess(e)}" for e in example["endings"]]
    gold = int(example["label"])
    return context, choices, gold


def _piqa_format(example: dict[str, Any]) -> tuple[str, list[str], int]:
    # lighteval/piqa fields: goal, sol1, sol2, label(0/1). Parquet mirror of
    # ybisk/piqa (which ships a removed dataset script).
    context = f"Question: {example['goal']}\nAnswer:"
    choices = [f" {example['sol1']}", f" {example['sol2']}"]
    gold = int(example["label"])
    return context, choices, gold


def _winogrande_format(example: dict[str, Any]) -> tuple[str, list[str], int]:
    # allenai/winogrande fields: sentence(with "_"), option1, option2, answer("1"/"2").
    # Completed-sentence continuation variant: the shared context is the text
    # before the blank; each choice fills the blank and carries the identical
    # suffix. Scoring the full completion given the prefix is a valid MC scheme.
    sentence = example["sentence"]
    blank = sentence.index("_")
    prefix = sentence[:blank]
    suffix = sentence[blank + 1 :]
    choices = [example["option1"] + suffix, example["option2"] + suffix]
    gold = int(example["answer"]) - 1
    return prefix, choices, gold


def _openbookqa_format(example: dict[str, Any]) -> tuple[str, list[str], int]:
    # allenai/openbookqa fields: question_stem, choices{text,label}, answerKey.
    labels = list(example["choices"]["label"])
    texts = list(example["choices"]["text"])
    context = example["question_stem"]
    choices = [f" {t}" for t in texts]
    gold = labels.index(example["answerKey"])
    return context, choices, gold


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

BENCHMARKS: dict[str, BenchmarkSpec] = {
    "arc_easy": BenchmarkSpec(
        name="arc_easy",
        dataset_id="allenai/ai2_arc",
        config="ARC-Easy",
        split="validation",
        format_fn=_arc_format,
        id_fn=lambda ex: str(ex["id"]),
        primary_metric="acc",
    ),
    "arc_challenge": BenchmarkSpec(
        name="arc_challenge",
        dataset_id="allenai/ai2_arc",
        config="ARC-Challenge",
        split="validation",
        format_fn=_arc_format,
        id_fn=lambda ex: str(ex["id"]),
        primary_metric="acc_norm",
    ),
    "hellaswag": BenchmarkSpec(
        name="hellaswag",
        dataset_id="Rowan/hellaswag",
        config=None,
        split="validation",
        format_fn=_hellaswag_format,
        id_fn=lambda ex: str(ex["ind"]),
        primary_metric="acc_norm",
    ),
    "piqa": BenchmarkSpec(
        name="piqa",
        dataset_id="lighteval/piqa",
        config=None,
        split="validation",
        format_fn=_piqa_format,
        id_fn=None,  # no natural id -> content hash
        primary_metric="acc_norm",
    ),
    "winogrande": BenchmarkSpec(
        name="winogrande",
        dataset_id="allenai/winogrande",
        config="winogrande_xl",
        split="validation",
        format_fn=_winogrande_format,
        id_fn=None,  # no natural id -> content hash
        primary_metric="acc",
    ),
    "openbookqa": BenchmarkSpec(
        name="openbookqa",
        dataset_id="allenai/openbookqa",
        config="main",
        split="validation",
        format_fn=_openbookqa_format,
        id_fn=lambda ex: str(ex["id"]),
        primary_metric="acc_norm",
    ),
}


def get_benchmark(name: str) -> BenchmarkSpec:
    """Return the registered :class:`BenchmarkSpec` for ``name``."""

    try:
        return BENCHMARKS[name]
    except KeyError as exc:
        raise KeyError(f"unknown benchmark {name!r}; known: {sorted(BENCHMARKS)}") from exc


# ---------------------------------------------------------------------------
# Deterministic subset selection
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SelectedItem:
    """One selected example plus its stable id."""

    item_id: str
    example: dict[str, Any]


def _load_split(spec: BenchmarkSpec) -> Any:
    """Load the full split (lazy import; runtime download allowed)."""

    from datasets import load_dataset  # local import: keep module import light

    kwargs: dict[str, Any] = {"split": spec.split}
    if spec.requires_trust_remote_code:
        kwargs["trust_remote_code"] = True
    if spec.config is not None:
        return load_dataset(spec.dataset_id, spec.config, **kwargs)
    return load_dataset(spec.dataset_id, **kwargs)


def select_items(
    spec: BenchmarkSpec,
    limit: int | None,
    seed: int,
    *,
    dataset: Sequence[dict[str, Any]] | None = None,
) -> list[SelectedItem]:
    """Return the same deterministic subset for a given ``(limit, seed)``.

    The dataset is first mapped to ``(stable_id, example)`` pairs and sorted by
    ``stable_id`` (a stable key independent of the dataset's on-disk order). A
    seeded permutation then selects the first ``limit`` items. Passing
    ``dataset`` explicitly (an iterable of dict examples) bypasses the HF
    loader and is used by tests.
    """

    raw = list(dataset) if dataset is not None else list(_load_split(spec))
    keyed = sorted(
        (SelectedItem(spec.stable_id(ex), ex) for ex in raw),
        key=lambda item: item.item_id,
    )
    n = len(keyed)
    order = np.random.default_rng(seed).permutation(n)
    if limit is not None:
        order = order[: min(limit, n)]
    return [keyed[int(i)] for i in order]


# ---------------------------------------------------------------------------
# Likelihood scoring
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _ScoringPair:
    """A tokenized (context, choice) sequence with its continuation span."""

    input_ids: list[int]
    cont_start: int
    cont_len: int


def _pad_token_id(tokenizer: Any) -> int:
    pad = getattr(tokenizer, "pad_token_id", None)
    if pad is None:
        pad = getattr(tokenizer, "eos_token_id", None)
    if pad is None:
        pad = 0
    return int(pad)


def build_scoring_pair(tokenizer: Any, context: str, choice: str) -> _ScoringPair:
    """Tokenize ``context`` and ``context + choice`` and locate the choice span.

    Special tokens (e.g. BOS) are added to the context so scoring conditions on
    the same prefix a normal forward pass would see. The continuation is
    everything the full encoding has beyond the context encoding — the standard
    boundary rule that tolerates tokenizer merges at the join.
    """

    ctx_ids = list(tokenizer(context, add_special_tokens=True).input_ids)
    full_ids = list(tokenizer(context + choice, add_special_tokens=True).input_ids)
    cont_start = len(ctx_ids)
    cont_len = len(full_ids) - cont_start
    return _ScoringPair(input_ids=full_ids, cont_start=cont_start, cont_len=cont_len)


@torch.no_grad()
def score_pairs(
    model: Any,
    tokenizer: Any,
    device: Any,
    pairs: Sequence[_ScoringPair],
    batch_size: int = 1,
) -> list[tuple[float, float]]:
    """Return ``(raw_sum, per_token_mean)`` log-prob scores for each pair.

    Sequences are right-padded per batch. Because the model is causal and pad
    positions are masked and lie after every scored (continuation) token, the
    padded batch produces identical continuation log-probs to scoring each
    sequence alone.
    """

    pad_id = _pad_token_id(tokenizer)
    results: list[tuple[float, float]] = []
    model.eval()

    for start in range(0, len(pairs), batch_size):
        batch = pairs[start : start + batch_size]
        max_len = max(len(p.input_ids) for p in batch)
        input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
        attention = torch.zeros((len(batch), max_len), dtype=torch.long)
        for row, pair in enumerate(batch):
            length = len(pair.input_ids)
            input_ids[row, :length] = torch.tensor(pair.input_ids, dtype=torch.long)
            attention[row, :length] = 1

        input_ids = input_ids.to(device)
        attention = attention.to(device)
        output = model(input_ids=input_ids, attention_mask=attention)
        logits = extract_causal_logits(output)
        log_probs = torch.log_softmax(logits.float(), dim=-1)

        for row, pair in enumerate(batch):
            if pair.cont_len <= 0 or pair.cont_start < 1:
                # Degenerate continuation (empty or no conditioning prefix):
                # cannot be scored, rank it last.
                results.append((-math.inf, -math.inf))
                continue
            # Shifted alignment: token at position p is predicted by logits at
            # position p-1. Continuation tokens occupy [cont_start, cont_end).
            cont_end = pair.cont_start + pair.cont_len
            pred_positions = torch.arange(pair.cont_start - 1, cont_end - 1, device=device)
            targets = torch.tensor(pair.input_ids[pair.cont_start : cont_end], device=device)
            token_lp = log_probs[row, pred_positions, targets]
            raw = float(token_lp.sum().item())
            results.append((raw, raw / pair.cont_len))

    return results


def score_choices(
    model: Any,
    tokenizer: Any,
    device: Any,
    context: str,
    choices: Sequence[str],
    batch_size: int = 1,
) -> tuple[list[float], list[float]]:
    """Score every choice for one item; return ``(raw_scores, norm_scores)``."""

    pairs = [build_scoring_pair(tokenizer, context, choice) for choice in choices]
    scored = score_pairs(model, tokenizer, device, pairs, batch_size=batch_size)
    raw = [s[0] for s in scored]
    norm = [s[1] for s in scored]
    return raw, norm


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluate_benchmark(
    spec: BenchmarkSpec,
    model: Any,
    tokenizer: Any,
    device: Any,
    limit: int | None = None,
    seed: int = 0,
    batch_size: int = 1,
    *,
    out_dir: str | Path = DEFAULT_OUTPUT_DIR,
    tag: str | None = None,
    dataset: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate ``model`` on ``spec`` and persist per-item records.

    Returns a result dict with the benchmark coordinates, the seed, the number
    of items, per-item records, aggregate ``acc`` / ``acc_norm``, the JSONL
    path, and the sha256 of that file. The model is scored in whatever state
    the caller left it in (this function never touches representations).
    """

    torch.manual_seed(seed)
    items = select_items(spec, limit, seed, dataset=dataset)

    records: list[dict[str, Any]] = []
    n_correct = 0
    n_correct_norm = 0

    for item in items:
        context, choices, gold = spec.format_fn(item.example)
        raw, norm = score_choices(model, tokenizer, device, context, choices, batch_size=batch_size)
        pred = int(np.argmax(raw))
        pred_norm = int(np.argmax(norm))
        correct = pred == gold
        correct_norm = pred_norm == gold
        n_correct += int(correct)
        n_correct_norm += int(correct_norm)
        records.append(
            {
                "item_id": item.item_id,
                "gold": gold,
                "predicted": pred,
                "predicted_norm": pred_norm,
                "scores_raw": raw,
                "scores_norm": norm,
                "correct": correct,
                "correct_norm": correct_norm,
            }
        )

    n_items = len(records)
    acc = n_correct / n_items if n_items else 0.0
    acc_norm = n_correct_norm / n_items if n_items else 0.0

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    label = tag if tag is not None else "run"
    jsonl_name = f"{spec.name}__{label}__limit{limit}__seed{seed}.jsonl"
    jsonl_path = out_dir / jsonl_name
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec) + "\n")
    jsonl_sha256 = _sha256_file(jsonl_path)

    return {
        "benchmark": spec.name,
        "dataset_id": spec.dataset_id,
        "config": spec.config,
        "split": spec.split,
        "primary_metric": spec.primary_metric,
        "seed": seed,
        "limit": limit,
        "batch_size": batch_size,
        "n_items": n_items,
        "selected_item_ids": [item.item_id for item in items],
        "records": records,
        "acc": acc,
        "acc_norm": acc_norm,
        "records_path": str(jsonl_path),
        "records_sha256": jsonl_sha256,
    }


# ---------------------------------------------------------------------------
# Paired dense-vs-candidate comparison
# ---------------------------------------------------------------------------


def _correct_by_id(result: dict[str, Any], metric: str) -> dict[str, bool]:
    key = "correct" if metric == "acc" else "correct_norm"
    return {rec["item_id"]: bool(rec[key]) for rec in result["records"]}


def paired_compare(
    dense_result: dict[str, Any],
    candidate_result: dict[str, Any],
    *,
    metric: str = "acc",
    n_boot: int = 10_000,
    seed: int = 0,
    ci: float = 0.95,
) -> dict[str, Any]:
    """Compare a dense and a candidate result on the *identical* item ids.

    The confidence interval for the paired accuracy difference
    (``candidate_acc - dense_acc``) is computed by a **paired bootstrap**:
    ``n_boot`` resamples (with replacement) of the shared items, recomputing the
    accuracy difference on each resample and taking the empirical percentile
    interval. Bootstrapping over items (rather than a normal approximation)
    respects the pairing and makes no distributional assumption. A McNemar
    discordant-pair summary (``b``/``c`` counts) is also reported for reference.

    Raises ``ValueError`` if the two results were not computed over the same set
    of item ids (paired comparison would otherwise be meaningless).
    """

    dense = _correct_by_id(dense_result, metric)
    cand = _correct_by_id(candidate_result, metric)
    if set(dense) != set(cand):
        raise ValueError("paired_compare requires identical item ids in both results")

    ids = sorted(dense)
    n = len(ids)
    dense_arr = np.array([dense[i] for i in ids], dtype=bool)
    cand_arr = np.array([cand[i] for i in ids], dtype=bool)

    dense_acc = float(dense_arr.mean()) if n else 0.0
    cand_acc = float(cand_arr.mean()) if n else 0.0
    delta = cand_acc - dense_acc
    retention = (cand_acc / dense_acc) if dense_acc > 0.0 else float("nan")

    # McNemar discordant pairs.
    b = int(np.sum(dense_arr & ~cand_arr))  # dense right, candidate wrong
    c = int(np.sum(~dense_arr & cand_arr))  # candidate right, dense wrong

    # Paired bootstrap CI over items.
    if n > 0:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=(n_boot, n))
        boot_delta = cand_arr[idx].mean(axis=1) - dense_arr[idx].mean(axis=1)
        lo_q = (1.0 - ci) / 2.0
        hi_q = 1.0 - lo_q
        ci_low = float(np.quantile(boot_delta, lo_q))
        ci_high = float(np.quantile(boot_delta, hi_q))
    else:
        ci_low = ci_high = float("nan")

    return {
        "metric": metric,
        "n_items": n,
        "dense_acc": dense_acc,
        "candidate_acc": cand_acc,
        "delta": delta,
        "retention": retention,
        "ci_level": ci,
        "ci_method": "paired_bootstrap",
        "delta_ci_low": ci_low,
        "delta_ci_high": ci_high,
        "mcnemar_b_dense_only": b,
        "mcnemar_c_candidate_only": c,
        "n_boot": n_boot,
    }


# ---------------------------------------------------------------------------
# Suite runner
# ---------------------------------------------------------------------------


def run_suite(
    model: Any,
    tokenizer: Any,
    device: Any,
    benchmark_names: Sequence[str],
    limit: int | None,
    seeds: Sequence[int],
    out_dir: str | Path = DEFAULT_OUTPUT_DIR,
    batch_size: int = 1,
    *,
    tag: str | None = None,
) -> dict[str, Any]:
    """Run several benchmarks over several seeds; report mean +/- std accuracy.

    Returns ``{"per_run": [...], "summary": {benchmark: {...}}}`` where each
    summary carries ``acc_mean``/``acc_std`` and ``acc_norm_mean``/
    ``acc_norm_std`` across seeds.
    """

    per_run: list[dict[str, Any]] = []
    by_bench: dict[str, dict[str, list[float]]] = {}

    for name in benchmark_names:
        spec = get_benchmark(name)
        by_bench.setdefault(name, {"acc": [], "acc_norm": []})
        for seed in seeds:
            run_tag = tag if tag is not None else "suite"
            result = evaluate_benchmark(
                spec,
                model,
                tokenizer,
                device,
                limit=limit,
                seed=seed,
                batch_size=batch_size,
                out_dir=out_dir,
                tag=f"{run_tag}_s{seed}",
            )
            per_run.append(result)
            by_bench[name]["acc"].append(result["acc"])
            by_bench[name]["acc_norm"].append(result["acc_norm"])

    summary: dict[str, Any] = {}
    for name, metrics in by_bench.items():
        acc = np.array(metrics["acc"], dtype=float)
        acc_norm = np.array(metrics["acc_norm"], dtype=float)
        summary[name] = {
            "primary_metric": get_benchmark(name).primary_metric,
            "seeds": list(seeds),
            "acc_mean": float(acc.mean()) if acc.size else 0.0,
            "acc_std": float(acc.std()) if acc.size else 0.0,
            "acc_norm_mean": float(acc_norm.mean()) if acc_norm.size else 0.0,
            "acc_norm_std": float(acc_norm.std()) if acc_norm.size else 0.0,
        }

    return {"per_run": per_run, "summary": summary}


__all__ = [
    "BENCHMARKS",
    "BenchmarkSpec",
    "SelectedItem",
    "build_scoring_pair",
    "evaluate_benchmark",
    "get_benchmark",
    "paired_compare",
    "run_suite",
    "score_choices",
    "score_pairs",
    "select_items",
]
