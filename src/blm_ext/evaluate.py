"""Frozen-corpus cross-entropy / perplexity evaluator for any causal LM.

First-principles design
-----------------------
This module measures the language-modeling quality of *whatever view* a causal
model is currently presenting. It is deliberately ignorant of binarization: the
caller sets the active representation (dense reference, sign view, progressive,
...) and simply hands the model here. That keeps the metric identical and
comparable across every representation.

Core method:

* Token-weighted mean cross-entropy with properly shifted labels (predict token
  ``t+1`` from tokens ``<= t``), padding ignored via the attention mask
  (converted to ``-100`` labels).
* ``perplexity = exp(mean_loss)``.
* All summation accumulated in ``float64`` to avoid drift over many batches, run
  under ``torch.no_grad()``.
* A fail-closed finite-state check via ``diagnose_finite_state``; a non-finite
  loss/perplexity flips ``finite`` to ``False``.
* Logits are pulled with ``extract_causal_logits`` so we never guess output
  tuple layout.

Perplexity is *lower-is-better*. :func:`paired_lm_compare` therefore reports a
dense-relative degradation bound and never calls perplexity "accuracy".
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

from binary_llm.adapters.contracts import extract_causal_logits
from binary_llm.math.scales import diagnose_finite_state

from .paths import output_root as _output_root

DEFAULT_OUTPUT_ROOT = str(_output_root())

# Constant, always-finite placeholders so the finite-state diagnostic (which
# requires scales + transformed_weights) reflects only the loss/perplexity we
# actually care about here.
_FINITE_PLACEHOLDER = torch.tensor([1.0], dtype=torch.float64)


def _shifted_label_loss_sum(
    logits: Tensor, input_ids: Tensor, attention_mask: Tensor
) -> tuple[float, int]:
    """Return ``(sum_ce, n_tokens)`` for one batch with shifted labels.

    ``logits`` has shape ``[B, L, V]``; labels are ``input_ids`` shifted left by
    one so position ``t`` predicts token ``t+1``. Positions whose *label* is
    masked out (attention_mask == 0) are set to ``-100`` and excluded from both
    the loss sum and the token count.
    """

    # Predict token t+1 from position t.
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous().clone()

    # A label at shifted position j corresponds to attention_mask[:, j + 1].
    label_mask = attention_mask[:, 1:].contiguous().to(torch.bool)
    shift_labels[~label_mask] = -100

    vocab = shift_logits.size(-1)
    flat_logits = shift_logits.view(-1, vocab).to(torch.float32)
    flat_labels = shift_labels.view(-1).to(torch.long)

    loss_sum = F.cross_entropy(
        flat_logits,
        flat_labels,
        ignore_index=-100,
        reduction="sum",
    )
    n_tokens = int((flat_labels != -100).sum().item())
    return float(loss_sum.item()), n_tokens


def evaluate_language_modeling(
    model: Any,
    batches_iterable: Iterable[dict[str, Tensor]],
    device: torch.device | str,
    *,
    seed: int | None = None,
    sequence_length: int | None = None,
) -> dict[str, Any]:
    """Compute token-weighted mean cross-entropy and perplexity for a model view.

    Parameters
    ----------
    model:
        Any callable causal LM whose output is a tensor or exposes ``.logits``.
        Its current representation is used exactly as-is.
    batches_iterable:
        Iterable of dicts with ``input_ids`` and ``attention_mask`` tensors of
        shape ``[batch, seq_len]`` (e.g. ``PackedCorpus.iter_batches``).
    device:
        Device to run evaluation on.
    seed, sequence_length:
        Recorded verbatim into the returned dict for provenance.

    Returns
    -------
    dict with: ``loss`` (mean CE), ``perplexity``, ``token_count``,
    ``n_batches``, ``finite`` (bool), ``seed``, ``sequence_length``.
    """

    model_device = torch.device(device)
    was_training = getattr(model, "training", False)
    if hasattr(model, "eval"):
        model.eval()

    total_loss = 0.0  # float64 accumulator (Python float is double precision)
    total_tokens = 0
    n_batches = 0

    with torch.no_grad():
        for batch in batches_iterable:
            input_ids = batch["input_ids"].to(model_device)
            attention_mask = batch["attention_mask"].to(model_device)
            output = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = extract_causal_logits(output)
            loss_sum, n_tokens = _shifted_label_loss_sum(logits, input_ids, attention_mask)
            total_loss += loss_sum
            total_tokens += n_tokens
            n_batches += 1

    if was_training and hasattr(model, "train"):
        model.train()

    if total_tokens == 0:
        raise ValueError("no scored tokens; every batch was empty or fully masked")

    mean_loss = total_loss / total_tokens
    perplexity = math.exp(mean_loss) if math.isfinite(mean_loss) else math.inf

    diagnostics = diagnose_finite_state(
        scales=_FINITE_PLACEHOLDER,
        transformed_weights=_FINITE_PLACEHOLDER,
        losses={
            "mean_cross_entropy": torch.tensor(mean_loss, dtype=torch.float64),
            "perplexity": torch.tensor(perplexity, dtype=torch.float64),
        },
    )

    return {
        "loss": mean_loss,
        "perplexity": perplexity,
        "token_count": total_tokens,
        "n_batches": n_batches,
        "finite": bool(diagnostics.is_finite),
        "seed": seed,
        "sequence_length": sequence_length,
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def persist_lm_result(
    result: dict[str, Any],
    *,
    name: str,
    filename: str = "lm-eval.json",
    output_root: str = DEFAULT_OUTPUT_ROOT,
) -> dict[str, Any]:
    """Write an evaluation result to JSON under the output dir.

    The evidence file contains the metrics only; the returned dict augments the
    input with ``evidence_path`` and ``evidence_sha256`` (a SHA-256 of the file
    bytes) so downstream steps can prove which evidence they consumed.
    """

    path = Path(output_root) / name / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    evidence_sha256 = _sha256_file(path)
    return {**result, "evidence_path": str(path), "evidence_sha256": evidence_sha256}


def paired_lm_compare(
    dense_result: dict[str, Any],
    candidate_result: dict[str, Any],
) -> dict[str, Any]:
    """Compare a candidate model view against the dense reference.

    Perplexity and cross-entropy are lower-is-better, so we report a
    *dense-relative degradation bound*: how much worse the candidate is than the
    dense reference. We never call these metrics "accuracy".
    """

    dense_loss = float(dense_result["loss"])
    candidate_loss = float(candidate_result["loss"])
    dense_ppl = float(dense_result["perplexity"])
    candidate_ppl = float(candidate_result["perplexity"])

    absolute_loss_degradation = candidate_loss - dense_loss
    relative_loss_degradation = candidate_loss / dense_loss if dense_loss != 0 else math.inf
    absolute_ppl_degradation = candidate_ppl - dense_ppl
    relative_ppl_degradation = candidate_ppl / dense_ppl if dense_ppl != 0 else math.inf

    return {
        "dense_loss": dense_loss,
        "dense_perplexity": dense_ppl,
        "candidate_loss": candidate_loss,
        "candidate_perplexity": candidate_ppl,
        "absolute_loss_degradation": absolute_loss_degradation,
        "relative_loss_degradation": relative_loss_degradation,
        "absolute_perplexity_degradation": absolute_ppl_degradation,
        "relative_perplexity_degradation": relative_ppl_degradation,
        "metric_direction": "lower_is_better",
        "note": (
            "Cross-entropy and perplexity are lower-is-better language-modeling "
            "metrics. Degradation is reported as a dense-relative bound "
            "(candidate - dense, and candidate / dense); these are NOT accuracy."
        ),
    }


__all__ = [
    "DEFAULT_OUTPUT_ROOT",
    "evaluate_language_modeling",
    "paired_lm_compare",
    "persist_lm_result",
]
