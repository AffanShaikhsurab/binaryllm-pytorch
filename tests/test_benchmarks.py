"""Fast, download-free tests for the benchmark harness.

These tests never touch the ``datasets`` library or the network. Likelihood
scoring is exercised with a controllable fake model + fake tokenizer, and the
selection / paired-comparison maths are tested on hand-crafted data.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from blm_ext.benchmarks import (
    BenchmarkSpec,
    build_scoring_pair,
    evaluate_benchmark,
    paired_compare,
    score_choices,
    select_items,
)

# ---------------------------------------------------------------------------
# Fake tokenizer + model
# ---------------------------------------------------------------------------


class SpaceTokenizer:
    """Tokenizes space-separated integers; prepends BOS=0 as a special token."""

    bos_token_id = 0
    pad_token_id = 0
    eos_token_id = 0

    def __call__(self, text: str, add_special_tokens: bool = True):
        toks = [int(x) for x in text.split()] if text.strip() else []
        if add_special_tokens:
            toks = [self.bos_token_id] + toks
        return SimpleNamespace(input_ids=toks)


class BiasModel:
    """Causal model whose next-token distribution is a fixed vocab-wide bias.

    ``logits[b, p, v] = bias[v]`` for every position, so the log-prob of a
    continuation is the sum over its tokens of ``log_softmax(bias)``. This makes
    the winning choice fully deterministic and lets us verify that exactly the
    continuation tokens (and no context/padding tokens) are counted.
    """

    def __init__(self, bias: torch.Tensor):
        self.bias = bias

    def eval(self):
        return self

    def __call__(self, input_ids, attention_mask=None):
        b, t = input_ids.shape
        logits = self.bias.view(1, 1, -1).expand(b, t, -1).clone()
        return SimpleNamespace(logits=logits)


def _bias_favoring(vocab: int, token: int, weight: float = 10.0) -> torch.Tensor:
    bias = torch.zeros(vocab)
    bias[token] = weight
    return bias


# ---------------------------------------------------------------------------
# (a) likelihood scoring picks the highest-logprob choice
# ---------------------------------------------------------------------------


def test_scoring_picks_highest_logprob_choice():
    vocab = 10
    model = BiasModel(_bias_favoring(vocab, token=7, weight=20.0))
    tok = SpaceTokenizer()
    context = "1 2 3"
    # choice index 1 is the single high-probability token 7.
    choices = [" 1 1", " 7", " 2 3"]
    raw, norm = score_choices(model, tok, "cpu", context, choices)

    assert int(np.argmax(raw)) == 1
    assert int(np.argmax(norm)) == 1
    # A different bias flips the winner.
    model2 = BiasModel(_bias_favoring(vocab, token=2, weight=20.0))
    raw2, _ = score_choices(model2, tok, "cpu", context, [" 7", " 2"])
    assert int(np.argmax(raw2)) == 1


def test_tiny_real_llama_runs():
    """A tiny real LlamaForCausalLM produces finite, rankable scores."""

    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    torch.manual_seed(0)
    model = LlamaForCausalLM(cfg).eval()
    tok = SpaceTokenizer()
    raw, norm = score_choices(model, tok, "cpu", "1 2 3", [" 4 5", " 6"])
    assert all(math.isfinite(x) for x in raw)
    assert all(math.isfinite(x) for x in norm)
    assert len(raw) == 2


# ---------------------------------------------------------------------------
# (d) shifted alignment counts only continuation tokens
# ---------------------------------------------------------------------------


def test_build_scoring_pair_boundary():
    tok = SpaceTokenizer()
    pair = build_scoring_pair(tok, "1 2 3", " 7 8")
    # context -> [BOS,1,2,3] (len 4); full -> [BOS,1,2,3,7,8]; continuation=[7,8]
    assert pair.cont_start == 4
    assert pair.cont_len == 2
    assert pair.input_ids[pair.cont_start :] == [7, 8]
    # Changing only the context length must not change continuation length.
    pair2 = build_scoring_pair(tok, "1 2 3 4 5", " 7 8")
    assert pair2.cont_len == 2


def test_score_counts_only_continuation_tokens():
    vocab = 10
    model = BiasModel(_bias_favoring(vocab, token=7, weight=5.0))
    tok = SpaceTokenizer()
    log_probs = torch.log_softmax(model.bias, dim=-1)
    per_tok = float(log_probs[7].item())

    # Raw sum scales with the number of continuation tokens (not context).
    raw1, norm1 = score_choices(model, tok, "cpu", "1 2 3 4", [" 7"])
    raw3, norm3 = score_choices(model, tok, "cpu", "1", [" 7 7 7"])
    assert raw1[0] == pytest.approx(per_tok, rel=1e-5)
    assert raw3[0] == pytest.approx(3 * per_tok, rel=1e-5)
    # Length-normalised score is the per-token mean regardless of count/context.
    assert norm1[0] == pytest.approx(per_tok, rel=1e-5)
    assert norm3[0] == pytest.approx(per_tok, rel=1e-5)


def test_batching_matches_single_sequence():
    vocab = 10
    model = BiasModel(_bias_favoring(vocab, token=4, weight=3.0))
    tok = SpaceTokenizer()
    choices = [" 4", " 4 4 4", " 1 2"]  # unequal lengths -> padding exercised
    raw_b1, norm_b1 = score_choices(model, tok, "cpu", "9 9", choices, batch_size=1)
    raw_b3, norm_b3 = score_choices(model, tok, "cpu", "9 9", choices, batch_size=3)
    assert raw_b1 == pytest.approx(raw_b3, rel=1e-5)
    assert norm_b1 == pytest.approx(norm_b3, rel=1e-5)


# ---------------------------------------------------------------------------
# (b) select_items reproducibility
# ---------------------------------------------------------------------------


def _dummy_dataset(n: int) -> list[dict]:
    return [{"id": f"q{i:03d}", "q": str(i), "gold": 0} for i in range(n)]


def _dummy_spec() -> BenchmarkSpec:
    return BenchmarkSpec(
        name="dummy",
        dataset_id="local/dummy",
        config=None,
        split="train",
        format_fn=lambda ex: (ex["q"], [" a", " b"], ex["gold"]),
        id_fn=lambda ex: ex["id"],
    )


def test_select_items_reproducible_and_seed_sensitive():
    spec = _dummy_spec()
    data = _dummy_dataset(50)
    a = select_items(spec, limit=10, seed=0, dataset=data)
    b = select_items(spec, limit=10, seed=0, dataset=data)
    assert [x.item_id for x in a] == [x.item_id for x in b]
    assert len(a) == 10
    c = select_items(spec, limit=10, seed=1, dataset=data)
    assert [x.item_id for x in a] != [x.item_id for x in c]
    # A subset with a larger limit at the same seed extends deterministically at
    # its front (same permutation, same prefix).
    big = select_items(spec, limit=20, seed=0, dataset=data)
    assert [x.item_id for x in big[:10]] == [x.item_id for x in a]


def test_select_items_content_hash_stable_without_id():
    spec = BenchmarkSpec(
        name="dummy2",
        dataset_id="local/dummy2",
        config=None,
        split="train",
        format_fn=lambda ex: (ex["q"], [" a", " b"], 0),
        id_fn=None,
    )
    data = [{"q": f"question {i}"} for i in range(20)]
    a = select_items(spec, limit=5, seed=3, dataset=data)
    # Same data shuffled on disk -> identical selection (sorted by stable id).
    shuffled = list(reversed(data))
    b = select_items(spec, limit=5, seed=3, dataset=shuffled)
    assert [x.item_id for x in a] == [x.item_id for x in b]


# ---------------------------------------------------------------------------
# evaluate_benchmark end-to-end on the fake stack
# ---------------------------------------------------------------------------


def test_evaluate_benchmark_writes_records(tmp_path):
    spec = BenchmarkSpec(
        name="fake",
        dataset_id="local/fake",
        config=None,
        split="train",
        # gold is always choice 1 (" 7"); the bias model prefers token 7.
        format_fn=lambda ex: (ex["q"], [" 1 1", " 7"], 1),
        id_fn=lambda ex: ex["id"],
    )
    data = [{"id": f"e{i}", "q": f"{i}"} for i in range(6)]
    model = BiasModel(_bias_favoring(10, token=7, weight=20.0))
    tok = SpaceTokenizer()
    result = evaluate_benchmark(
        spec, model, tok, "cpu", limit=4, seed=0, out_dir=tmp_path, dataset=data
    )
    assert result["n_items"] == 4
    assert result["acc"] == 1.0
    assert result["acc_norm"] == 1.0
    assert len(result["records"]) == 4
    # JSONL persisted and hashed.
    from pathlib import Path

    path = Path(result["records_path"])
    assert path.exists()
    lines = path.read_text().strip().splitlines()
    assert len(lines) == 4
    assert len(result["records_sha256"]) == 64


# ---------------------------------------------------------------------------
# (c) paired_compare maths
# ---------------------------------------------------------------------------


def _result_from_correct(correct: list[bool], correct_norm=None) -> dict:
    correct_norm = correct if correct_norm is None else correct_norm
    return {
        "records": [
            {
                "item_id": f"i{i}",
                "correct": bool(c),
                "correct_norm": bool(cn),
            }
            for i, (c, cn) in enumerate(zip(correct, correct_norm))
        ]
    }


def test_paired_compare_math():
    # dense: 8/10 correct; candidate: 6/10 correct.
    dense = _result_from_correct([True, True, True, True, True, True, True, True, False, False])
    cand = _result_from_correct([True, True, True, True, True, True, False, False, False, False])
    out = paired_compare(dense, cand, seed=0, n_boot=2000)
    assert out["dense_acc"] == pytest.approx(0.8)
    assert out["candidate_acc"] == pytest.approx(0.6)
    assert out["delta"] == pytest.approx(-0.2)
    assert out["retention"] == pytest.approx(0.6 / 0.8)
    # discordant pairs: dense right & cand wrong at indices 6,7 -> b=2; c=0.
    assert out["mcnemar_b_dense_only"] == 2
    assert out["mcnemar_c_candidate_only"] == 0
    assert out["delta_ci_low"] <= out["delta"] <= out["delta_ci_high"]


def test_paired_compare_zero_division_guard():
    dense = _result_from_correct([False, False, False])
    cand = _result_from_correct([True, False, True])
    out = paired_compare(dense, cand, n_boot=100)
    assert math.isnan(out["retention"])


def test_paired_compare_requires_matching_ids():
    dense = {"records": [{"item_id": "a", "correct": True, "correct_norm": True}]}
    cand = {"records": [{"item_id": "b", "correct": True, "correct_norm": True}]}
    with pytest.raises(ValueError):
        paired_compare(dense, cand)


def test_module_import_has_no_side_effects():
    # Importing the module must not require datasets / network. Re-import check.
    import importlib

    import blm_ext.benchmarks as mod

    importlib.reload(mod)
    assert hasattr(mod, "evaluate_benchmark")
