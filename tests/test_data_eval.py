"""Fast, download-free tests for blm_ext.data and blm_ext.evaluate.

These use tiny synthetic models/tokenizers so the whole suite runs in seconds
with no network access and no real model weights.
"""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from torch import Tensor

from blm_ext import data, evaluate

# --------------------------------------------------------------------------- #
# Test doubles
# --------------------------------------------------------------------------- #


class ConstantLogitsModel(torch.nn.Module):
    """Returns a fixed logits tensor regardless of input (for exact-value tests)."""

    def __init__(self, logits: Tensor) -> None:
        super().__init__()
        self._logits = logits

    def forward(self, *, input_ids: Tensor, attention_mask: Tensor) -> Tensor:  # noqa: ARG002
        return self._logits


class UniformLogitsModel(torch.nn.Module):
    """Emits uniform (zero) logits of shape [B, L, vocab] for any input."""

    def __init__(self, vocab: int) -> None:
        super().__init__()
        self.vocab = vocab

    def forward(self, *, input_ids: Tensor, attention_mask: Tensor) -> Tensor:  # noqa: ARG002
        b, length = input_ids.shape
        return torch.zeros(b, length, self.vocab, dtype=torch.float32)


class FakeTokenizer:
    """Deterministic char-code tokenizer sufficient for packing tests."""

    def __init__(self) -> None:
        self.name_or_path = "fake-tokenizer"
        self.vocab_size = 256
        self.bos_token_id = 1
        self.eos_token_id = 2

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, Any]:  # noqa: ARG002
        return {"input_ids": [ord(ch) % self.vocab_size for ch in text]}


# --------------------------------------------------------------------------- #
# (a) perplexity == exp(loss); uniform logits -> loss ~= ln(vocab)
# --------------------------------------------------------------------------- #


def test_uniform_logits_gives_ln_vocab_and_ppl_equals_exp_loss() -> None:
    vocab = 64
    model = UniformLogitsModel(vocab)
    input_ids = torch.randint(0, vocab, (2, 8))
    attention_mask = torch.ones_like(input_ids)
    batches = [{"input_ids": input_ids, "attention_mask": attention_mask}]

    result = evaluate.evaluate_language_modeling(model, batches, "cpu")

    assert result["loss"] == pytest.approx(math.log(vocab), abs=1e-5)
    assert result["perplexity"] == pytest.approx(math.exp(result["loss"]), rel=1e-9)
    assert result["perplexity"] == pytest.approx(vocab, rel=1e-4)
    assert result["finite"] is True
    # 2 sequences * (8 - 1) shifted labels = 14 scored tokens.
    assert result["token_count"] == 14


def test_tiny_llama_perplexity_equals_exp_loss() -> None:
    from transformers import LlamaConfig, LlamaForCausalLM

    config = LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    torch.manual_seed(0)
    model = LlamaForCausalLM(config)
    input_ids = torch.randint(0, 64, (2, 10))
    attention_mask = torch.ones_like(input_ids)
    batches = [{"input_ids": input_ids, "attention_mask": attention_mask}]

    result = evaluate.evaluate_language_modeling(model, batches, "cpu", seed=0, sequence_length=10)

    assert result["finite"] is True
    assert result["perplexity"] == pytest.approx(math.exp(result["loss"]), rel=1e-9)
    assert result["seed"] == 0
    assert result["sequence_length"] == 10


# --------------------------------------------------------------------------- #
# (b) shifted-label alignment + padding ignored, with a known answer
# --------------------------------------------------------------------------- #


def test_shifted_labels_and_padding_ignored_known_answer() -> None:
    vocab = 16
    # Sequence: ids [5, 6, 7, 0, 0], attention_mask [1,1,1,0,0].
    # Shifted labels (predict t+1) = [6, 7, 0, 0] at positions 0..3.
    # Label mask = attention_mask[1:] = [1, 1, 0, 0] -> only positions 0,1 count.
    input_ids = torch.tensor([[5, 6, 7, 0, 0]])
    attention_mask = torch.tensor([[1, 1, 1, 0, 0]])

    # Build logits that put a huge value on the correct next token at the two
    # valid label positions -> near-zero loss there.
    logits = torch.zeros(1, 5, vocab, dtype=torch.float32)
    logits[0, 0, 6] = 50.0  # position 0 predicts label 6
    logits[0, 1, 7] = 50.0  # position 1 predicts label 7
    # Positions 2,3 are masked-out labels; give them wrong/garbage logits to
    # prove they are excluded.
    logits[0, 2, 3] = 50.0
    logits[0, 3, 9] = 50.0

    model = ConstantLogitsModel(logits)
    result = evaluate.evaluate_language_modeling(
        model, [{"input_ids": input_ids, "attention_mask": attention_mask}], "cpu"
    )

    assert result["token_count"] == 2  # only the two unmasked label positions
    assert result["loss"] == pytest.approx(0.0, abs=1e-4)
    assert result["perplexity"] == pytest.approx(1.0, abs=1e-3)


# --------------------------------------------------------------------------- #
# (c) split disjointness assertion fires on injected duplicate
# --------------------------------------------------------------------------- #


def test_split_disjointness_fires_on_duplicate() -> None:
    shared = data.Document.from_text("a shared line that leaks across splits")
    train_only = data.Document.from_text("train unique")
    dev_only = data.Document.from_text("dev unique")

    good = {"train": (train_only,), "dev": (dev_only,), "blind": ()}
    data.assert_splits_disjoint(good)  # no raise

    leaked = {"train": (train_only, shared), "dev": (dev_only, shared), "blind": ()}
    with pytest.raises(ValueError, match="leakage"):
        data.assert_splits_disjoint(leaked)


def test_dedupe_across_splits_removes_leakage() -> None:
    shared = data.Document.from_text("shared")
    raw = {
        "train": [data.Document.from_text("t1"), shared],
        "dev": [data.Document.from_text("d1"), shared],
        "blind": [data.Document.from_text("b1"), shared],
    }
    deduped = data._dedupe_across_splits(raw)
    # Priority is (blind, dev, train): blind keeps `shared`, others drop it.
    assert shared in deduped["blind"]
    assert shared not in deduped["dev"]
    assert shared not in deduped["train"]
    data.assert_splits_disjoint(deduped)


# --------------------------------------------------------------------------- #
# (d) manifest verify fails closed after mutation
# --------------------------------------------------------------------------- #


def _tiny_packed_corpus() -> data.PackedCorpus:
    splits = data.CorpusSplits(
        train=tuple(data.Document.from_text(f"train line {i}") for i in range(20)),
        dev=tuple(data.Document.from_text(f"dev line {i}") for i in range(6)),
        blind=tuple(data.Document.from_text(f"blind line {i}") for i in range(6)),
    )
    policy = data.PackingPolicy(sequence_length=8)
    return data.PackedCorpus(splits, FakeTokenizer(), policy)


def test_manifest_verify_passes_then_fails_after_mutation(tmp_path: Any) -> None:
    corpus = _tiny_packed_corpus()
    manifest = data.build_manifest("unit-test", corpus, config_name="wikitext-2-raw-v1")
    path = data.write_manifest("unit-test", manifest, output_root=str(tmp_path))

    # Untouched manifest verifies.
    verified = data.verify_manifest(path)
    assert verified["name"] == "unit-test"

    # Mutating any field breaks the sealed hash -> fail closed.
    mutated = dict(manifest)
    mutated["sequence_length"] = 999
    import json

    path.write_text(json.dumps(mutated, indent=2, sort_keys=True), encoding="utf-8")
    with pytest.raises(ValueError, match="integrity check failed"):
        data.verify_manifest(path)


def test_manifest_missing_hash_fails_closed(tmp_path: Any) -> None:
    import json

    path = tmp_path / "data-manifest.json"
    path.write_text(json.dumps({"name": "x"}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        data.verify_manifest(path)


# --------------------------------------------------------------------------- #
# (e) deterministic batch order
# --------------------------------------------------------------------------- #


def test_deterministic_batch_order() -> None:
    corpus = _tiny_packed_corpus()

    def collect() -> list[tuple[list[list[int]], list[list[int]]]]:
        out = []
        for batch in corpus.iter_batches("train", batch_size=2):
            out.append((batch["input_ids"].tolist(), batch["attention_mask"].tolist()))
        return out

    first = collect()
    second = collect()
    assert first == second
    # All packed sequences are full length with all-ones masks.
    for input_ids, mask in first:
        for row in input_ids:
            assert len(row) == 8
        assert all(all(v == 1 for v in row) for row in mask)


def test_paired_lm_compare_reports_degradation() -> None:
    dense = {"loss": 2.0, "perplexity": math.exp(2.0)}
    candidate = {"loss": 2.5, "perplexity": math.exp(2.5)}
    cmp = evaluate.paired_lm_compare(dense, candidate)
    assert cmp["absolute_loss_degradation"] == pytest.approx(0.5)
    assert cmp["relative_loss_degradation"] == pytest.approx(1.25)
    assert cmp["metric_direction"] == "lower_is_better"
    # The note must frame perplexity as lower-is-better and disclaim "accuracy".
    assert "lower-is-better" in cmp["note"].lower()
    assert "not accuracy" in cmp["note"].lower()
