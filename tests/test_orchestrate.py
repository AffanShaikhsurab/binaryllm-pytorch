"""CPU tests for orchestration helpers (no model, no network)."""

from __future__ import annotations

import torch

from blm_ext import orchestrate
from blm_ext.data import CorpusSplits, Document, PackedCorpus, PackingPolicy


class _StubTokenizer:
    name_or_path = "stub"
    vocab_size = 64
    eos_token_id = 1
    bos_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        ids = [((ord(c) % 60) + 2) for c in text.split(" ")[0][:10]] or [2]
        return {"input_ids": ids}


def _corpus() -> PackedCorpus:
    docs = tuple(Document.from_text(f"word{i} more text here") for i in range(40))
    splits = CorpusSplits(train=docs, dev=docs[:8], blind=docs[:8])
    return PackedCorpus(splits, _StubTokenizer(), PackingPolicy(sequence_length=8))


def test_make_train_batch_factory_is_deterministic_and_shaped():
    corpus = _corpus()
    factory = orchestrate.make_train_batch_factory(corpus, seq_len=6, microbatch=2, max_chunks=4)
    b1 = [b["input_ids"].tolist() for b in factory()]
    b2 = [b["input_ids"].tolist() for b in factory()]
    assert b1 == b2  # deterministic replay
    for batch in factory():
        assert batch["input_ids"].shape[1] == 6
        assert batch["input_ids"].shape[0] <= 2
        assert torch.equal(batch["attention_mask"], torch.ones_like(batch["input_ids"]))


def test_compute_retention_flags_090_threshold():
    dense = {
        "benchmark_summary": {
            "arc_easy": {"primary_metric": "acc", "acc": 0.70, "acc_norm": 0.64},
            "hellaswag": {"primary_metric": "acc_norm", "acc": 0.37, "acc_norm": 0.45},
        },
        "perplexity": {"loss": 3.0, "perplexity": 20.0},
    }
    final_summary = {
        "arc_easy": {
            "primary_metric": "acc",
            "acc": 0.65,
            "acc_norm": 0.60,
            "primary_value": 0.65,
            "n_items": 200,
        },
        "hellaswag": {
            "primary_metric": "acc_norm",
            "acc": 0.30,
            "acc_norm": 0.36,
            "primary_value": 0.36,
            "n_items": 200,
        },
    }
    final_ppl = {"loss": 3.9, "perplexity": 49.4}
    out = orchestrate.compute_retention(dense, final_summary, final_ppl)
    arc = out["benchmarks"]["arc_easy"]
    assert abs(arc["retention"] - (0.65 / 0.70)) < 1e-9
    assert arc["passes_0p90"] is True  # 0.65 >= 0.63
    hs = out["benchmarks"]["hellaswag"]
    assert hs["passes_0p90"] is False  # 0.36 < 0.405
    assert out["perplexity"]["metric_direction"] == "lower_is_better"


def test_compute_retention_handles_missing_baseline():
    out = orchestrate.compute_retention(None, {}, {"loss": 1.0, "perplexity": 2.0})
    assert out == {"benchmarks": {}, "perplexity": {}}
