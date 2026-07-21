"""Fast, network-free CPU test for the export/verify run script.

This drives the exact functions the ``scripts/export_verify_run.py`` CLI uses
(factored to be argparse-free and snapshot-agnostic) on a TINY untied
``LlamaForCausalLM`` so the real :class:`MiniCPM5_1BAdapter` applies. It:

1. converts a tiny dense model, runs a couple of Stage-1 + Stage-2 steps,
2. saves a checkpoint through :func:`blm_ext.train.save_checkpoint`,
3. exercises checkpoint -> export -> reload -> parity via
   :func:`export_verify_from_checkpoint`,

then asserts byte accounting is internally consistent, the reload is runnable,
and parity is within tolerance. No 1B model, no snapshot, no GPU, no download.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import torch

from binary_llm.adapters.contracts import ActiveRepresentation
from blm_ext import train
from blm_ext.adapter import MiniCPM5_1BAdapter


def _load_script_module():
    """Import ``scripts/export_verify_run.py`` by path (scripts is not a package)."""

    path = Path(__file__).resolve().parents[1] / "scripts" / "export_verify_run.py"
    spec = importlib.util.spec_from_file_location("export_verify_run", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


EVR = _load_script_module()


# ---------------------------------------------------------------------------
# Tiny fixtures (match the untied Llama shape called for by the task)
# ---------------------------------------------------------------------------
def _tiny_config():
    from transformers import LlamaConfig

    return LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )


def _dense_model_factory(seed: int = 0):
    def factory():
        from transformers import LlamaForCausalLM

        torch.manual_seed(seed)
        return LlamaForCausalLM(_tiny_config())

    return factory


def _tiny_cfg():
    return train.TrainConfig(
        phase_count=2,
        phase_index_convention="0..1",
        schedule_kind="paper_exponential",
        stage1_steps=3,
        stage2_steps_per_phase=2,
        stage1_lr=5e-2,
        stage2_weight_lr=5e-3,
        stage2_scale_lr=5e-2,
        grad_accum=1,
        seq_len=16,
        microbatch=1,
        gradient_checkpointing=False,
        seed=0,
    )


def _fixed_batch_factory():
    torch.manual_seed(123)
    ids = torch.randint(0, 64, (2, 16))
    mask = torch.ones_like(ids)

    def factory():
        yield {"input_ids": ids, "attention_mask": mask}

    return factory


class _CharTokenizer:
    """Deterministic tokenizer mapping characters into the tiny vocab (<64)."""

    def __call__(self, text: str, return_tensors: str = "pt"):
        ids = [1] + [(ord(c) % 62) + 1 for c in text]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}


def _train_and_checkpoint(tmp_path: Path) -> tuple[str, MiniCPM5_1BAdapter]:
    """Convert + briefly train a tiny model and save a real checkpoint payload."""

    adapter = MiniCPM5_1BAdapter()
    cfg = _tiny_cfg()
    model = _dense_model_factory(seed=0)()
    train.convert_model(model, adapter, cfg)

    ref: dict[str, float] = {}
    train.train_stage1(model, adapter, _fixed_batch_factory(), cfg, "cpu", ref)
    train.train_progressive(model, adapter, _fixed_batch_factory(), cfg, "cpu", ref)

    # Saving in the SIGN view is harmless: the saved weights are view-independent.
    adapter.set_active_representation(model, ActiveRepresentation.SIGN)
    info = train.save_checkpoint(
        model,
        None,
        out_dir=tmp_path / "ckpts",
        stage="stage2",
        phase_index=1,
        progression_parameter=None,
        cfg=cfg,
    )
    return info["path"], adapter


# ---------------------------------------------------------------------------
# Config reconstruction round-trips exactly
# ---------------------------------------------------------------------------
def test_reconstruct_train_config_roundtrip(tmp_path):
    checkpoint_path, _ = _train_and_checkpoint(tmp_path)
    payload = EVR.read_checkpoint_payload(checkpoint_path)
    cfg = EVR.reconstruct_train_config(payload)
    assert cfg.config_hash() == payload["config_hash"]
    assert cfg.to_dict() == payload["config"]


def test_reconstruct_train_config_detects_tamper(tmp_path):
    import pytest

    checkpoint_path, _ = _train_and_checkpoint(tmp_path)
    payload = EVR.read_checkpoint_payload(checkpoint_path)
    payload["config"]["stage1_steps"] += 1  # config no longer matches stored hash
    with pytest.raises(ValueError, match="hash"):
        EVR.reconstruct_train_config(payload)


# ---------------------------------------------------------------------------
# Full end-to-end: checkpoint -> export -> reload -> parity
# ---------------------------------------------------------------------------
def test_export_verify_end_to_end(tmp_path):
    checkpoint_path, adapter = _train_and_checkpoint(tmp_path)
    out_dir = tmp_path / "pack"

    # Generous tolerances are intentional: this is a 2-layer *randomly initialised*
    # tiny model trained for only a handful of steps, so the embedding/LM-head Q4
    # rounding and the fp16 rounding of each per-row scale propagate through two
    # attention+FFN blocks. The reconstruction is still exact up to those documented
    # roundings; we assert agreement, not bit-identity.
    report, manifest = EVR.export_verify_from_checkpoint(
        checkpoint_path=checkpoint_path,
        adapter=adapter,
        dense_model_factory=_dense_model_factory(seed=7),
        tokenizer=_CharTokenizer(),
        out_dir=out_dir,
        device="cpu",
        prompts=["hello world", "abc", "def add"],
        group_size=128,
        logit_tolerance=5e-1,
        loss_tolerance=5e-1,
        max_new_tokens=3,
    )

    # (1) Byte accounting is internally consistent (export already asserts against the
    # on-disk sizes; re-check the arithmetic identities here for good measure).
    acc = report["byte_accounting"]
    parts = (
        acc["packed_binary_payload_bytes"]
        + acc["scale_bytes"]
        + acc["q4_exclusion_bytes"]
        + acc["metadata_bytes"]
        + acc["indices_padding_bytes"]
    )
    assert parts == acc["total_artifact_bytes"]
    assert acc["metadata_bytes"] == acc["manifest_bytes"] + acc["q4_metadata_bytes"]
    assert acc["q4_exclusion_bytes"] == acc["q4_payload_bytes"] + acc["q4_scale_bytes"]
    on_disk = sum(p.stat().st_size for p in out_dir.iterdir() if p.is_file())
    assert on_disk == acc["total_artifact_bytes"]
    assert acc["compression_ratio"] > 1.0
    assert acc["dense_bytes"] > acc["total_artifact_bytes"]
    for key in EVR.REQUIRED_ACCOUNTING_KEYS:
        assert key in acc

    # (2) Reload produced a runnable model: parity ran forward + greedy generation on
    # every prompt through both the sign-active and the reloaded packed model.
    parity = report["parity"]
    assert len(parity["per_prompt"]) == 3
    for item in parity["per_prompt"]:
        assert len(item["reloaded_greedy_tokens"]) == 3
        assert len(item["reference_greedy_tokens"]) == 3

    # (3) Parity holds within tolerance.
    assert parity["within_tolerance"] is True
    assert parity["max_abs_logit_diff"] >= 0.0
    assert manifest.byte_accounting.total_artifact_bytes == acc["total_artifact_bytes"]


def test_export_verify_report_persists(tmp_path):
    checkpoint_path, adapter = _train_and_checkpoint(tmp_path)
    report, _ = EVR.export_verify_from_checkpoint(
        checkpoint_path=checkpoint_path,
        adapter=adapter,
        dense_model_factory=_dense_model_factory(seed=0),
        tokenizer=_CharTokenizer(),
        out_dir=tmp_path / "pack",
        device="cpu",
        prompts=["hello"],
        group_size=128,
        logit_tolerance=5e-1,
        loss_tolerance=5e-1,
        max_new_tokens=2,
    )
    report["run_name"] = "tiny-run"
    json_path = tmp_path / "out" / "tiny-run-export.json"
    written = EVR.persist_report(report, path=json_path)

    reloaded = json.loads(Path(written).read_text())
    assert reloaded["run_name"] == "tiny-run"
    assert reloaded["byte_accounting"]["total_artifact_bytes"] > 0
    assert reloaded["parity"]["within_tolerance"] is True
    assert reloaded["config_hash"] == report["config_hash"]


# ---------------------------------------------------------------------------
# Device guard never silently escalates to a busy GPU
# ---------------------------------------------------------------------------
def test_resolve_device_defaults_cpu():
    assert EVR.resolve_device("cpu").type == "cpu"


def test_resolve_device_rejects_unavailable_cuda():
    import pytest

    if torch.cuda.is_available():
        import pytest as _pytest

        _pytest.skip("CUDA is available; the unavailable-guard path cannot be exercised")
    with pytest.raises(RuntimeError, match="CUDA"):
        EVR.resolve_device("cuda")
