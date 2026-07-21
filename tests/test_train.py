"""Fast CPU tests for the Stage 1 + progressive Stage 2 training loop.

These use a tiny untied LlamaForCausalLM (so the real MiniCPM adapter applies)
and a tiny fixed overfit batch. They prove the loop runs, loss can decrease
(Rung 2 overfit diagnostic), phase scheduling is correct, guards fire, and
checkpoints save/resume. No network, no 1B model.
"""

from __future__ import annotations

import pytest
import torch

from binary_llm.adapters.contracts import ActiveRepresentation
from blm_ext import train
from blm_ext.adapter import MiniCPM5_1BAdapter


def _tiny_model():
    from transformers import LlamaConfig, LlamaForCausalLM

    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    return LlamaForCausalLM(cfg)


def _fixed_batch_factory():
    torch.manual_seed(123)
    ids = torch.randint(0, 64, (2, 16))
    mask = torch.ones_like(ids)

    def factory():
        # a single fixed batch per epoch -> overfit signal
        yield {"input_ids": ids, "attention_mask": mask}

    return factory


def _tiny_cfg(**kw):
    base = dict(
        phase_count=2,
        phase_index_convention="0..1",
        schedule_kind="paper_exponential",
        stage1_steps=40,
        stage2_steps_per_phase=25,
        stage1_lr=5e-2,
        stage2_weight_lr=5e-3,
        stage2_scale_lr=5e-2,
        grad_accum=1,
        seq_len=16,
        microbatch=1,
        gradient_checkpointing=False,
        seed=0,
    )
    base.update(kw)
    return train.TrainConfig(**base)


def test_phase_ts_matches_schedule():
    cfg = _tiny_cfg(phase_count=4, phase_index_convention="0..3")
    ts = train.phase_ts(cfg)
    assert len(ts) == 4
    assert ts[0] == 0.0  # paper exponential at index 0
    assert all(b >= a for a, b in zip(ts, ts[1:]))  # monotonic increasing


def test_convert_then_views_run():
    model = _tiny_model()
    adapter = MiniCPM5_1BAdapter()
    train.convert_model(model, adapter, _tiny_cfg())
    from binary_llm.adapters.linear import BinaryLinear

    n = sum(isinstance(m, BinaryLinear) for m in model.modules())
    assert n == 2 * 7  # 2 layers x 7 llama linears


def test_stage1_overfit_reduces_loss():
    model = _tiny_model()
    adapter = MiniCPM5_1BAdapter()
    train.convert_model(model, adapter, _tiny_cfg())
    ref: dict[str, float] = {}
    logs = train.train_stage1(model, adapter, _fixed_batch_factory(), _tiny_cfg(), "cpu", ref)
    assert len(logs) == 40
    assert all(step.loss == step.loss for step in logs)  # finite
    # Overfit diagnostic: with the explicit activation transform, scale learning
    # should reduce the fixed-batch loss below its starting value.
    assert min(step.loss for step in logs) < logs[0].loss


def test_full_run_training_completes_and_reduces_loss(tmp_path):
    model = _tiny_model()
    adapter = MiniCPM5_1BAdapter()
    cfg = _tiny_cfg()
    train.convert_model(model, adapter, cfg)

    fixed = _fixed_batch_factory()

    def eval_fn(m):
        # held-out proxy = loss on the fixed batch in current view
        m.eval()
        with torch.no_grad():
            batch = next(iter(fixed()))
            loss = train._lm_loss(m, batch, "cpu")
        m.train()
        return float(loss.item())

    result = train.run_training(
        model,
        adapter,
        fixed,
        cfg,
        "cpu",
        eval_fn=eval_fn,
        checkpoint_dir=tmp_path,
    )
    assert len(result.stage1_logs) == 40
    assert set(result.stage2_logs.keys()) == {0, 1}
    assert "final_sign_heldout_loss" in result.boundary_losses
    assert "pre_transition_training_view" in result.boundary_losses
    assert "post_transition_progressive_phase0" in result.boundary_losses
    # checkpoints written (one per phase, rolling retention keeps last few)
    assert len(list(tmp_path.glob("ckpt_*.pt"))) >= 1
    # Overfit diagnostic: Stage 2 (which trains the latent weights directly)
    # should drive some step below the initial Stage 1 loss.
    stage1_start = result.stage1_logs[0]["loss"]
    stage2_min = min(step["loss"] for phase in result.stage2_logs.values() for step in phase)
    assert stage2_min < stage1_start


def test_checkpoint_save_and_resume(tmp_path):
    model = _tiny_model()
    adapter = MiniCPM5_1BAdapter()
    cfg = _tiny_cfg()
    train.convert_model(model, adapter, cfg)
    adapter.set_active_representation(
        model, ActiveRepresentation.PROGRESSIVE, progression_parameter=0.5
    )
    opt = torch.optim.AdamW(train._param_groups_stage2(model, cfg))
    info = train.save_checkpoint(
        model,
        opt,
        out_dir=tmp_path,
        stage="stage2",
        phase_index=0,
        progression_parameter=0.5,
        cfg=cfg,
    )
    assert info["sha256"]

    # Fresh model; resume and confirm a body weight matches.
    fresh = _tiny_model()
    adapter.replace_linears(
        fresh,
        __import__(
            "binary_llm.adapters.linear", fromlist=["ConfiguredBinaryLinearFactory"]
        ).ConfiguredBinaryLinearFactory(train.build_binary_linear_config(cfg)),
    )
    payload = train.load_checkpoint(info["path"], fresh)
    assert payload["phase_index"] == 0
    assert payload["config_hash"] == cfg.config_hash()
    ref_sd = model.state_dict()
    new_sd = fresh.state_dict()
    key = next(k for k in ref_sd if k.endswith("self_attn.q_proj.weight"))
    assert torch.equal(ref_sd[key], new_sd[key])


def test_lean_checkpoint_roundtrips_trained_tensors(tmp_path):
    # A lean checkpoint stores only trained tensors (body weights + scales). It
    # must reload correctly onto a FRESH convert-from-init model (strict=False),
    # restoring the trained body weight while leaving frozen tensors intact.
    model = _tiny_model()
    adapter = MiniCPM5_1BAdapter()
    cfg = _tiny_cfg()
    train.convert_model(model, adapter, cfg)
    adapter.set_active_representation(
        model, ActiveRepresentation.PROGRESSIVE, progression_parameter=0.5
    )
    # perturb a trained body weight so it differs from init
    key = next(k for k in model.state_dict() if k.endswith("self_attn.q_proj.weight"))
    with torch.no_grad():
        model.state_dict()[key].add_(0.123)
    info = train.save_checkpoint(
        model,
        None,
        out_dir=tmp_path,
        stage="stage2",
        phase_index=0,
        progression_parameter=0.5,
        cfg=cfg,
        keep_last=1,
        lean=True,
        include_optimizer=False,
    )
    assert info["lean"] is True
    # lean checkpoint must be much smaller than a full one
    full = train.save_checkpoint(
        model,
        None,
        out_dir=tmp_path / "full",
        stage="stage2",
        phase_index=0,
        progression_parameter=0.5,
        cfg=cfg,
        lean=False,
    )
    assert info["bytes"] < full["bytes"]

    fresh = _tiny_model()
    from binary_llm.adapters.linear import ConfiguredBinaryLinearFactory

    adapter.replace_linears(
        fresh, ConfiguredBinaryLinearFactory(train.build_binary_linear_config(cfg))
    )
    payload = train.load_checkpoint(info["path"], fresh)
    # only recoverable frozen tensors may be missing; no unexpected keys
    assert not payload["unexpected_keys"]
    assert all(
        any(sub in k for sub in train._RECOVERABLE_SUBSTRINGS) for k in payload["missing_keys"]
    )
    torch.testing.assert_close(model.state_dict()[key], fresh.state_dict()[key])


def test_catastrophic_loss_guard_fires():
    model = _tiny_model()
    adapter = MiniCPM5_1BAdapter()
    cfg = _tiny_cfg(stage1_lr=1e9, stage1_steps=10, catastrophic_loss_multiple=2.0)
    train.convert_model(model, adapter, cfg)
    # Fail-closed: either the loss guard trips (FloatingPointError) or the scale
    # blows up to a non-positive/inf value that the scale primitive rejects
    # (ValueError). Both are acceptable hard stops; silent divergence is not.
    with pytest.raises((FloatingPointError, ValueError)):
        train.train_stage1(model, adapter, _fixed_batch_factory(), cfg, "cpu", {})
