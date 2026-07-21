"""Stage 1 (scale learning) + Stage 2 (progressive binarization) training.

First-principles structure
--------------------------
The dense model is converted so its attention/FFN linears become
:class:`BinaryLinear` modules with four views. Training then proceeds:

1. **Stage 1 — scale learning.** In the ``TRAINING`` view only the per-input
   channel scales are trainable; the frozen dense weight is binarized through a
   sign view with a declared straight-through / detached estimator. The scales
   learn to make the binarized weight a good approximation.
2. **Transition.** Held-out loss is measured immediately before and after the
   switch to the progressive view so the transition cost is explicit.
3. **Stage 2 — progressive binarization.** In the ``PROGRESSIVE`` view the
   latent weights and learned row scales are trainable. The operator
   ``tanh(t*x)/tanh(t)`` sharpens from a smooth approximation toward a hard sign
   as ``t`` grows across phases; at every phase boundary we evaluate held-out
   loss and checkpoint resumable state.

The loop is deliberately budgeted (steps / tokens / phases are all caller
supplied) so a tiny modified-development smoke and a larger reference run share
one code path. Nothing here claims a paper result; it produces evidence.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from binary_llm.adapters.contracts import ActiveRepresentation
from binary_llm.adapters.linear import (
    BinaryLinear,
    BinaryLinearConfig,
    ConfiguredBinaryLinearFactory,
)
from binary_llm.math import (
    PhaseIndexConvention,
    ProgressionScheduleConfig,
    ProgressiveOperatorConfig,
    progression_parameters,
)

_ROW_SCALE_SUFFIX = "dual_scale.learned.value"
_INPUT_SCALE_SUFFIX = "input_scale.raw_scale"


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """Every material training/operator choice, recorded into evidence."""

    # operator / conversion
    scale_parameterization: str = "positive_exp"
    # Stage 1 is only meaningful with the explicit activation transform: with a
    # positive input scale, sign(W/s) == sign(W), so in weight_only mode the
    # training-view forward is invariant to the scale and Stage 1 cannot learn.
    training_activation_mode: str = "explicit_activation_transform"
    stage1_gradient_estimator: str = "identity_ste"
    analytical_scale_gradient: str = "detached"
    zero_sign_rule: str = "positive"
    operator_precision: str = "fp32"
    # schedule
    phase_count: int = 4
    phase_index_convention: str = "0..3"
    schedule_kind: str = "paper_exponential"
    # optimization
    stage1_steps: int = 50
    stage2_steps_per_phase: int = 50
    stage1_lr: float = 1e-3
    stage2_weight_lr: float = 1e-4
    stage2_scale_lr: float = 1e-3
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    seq_len: int = 512
    microbatch: int = 1
    grad_accum: int = 8
    seed: int = 0
    # stability
    catastrophic_loss_multiple: float = 20.0
    gradient_checkpointing: bool = True
    # checkpointing (disk-economy for a 1B model on a bounded volume)
    # lean = save only trained tensors (body latent weights + scales); the frozen
    # embeddings/head/norms and dense_reference buffers are recoverable from the
    # sealed snapshot on a fresh convert, so they are omitted and reloaded via a
    # strict=False load. This shrinks a ~6 GB full checkpoint to ~1.4 GB.
    checkpoint_lean: bool = True
    checkpoint_keep_last: int = 1
    checkpoint_include_optimizer: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def config_hash(self) -> str:
        return hashlib.sha256(
            json.dumps(self.to_dict(), sort_keys=True).encode("utf-8")
        ).hexdigest()


def build_binary_linear_config(cfg: TrainConfig) -> BinaryLinearConfig:
    return BinaryLinearConfig(
        scale_parameterization=cfg.scale_parameterization,
        training_activation_mode=cfg.training_activation_mode,
        stage1_gradient_estimator=cfg.stage1_gradient_estimator,
        progressive_operator=ProgressiveOperatorConfig(
            precision=cfg.operator_precision,
            analytical_scale_gradient=cfg.analytical_scale_gradient,
        ),
        zero_sign_rule=cfg.zero_sign_rule,
    )


def convert_model(model: nn.Module, adapter: Any, cfg: TrainConfig) -> nn.Module:
    """Replace declared attention/FFN linears with BinaryLinear modules."""

    factory = ConfiguredBinaryLinearFactory(build_binary_linear_config(cfg))
    adapter.replace_linears(model, factory)
    n = sum(isinstance(m, BinaryLinear) for m in model.modules())
    if n == 0:
        raise ValueError("conversion replaced no linears")
    return model


def phase_ts(cfg: TrainConfig) -> tuple[float, ...]:
    """Return the progression parameter t for each phase."""

    # PhaseIndexConvention is a zero/one-based flag whose enum values are the
    # fixed strings "0..19"/"1..20"; map our per-run convention by its leading
    # index (0 -> zero-based, otherwise one-based).
    convention = (
        PhaseIndexConvention.ZERO_BASED
        if str(cfg.phase_index_convention).startswith("0")
        else PhaseIndexConvention.ONE_BASED
    )
    schedule = ProgressionScheduleConfig(
        schedule=cfg.schedule_kind,
        phase_index=convention,
    )
    return progression_parameters(schedule, phase_count=cfg.phase_count)


# --------------------------------------------------------------------------- #
# Training helpers
# --------------------------------------------------------------------------- #


def _lm_loss(model: nn.Module, batch: dict[str, torch.Tensor], device: Any) -> torch.Tensor:
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    labels = input_ids.clone()
    out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
    return out.loss


def _cycle(iterable_factory) -> Iterator[dict[str, torch.Tensor]]:
    """Infinite deterministic cycle over freshly created batch iterators."""

    while True:
        yield from iterable_factory()


def _trainable_params(model: nn.Module) -> list[nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]


def _param_groups_stage2(model: nn.Module, cfg: TrainConfig) -> list[dict[str, Any]]:
    weights, scales = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.endswith(_ROW_SCALE_SUFFIX):
            scales.append(p)
        else:
            weights.append(p)
    groups = []
    if weights:
        groups.append({"params": weights, "lr": cfg.stage2_weight_lr})
    if scales:
        groups.append({"params": scales, "lr": cfg.stage2_scale_lr})
    return groups


@dataclass
class StepLog:
    step: int
    loss: float
    grad_norm: float


def _run_optimization(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    batches: Iterator[dict[str, torch.Tensor]],
    *,
    n_steps: int,
    cfg: TrainConfig,
    device: Any,
    stage: str,
    initial_loss_ref: dict[str, float],
) -> list[StepLog]:
    """Run ``n_steps`` optimizer steps with grad accumulation + guards."""

    logs: list[StepLog] = []
    model.train()
    for step in range(n_steps):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(cfg.grad_accum):
            batch = next(batches)
            loss = _lm_loss(model, batch, device) / cfg.grad_accum
            loss.backward()
            step_loss += float(loss.item())
        if not (step_loss == step_loss and abs(step_loss) != float("inf")):
            raise FloatingPointError(f"{stage}: non-finite loss at step {step}: {step_loss}")
        ref = initial_loss_ref.setdefault(stage, step_loss)
        if step_loss > cfg.catastrophic_loss_multiple * max(ref, 1e-6):
            raise FloatingPointError(
                f"{stage}: catastrophic loss {step_loss:.3f} > "
                f"{cfg.catastrophic_loss_multiple}x initial {ref:.3f} at step {step}"
            )
        grad_norm = torch.nn.utils.clip_grad_norm_(_trainable_params(model), cfg.grad_clip)
        optimizer.step()
        logs.append(StepLog(step=step, loss=step_loss, grad_norm=float(grad_norm)))
    return logs


# --------------------------------------------------------------------------- #
# Checkpointing (content-addressed, rolling retention)
# --------------------------------------------------------------------------- #


def _rng_state() -> dict[str, Any]:
    state = {"torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


# Substrings identifying frozen tensors that are recoverable from a fresh
# convert-from-snapshot and therefore omitted from a lean checkpoint.
_RECOVERABLE_SUBSTRINGS = ("embed_tokens", "lm_head", "norm", "dense_reference")


def _lean_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return only the trained tensors: body latent weights + scales.

    Everything matched by :data:`_RECOVERABLE_SUBSTRINGS` (token embedding, LM
    head, normalization, and the dense_reference buffers) is frozen and identical
    to a freshly converted-from-snapshot model, so it is omitted here and restored
    by a strict=False load onto a fresh convert.
    """

    return {
        name: param.detach().cpu()
        for name, param in model.named_parameters()
        if not any(sub in name for sub in _RECOVERABLE_SUBSTRINGS)
    }


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    *,
    out_dir: Path,
    stage: str,
    phase_index: int,
    progression_parameter: float | None,
    cfg: TrainConfig,
    extra: dict[str, Any] | None = None,
    keep_last: int = 3,
    lean: bool = False,
    include_optimizer: bool = True,
) -> dict[str, Any]:
    """Save a checkpoint and prune to the last ``keep_last``.

    When ``lean`` only the trained tensors are stored (see :func:`_lean_state`);
    when ``include_optimizer`` is false the optimizer moments are dropped. Both
    default to the full, resumable behavior so existing callers/tests are
    unaffected; the training loop passes the lean/disk-economy settings from
    :class:`TrainConfig`.
    """

    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": _lean_state(model) if lean else model.state_dict(),
        "model_state_lean": lean,
        "optimizer_state": (
            optimizer.state_dict() if (optimizer is not None and include_optimizer) else None
        ),
        "rng_state": _rng_state(),
        "stage": stage,
        "phase_index": phase_index,
        "progression_parameter": progression_parameter,
        "config": cfg.to_dict(),
        "config_hash": cfg.config_hash(),
    }
    if extra:
        payload["extra"] = extra
    tmp = out_dir / f".ckpt_{stage}_p{phase_index}.tmp"
    torch.save(payload, tmp)
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    final = out_dir / f"ckpt_{stage}_p{phase_index}_{digest[:12]}.pt"
    tmp.replace(final)
    # rolling retention: keep only the most recent keep_last checkpoints
    ckpts = sorted(out_dir.glob("ckpt_*.pt"), key=lambda p: p.stat().st_mtime)
    for old in ckpts[: -keep_last if keep_last > 0 else None]:
        old.unlink()
    return {
        "path": str(final),
        "sha256": digest,
        "stage": stage,
        "phase_index": phase_index,
        "lean": lean,
        "bytes": final.stat().st_size,
    }


def load_checkpoint(
    path: str | Path, model: nn.Module, optimizer: torch.optim.Optimizer | None = None
) -> dict[str, Any]:
    """Load a checkpoint onto ``model`` (strict=False to allow lean checkpoints).

    A lean checkpoint omits the frozen recoverable tensors, so the target model
    MUST already be a fresh convert-from-snapshot (which supplies those tensors).
    The returned payload includes ``missing_keys``/``unexpected_keys`` for
    transparency; unexpected keys always fail closed.
    """

    payload = torch.load(path, map_location="cpu", weights_only=False)
    result = model.load_state_dict(payload["model_state"], strict=False)
    if result.unexpected_keys:
        raise ValueError(f"checkpoint has unexpected keys: {result.unexpected_keys[:8]}")
    if payload.get("model_state_lean"):
        # Only recoverable frozen tensors may be missing from a lean checkpoint.
        offenders = [
            k for k in result.missing_keys if not any(sub in k for sub in _RECOVERABLE_SUBSTRINGS)
        ]
        if offenders:
            raise ValueError(f"lean checkpoint missing trained tensors: {offenders[:8]}")
    elif result.missing_keys:
        raise ValueError(f"checkpoint missing keys: {result.missing_keys[:8]}")
    if optimizer is not None and payload.get("optimizer_state") is not None:
        optimizer.load_state_dict(payload["optimizer_state"])
    payload["missing_keys"] = list(result.missing_keys)
    payload["unexpected_keys"] = list(result.unexpected_keys)
    return payload


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #


@dataclass
class TrainingResult:
    config: dict[str, Any]
    phase_ts: list[float]
    stage1_logs: list[dict[str, Any]] = field(default_factory=list)
    stage2_logs: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    boundary_losses: dict[str, float] = field(default_factory=dict)
    checkpoints: list[dict[str, Any]] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    peak_gpu_gb: float = 0.0


def train_stage1(
    model: nn.Module,
    adapter: Any,
    train_batches_factory,
    cfg: TrainConfig,
    device: Any,
    initial_loss_ref: dict[str, float],
) -> list[StepLog]:
    adapter.set_active_representation(model, ActiveRepresentation.TRAINING)
    params = _trainable_params(model)
    if not params:
        raise ValueError("stage 1 has no trainable parameters (expected input scales)")
    optimizer = torch.optim.AdamW(params, lr=cfg.stage1_lr, weight_decay=cfg.weight_decay)
    batches = _cycle(train_batches_factory)
    return _run_optimization(
        model,
        optimizer,
        batches,
        n_steps=cfg.stage1_steps,
        cfg=cfg,
        device=device,
        stage="stage1",
        initial_loss_ref=initial_loss_ref,
    )


def train_progressive(
    model: nn.Module,
    adapter: Any,
    train_batches_factory,
    cfg: TrainConfig,
    device: Any,
    initial_loss_ref: dict[str, float],
    *,
    eval_fn=None,
    checkpoint_dir: Path | None = None,
    result: TrainingResult | None = None,
) -> dict[int, list[StepLog]]:
    ts = phase_ts(cfg)
    # Establish the progressive trainable set once, then build one optimizer so
    # Adam moments persist across phases (continuous optimization).
    adapter.set_active_representation(
        model, ActiveRepresentation.PROGRESSIVE, progression_parameter=ts[0]
    )
    optimizer = torch.optim.AdamW(_param_groups_stage2(model, cfg), weight_decay=cfg.weight_decay)
    batches = _cycle(train_batches_factory)
    per_phase: dict[int, list[StepLog]] = {}
    for phase_index, t in enumerate(ts):
        adapter.set_active_representation(
            model, ActiveRepresentation.PROGRESSIVE, progression_parameter=t
        )
        logs = _run_optimization(
            model,
            optimizer,
            batches,
            n_steps=cfg.stage2_steps_per_phase,
            cfg=cfg,
            device=device,
            stage=f"stage2_phase{phase_index}",
            initial_loss_ref=initial_loss_ref,
        )
        per_phase[phase_index] = logs
        if eval_fn is not None:
            held = eval_fn(model)
            if result is not None:
                result.boundary_losses[f"phase{phase_index}_heldout_loss"] = held
        if checkpoint_dir is not None:
            ckpt = save_checkpoint(
                model,
                optimizer,
                out_dir=checkpoint_dir,
                stage="stage2",
                phase_index=phase_index,
                progression_parameter=t,
                cfg=cfg,
                keep_last=cfg.checkpoint_keep_last,
                lean=cfg.checkpoint_lean,
                include_optimizer=cfg.checkpoint_include_optimizer,
            )
            if result is not None:
                result.checkpoints.append(ckpt)
    return per_phase


def _logs_to_dicts(logs: Iterable[StepLog]) -> list[dict[str, Any]]:
    return [asdict(x) for x in logs]


def run_training(
    model: nn.Module,
    adapter: Any,
    train_batches_factory,
    cfg: TrainConfig,
    device: Any,
    *,
    eval_fn=None,
    checkpoint_dir: Path | None = None,
) -> TrainingResult:
    """Full Stage 1 -> transition -> Stage 2 progressive path with evidence."""

    torch.manual_seed(cfg.seed)
    if cfg.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        # Non-reentrant checkpointing is required here: only a small set of
        # parameters (input scales in Stage 1) are trainable and the token
        # embedding is frozen, so the hidden states entering each checkpointed
        # block do NOT require grad. Reentrant checkpointing severs the backward
        # graph in that case ("element 0 ... does not require grad"). Non-reentrant
        # checkpointing tracks grad through the trainable *parameters* inside the
        # block regardless of input requires_grad. We also register the standard
        # input-require-grads hook (as HF/PEFT do for frozen-embedding training).
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        if hasattr(model, "config"):
            model.config.use_cache = False

    result = TrainingResult(config=cfg.to_dict(), phase_ts=list(phase_ts(cfg)))
    initial_loss_ref: dict[str, float] = {}
    started = time.time()

    # Stage 1
    s1 = train_stage1(model, adapter, train_batches_factory, cfg, device, initial_loss_ref)
    result.stage1_logs = _logs_to_dicts(s1)

    # Transition: measure held-out loss right before and after the view switch.
    if eval_fn is not None:
        adapter.set_active_representation(model, ActiveRepresentation.TRAINING)
        result.boundary_losses["pre_transition_training_view"] = eval_fn(model)
        adapter.set_active_representation(
            model, ActiveRepresentation.PROGRESSIVE, progression_parameter=phase_ts(cfg)[0]
        )
        result.boundary_losses["post_transition_progressive_phase0"] = eval_fn(model)

    # Stage 2
    s2 = train_progressive(
        model,
        adapter,
        train_batches_factory,
        cfg,
        device,
        initial_loss_ref,
        eval_fn=eval_fn,
        checkpoint_dir=checkpoint_dir,
        result=result,
    )
    result.stage2_logs = {k: _logs_to_dicts(v) for k, v in s2.items()}

    # Final sign view held-out loss
    adapter.set_active_representation(model, ActiveRepresentation.SIGN)
    if eval_fn is not None:
        result.boundary_losses["final_sign_heldout_loss"] = eval_fn(model)

    result.elapsed_seconds = time.time() - started
    if (
        isinstance(device, str)
        and device.startswith("cuda")
        or getattr(device, "type", "") == "cuda"
    ):
        result.peak_gpu_gb = torch.cuda.max_memory_allocated() / 1e9
    return result


def persist_training_result(result: TrainingResult, *, path: str | Path) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(asdict(result), indent=2, sort_keys=True, default=str), encoding="utf-8"
    )
    return str(p)


__all__ = [
    "StepLog",
    "TrainConfig",
    "TrainingResult",
    "build_binary_linear_config",
    "convert_model",
    "load_checkpoint",
    "persist_training_result",
    "phase_ts",
    "run_training",
    "save_checkpoint",
    "train_progressive",
    "train_stage1",
]
