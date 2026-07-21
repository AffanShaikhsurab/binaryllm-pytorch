"""Export a trained BinaryLLM checkpoint to the 1-bit pack, reload, and verify parity.

First-principles rationale
--------------------------
A trained MiniCPM5-1B checkpoint (as written by :func:`blm_ext.train.save_checkpoint`)
carries the full :class:`~blm_ext.train.TrainConfig` in its payload, so the *exact*
conversion that produced the trained weights can be reconstructed deterministically.
This script rebuilds that conversion, loads the trained ``model_state``, switches the
model into its ``SIGN`` inference view, and then exercises the public export pack:

    dense sign view  --export_binary_model-->  {1-bit body + Q4 exclusions + manifest}
                     --load_binary_model----->  frozen reconstructed model
                     --verify_export_parity-->  logits / loss / greedy-token agreement

It prints and persists the exact byte accounting (dense vs. packed) and the parity
report. The binary body is exact up to fp16 rounding of the per-row scale and the
excluded tensors go through grouped Q4, so tiny logit/loss differences are expected
and bounded by the caller-supplied tolerances.

GPU safety
----------
The MiniCPM5-1B end-to-end path needs the GPU (which may be busy with a training job),
so device selection defaults to CPU and this module NEVER auto-selects CUDA. The core
logic is factored into importable, snapshot-agnostic functions so a tiny CPU model can
drive the whole export->reload->parity path in a unit test without argparse, a snapshot,
or the GPU.

Usage
-----
    export PYTHONPATH=src
    python scripts/export_verify_run.py my-run \
        --checkpoint "$BLM_STORE/output/minicpm5-1b/ckpt_stage2_p3_<sha>.pt"

Writes ``<store>/output/minicpm5-1b/<run_name>-export.json`` by default (store root
from ``BLM_STORE``; defaults to ``~/binaryllm-store``). Never commit the produced
weights; write only under the artifact store.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from binary_llm.adapters.contracts import ActiveRepresentation
from blm_ext import paths as blm_paths
from blm_ext import train
from blm_ext.adapter import (
    MINICPM5_1B_PARAMETER_COUNT,
    MiniCPM5_1BAdapter,
    sealed_identity_from_snapshot,
)
from blm_ext.export_pack import (
    ExportManifest,
    export_binary_model,
    load_binary_model,
    verify_export_parity,
)

DEFAULT_EXPERIMENT = "minicpm5-1b"
DEFAULT_OUTPUT_ROOT = blm_paths.output_root()
DEFAULT_SNAPSHOT = blm_paths.model_snapshot("minicpm5-1b")
DEFAULT_PROMPTS: tuple[str, ...] = (
    "The capital of France is",
    "In a shocking finding, scientists discovered that",
    "def add(a, b):",
)

# Byte-accounting keys the task requires in the persisted report. The manifest's
# accounting exposes a superset; we persist the whole dict but assert these exist.
REQUIRED_ACCOUNTING_KEYS: tuple[str, ...] = (
    "dense_bytes",
    "packed_binary_payload_bytes",
    "scale_bytes",
    "q4_exclusion_bytes",
    "metadata_bytes",
    "total_artifact_bytes",
    "compression_ratio",
)


# --------------------------------------------------------------------------- #
# Checkpoint -> config -> sign-active model
# --------------------------------------------------------------------------- #
def read_checkpoint_payload(checkpoint_path: str | Path) -> dict[str, Any]:
    """Load a ``save_checkpoint`` payload onto CPU (no GPU touch, no state load)."""

    return torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)


def reconstruct_train_config(payload: Mapping[str, Any]) -> train.TrainConfig:
    """Rebuild the exact :class:`TrainConfig` recorded in the checkpoint payload.

    ``save_checkpoint`` stores ``cfg.to_dict()`` (an ``asdict`` of the dataclass), so
    reconstruction is a faithful round-trip. When present, the stored ``config_hash``
    is re-validated so a mutated/mismatched config fails closed rather than silently
    reconstructing a different conversion than the one that produced the weights.
    """

    config = payload.get("config")
    if not isinstance(config, Mapping):
        raise ValueError("checkpoint payload is missing a 'config' mapping")
    cfg = train.TrainConfig(**dict(config))
    expected_hash = payload.get("config_hash")
    if expected_hash is not None and cfg.config_hash() != expected_hash:
        raise ValueError("reconstructed TrainConfig hash does not match the checkpoint")
    return cfg


def build_sign_active_model(
    dense_model_factory: Callable[[], nn.Module],
    adapter: Any,
    checkpoint_path: str | Path,
    cfg: train.TrainConfig,
    device: str | torch.device,
) -> nn.Module:
    """Build the trained model in its SIGN inference view.

    Steps mirror the training pipeline exactly: convert the dense linears to
    :class:`BinaryLinear` with the reconstructed config, load the trained
    ``model_state`` via :func:`train.load_checkpoint`, then select the ``SIGN`` view
    (the exact object the export pack is defined against).
    """

    model = dense_model_factory()
    train.convert_model(model, adapter, cfg)
    train.load_checkpoint(checkpoint_path, model)
    adapter.set_active_representation(model, ActiveRepresentation.SIGN)
    model.to(device)
    model.eval()
    return model


def collect_excluded_tensors(model: nn.Module, adapter: Any) -> dict[str, Tensor]:
    """Gather the excluded tensors (embeddings, LM head, norms) by adapter-declared name.

    The adapter's ``_excluded_parameter_roles`` is the single source of truth for which
    tensors are exported outside the 1-bit body; we return a detached CPU copy keyed by
    the exact parameter names the export pack validates against.
    """

    roles = adapter._excluded_parameter_roles(model)
    params = dict(model.named_parameters())
    missing = tuple(sorted(name for name in roles if name not in params))
    if missing:
        raise ValueError(f"excluded tensors missing from model state: {missing}")
    return {name: params[name].detach().cpu().clone() for name in roles}


def make_base_model_factory(
    dense_model_factory: Callable[[], nn.Module],
    adapter: Any,
    cfg: train.TrainConfig,
) -> Callable[[], nn.Module]:
    """Return a zero-arg factory that rebuilds a fresh dense model and converts it.

    :func:`load_binary_model` discards the float body weights entirely (they are
    replaced by frozen sign-reconstructed linears), but it needs a model whose module
    *paths* match the manifest. Reproducing the dense build + convert step guarantees
    the architecture matches regardless of what random weights the fresh model holds.
    """

    def factory() -> nn.Module:
        fresh = dense_model_factory()
        train.convert_model(fresh, adapter, cfg)
        return fresh

    return factory


# --------------------------------------------------------------------------- #
# Core end-to-end (argparse-free, snapshot-agnostic, importable by tests)
# --------------------------------------------------------------------------- #
def export_verify_from_checkpoint(
    *,
    checkpoint_path: str | Path,
    adapter: Any,
    dense_model_factory: Callable[[], nn.Module],
    tokenizer: Any,
    out_dir: str | Path,
    device: str | torch.device = "cpu",
    prompts: Sequence[str],
    group_size: int = 128,
    logit_tolerance: float = 1e-1,
    loss_tolerance: float = 1e-2,
    max_new_tokens: int = 4,
) -> tuple[dict[str, Any], ExportManifest]:
    """Run checkpoint -> export -> reload -> parity and return (report, manifest).

    This is the reusable heart of the script: it takes callables/objects rather than
    filesystem snapshots so both the real MiniCPM5-1B run and a tiny CPU unit test share
    one code path. It performs no GPU selection of its own; the caller owns ``device``.
    """

    payload = read_checkpoint_payload(checkpoint_path)
    cfg = reconstruct_train_config(payload)

    sign_model = build_sign_active_model(dense_model_factory, adapter, checkpoint_path, cfg, device)
    excluded = collect_excluded_tensors(sign_model, adapter)

    manifest = export_binary_model(sign_model, adapter, excluded, out_dir, group_size=group_size)

    base_factory = make_base_model_factory(dense_model_factory, adapter, cfg)
    reloaded = load_binary_model(out_dir, base_factory, reconstruct_dtype=torch.float32)
    reloaded.to(device)

    parity = verify_export_parity(
        sign_model,
        reloaded,
        tokenizer,
        device,
        list(prompts),
        logit_tolerance=logit_tolerance,
        loss_tolerance=loss_tolerance,
        max_new_tokens=max_new_tokens,
    )

    accounting = manifest.byte_accounting.as_dict()
    for key in REQUIRED_ACCOUNTING_KEYS:
        if key not in accounting:
            raise ValueError(f"byte accounting is missing required key: {key}")

    report: dict[str, Any] = {
        "checkpoint": str(Path(checkpoint_path)),
        "out_dir": str(Path(out_dir)),
        "device": str(device),
        "group_size": group_size,
        "config_hash": cfg.config_hash(),
        "train_config": cfg.to_dict(),
        "manifest_sha256": manifest.manifest_sha256,
        "schema_version": manifest.schema_version,
        "prompts": list(prompts),
        "byte_accounting": accounting,
        "parity": parity,
    }
    return report, manifest


def persist_report(report: Mapping[str, Any], *, path: str | Path) -> str:
    """Write the export/parity report to ``path`` as pretty, sorted JSON."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return str(target)


def print_report(report: Mapping[str, Any]) -> None:
    """Emit a compact human-readable summary of accounting + parity."""

    print("byte accounting:")
    for key, value in report["byte_accounting"].items():
        print(f"  {key}: {value}")
    parity = report["parity"]
    print("parity:")
    print(f"  within_tolerance: {parity['within_tolerance']}")
    print(f"  max_abs_logit_diff: {parity['max_abs_logit_diff']}")
    print(f"  max_loss_diff: {parity['max_loss_diff']}")
    print(f"  greedy_tokens_match: {parity['greedy_tokens_match']}")


# --------------------------------------------------------------------------- #
# Real MiniCPM5-1B snapshot wiring (CPU-selectable; GPU only if caller opts in)
# --------------------------------------------------------------------------- #
def load_snapshot_factory_and_tokenizer(
    adapter: Any,
    model_dir: str | Path,
    tokenizer_dir: str | Path,
) -> tuple[Callable[[], nn.Module], Any]:
    """Build a fresh-dense-model factory and load the tokenizer from a sealed snapshot.

    The sealed identity is derived from the acquisition manifest (real bytes) and the
    parameter count is cross-checked against the pinned constant. The returned factory
    reloads a fresh dense model on each call (offline, no remote code) so it can serve
    both the pre-export model and the post-export reconstruction base.
    """

    from binary_llm.adapters.small_models import LocalSmallModelRequest

    identity = sealed_identity_from_snapshot(model_dir)
    if identity.parameter_count != MINICPM5_1B_PARAMETER_COUNT:
        raise ValueError("sealed identity parameter count does not match the pinned model")

    def _request() -> LocalSmallModelRequest:
        return LocalSmallModelRequest(
            model_directory=Path(model_dir),
            tokenizer_directory=Path(tokenizer_dir),
            identity=identity,
        )

    def dense_model_factory() -> nn.Module:
        return adapter.load_local(_request()).model

    tokenizer = adapter.load_local(_request()).tokenizer
    return dense_model_factory, tokenizer


def resolve_device(requested: str) -> torch.device:
    """Resolve a device string, refusing to silently fall back to a busy GPU.

    Default selection is CPU; CUDA is only ever used when the caller explicitly asks
    for it AND it is available, so an accidental run cannot preempt the training job.
    """

    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available")
    return device


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_name", help="run label used for output file names")
    parser.add_argument(
        "--checkpoint", required=True, help="path to a save_checkpoint payload (.pt)"
    )
    parser.add_argument("--model-dir", default=str(DEFAULT_SNAPSHOT))
    parser.add_argument("--tokenizer-dir", default=str(DEFAULT_SNAPSHOT))
    parser.add_argument(
        "--out-dir",
        default=None,
        help="pack output directory (default: <output-root>/<experiment>/<run>-pack)",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="report path (default: <output-root>/<experiment>/<run>-export.json)",
    )
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument(
        "--device",
        default="cpu",
        help="torch device (default: cpu; never auto-selects the GPU)",
    )
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--prompt", action="append", dest="prompts", default=None)
    parser.add_argument("--logit-tolerance", type=float, default=1e-1)
    parser.add_argument("--loss-tolerance", type=float, default=1e-2)
    parser.add_argument("--max-new-tokens", type=int, default=4)
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    device = resolve_device(args.device)

    experiment_dir = Path(args.output_root) / args.experiment
    out_dir = Path(args.out_dir) if args.out_dir else experiment_dir / f"{args.run_name}-pack"
    json_out = (
        Path(args.json_out) if args.json_out else experiment_dir / f"{args.run_name}-export.json"
    )
    prompts = tuple(args.prompts) if args.prompts else DEFAULT_PROMPTS

    adapter = MiniCPM5_1BAdapter()
    dense_model_factory, tokenizer = load_snapshot_factory_and_tokenizer(
        adapter, args.model_dir, args.tokenizer_dir
    )

    report, _ = export_verify_from_checkpoint(
        checkpoint_path=args.checkpoint,
        adapter=adapter,
        dense_model_factory=dense_model_factory,
        tokenizer=tokenizer,
        out_dir=out_dir,
        device=device,
        prompts=prompts,
        group_size=args.group_size,
        logit_tolerance=args.logit_tolerance,
        loss_tolerance=args.loss_tolerance,
        max_new_tokens=args.max_new_tokens,
    )
    report["run_name"] = args.run_name
    written = persist_report(report, path=json_out)

    print_report(report)
    print(f"report written: {written}")
    if not report["parity"]["within_tolerance"]:
        raise SystemExit("export parity outside tolerance")
    return report


if __name__ == "__main__":
    main()
