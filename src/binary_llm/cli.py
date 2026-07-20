"""Command-line entry point for safe, reproducible BinaryLLM workflows."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import torch

from .config import load_config
from .orchestration.acquisition import (
    acquire_and_seal,
    dry_run_report,
    load_workflow,
)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _environment() -> dict[str, object]:
    return {
        "python": platform.python_version(),
        "python_supported": sys.version_info[:2] == (3, 12),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_runtime": torch.version.cuda,
    }


def _environment_smoke_check(config_path: Path) -> dict[str, object]:
    config = load_config(config_path)
    checks = {
        "python_3_12": sys.version_info[:2] == (3, 12),
        "torch_imported": bool(torch.__version__),
        "output_parent_exists": config.output_directory.parent.is_dir(),
    }
    evidence = {
        "schema_version": 1,
        "kind": "environment_smoke_evidence",
        "experiment_id": config.experiment_id,
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "checks_passed": all(checks.values()),
        "checks": checks,
        "environment": _environment(),
        "scope": "Environment and configuration checks only; no model or training calibration.",
    }
    target = config.output_directory / "evidence" / "environment-smoke.json"
    _write_json(target, evidence)
    return {"evidence": str(target), **evidence}


def _run(config_path: Path, acknowledge: bool) -> dict[str, object]:
    config = load_config(config_path)
    evidence_path = config.output_directory / "evidence" / "environment-smoke.json"
    if not acknowledge and os.environ.get("BINARYLLM_ACK_FULL_RUN") != "I_UNDERSTAND_THE_COST":
        raise PermissionError(
            "full run requires --acknowledge-cost or BINARYLLM_ACK_FULL_RUN=I_UNDERSTAND_THE_COST"
        )
    if not evidence_path.is_file():
        raise FileNotFoundError("environment smoke evidence is required before a full run")
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(config_path.read_bytes()).hexdigest()
    if evidence.get("checks_passed") is not True or evidence.get("config_sha256") != digest:
        raise ValueError("environment smoke checks did not pass for this exact config")
    manifest = {
        "schema_version": 1,
        "kind": "run_manifest",
        "status": "authorized_not_implemented",
        "experiment_id": config.experiment_id,
        "classification": config.classification,
        "config_sha256": digest,
        "environment_smoke_evidence": str(evidence_path),
        "message": (
            "The public runner validates launch safety and evidence composition. "
            "Training-loop integration remains experimental and must be supplied explicitly."
        ),
    }
    target = config.output_directory / "manifests" / "run.json"
    _write_json(target, manifest)
    return {"manifest": str(target), **manifest}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="binaryllm")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify-environment")
    validate = commands.add_parser("validate-config")
    validate.add_argument("config", type=Path)
    acquire = commands.add_parser("acquire")
    acquire.add_argument("workflow", type=Path)
    acquire.add_argument("--cache-dir", type=Path, required=True)
    acquire.add_argument("--allow-downloads", action="store_true")
    acquire.add_argument("--execute", action="store_true")
    smoke = commands.add_parser(
        "smoke-check",
        help="check the environment/config only; does not calibrate a model or training",
    )
    smoke.add_argument("config", type=Path)
    calibrate = commands.add_parser(
        "calibrate",
        help="deprecated alias for smoke-check; performs no model/training calibration",
    )
    calibrate.add_argument("config", type=Path)
    run = commands.add_parser("run")
    run.add_argument("config", type=Path)
    run.add_argument("--acknowledge-cost", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    if arguments.command == "verify-environment":
        result = _environment()
    elif arguments.command == "validate-config":
        result = {
            "valid": True,
            "config": str(arguments.config),
            **asdict(load_config(arguments.config)),
        }
    elif arguments.command == "acquire":
        requests = load_workflow(arguments.workflow)
        kwargs = {
            "cache_dir": arguments.cache_dir,
            "allow_downloads": arguments.allow_downloads,
        }
        result = (
            acquire_and_seal(requests, **kwargs)
            if arguments.execute
            else dry_run_report(requests, **kwargs)
        )
    elif arguments.command in {"smoke-check", "calibrate"}:
        result = _environment_smoke_check(arguments.config)
    else:
        result = _run(arguments.config, arguments.acknowledge_cost)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
