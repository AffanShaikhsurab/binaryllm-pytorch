"""Strictly validated experiment configuration and scientific classification."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

_TOP_LEVEL_FIELDS = {
    "schema_version",
    "experiment_id",
    "classification",
    "output_directory",
    "model",
    "budget",
    "sagemaker",
    "safety",
    "operator",
}
_SECTION_FIELDS = {
    "model": {"id", "revision"},
    "budget": {"max_tokens", "max_optimizer_steps", "max_wall_seconds"},
    "sagemaker": {"instance_type"},
    "safety": {"environment_smoke_check_required"},
    "operator": {
        "binary_scope",
        "excluded",
        "excluded_storage",
        "phase_count",
        "phase_index_convention",
        "progression",
        "analytical_scale_gradient",
        "analytical_scale_gradient_ambiguity",
    },
}
_CLASSIFICATIONS = {"paper_reference", "modified_development"}
_BINARY_SCOPES = {"attention_and_ffn_weights", "all_linear_weights"}
_EXCLUDED_STORAGES = {"grouped_symmetric_q4", "floating_point"}
_GRADIENTS = {"detached", "differentiable"}
_AMBIGUITY_STATUSES = {"framework_selected_detached", "framework_selected_differentiable"}
_PAPER_EXCLUDED = (
    "token_embeddings",
    "language_model_head",
    "normalization",
    "biases",
)
_PAPER_PROGRESSION = "1.3 * exp(0.22 * c) - 1.3"
_PAPER_MINIMUM_BUDGET = (1_000_000, 100, 3_600)
_PAPER_REFERENCE_IDENTITY = {
    "experiment_id": "pythia-70m-paper-reference-v1",
    "model_id": "EleutherAI/pythia-70m-deduped",
    "revision": "555800e6c6c96e69f059cd7666c16224a60dd0b1",
    "instance_type": "ml.g5.2xlarge",
}


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    schema_version: int
    experiment_id: str
    classification: str
    model_id: str
    revision: str
    output_directory: Path
    max_tokens: int
    max_optimizer_steps: int
    max_wall_seconds: int
    instance_type: str
    environment_smoke_check_required: bool
    binary_scope: str
    excluded: tuple[str, ...]
    excluded_storage: str
    phase_count: int
    phase_index_convention: str
    progression: str
    analytical_scale_gradient: str
    analytical_scale_gradient_ambiguity: str


def _mapping(value: object, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} section is required and must be a mapping")
    unknown = set(value) - _SECTION_FIELDS[name]
    missing = _SECTION_FIELDS[name] - set(value)
    if unknown:
        raise ValueError(f"unknown {name} fields: {sorted(unknown)}")
    if missing:
        raise ValueError(f"missing {name} fields: {sorted(missing)}")
    return value


def _required_string(mapping: dict[str, Any], field: str) -> str:
    value = mapping[field]
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _positive_integer(mapping: dict[str, Any], field: str) -> int:
    value = mapping[field]
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field} must be a positive integer")
    return value


def _canonical_progression(value: str) -> str:
    compact = re.sub(r"\s+", "", value)
    if compact == "1.3*exp(0.22*c)-1.3":
        return _PAPER_PROGRESSION
    if value == "endpoint_matched_development_schedule":
        return value
    raise ValueError("operator.progression is not a supported declared progression")


def load_config(path: str | Path) -> ExperimentConfig:
    source = Path(path)
    raw: Any = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("configuration must be a schema_version 1 mapping")
    unknown = set(raw) - _TOP_LEVEL_FIELDS
    missing = _TOP_LEVEL_FIELDS - set(raw)
    if unknown:
        raise ValueError(f"unknown configuration fields: {sorted(unknown)}")
    if missing:
        raise ValueError(f"missing configuration fields: {sorted(missing)}")
    if raw["schema_version"] != 1:
        raise ValueError("configuration must use schema_version 1")
    classification = raw["classification"]
    if classification not in _CLASSIFICATIONS:
        raise ValueError("classification must be paper_reference or modified_development")

    model = _mapping(raw["model"], "model")
    budget = _mapping(raw["budget"], "budget")
    sagemaker = _mapping(raw["sagemaker"], "sagemaker")
    safety = _mapping(raw["safety"], "safety")
    operator = _mapping(raw["operator"], "operator")
    revision = _required_string(model, "revision")
    if not re.fullmatch(r"[0-9a-fA-F]{40,64}", revision):
        raise ValueError("model.revision must be a full 40-64 character hexadecimal commit")
    excluded = operator["excluded"]
    if (
        not isinstance(excluded, list)
        or not excluded
        or any(not isinstance(item, str) or not item for item in excluded)
        or len(excluded) != len(set(excluded))
    ):
        raise ValueError("operator.excluded must be a non-empty list of unique strings")
    phase_count = _positive_integer(operator, "phase_count")
    convention = _required_string(operator, "phase_index_convention")
    if convention not in {f"0..{phase_count - 1}", f"1..{phase_count}"}:
        raise ValueError("operator.phase_index_convention must exactly match phase_count")
    binary_scope = _required_string(operator, "binary_scope")
    excluded_storage = _required_string(operator, "excluded_storage")
    gradient = _required_string(operator, "analytical_scale_gradient")
    ambiguity = _required_string(operator, "analytical_scale_gradient_ambiguity")
    if binary_scope not in _BINARY_SCOPES:
        raise ValueError(f"operator.binary_scope must be one of {sorted(_BINARY_SCOPES)}")
    if excluded_storage not in _EXCLUDED_STORAGES:
        raise ValueError(f"operator.excluded_storage must be one of {sorted(_EXCLUDED_STORAGES)}")
    if gradient not in _GRADIENTS:
        raise ValueError(f"operator.analytical_scale_gradient must be one of {sorted(_GRADIENTS)}")
    if ambiguity not in _AMBIGUITY_STATUSES:
        raise ValueError(
            "operator.analytical_scale_gradient_ambiguity must declare a framework selection"
        )
    if ambiguity != f"framework_selected_{gradient}":
        raise ValueError("analytical gradient and ambiguity declaration disagree")
    if safety["environment_smoke_check_required"] is not True:
        raise ValueError("safety.environment_smoke_check_required must be true")

    config = ExperimentConfig(
        schema_version=1,
        experiment_id=_required_string(raw, "experiment_id"),
        classification=classification,
        model_id=_required_string(model, "id"),
        revision=revision,
        output_directory=Path(_required_string(raw, "output_directory")).expanduser(),
        max_tokens=_positive_integer(budget, "max_tokens"),
        max_optimizer_steps=_positive_integer(budget, "max_optimizer_steps"),
        max_wall_seconds=_positive_integer(budget, "max_wall_seconds"),
        instance_type=_required_string(sagemaker, "instance_type"),
        environment_smoke_check_required=True,
        binary_scope=binary_scope,
        excluded=tuple(excluded),
        excluded_storage=excluded_storage,
        phase_count=phase_count,
        phase_index_convention=convention,
        progression=_canonical_progression(_required_string(operator, "progression")),
        analytical_scale_gradient=gradient,
        analytical_scale_gradient_ambiguity=ambiguity,
    )
    output_text = str(raw["output_directory"])
    portable_absolute = output_text.startswith("/")
    if not config.output_directory.is_absolute() and not portable_absolute:
        raise ValueError("output_directory must be absolute and outside the repository")
    if not portable_absolute:
        repository_root = Path(__file__).resolve().parents[2]
        try:
            config.output_directory.resolve().relative_to(repository_root)
        except ValueError:
            pass
        else:
            raise ValueError("output_directory must be outside the repository")

    if classification == "paper_reference":
        expected = {
            **_PAPER_REFERENCE_IDENTITY,
            "binary_scope": "attention_and_ffn_weights",
            "excluded": _PAPER_EXCLUDED,
            "excluded_storage": "grouped_symmetric_q4",
            "phase_count": 20,
            "phase_index_convention": "0..19",
            "progression": _PAPER_PROGRESSION,
            "analytical_scale_gradient": "detached",
            "analytical_scale_gradient_ambiguity": "framework_selected_detached",
        }
        for field, value in expected.items():
            if getattr(config, field) != value:
                raise ValueError(f"paper_reference requires {field}={value!r}")
        actual_budget = (
            config.max_tokens,
            config.max_optimizer_steps,
            config.max_wall_seconds,
        )
        if any(actual < minimum for actual, minimum in zip(actual_budget, _PAPER_MINIMUM_BUDGET)):
            raise ValueError(
                "paper_reference budget is below conservative framework guardrails; "
                "these are not claimed as paper-sourced exact minima"
            )
    return config
