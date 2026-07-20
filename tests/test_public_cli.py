from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from binary_llm.cli import main
from binary_llm.config import load_config

ROOT = Path(__file__).parents[1]


def test_public_configs_are_explicitly_classified() -> None:
    reference = load_config(ROOT / "configs" / "paper-reference-pythia.yaml")
    development = load_config(ROOT / "configs" / "modified-development.yaml")

    assert reference.classification == "paper_reference"
    assert reference.experiment_id == "pythia-70m-paper-reference-v1"
    assert reference.model_id == "EleutherAI/pythia-70m-deduped"
    assert reference.revision == "555800e6c6c96e69f059cd7666c16224a60dd0b1"
    assert reference.instance_type == "ml.g5.2xlarge"
    assert reference.max_optimizer_steps == 500
    assert reference.phase_count == 20
    assert reference.progression == "1.3 * exp(0.22 * c) - 1.3"
    assert development.classification == "modified_development"
    assert reference.output_directory.as_posix().startswith("/opt/ml/")


def test_cli_validates_config(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["validate-config", str(ROOT / "configs" / "modified-development.yaml")]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["valid"] is True
    assert output["classification"] == "modified_development"


def test_full_run_requires_explicit_acknowledgement(tmp_path, monkeypatch) -> None:
    config = (ROOT / "configs" / "modified-development.yaml").read_text(encoding="utf-8")
    config = config.replace(
        "/opt/ml/binaryllm-output/pythia-development",
        tmp_path.as_posix(),
    )
    path = tmp_path / "config.yaml"
    path.write_text(config, encoding="utf-8")
    monkeypatch.delenv("BINARYLLM_ACK_FULL_RUN", raising=False)

    with pytest.raises(PermissionError, match="requires"):
        main(["run", str(path)])


def test_smoke_check_is_environment_only_and_authorizes_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config_text = (ROOT / "configs" / "modified-development.yaml").read_text(encoding="utf-8")
    config_text = config_text.replace(
        "/opt/ml/binaryllm-output/pythia-development",
        tmp_path.as_posix(),
    )
    path = tmp_path / "config.yaml"
    path.write_text(config_text, encoding="utf-8")

    assert main(["smoke-check", str(path)]) == 0
    smoke = json.loads(capsys.readouterr().out)
    assert smoke["kind"] == "environment_smoke_evidence"
    assert smoke["checks_passed"] is True
    assert "calibration" in smoke["scope"]

    assert main(["run", str(path), "--acknowledge-cost"]) == 0
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["status"] == "authorized_not_implemented"
    assert "environment_smoke_evidence" in manifest


def _reference_mapping() -> dict[str, object]:
    value = yaml.safe_load(
        (ROOT / "configs" / "paper-reference-pythia.yaml").read_text(encoding="utf-8")
    )
    assert isinstance(value, dict)
    return value


def _write_config(tmp_path: Path, value: dict[str, object]) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda value: value["operator"].update(phase_count=1), "phase_index_convention"),
        (
            lambda value: value["operator"].update(analytical_scale_gradient="imaginary"),
            "analytical_scale_gradient",
        ),
        (lambda value: value["operator"].pop("binary_scope"), "missing operator fields"),
        (
            lambda value: value["operator"].update(binary_scope="all_linear_weights"),
            "paper_reference requires binary_scope",
        ),
        (
            lambda value: value["operator"].update(
                excluded=["token_embeddings", "language_model_head"]
            ),
            "paper_reference requires excluded",
        ),
        (
            lambda value: value["budget"].update(max_tokens=1, max_optimizer_steps=1),
            "conservative framework guardrails",
        ),
        (
            lambda value: value.update(experiment_id="renamed-paper-reference"),
            "paper_reference requires experiment_id",
        ),
        (
            lambda value: value["model"].update(id="EleutherAI/pythia-70m"),
            "paper_reference requires model_id",
        ),
        (
            lambda value: value["model"].update(revision="0" * 40),
            "paper_reference requires revision",
        ),
        (
            lambda value: value["sagemaker"].update(instance_type="ml.g5.xlarge"),
            "paper_reference requires instance_type",
        ),
        (lambda value: value.update(unknown_field=True), "unknown configuration fields"),
        (
            lambda value: value["model"].update(unrecognized_identity="value"),
            "unknown model fields",
        ),
    ],
)
def test_paper_reference_rejects_invalid_or_unbound_settings(
    tmp_path: Path, mutate, message: str
) -> None:
    value = _reference_mapping()
    mutate(value)
    with pytest.raises(ValueError, match=message):
        load_config(_write_config(tmp_path, value))


def test_paper_reference_canonicalizes_documented_progression(tmp_path: Path) -> None:
    value = _reference_mapping()
    value["operator"]["progression"] = "1.3*exp(0.22*c)-1.3"
    assert load_config(_write_config(tmp_path, value)).progression == "1.3 * exp(0.22 * c) - 1.3"


def test_modified_development_allows_declared_operator_flexibility(tmp_path: Path) -> None:
    value = yaml.safe_load(
        (ROOT / "configs" / "modified-development.yaml").read_text(encoding="utf-8")
    )
    value["operator"].update(
        binary_scope="all_linear_weights",
        excluded=["token_embeddings"],
        excluded_storage="floating_point",
        phase_count=3,
        phase_index_convention="1..3",
        analytical_scale_gradient="differentiable",
        analytical_scale_gradient_ambiguity="framework_selected_differentiable",
    )
    value.update(experiment_id="custom-development-profile")
    value["model"].update(id="local/custom-model", revision="a" * 40)
    value["sagemaker"].update(instance_type="ml.g6.2xlarge")
    config = load_config(_write_config(tmp_path, value))
    assert config.experiment_id == "custom-development-profile"
    assert config.model_id == "local/custom-model"
    assert config.revision == "a" * 40
    assert config.instance_type == "ml.g6.2xlarge"
    assert config.phase_count == 3
    assert config.analytical_scale_gradient == "differentiable"
