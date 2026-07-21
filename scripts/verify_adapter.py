"""Fail-closed verification of the MiniCPM5-1B adapter on the sealed snapshot."""

from __future__ import annotations

import sys

import torch

from binary_llm.adapters import (
    ActiveRepresentation,
    BinaryLinear,
    BinaryLinearConfig,
    ConfiguredBinaryLinearFactory,
    LocalSmallModelRequest,
    TrainingActivationMode,
)
from binary_llm.adapters.linear import Stage1GradientEstimator
from binary_llm.math import (
    AnalyticalScaleGradient,
    OperatorPrecision,
    ProgressiveOperatorConfig,
    ScaleParameterization,
    ZeroSignRule,
    paper_exponential_parameter,
)
from blm_ext import paths as blm_paths
from blm_ext.adapter import (
    MINICPM5_1B_PARAMETER_COUNT,
    MiniCPM5_1BAdapter,
    sealed_identity_from_snapshot,
)

SNAPSHOT = str(blm_paths.model_snapshot("minicpm5-1b"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def factory() -> ConfiguredBinaryLinearFactory:
    return ConfiguredBinaryLinearFactory(
        BinaryLinearConfig(
            scale_parameterization=ScaleParameterization.POSITIVE_EXP,
            training_activation_mode=TrainingActivationMode.WEIGHT_ONLY,
            stage1_gradient_estimator=Stage1GradientEstimator.IDENTITY_STE,
            progressive_operator=ProgressiveOperatorConfig(
                precision=OperatorPrecision.FLOAT32,
                analytical_scale_gradient=AnalyticalScaleGradient.DETACHED,
            ),
            zero_sign_rule=ZeroSignRule.POSITIVE,
        )
    )


def main() -> int:
    adapter = MiniCPM5_1BAdapter()
    identity = sealed_identity_from_snapshot(SNAPSHOT)
    print("identity.parameter_count:", identity.parameter_count)
    print("identity.revision:", identity.revision)
    print("identity.tied_weights:", identity.tied_weights)
    assert identity.parameter_count == MINICPM5_1B_PARAMETER_COUNT

    loaded = adapter.load_local(LocalSmallModelRequest(SNAPSHOT, SNAPSHOT, identity))
    model = loaded.model
    print("model type:", type(model).__name__)

    inventory = adapter.enumerate_tensors(model)
    scope = adapter.binary_body(inventory)
    print("binary_body count:", len(scope.binary_body), "(expect 24*7=168)")
    print("excluded count:", len(scope.excluded))
    assert len(scope.binary_body) == 24 * 7
    body_params = sum(d.parameter_count for d in scope.binary_body)
    excl_params = sum(d.parameter_count for d in scope.excluded)
    print(f"binary-body params: {body_params:,}  excluded params: {excl_params:,}")
    print(f"binary-body fraction: {body_params / (body_params + excl_params):.3f}")

    adapter.replace_linears(model, factory())
    n_binary = sum(isinstance(m, BinaryLinear) for m in model.modules())
    print("BinaryLinear modules:", n_binary)
    assert n_binary == 24 * 7
    assert not isinstance(model.get_output_embeddings(), BinaryLinear), "LM head must stay dense"

    model.to(DEVICE)
    tok = loaded.tokenizer
    enc = tok("The capital of France is Paris.", return_tensors="pt")
    input_ids = enc["input_ids"].to(DEVICE)
    attn = enc["attention_mask"].to(DEVICE)

    t19 = paper_exponential_parameter(19)
    results = {}
    for view, kwargs in [
        (ActiveRepresentation.DENSE_REFERENCE, {}),
        (ActiveRepresentation.TRAINING, {}),
        (
            ActiveRepresentation.PROGRESSIVE,
            {"progression_parameter": paper_exponential_parameter(1)},
        ),
        (ActiveRepresentation.PROGRESSIVE, {"progression_parameter": t19}),
        (ActiveRepresentation.SIGN, {}),
    ]:
        adapter.set_active_representation(model, view, **kwargs)
        with torch.no_grad():
            out = model(input_ids=input_ids, attention_mask=attn, labels=input_ids)
        finite = torch.isfinite(out.logits).all().item()
        loss = float(out.loss.item())
        tag = view.value + (f"@t={kwargs['progression_parameter']:.2f}" if kwargs else "")
        results[tag] = loss
        print(f"  view={tag:28s} loss={loss:.4f} logits_finite={finite}")
        assert finite, f"non-finite logits in view {tag}"

    print("\nDENSE vs SIGN loss delta:", results["sign"] - results["dense_reference"])
    print(
        "peak GPU mem (GB): %.2f"
        % (torch.cuda.max_memory_allocated() / 1e9 if DEVICE == "cuda" else 0.0)
    )
    print("ADAPTER VERIFICATION: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
