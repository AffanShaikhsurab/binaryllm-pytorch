"""Optional smoke test for the 1-bit export pack on a real MiniCPM5-1B snapshot.

This is INTENTIONALLY not part of the fast test suite: on the 1B model it is
slow and needs the sealed local snapshot. It exercises the exact same public
API as the tiny-model tests (:func:`export_binary_model`,
:func:`load_binary_model`, :func:`verify_export_parity`).

Usage
-----
    export PYTHONPATH=src
    python scripts/smoke_export.py \
        --model-dir "$BLM_STORE/models/minicpm5-1b" \
        --tokenizer-dir "$BLM_STORE/models/minicpm5-1b"

Notes
-----
* This does NOT train; it just packs whatever sign-view weights the loaded model
  currently has (the untrained dense-derived sign view), which is enough to
  validate exact reconstruction + byte accounting end to end.
* Never commit the produced weights; write only under the artifact store
  (``BLM_STORE``; defaults to ``~/binaryllm-store/output``).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from binary_llm.adapters.contracts import ActiveRepresentation
from binary_llm.adapters.linear import (
    BinaryLinearConfig,
    ConfiguredBinaryLinearFactory,
)
from binary_llm.math import ProgressiveOperatorConfig
from blm_ext import paths as blm_paths
from blm_ext.adapter import (
    MINICPM5_1B_PARAMETER_COUNT,
    MiniCPM5_1BAdapter,
    sealed_identity_from_snapshot,
)
from blm_ext.export_pack import (
    export_binary_model,
    load_binary_model,
    verify_export_parity,
)


def _binary_config() -> BinaryLinearConfig:
    return BinaryLinearConfig(
        scale_parameterization="positive_exp",
        training_activation_mode="weight_only",
        stage1_gradient_estimator="identity_ste",
        progressive_operator=ProgressiveOperatorConfig(
            precision="fp32",
            analytical_scale_gradient="detached",
        ),
        zero_sign_rule="positive",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--tokenizer-dir", required=True)
    parser.add_argument("--out-dir", default=str(blm_paths.output_root() / "minicpm5-1b-pack"))
    parser.add_argument("--prompt", default="The capital of France is")
    args = parser.parse_args()

    from binary_llm.adapters.small_models import LocalSmallModelRequest

    adapter = MiniCPM5_1BAdapter()
    identity = sealed_identity_from_snapshot(args.model_dir)
    assert identity.parameter_count == MINICPM5_1B_PARAMETER_COUNT
    loaded = adapter.load_local(
        LocalSmallModelRequest(
            model_directory=Path(args.model_dir),
            tokenizer_directory=Path(args.tokenizer_dir),
            identity=identity,
        )
    )
    model, tokenizer = loaded.model, loaded.tokenizer

    factory = ConfiguredBinaryLinearFactory(_binary_config())
    adapter.replace_linears(model, factory)
    adapter.set_active_representation(model, ActiveRepresentation.SIGN)
    model.eval()

    params = dict(model.named_parameters())
    excluded = {
        name: params[name].detach().clone() for name in adapter._excluded_parameter_roles(model)
    }

    manifest = export_binary_model(model, adapter, excluded, args.out_dir)
    acc = manifest.byte_accounting
    print("byte accounting:")
    for key, value in acc.as_dict().items():
        print(f"  {key}: {value}")

    def factory_fresh():
        from binary_llm.adapters.small_models import LocalSmallModelRequest as _Req

        fresh = adapter.load_local(
            _Req(
                model_directory=Path(args.model_dir),
                tokenizer_directory=Path(args.tokenizer_dir),
                identity=identity,
            )
        )
        return fresh.model

    reloaded = load_binary_model(args.out_dir, factory_fresh, reconstruct_dtype=torch.float32)
    report = verify_export_parity(
        model,
        reloaded,
        tokenizer,
        "cpu",
        [args.prompt],
        logit_tolerance=5e-1,
        loss_tolerance=5e-1,
        max_new_tokens=4,
    )
    print("parity:", report)


if __name__ == "__main__":
    main()
