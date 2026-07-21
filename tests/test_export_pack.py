"""Fast, network-free tests for the 1-bit export/reload pack.

Everything runs on a TINY ``LlamaForCausalLM`` (vocab 64, hidden 16, 1 layer,
untied) converted through the real :class:`MiniCPM5_1BAdapter`. No 1B model, no
download, no ``datasets``.
"""

from __future__ import annotations

import json

import pytest
import torch

from binary_llm.adapters.contracts import ActiveRepresentation
from binary_llm.adapters.linear import (
    BinaryLinearConfig,
    ConfiguredBinaryLinearFactory,
)
from binary_llm.export.q4 import Q4TensorArtifact, load_q4_tensor
from binary_llm.math import (
    ProgressiveOperatorConfig,
    ZeroSignRule,
    binary_sign,
)
from blm_ext.adapter import MiniCPM5_1BAdapter
from blm_ext.export_pack import (
    export_binary_model,
    load_binary_model,
    pack_binary_linear,
    verify_export_parity,
)


# ---------------------------------------------------------------------------
# Fixtures / builders
# ---------------------------------------------------------------------------
def _tiny_config():
    from transformers import LlamaConfig

    return LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=False,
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


def _build_sign_active_model(seed: int = 0):
    from transformers import LlamaForCausalLM

    torch.manual_seed(seed)
    model = LlamaForCausalLM(_tiny_config())
    adapter = MiniCPM5_1BAdapter()
    factory = ConfiguredBinaryLinearFactory(_binary_config())
    adapter.replace_linears(model, factory)
    # Perturb the learned row scale so it is not the trivial identity.
    with torch.no_grad():
        for module in model.modules():
            learned = getattr(getattr(module, "dual_scale", None), "learned", None)
            if learned is not None:
                learned.value.add_(torch.randn_like(learned.value) * 0.05)
    adapter.set_active_representation(model, ActiveRepresentation.SIGN)
    model.eval()
    return model, adapter


def _excluded_tensors(model, adapter):
    roles = adapter._excluded_parameter_roles(model)
    params = dict(model.named_parameters())
    return {name: params[name].detach().clone() for name in roles}


def _first_binary_linear(model, adapter):
    from blm_ext.export_pack import _get_module

    path = sorted(adapter._linear_roles(model))[0]
    return _get_module(model, path)


# ---------------------------------------------------------------------------
# (a) pack -> unpack of one binary linear
# ---------------------------------------------------------------------------
def test_pack_unpack_single_linear_reproduces_sign_and_weight():
    model, adapter = _build_sign_active_model()
    module = _first_binary_linear(model, adapter)

    packed = pack_binary_linear(module)

    # Sign bits reproduce binary_sign(transformed) EXACTLY.
    transformed = module.transformed_weight().detach().to(torch.float32)
    expected_sign = binary_sign(transformed, ZeroSignRule.POSITIVE)
    assert torch.equal(packed.sign_matrix(), expected_sign)

    # merged_row within fp16 tolerance of analytical * learned.
    gradient = module.config.progressive_operator.analytical_scale_gradient
    from binary_llm.math import analytical_row_scales

    merged = analytical_row_scales(transformed, gradient=gradient) * module.dual_scale.learned()
    assert torch.allclose(packed.merged_row_fp16().to(torch.float32), merged, rtol=1e-3, atol=1e-3)

    # Reconstructed W_eff matches module.effective_weight() to fp16 tolerance.
    reconstructed = packed.reconstruct_effective_weight(dtype=torch.float32)
    true_weight = module.effective_weight().detach().to(torch.float32)
    assert torch.allclose(reconstructed, true_weight, rtol=1e-3, atol=1e-3)


def test_pack_rejects_bias():
    model, adapter = _build_sign_active_model()
    module = _first_binary_linear(model, adapter)
    module.bias = torch.nn.Parameter(torch.zeros(module.out_features))
    with pytest.raises(ValueError):
        pack_binary_linear(module)


# ---------------------------------------------------------------------------
# (b) full export -> reload
# ---------------------------------------------------------------------------
def test_export_reload_body_and_exclusions(tmp_path):
    model, adapter = _build_sign_active_model()
    excluded = _excluded_tensors(model, adapter)

    manifest = export_binary_model(model, adapter, excluded, tmp_path)

    reloaded = load_binary_model(
        tmp_path, lambda: __import__("transformers").LlamaForCausalLM(_tiny_config())
    )

    from blm_ext.export_pack import FrozenBinaryLinear, _get_module

    # Body: reloaded W_eff equals sign-active effective weights (fp16 tol).
    for path in sorted(adapter._linear_roles(model)):
        original = _get_module(model, path)
        frozen = _get_module(reloaded, path)
        assert isinstance(frozen, FrozenBinaryLinear)
        true_weight = original.effective_weight().detach().to(torch.float32)
        got = frozen.weight_eff.to(torch.float32)
        assert torch.allclose(got, true_weight, rtol=1e-3, atol=1e-3)

    # Exclusions: dequantize within the recorded Q4 error bound.
    reloaded_params = dict(reloaded.named_parameters())
    for entry in manifest.excluded_entries:
        artifact = Q4TensorArtifact(
            name=entry["name"],
            path=tmp_path / entry["file"],
            sha256=entry["sha256"],
            bytes=entry["file_bytes"],
            shape=tuple(entry["shape"]),
            group_size=entry["group_size"],
            group_count=entry["group_count"],
            payload_bytes=entry["payload_bytes"],
            scale_bytes=entry["scale_bytes"],
            maximum_absolute_error=entry["maximum_absolute_error"],
        )
        dequant = load_q4_tensor(artifact)
        assert torch.allclose(
            reloaded_params[entry["name"]].detach().to(torch.float32),
            dequant.to(torch.float32),
            atol=1e-6,
        )
        original = dict(model.named_parameters())[entry["name"]].detach().to(torch.float32)
        # Symmetric grouped-Q4 with fp16 scales: error is bounded by one
        # quantization step (max|w| / 7) per group, which safely covers both the
        # 4-bit rounding and the fp16 rounding of the stored scale.
        step_bound = float(original.abs().max().item()) / 7.0 + 1e-6
        assert (original - dequant.to(torch.float32)).abs().max().item() <= step_bound


def test_reloaded_model_ignores_original_body_weights(tmp_path):
    """A reload from a factory with RANDOM body weights still matches exactly."""

    model, adapter = _build_sign_active_model(seed=0)
    excluded = _excluded_tensors(model, adapter)
    export_binary_model(model, adapter, excluded, tmp_path)

    from blm_ext.export_pack import FrozenBinaryLinear, _get_module

    # Factory returns a model with DIFFERENT random body weights (seed 999).
    def factory():
        from transformers import LlamaForCausalLM

        torch.manual_seed(999)
        return LlamaForCausalLM(_tiny_config())

    reloaded = load_binary_model(tmp_path, factory)
    for path in sorted(adapter._linear_roles(model)):
        original = _get_module(model, path)
        frozen = _get_module(reloaded, path)
        assert isinstance(frozen, FrozenBinaryLinear)
        assert torch.allclose(
            frozen.weight_eff.to(torch.float32),
            original.effective_weight().detach().to(torch.float32),
            rtol=1e-3,
            atol=1e-3,
        )


# ---------------------------------------------------------------------------
# (c) exact byte accounting
# ---------------------------------------------------------------------------
def test_exact_byte_accounting(tmp_path):
    model, adapter = _build_sign_active_model()
    excluded = _excluded_tensors(model, adapter)
    manifest = export_binary_model(model, adapter, excluded, tmp_path)
    acc = manifest.byte_accounting

    # Sum of parts == total.
    parts = (
        acc.packed_binary_payload_bytes
        + acc.scale_bytes
        + acc.q4_exclusion_bytes
        + acc.metadata_bytes
        + acc.indices_padding_bytes
    )
    assert parts == acc.total_artifact_bytes

    # Total == sum of on-disk file sizes.
    on_disk = sum(p.stat().st_size for p in tmp_path.iterdir() if p.is_file())
    assert on_disk == acc.total_artifact_bytes

    # metadata_bytes decomposes into manifest + q4 internal metadata.
    assert acc.metadata_bytes == acc.manifest_bytes + acc.q4_metadata_bytes
    assert acc.q4_exclusion_bytes == acc.q4_payload_bytes + acc.q4_scale_bytes

    # Compression beats the dense fp32 baseline.
    assert acc.compression_ratio > 1.0
    assert acc.dense_bytes > acc.total_artifact_bytes


# ---------------------------------------------------------------------------
# (d) manifest mutation is rejected on load
# ---------------------------------------------------------------------------
def test_manifest_count_mutation_rejected(tmp_path):
    model, adapter = _build_sign_active_model()
    excluded = _excluded_tensors(model, adapter)
    export_binary_model(model, adapter, excluded, tmp_path)

    manifest_path = tmp_path / "manifest.json"
    document = json.loads(manifest_path.read_text())
    document["byte_accounting"]["packed_binary_payload_bytes"] += 1  # tamper a count
    manifest_path.write_text(json.dumps(document, indent=2, sort_keys=True))

    with pytest.raises(ValueError, match="integrity"):
        load_binary_model(
            tmp_path, lambda: __import__("transformers").LlamaForCausalLM(_tiny_config())
        )


def test_payload_byte_flip_rejected(tmp_path):
    model, adapter = _build_sign_active_model()
    excluded = _excluded_tensors(model, adapter)
    manifest = export_binary_model(model, adapter, excluded, tmp_path)

    # Flip a byte in the first sign payload.
    sign_file = tmp_path / manifest.binary_entries[0]["sign_file"]
    raw = bytearray(sign_file.read_bytes())
    raw[0] ^= 0xFF
    sign_file.write_bytes(bytes(raw))

    with pytest.raises(ValueError, match="corrupted"):
        load_binary_model(
            tmp_path, lambda: __import__("transformers").LlamaForCausalLM(_tiny_config())
        )


def test_q4_byte_flip_rejected(tmp_path):
    model, adapter = _build_sign_active_model()
    excluded = _excluded_tensors(model, adapter)
    manifest = export_binary_model(model, adapter, excluded, tmp_path)

    q4_file = tmp_path / manifest.excluded_entries[0]["file"]
    raw = bytearray(q4_file.read_bytes())
    raw[-1] ^= 0xFF  # corrupt a scale byte
    q4_file.write_bytes(bytes(raw))

    with pytest.raises(ValueError):
        load_binary_model(
            tmp_path, lambda: __import__("transformers").LlamaForCausalLM(_tiny_config())
        )


# ---------------------------------------------------------------------------
# (e) parity between sign-active and reloaded model
# ---------------------------------------------------------------------------
class _CharTokenizer:
    """Deterministic tokenizer mapping characters into the tiny vocab."""

    def __call__(self, text: str, return_tensors: str = "pt"):
        ids = [1] + [(ord(c) % 62) + 1 for c in text]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}


def test_parity_logits_loss_within_tolerance(tmp_path):
    model, adapter = _build_sign_active_model()
    excluded = _excluded_tensors(model, adapter)
    export_binary_model(model, adapter, excluded, tmp_path)

    reloaded = load_binary_model(
        tmp_path, lambda: __import__("transformers").LlamaForCausalLM(_tiny_config())
    )

    report = verify_export_parity(
        model,
        reloaded,
        _CharTokenizer(),
        "cpu",
        ["hello", "abc"],
        logit_tolerance=1e-1,
        loss_tolerance=1e-1,
        max_new_tokens=3,
    )
    assert report["within_tolerance"]
    assert report["max_abs_logit_diff"] >= 0.0
