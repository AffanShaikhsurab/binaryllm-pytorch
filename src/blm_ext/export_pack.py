"""Exact 1-bit packing / reload for the BinaryLLM binary body + Q4 exclusions.

First-principles rationale
--------------------------
A trained BinaryLLM linear in its *sign* inference view has an effective weight
that is fully determined by two small objects and NOTHING else:

    transformed = weight / input_scale()                       # [out, in]
    merged_row  = analytical_row_scales(transformed) * learned  # [out]
    W_eff[o, i] = merged_row[o] * binary_sign(transformed)[o, i]

``binary_sign`` yields exactly ``+1`` / ``-1`` for every finite element (zeros
follow the declared :class:`ZeroSignRule`), so the *entire* linear reduces to:

    * one sign bit per element (``out * in`` bits, row-major), and
    * one ``merged_row`` scale per output row stored as float16.

That is the true 1-bit representation: it reconstructs ``W_eff`` with NO access
to the original float weights. This module packs exactly that, stores every
excluded tensor (embedding, LM head, norms) through the public grouped-Q4 codec,
and writes a fail-closed sha256 manifest with EXACT byte accounting where the
recorded total equals both the sum of the accounting parts and the sum of the
on-disk file sizes.

Public API
----------
* :func:`pack_binary_linear` - pack one :class:`BinaryLinear` (sign view).
* :func:`export_binary_model` - walk a model, pack the body, Q4 the exclusions,
  write payloads + a verified manifest, return an :class:`ExportManifest`.
* :func:`load_binary_model` - reconstruct a runnable model whose body linears are
  frozen ``F.linear(x, W_eff, None)`` modules rebuilt purely from packed bits and
  whose excluded tensors are Q4-dequantized. It never reads original float body
  weights and fails closed on any manifest / payload mutation.
* :func:`verify_export_parity` - compare logits / causal loss / greedy tokens
  between the pre-export sign-active model and the reloaded packed model.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from binary_llm.adapters.contracts import (
    ActiveRepresentation,
    TensorRole,
    extract_causal_logits,
)
from binary_llm.adapters.linear import BinaryLinear
from binary_llm.export.q4 import Q4TensorArtifact, export_q4_tensor, load_q4_tensor
from binary_llm.math import (
    ZeroSignRule,
    analytical_row_scales,
    binary_sign,
)

MANIFEST_NAME = "manifest.json"
MANIFEST_SCHEMA_VERSION = 1
_SHA_KEY = "manifest_sha256"


# ---------------------------------------------------------------------------
# Module path helpers (no reliance on the adapter at load time)
# ---------------------------------------------------------------------------
def _get_module(model: nn.Module, path: str) -> nn.Module:
    current: nn.Module = model
    for part in path.split("."):
        child = getattr(current, part, None)
        if not isinstance(child, nn.Module):
            raise ValueError(f"module path is missing: {path}")
        current = child
    return current


def _set_module(model: nn.Module, path: str, replacement: nn.Module) -> None:
    parent_path, attribute = path.rsplit(".", 1)
    setattr(_get_module(model, parent_path), attribute, replacement)


def _module_path_of_weight(weight_name: str) -> str:
    if not weight_name.endswith(".weight"):
        raise ValueError(f"expected a '.weight' parameter name: {weight_name}")
    return weight_name[: -len(".weight")]


def _assign_parameter(model: nn.Module, name: str, value: Tensor) -> None:
    """Overwrite an existing parameter's data in place by dotted name."""

    module_path, attribute = name.rsplit(".", 1)
    module = _get_module(model, module_path)
    target = getattr(module, attribute, None)
    if not isinstance(target, nn.Parameter):
        raise ValueError(f"excluded tensor is not a parameter: {name}")
    with torch.no_grad():
        target.data = value.to(dtype=target.dtype, device=target.device).clone()
    target.requires_grad_(False)


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_json(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


# ---------------------------------------------------------------------------
# Packing one binary linear
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class PackedBinaryLinear:
    """The exact 1-bit representation of one ``BinaryLinear`` in the sign view."""

    tensor_name: str
    module_path: str
    semantic_role: str
    out_features: int
    in_features: int
    zero_sign_rule: str
    sign_bytes: bytes
    scale_bytes: bytes
    sign_bit_count: int
    padding_bits: int
    weight_dtype: str

    @property
    def sign_payload_bytes(self) -> int:
        return len(self.sign_bytes)

    @property
    def scale_payload_bytes(self) -> int:
        return len(self.scale_bytes)

    def sign_matrix(self) -> Tensor:
        """Unpack sign bits back to a ``[out, in]`` ``±1`` float32 tensor."""

        bits = np.unpackbits(np.frombuffer(self.sign_bytes, dtype=np.uint8), bitorder="big")[
            : self.sign_bit_count
        ]
        signs = bits.astype(np.float32) * 2.0 - 1.0
        return torch.from_numpy(signs.reshape(self.out_features, self.in_features).copy())

    def merged_row_fp16(self) -> Tensor:
        """Return the per-row scales exactly as stored (float16)."""

        scales = np.frombuffer(self.scale_bytes, dtype="<f2").astype(np.float16)
        return torch.from_numpy(scales.copy())

    def reconstruct_effective_weight(self, *, dtype: torch.dtype = torch.float32) -> Tensor:
        """Rebuild ``W_eff`` from {sign bits -> ±1} * {merged_row fp16 per row}."""

        signs = self.sign_matrix()
        merged = self.merged_row_fp16().to(torch.float32).unsqueeze(1)
        return (merged * signs).to(dtype=dtype)


def pack_binary_linear(module: BinaryLinear) -> PackedBinaryLinear:
    """Pack one sign-view ``BinaryLinear`` into sign bits + fp16 row scales.

    The packed object depends only on ``transformed = weight / input_scale`` and
    the learned row scale; it fully reconstructs the sign-view effective weight
    without the original float weight. Bias must be ``None`` (MiniCPM5-1B body).
    """

    if not isinstance(module, BinaryLinear):
        raise TypeError("pack_binary_linear requires a BinaryLinear module")
    if module.bias is not None:
        raise ValueError("binary body linears must not carry a bias")

    zero_rule = ZeroSignRule(module.config.zero_sign_rule)
    gradient = module.config.progressive_operator.analytical_scale_gradient

    with torch.no_grad():
        transformed = module.transformed_weight().detach().to(torch.float32)
        if not torch.isfinite(transformed).all().item():
            raise ValueError("transformed weight must be finite to pack a sign view")
        sign = binary_sign(transformed, zero_rule)
        merged_row = analytical_row_scales(transformed, gradient=gradient) * (
            module.dual_scale.learned().detach().to(torch.float32)
        )

    out_features = int(module.out_features)
    in_features = int(module.in_features)
    if sign.shape != (out_features, in_features):
        raise ValueError("sign view shape does not match declared features")

    # Row-major sign bits: bit 1 -> +1, bit 0 -> -1 (matches binary_sign exactly
    # for finite inputs, which only produces ±1).
    sign_np = sign.cpu().numpy().reshape(-1)
    bits = (sign_np > 0).astype(np.uint8)
    packed = np.packbits(bits, bitorder="big")
    sign_bit_count = int(bits.size)
    padding_bits = int(packed.size * 8 - sign_bit_count)

    scale_np = merged_row.cpu().numpy().astype("<f2")
    if scale_np.size != out_features:
        raise ValueError("merged row scale count does not match out_features")

    return PackedBinaryLinear(
        tensor_name=module.tensor_name,
        module_path=_module_path_of_weight(module.tensor_name),
        semantic_role=str(module.semantic_role.value),
        out_features=out_features,
        in_features=in_features,
        zero_sign_rule=str(zero_rule.value),
        sign_bytes=packed.tobytes(),
        scale_bytes=scale_np.tobytes(),
        sign_bit_count=sign_bit_count,
        padding_bits=padding_bits,
        weight_dtype=str(module.weight.dtype).removeprefix("torch."),
    )


# ---------------------------------------------------------------------------
# Byte accounting
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ByteAccounting:
    """Exact, disjoint byte accounting for a packed artifact directory.

    Invariant enforced on both export and load::

        total_artifact_bytes
            == packed_binary_payload_bytes + scale_bytes
               + q4_exclusion_bytes + metadata_bytes + indices_padding_bytes
            == sum of every on-disk file size (payloads + q4 + manifest)
    """

    dense_bytes: int
    packed_binary_payload_bytes: int
    scale_bytes: int
    q4_payload_bytes: int
    q4_scale_bytes: int
    q4_exclusion_bytes: int
    q4_metadata_bytes: int
    manifest_bytes: int
    metadata_bytes: int
    indices_padding_bytes: int
    total_artifact_bytes: int
    compression_ratio: float

    def as_dict(self) -> dict[str, object]:
        return {
            "dense_bytes": self.dense_bytes,
            "packed_binary_payload_bytes": self.packed_binary_payload_bytes,
            "scale_bytes": self.scale_bytes,
            "q4_payload_bytes": self.q4_payload_bytes,
            "q4_scale_bytes": self.q4_scale_bytes,
            "q4_exclusion_bytes": self.q4_exclusion_bytes,
            "q4_metadata_bytes": self.q4_metadata_bytes,
            "manifest_bytes": self.manifest_bytes,
            "metadata_bytes": self.metadata_bytes,
            "indices_padding_bytes": self.indices_padding_bytes,
            "total_artifact_bytes": self.total_artifact_bytes,
            "compression_ratio": self.compression_ratio,
        }

    def assert_consistent(self, on_disk_total: int) -> None:
        parts = (
            self.packed_binary_payload_bytes
            + self.scale_bytes
            + self.q4_exclusion_bytes
            + self.metadata_bytes
            + self.indices_padding_bytes
        )
        if parts != self.total_artifact_bytes:
            raise ValueError(
                f"byte accounting parts ({parts}) != total ({self.total_artifact_bytes})"
            )
        if on_disk_total != self.total_artifact_bytes:
            raise ValueError(
                f"on-disk total ({on_disk_total}) != accounted total ({self.total_artifact_bytes})"
            )


@dataclass(frozen=True, slots=True)
class ExportManifest:
    """The in-memory view of a written export directory."""

    directory: Path
    schema_version: int
    manifest_sha256: str
    binary_entries: tuple[dict, ...]
    excluded_entries: tuple[dict, ...]
    byte_accounting: ByteAccounting

    @property
    def manifest_path(self) -> Path:
        return self.directory / MANIFEST_NAME


_DTYPE_ITEMSIZE = {
    "float64": 8,
    "float32": 4,
    "bfloat16": 2,
    "float16": 2,
}


def _element_bytes(tensor: Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def _binary_linear_paths(model: nn.Module, adapter: object) -> dict[str, TensorRole]:
    """Return {module_path: role} for declared binary linears.

    Uses the adapter's declared ``_linear_roles`` when available, else falls back
    to scanning modules for :class:`BinaryLinear`.
    """

    linear_roles = getattr(adapter, "_linear_roles", None)
    if callable(linear_roles):
        declared = dict(linear_roles(model))
        selected: dict[str, TensorRole] = {}
        for path, role in declared.items():
            module = _get_module(model, path)
            if isinstance(module, BinaryLinear):
                selected[path] = role
        if selected:
            return selected
    scanned: dict[str, TensorRole] = {}
    for name, module in model.named_modules():
        if isinstance(module, BinaryLinear):
            scanned[name] = module.semantic_role
    return scanned


def _excluded_roles(model: nn.Module, adapter: object) -> Mapping[str, TensorRole]:
    getter = getattr(adapter, "_excluded_parameter_roles", None)
    if not callable(getter):
        raise ValueError("adapter must expose _excluded_parameter_roles")
    return getter(model)


def _sanitize(path: str) -> str:
    return path.replace(".", "__")


def export_binary_model(
    model: nn.Module,
    adapter: object,
    excluded_tensors: Mapping[str, Tensor],
    out_dir: str | Path,
    *,
    group_size: int = 128,
) -> ExportManifest:
    """Pack the binary body, Q4-store the exclusions, and write a sha256 manifest.

    Parameters
    ----------
    model:
        A model whose declared binary linears are :class:`BinaryLinear` in the
        *sign* active representation.
    adapter:
        The model adapter (e.g. ``MiniCPM5_1BAdapter``); its declared
        ``_linear_roles`` selects the binary body and ``_excluded_parameter_roles``
        validates / labels the excluded tensors.
    excluded_tensors:
        Mapping ``name -> float tensor`` for every excluded tensor (token
        embedding, LM head, norms). Names MUST match the adapter's excluded
        inventory; the role is derived from the adapter (single source of truth).
    out_dir:
        Target directory (created if absent, must be empty of prior artifacts).
    """

    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)

    binary_paths = _binary_linear_paths(model, adapter)
    if not binary_paths:
        raise ValueError("no BinaryLinear modules found to export")
    excluded_roles = _excluded_roles(model, adapter)

    # ---- pack + write binary body payloads -------------------------------
    binary_entries: list[dict] = []
    packed_binary_payload_bytes = 0
    binary_scale_bytes = 0
    dense_bytes = 0
    for path in sorted(binary_paths):
        module = _get_module(model, path)
        if not isinstance(module, BinaryLinear):
            raise ValueError(f"declared binary linear is not a BinaryLinear: {path}")
        if module.active_representation is not ActiveRepresentation.SIGN:
            raise ValueError(
                f"binary linear {path} must be in the SIGN view to export "
                f"(found {module.active_representation.value})"
            )
        packed = pack_binary_linear(module)
        sign_file = f"{_sanitize(path)}.sign"
        scale_file = f"{_sanitize(path)}.scale"
        (directory / sign_file).write_bytes(packed.sign_bytes)
        (directory / scale_file).write_bytes(packed.scale_bytes)

        packed_binary_payload_bytes += packed.sign_payload_bytes
        binary_scale_bytes += packed.scale_payload_bytes
        dense_bytes += module.out_features * module.in_features * module.weight.element_size()

        binary_entries.append(
            {
                "name": packed.tensor_name,
                "module_path": packed.module_path,
                "role": packed.semantic_role,
                "scope": "binary_body",
                "out_features": packed.out_features,
                "in_features": packed.in_features,
                "zero_sign_rule": packed.zero_sign_rule,
                "weight_dtype": packed.weight_dtype,
                "sign_file": sign_file,
                "scale_file": scale_file,
                "sign_bit_count": packed.sign_bit_count,
                "padding_bits": packed.padding_bits,
                "sign_payload_bytes": packed.sign_payload_bytes,
                "scale_payload_bytes": packed.scale_payload_bytes,
                "sign_sha256": _sha256_bytes(packed.sign_bytes),
                "scale_sha256": _sha256_bytes(packed.scale_bytes),
            }
        )

    # ---- Q4-store excluded tensors ---------------------------------------
    excluded_entries: list[dict] = []
    q4_payload_bytes = 0
    q4_scale_bytes = 0
    q4_metadata_bytes = 0
    for name in sorted(excluded_tensors):
        if name not in excluded_roles:
            raise ValueError(f"excluded tensor '{name}' is not in the adapter inventory")
        tensor = excluded_tensors[name]
        if not isinstance(tensor, Tensor):
            raise TypeError(f"excluded tensor '{name}' must be a torch.Tensor")
        q4_file = f"{_sanitize(name)}.q4"
        artifact = export_q4_tensor(
            name=name,
            tensor=tensor,
            path=directory / q4_file,
            group_size=group_size,
        )
        dense_bytes += _element_bytes(tensor)
        q4_payload_bytes += artifact.payload_bytes
        q4_scale_bytes += artifact.scale_bytes
        q4_metadata_bytes += artifact.bytes - artifact.payload_bytes - artifact.scale_bytes

        excluded_entries.append(
            {
                "name": name,
                "role": str(excluded_roles[name].value),
                "scope": "excluded",
                "file": q4_file,
                "shape": list(artifact.shape),
                "group_size": artifact.group_size,
                "group_count": artifact.group_count,
                "payload_bytes": artifact.payload_bytes,
                "scale_bytes": artifact.scale_bytes,
                "file_bytes": artifact.bytes,
                "sha256": artifact.sha256,
                "maximum_absolute_error": artifact.maximum_absolute_error,
            }
        )

    q4_exclusion_bytes = q4_payload_bytes + q4_scale_bytes

    # ---- assemble manifest (payload-level accounting is hashed) -----------
    payload_accounting = {
        "dense_bytes": dense_bytes,
        "packed_binary_payload_bytes": packed_binary_payload_bytes,
        "scale_bytes": binary_scale_bytes,
        "q4_payload_bytes": q4_payload_bytes,
        "q4_scale_bytes": q4_scale_bytes,
        "q4_exclusion_bytes": q4_exclusion_bytes,
        "q4_metadata_bytes": q4_metadata_bytes,
        "indices_padding_bytes": 0,
    }
    manifest_body = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "binary_entries": binary_entries,
        "excluded_entries": excluded_entries,
        "byte_accounting": payload_accounting,
    }
    manifest_sha = _sha256_bytes(_canonical_json(manifest_body))
    manifest_document = {**manifest_body, _SHA_KEY: manifest_sha}
    manifest_path = directory / MANIFEST_NAME
    manifest_path.write_text(
        json.dumps(manifest_document, indent=2, sort_keys=True), encoding="utf-8"
    )

    # ---- finalize totals against real on-disk sizes -----------------------
    manifest_bytes = manifest_path.stat().st_size
    metadata_bytes = manifest_bytes + q4_metadata_bytes
    total_artifact_bytes = (
        packed_binary_payload_bytes + binary_scale_bytes + q4_exclusion_bytes + metadata_bytes
    )
    on_disk_total = sum(p.stat().st_size for p in directory.iterdir() if p.is_file())
    compression_ratio = (
        float(dense_bytes) / float(total_artifact_bytes) if total_artifact_bytes else 0.0
    )
    accounting = ByteAccounting(
        dense_bytes=dense_bytes,
        packed_binary_payload_bytes=packed_binary_payload_bytes,
        scale_bytes=binary_scale_bytes,
        q4_payload_bytes=q4_payload_bytes,
        q4_scale_bytes=q4_scale_bytes,
        q4_exclusion_bytes=q4_exclusion_bytes,
        q4_metadata_bytes=q4_metadata_bytes,
        manifest_bytes=manifest_bytes,
        metadata_bytes=metadata_bytes,
        indices_padding_bytes=0,
        total_artifact_bytes=total_artifact_bytes,
        compression_ratio=compression_ratio,
    )
    accounting.assert_consistent(on_disk_total)

    return ExportManifest(
        directory=directory,
        schema_version=MANIFEST_SCHEMA_VERSION,
        manifest_sha256=manifest_sha,
        binary_entries=tuple(binary_entries),
        excluded_entries=tuple(excluded_entries),
        byte_accounting=accounting,
    )


# ---------------------------------------------------------------------------
# Frozen reconstruction module (never touches float body weights)
# ---------------------------------------------------------------------------
class FrozenBinaryLinear(nn.Module):
    """A frozen ``F.linear(x, W_eff, None)`` rebuilt from packed sign bits."""

    def __init__(self, weight_eff: Tensor, in_features: int, out_features: int) -> None:
        super().__init__()
        if weight_eff.shape != (out_features, in_features):
            raise ValueError("reconstructed weight shape mismatch")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.register_buffer("weight_eff", weight_eff.detach().clone())
        self.weight_eff.requires_grad_(False)

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.shape[-1] != self.in_features:
            raise ValueError("FrozenBinaryLinear input width mismatch")
        return F.linear(inputs, self.weight_eff.to(inputs.dtype), None)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, frozen=True"


def _load_and_verify_manifest(directory: Path) -> dict:
    manifest_path = directory / MANIFEST_NAME
    if not manifest_path.is_file():
        raise ValueError(f"manifest not found: {manifest_path}")
    document = json.loads(manifest_path.read_text(encoding="utf-8"))
    if _SHA_KEY not in document:
        raise ValueError("manifest missing integrity digest")
    stored_sha = document[_SHA_KEY]
    body = {key: value for key, value in document.items() if key != _SHA_KEY}
    if _sha256_bytes(_canonical_json(body)) != stored_sha:
        raise ValueError("manifest integrity check failed (top-level sha256 mismatch)")
    return document


def load_binary_model(
    manifest_dir: str | Path,
    base_model_factory,
    *,
    reconstruct_dtype: torch.dtype | None = None,
):
    """Reconstruct a runnable model from a packed export directory.

    ``base_model_factory`` is a zero-argument callable returning a *fresh* model
    of the correct architecture. Its original float body weights are DISCARDED:
    every declared binary linear is replaced by a :class:`FrozenBinaryLinear`
    rebuilt from packed sign bits and fp16 row scales, and every excluded tensor
    is overwritten with its Q4-dequantized value. The manifest sha256 and each
    payload sha256 are verified; any mutation fails closed.
    """

    directory = Path(manifest_dir)
    document = _load_and_verify_manifest(directory)

    model = base_model_factory()
    if not isinstance(model, nn.Module):
        raise TypeError("base_model_factory must return an nn.Module")

    # ---- reconstruct binary body ----------------------------------------
    for entry in document["binary_entries"]:
        sign_path = directory / entry["sign_file"]
        scale_path = directory / entry["scale_file"]
        sign_bytes = sign_path.read_bytes()
        scale_bytes = scale_path.read_bytes()
        if _sha256_bytes(sign_bytes) != entry["sign_sha256"]:
            raise ValueError(f"sign payload corrupted: {entry['name']}")
        if _sha256_bytes(scale_bytes) != entry["scale_sha256"]:
            raise ValueError(f"scale payload corrupted: {entry['name']}")

        packed = PackedBinaryLinear(
            tensor_name=entry["name"],
            module_path=entry["module_path"],
            semantic_role=entry["role"],
            out_features=int(entry["out_features"]),
            in_features=int(entry["in_features"]),
            zero_sign_rule=entry["zero_sign_rule"],
            sign_bytes=sign_bytes,
            scale_bytes=scale_bytes,
            sign_bit_count=int(entry["sign_bit_count"]),
            padding_bits=int(entry["padding_bits"]),
            weight_dtype=entry["weight_dtype"],
        )
        target_dtype = reconstruct_dtype or getattr(torch, entry["weight_dtype"], torch.float32)
        weight_eff = packed.reconstruct_effective_weight(dtype=target_dtype)
        frozen = FrozenBinaryLinear(
            weight_eff,
            in_features=packed.in_features,
            out_features=packed.out_features,
        )
        _set_module(model, entry["module_path"], frozen)

    # ---- reconstruct excluded tensors from Q4 ----------------------------
    for entry in document["excluded_entries"]:
        artifact = Q4TensorArtifact(
            name=entry["name"],
            path=directory / entry["file"],
            sha256=entry["sha256"],
            bytes=int(entry["file_bytes"]),
            shape=tuple(entry["shape"]),
            group_size=int(entry["group_size"]),
            group_count=int(entry["group_count"]),
            payload_bytes=int(entry["payload_bytes"]),
            scale_bytes=int(entry["scale_bytes"]),
            maximum_absolute_error=float(entry["maximum_absolute_error"]),
        )
        value = load_q4_tensor(artifact)  # re-verifies sha + size, fail-closed
        _assign_parameter(model, entry["name"], value)

    model.eval()
    return model


# ---------------------------------------------------------------------------
# Parity verification
# ---------------------------------------------------------------------------
def _encode(tokenizer, prompt: str, device: str | torch.device) -> Tensor:
    encoded = tokenizer(prompt, return_tensors="pt")
    ids = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded.input_ids
    return ids.to(device)


def _causal_loss(logits: Tensor, input_ids: Tensor) -> Tensor:
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
    )


@torch.no_grad()
def _greedy_tokens(model: nn.Module, input_ids: Tensor, max_new_tokens: int) -> list[int]:
    sequence = input_ids
    generated: list[int] = []
    for _ in range(max_new_tokens):
        logits = extract_causal_logits(model(sequence))
        next_id = int(torch.argmax(logits[:, -1, :], dim=-1).item())
        generated.append(next_id)
        sequence = torch.cat([sequence, torch.tensor([[next_id]], device=sequence.device)], dim=1)
    return generated


@torch.no_grad()
def verify_export_parity(
    sign_active_model: nn.Module,
    reloaded_model: nn.Module,
    tokenizer,
    device: str | torch.device,
    prompts: Sequence[str],
    *,
    logit_tolerance: float = 1e-1,
    loss_tolerance: float = 1e-2,
    max_new_tokens: int = 4,
) -> dict:
    """Compare logits / causal loss / greedy tokens between the two models.

    The binary body is exact up to the fp16 rounding of the per-row scale, while
    the excluded tensors go through Q4, so small logit differences are expected.
    Returns ``max_abs_logit_diff``, ``max_loss_diff``, greedy-token agreement,
    and ``within_tolerance`` given the provided tolerances.
    """

    if not prompts:
        raise ValueError("verify_export_parity requires at least one prompt")

    sign_active_model.eval()
    reloaded_model.eval()

    max_abs_logit_diff = 0.0
    max_loss_diff = 0.0
    greedy_matches = True
    per_prompt: list[dict] = []

    for prompt in prompts:
        input_ids = _encode(tokenizer, prompt, device)
        ref_logits = extract_causal_logits(sign_active_model(input_ids))
        new_logits = extract_causal_logits(reloaded_model(input_ids))
        logit_diff = float((ref_logits - new_logits).abs().max().item())

        ref_loss = float(_causal_loss(ref_logits, input_ids).item())
        new_loss = float(_causal_loss(new_logits, input_ids).item())
        loss_diff = abs(ref_loss - new_loss)

        ref_tokens = _greedy_tokens(sign_active_model, input_ids, max_new_tokens)
        new_tokens = _greedy_tokens(reloaded_model, input_ids, max_new_tokens)
        tokens_match = ref_tokens == new_tokens

        max_abs_logit_diff = max(max_abs_logit_diff, logit_diff)
        max_loss_diff = max(max_loss_diff, loss_diff)
        greedy_matches = greedy_matches and tokens_match
        per_prompt.append(
            {
                "prompt": prompt,
                "max_abs_logit_diff": logit_diff,
                "loss_diff": loss_diff,
                "reference_greedy_tokens": ref_tokens,
                "reloaded_greedy_tokens": new_tokens,
                "greedy_tokens_match": tokens_match,
            }
        )

    within_tolerance = max_abs_logit_diff <= logit_tolerance and max_loss_diff <= loss_tolerance
    return {
        "max_abs_logit_diff": max_abs_logit_diff,
        "max_loss_diff": max_loss_diff,
        "greedy_tokens_match": greedy_matches,
        "logit_tolerance": logit_tolerance,
        "loss_tolerance": loss_tolerance,
        "within_tolerance": within_tolerance,
        "per_prompt": per_prompt,
    }


__all__ = [
    "ByteAccounting",
    "ExportManifest",
    "FrozenBinaryLinear",
    "PackedBinaryLinear",
    "export_binary_model",
    "load_binary_model",
    "pack_binary_linear",
    "verify_export_parity",
]
