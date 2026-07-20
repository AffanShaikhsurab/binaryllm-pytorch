"""Deterministic grouped Q4 storage for tensors excluded from the binary body."""

from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

Q4_MAGIC = b"BLLMQ4\0\0"
_HEADER = struct.Struct("<8sQ")


@dataclass(frozen=True, slots=True)
class Q4TensorArtifact:
    name: str
    path: Path
    sha256: str
    bytes: int
    shape: tuple[int, ...]
    group_size: int
    group_count: int
    payload_bytes: int
    scale_bytes: int
    maximum_absolute_error: float


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _quantize_group(group: Tensor) -> tuple[Tensor, float]:
    maximum = float(group.abs().max().item())
    scale = 1.0 if maximum == 0.0 else maximum / 7.0
    quantized = torch.round(group / scale).clamp(-8, 7).to(torch.int8)
    return quantized, scale


def export_q4_tensor(
    *,
    name: str,
    tensor: Tensor,
    path: Path,
    group_size: int = 128,
) -> Q4TensorArtifact:
    """Write grouped symmetric Q4 values and FP16 scales without hidden dense bytes."""

    if not name:
        raise ValueError("Q4 tensor name must be explicit")
    if not isinstance(tensor, Tensor) or not tensor.is_floating_point() or tensor.ndim < 1:
        raise TypeError("Q4 source must be a non-empty floating tensor")
    if not torch.isfinite(tensor).all().item():
        raise ValueError("Q4 source tensor must be finite")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
        raise ValueError("group_size must be a positive integer")
    flat = tensor.detach().to(dtype=torch.float32, device="cpu").contiguous().view(-1)
    codes = bytearray((flat.numel() + 1) // 2)
    scales: list[float] = []
    maximum_error = 0.0
    for group_index, start in enumerate(range(0, flat.numel(), group_size)):
        group = flat[start : start + group_size]
        quantized, scale = _quantize_group(group)
        scales.append(scale)
        maximum_error = max(
            maximum_error,
            float((group - quantized.to(torch.float32) * scale).abs().max().item()),
        )
        for local_index, value in enumerate(quantized.tolist()):
            absolute = start + local_index
            encoded = int(value) + 8
            if absolute % 2 == 0:
                codes[absolute // 2] = encoded
            else:
                codes[absolute // 2] |= encoded << 4
    metadata = {
        "schema_version": 1,
        "name": name,
        "shape": list(tensor.shape),
        "dtype": "q4_symmetric",
        "group_size": group_size,
        "group_count": len(scales),
        "element_count": flat.numel(),
        "payload_bytes": len(codes),
        "scale_dtype": "float16",
        "scale_bytes": len(scales) * 2,
    }
    metadata_bytes = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as handle:
        handle.write(_HEADER.pack(Q4_MAGIC, len(metadata_bytes)))
        handle.write(metadata_bytes)
        handle.write(codes)
        for scale in scales:
            if not math.isfinite(scale):
                raise ValueError("Q4 scale must be finite")
            handle.write(struct.pack("<e", scale))
    return Q4TensorArtifact(
        name=name,
        path=target,
        sha256=_sha256_file(target),
        bytes=target.stat().st_size,
        shape=tuple(tensor.shape),
        group_size=group_size,
        group_count=len(scales),
        payload_bytes=len(codes),
        scale_bytes=len(scales) * 2,
        maximum_absolute_error=maximum_error,
    )


def load_q4_tensor(artifact: Q4TensorArtifact) -> Tensor:
    """Decode a Q4 tensor for correctness and parity testing."""

    path = Path(artifact.path)
    if _sha256_file(path) != artifact.sha256 or path.stat().st_size != artifact.bytes:
        raise ValueError("Q4 artifact size or checksum mismatch")
    with path.open("rb") as handle:
        magic, metadata_length = _HEADER.unpack(handle.read(_HEADER.size))
        if magic != Q4_MAGIC:
            raise ValueError("Q4 artifact magic mismatch")
        metadata = json.loads(handle.read(metadata_length))
        payload = handle.read(metadata["payload_bytes"])
        scales_raw = handle.read(metadata["scale_bytes"])
        if handle.read(1):
            raise ValueError("Q4 artifact contains unaccounted trailing bytes")
    element_count = metadata["element_count"]
    values = torch.empty(element_count, dtype=torch.float32)
    for index in range(element_count):
        byte = payload[index // 2]
        encoded = (byte & 0x0F) if index % 2 == 0 else (byte >> 4)
        group = index // metadata["group_size"]
        scale = struct.unpack_from("<e", scales_raw, group * 2)[0]
        values[index] = (encoded - 8) * scale
    return values.view(tuple(metadata["shape"]))


__all__ = ["Q4TensorArtifact", "export_q4_tensor", "load_q4_tensor"]
