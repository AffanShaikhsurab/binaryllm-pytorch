from __future__ import annotations

import pytest
import torch

from binary_llm.export import export_q4_tensor, load_q4_tensor


@pytest.mark.parametrize("shape", [(3,), (3, 5), (2, 3, 5)])
def test_q4_round_trip_is_bounded_and_fully_accounted(tmp_path, shape) -> None:
    source = torch.linspace(-3.0, 3.0, steps=int(torch.tensor(shape).prod())).view(shape)

    artifact = export_q4_tensor(
        name="model.embed_tokens.weight",
        tensor=source,
        path=tmp_path / "embedding.bllmq4",
        group_size=7,
    )
    decoded = load_q4_tensor(artifact)

    assert decoded.shape == source.shape
    assert artifact.payload_bytes == (source.numel() + 1) // 2
    assert artifact.scale_bytes == artifact.group_count * 2
    assert torch.max(torch.abs(decoded - source)).item() <= artifact.maximum_absolute_error + 0.002
    assert artifact.bytes == artifact.path.stat().st_size


def test_q4_loader_rejects_corruption(tmp_path) -> None:
    artifact = export_q4_tensor(
        name="lm_head.weight",
        tensor=torch.randn(4, 5),
        path=tmp_path / "head.bllmq4",
    )
    data = bytearray(artifact.path.read_bytes())
    data[-1] ^= 0x01
    artifact.path.write_bytes(data)

    with pytest.raises(ValueError, match="checksum"):
        load_q4_tensor(artifact)
