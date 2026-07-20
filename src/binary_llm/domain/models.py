"""Minimal public domain records used by model adapters."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True, slots=True)
class ModelIdentity:
    model_id: str
    revision: str
    tokenizer_revision: str
    architecture: str
    parameter_count: int
    config_hash: str
    tokenizer_hashes: tuple[str, ...]
    template_hashes: tuple[str, ...]
    weight_hashes: tuple[str, ...]
    tied_weights: bool
    schema_version: int = 1

    def __post_init__(self) -> None:
        for field in ("model_id", "revision", "tokenizer_revision", "architecture", "config_hash"):
            if not getattr(self, field):
                raise ValueError(f"{field} must be non-empty")
        if self.parameter_count < 1:
            raise ValueError("parameter_count must be positive")
        if self.schema_version != 1:
            raise ValueError("unsupported schema_version")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
