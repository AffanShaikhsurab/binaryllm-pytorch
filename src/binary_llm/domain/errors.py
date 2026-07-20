"""Stable machine-readable failures exposed by the public framework."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from enum import StrEnum
from typing import Any


class Retryability(StrEnum):
    NEVER = "never"
    AFTER_REMEDIATION = "after_remediation"
    FROM_CHECKPOINT = "from_checkpoint"
    TRANSIENT = "transient"


class FrameworkFailure(Exception):
    category = "framework"

    def __init__(
        self,
        message: str,
        *,
        retryability: Retryability,
        code: str | None = None,
        affected_ids: Mapping[str, Iterable[str]] | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> None:
        if not message:
            raise ValueError("failure message must be non-empty")
        self.message = message
        self.code = code or self.category
        self.retryability = retryability
        self.affected_ids = {
            key: tuple(sorted(set(values))) for key, values in (affected_ids or {}).items()
        }
        self.context = dict(context or {})
        super().__init__(message)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "error_type": type(self).__name__,
            "code": self.code,
            "message": self.message,
            "retryability": self.retryability.value,
            "affected_ids": {key: list(values) for key, values in self.affected_ids.items()},
            "context": self.context,
        }


class NumericalFailure(FrameworkFailure):
    category = "numerical"
