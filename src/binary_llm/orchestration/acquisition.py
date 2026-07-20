"""Offline-first acquisition and immutable sealing of model-ladder artifacts."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

MANIFEST_NAME = "artifact-manifest.json"
_SHA256_LENGTH = 64
_GIT_REVISION = re.compile(r"[0-9a-f]{40,64}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == _SHA256_LENGTH
        and all(character in "0123456789abcdef" for character in value)
    )


def directory_identity(files: Sequence[Mapping[str, object]]) -> str:
    canonical = json.dumps(
        list(files), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def file_inventory(root: Path) -> list[dict[str, object]]:
    resolved = root.resolve(strict=True)
    return [
        {
            "path": path.relative_to(resolved).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in sorted(resolved.rglob("*"))
        if path.is_file() and path.name != MANIFEST_NAME
    ]


def verify_artifact_manifest(root: Path) -> dict[str, Any]:
    """Verify a sealed directory's exact paths, sizes, hashes, and identity."""

    resolved = root.resolve(strict=True)
    manifest_path = resolved / MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError("unsupported artifact manifest schema")
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("artifact manifest requires a non-empty file inventory")
    seen: set[str] = set()
    for entry in files:
        if not isinstance(entry, dict):
            raise ValueError("artifact manifest contains an invalid file entry")
        relative = entry.get("path")
        if not isinstance(relative, str) or not relative:
            raise ValueError("artifact manifest contains an invalid path")
        portable = PurePosixPath(relative)
        candidate = (resolved / Path(*portable.parts)).resolve()
        try:
            candidate.relative_to(resolved)
        except ValueError as error:
            raise ValueError(f"artifact manifest path escapes root: {relative}") from error
        if (
            portable.is_absolute()
            or relative in seen
            or not candidate.is_file()
            or not _is_sha256(entry.get("sha256"))
        ):
            raise ValueError(f"artifact manifest path is duplicate, missing, or unsafe: {relative}")
        if candidate.stat().st_size != entry.get("bytes"):
            raise ValueError(f"artifact file size mismatch: {relative}")
        if sha256_file(candidate) != entry["sha256"]:
            raise ValueError(f"artifact file hash mismatch: {relative}")
        seen.add(relative)
    actual = {
        path.relative_to(resolved).as_posix()
        for path in resolved.rglob("*")
        if path.is_file() and path.name != MANIFEST_NAME
    }
    if actual != seen:
        raise ValueError(
            f"artifact manifest inventory mismatch: missing={sorted(actual - seen)}, "
            f"extra={sorted(seen - actual)}"
        )
    if manifest.get("artifact_sha256") != directory_identity(files):
        raise ValueError("artifact manifest identity mismatch")
    return manifest


@dataclass(frozen=True, slots=True)
class ArtifactRequest:
    artifact_id: str
    role: str
    source_type: str
    output: Path
    expected_bytes: int
    model_id: str | None = None
    revision: str | None = None
    source_path: Path | None = None
    allow_patterns: tuple[str, ...] = ()
    parents: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, value: Mapping[str, Any], root: Path) -> ArtifactRequest:
        source = value.get("source")
        if not isinstance(source, Mapping):
            raise ValueError("artifact source must be an object")
        source_type = source.get("type")
        if source_type not in {"huggingface", "local"}:
            raise ValueError("artifact source type must be huggingface or local")
        expected = value.get("expected_bytes")
        if not isinstance(expected, int) or isinstance(expected, bool) or expected < 1:
            raise ValueError("expected_bytes must be a positive integer")
        output_value = value.get("output")
        if not isinstance(output_value, str) or not output_value:
            raise ValueError("artifact output must be a non-empty path")
        model_id = source.get("model_id")
        revision = source.get("revision")
        source_path_value = source.get("path")
        if source_type == "huggingface":
            if not isinstance(model_id, str) or not model_id:
                raise ValueError("Hugging Face source requires model_id")
            if not isinstance(revision, str) or not _GIT_REVISION.fullmatch(revision):
                raise ValueError(
                    "Hugging Face revision must be a full 40-64 character hexadecimal commit"
                )
        elif not isinstance(source_path_value, str) or not source_path_value:
            raise ValueError("local source requires path")
        return cls(
            artifact_id=str(value.get("artifact_id", "")),
            role=str(value.get("role", "")),
            source_type=source_type,
            output=(
                Path(output_value).expanduser().resolve()
                if Path(output_value).expanduser().is_absolute()
                else (root / output_value).resolve()
            ),
            expected_bytes=expected,
            model_id=model_id,
            revision=revision,
            source_path=(
                None if source_path_value is None else (root / source_path_value).resolve()
            ),
            allow_patterns=tuple(source.get("allow_patterns", ())),
            parents=tuple(value.get("parents", ())),
        )

    def __post_init__(self) -> None:
        if not self.artifact_id or not self.role:
            raise ValueError("artifact_id and role must be non-empty")
        if self.source_type == "local" and self.output != self.source_path:
            raise ValueError(
                "local artifacts must be sealed in place (output must equal source path)"
            )


class SnapshotBackend(Protocol):
    def resolve(
        self,
        *,
        model_id: str,
        revision: str,
        allow_patterns: tuple[str, ...],
        cache_dir: Path,
        allow_downloads: bool,
    ) -> Path: ...


class HuggingFaceSnapshotBackend:
    """Lazy adapter around huggingface_hub; local-only unless explicitly authorized."""

    def resolve(
        self,
        *,
        model_id: str,
        revision: str,
        allow_patterns: tuple[str, ...],
        cache_dir: Path,
        allow_downloads: bool,
    ) -> Path:
        from huggingface_hub import HfApi, snapshot_download

        if allow_downloads:
            info = HfApi().model_info(model_id, revision=revision, files_metadata=True)
            if info.sha != revision:
                raise ValueError(f"resolved revision {info.sha!r} differs from pin {revision}")
        return Path(
            snapshot_download(
                model_id,
                revision=revision,
                allow_patterns=list(allow_patterns) or None,
                cache_dir=cache_dir,
                local_files_only=not allow_downloads,
            )
        )


def _free_bytes(path: Path) -> int:
    existing = path
    while not existing.exists():
        existing = existing.parent
    return shutil.disk_usage(existing).free


def _write_manifest(
    root: Path,
    request: ArtifactRequest,
    files: list[dict[str, object]],
) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "artifact_id": request.artifact_id,
        "role": request.role,
        "source": {
            "type": request.source_type,
            **(
                {"model_id": request.model_id, "revision": request.revision}
                if request.source_type == "huggingface"
                else {"path": "."}
            ),
        },
        "expected_bytes": request.expected_bytes,
        "observed_bytes": sum(int(item["bytes"]) for item in files),
        "parents": list(request.parents),
        "files": files,
        "artifact_sha256": directory_identity(files),
    }
    (root / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def _require_request_match(manifest: Mapping[str, Any], request: ArtifactRequest) -> None:
    expected_source = (
        {
            "type": "huggingface",
            "model_id": request.model_id,
            "revision": request.revision,
        }
        if request.source_type == "huggingface"
        else {"type": "local", "path": "."}
    )
    mismatches = {
        "artifact_id": (manifest.get("artifact_id"), request.artifact_id),
        "role": (manifest.get("role"), request.role),
        "source": (manifest.get("source"), expected_source),
        "parents": (manifest.get("parents"), list(request.parents)),
    }
    changed = {
        field: {"observed": observed, "expected": expected}
        for field, (observed, expected) in mismatches.items()
        if observed != expected
    }
    if changed:
        raise ValueError(f"existing seal does not match artifact request: {changed}")


def dry_run_report(
    requests: Sequence[ArtifactRequest],
    *,
    cache_dir: Path,
    allow_downloads: bool,
    free_bytes: Callable[[Path], int] = _free_bytes,
) -> dict[str, Any]:
    artifacts: list[dict[str, Any]] = []
    total_required = 0
    for request in requests:
        if request.output.exists() and (request.output / MANIFEST_NAME).is_file():
            try:
                manifest = verify_artifact_manifest(request.output)
                _require_request_match(manifest, request)
                status = "sealed"
                required = 0
                identity = manifest["artifact_sha256"]
            except (OSError, ValueError, json.JSONDecodeError):
                status, required, identity = "invalid_existing_output", 0, None
        elif request.source_type == "local":
            status = (
                "ready_to_seal"
                if request.source_path and request.source_path.is_dir()
                else "missing"
            )
            required, identity = 0, None
        else:
            status = "cache_or_download" if allow_downloads else "cache_only"
            required, identity = request.expected_bytes, None
        total_required += required
        artifacts.append(
            {
                "artifact_id": request.artifact_id,
                "role": request.role,
                "source_type": request.source_type,
                "output": str(request.output),
                "expected_bytes": request.expected_bytes,
                "required_free_bytes": required,
                "status": status,
                "artifact_sha256": identity,
            }
        )
    available = min(free_bytes(cache_dir), *(free_bytes(item.output) for item in requests))
    return {
        "schema_version": 1,
        "dry_run": True,
        "network_allowed": allow_downloads,
        "cache_dir": str(cache_dir.resolve()),
        "expected_bytes": sum(item.expected_bytes for item in requests),
        "required_free_bytes": total_required,
        "available_free_bytes": available,
        "disk_preflight_ok": available >= total_required,
        "artifacts": artifacts,
    }


def acquire_and_seal(
    requests: Sequence[ArtifactRequest],
    *,
    cache_dir: Path,
    allow_downloads: bool,
    backend: SnapshotBackend | None = None,
    free_bytes: Callable[[Path], int] = _free_bytes,
) -> dict[str, Any]:
    """Resume from cache or sealed outputs; never access network without opt-in."""

    report = dry_run_report(
        requests, cache_dir=cache_dir, allow_downloads=allow_downloads, free_bytes=free_bytes
    )
    if not report["disk_preflight_ok"]:
        raise OSError(
            f"insufficient disk space: need {report['required_free_bytes']} bytes, "
            f"have {report['available_free_bytes']} bytes"
        )
    resolver = backend or HuggingFaceSnapshotBackend()
    results: list[dict[str, Any]] = []
    cache_dir.mkdir(parents=True, exist_ok=True)
    for request in requests:
        if request.output.exists() and (request.output / MANIFEST_NAME).is_file():
            manifest = verify_artifact_manifest(request.output)
            _require_request_match(manifest, request)
            results.append(
                {"artifact_id": request.artifact_id, "status": "reused_seal", **manifest}
            )
            continue
        if request.output.exists() and request.source_type == "huggingface":
            raise FileExistsError(f"unsealed output already exists: {request.output}")
        if request.source_type == "local":
            assert request.source_path is not None
            source = request.source_path.resolve(strict=True)
            if not source.is_dir():
                raise ValueError(f"local artifact is not a directory: {source}")
            files = file_inventory(source)
            manifest = _write_manifest(source, request, files)
            verify_artifact_manifest(source)
            results.append(
                {"artifact_id": request.artifact_id, "status": "sealed_local", **manifest}
            )
            continue
        assert request.model_id is not None and request.revision is not None
        source = resolver.resolve(
            model_id=request.model_id,
            revision=request.revision,
            allow_patterns=request.allow_patterns,
            cache_dir=cache_dir,
            allow_downloads=allow_downloads,
        ).resolve(strict=True)
        source_files = [path for path in source.rglob("*") if path.is_file()]
        exact_bytes = sum(path.stat().st_size for path in source_files)
        if free_bytes(request.output) < exact_bytes:
            raise OSError(f"insufficient disk space to stage {request.artifact_id}")
        request.output.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(
            tempfile.mkdtemp(prefix=f".{request.output.name}.", dir=request.output.parent)
        )
        try:
            for path in source_files:
                relative = path.relative_to(source)
                target = staging / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
            files = file_inventory(staging)
            manifest = _write_manifest(staging, request, files)
            verify_artifact_manifest(staging)
            staging.replace(request.output)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
        results.append(
            {"artifact_id": request.artifact_id, "status": "sealed_snapshot", **manifest}
        )
    return {
        "schema_version": 1,
        "dry_run": False,
        "network_allowed": allow_downloads,
        "artifacts": results,
    }


def load_workflow(path: Path, root: Path | None = None) -> tuple[ArtifactRequest, ...]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema_version") != 1 or not isinstance(value.get("artifacts"), list):
        raise ValueError("workflow must use schema_version 1 and contain artifacts")
    base = (root or path.parent).resolve()
    requests = tuple(ArtifactRequest.from_dict(item, base) for item in value["artifacts"])
    ids = tuple(item.artifact_id for item in requests)
    if len(ids) != len(set(ids)):
        raise ValueError("workflow artifact IDs must be unique")
    known: set[str] = set()
    for request in requests:
        if any(parent not in known for parent in request.parents):
            raise ValueError(f"artifact {request.artifact_id} has an undeclared or forward parent")
        known.add(request.artifact_id)
    return requests


__all__ = [
    "MANIFEST_NAME",
    "ArtifactRequest",
    "HuggingFaceSnapshotBackend",
    "SnapshotBackend",
    "acquire_and_seal",
    "directory_identity",
    "dry_run_report",
    "file_inventory",
    "load_workflow",
    "sha256_file",
    "verify_artifact_manifest",
]
