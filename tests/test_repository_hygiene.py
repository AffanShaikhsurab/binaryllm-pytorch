from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).parents[1]
FORBIDDEN_SUFFIXES = {
    ".bin",
    ".ckpt",
    ".onnx",
    ".parquet",
    ".pdf",
    ".pt",
    ".pth",
    ".safetensors",
}
IGNORED_DIRECTORIES = {".git", ".pytest_cache", ".ruff_cache", "__pycache__", "build", "dist"}


def _is_ignored(path: Path) -> bool:
    return any(
        part in IGNORED_DIRECTORIES or part.startswith(".venv") or part.endswith(".egg-info")
        for part in path.parts
    )


def repository_files() -> list[Path]:
    return [path for path in ROOT.rglob("*") if path.is_file() and not _is_ignored(path)]


def test_repository_contains_no_artifact_payloads_or_oversized_files() -> None:
    for path in repository_files():
        assert path.suffix.lower() not in FORBIDDEN_SUFFIXES, path
        assert path.stat().st_size < 1_000_000, path


def test_repository_has_no_private_coupling_or_absolute_windows_paths() -> None:
    forbidden = (
        "iris_" + "training",
        "C:" + "\\Users\\",
        "/Users/" + "affan/",
        "arn:" + "aws:",
        "AK" + "IA",
    )
    for path in repository_files():
        if path.suffix.lower() not in {".py", ".md", ".toml", ".json", ".yaml", ".yml", ".sh"}:
            continue
        text = path.read_text(encoding="utf-8")
        for marker in forbidden:
            assert marker not in text, f"{marker!r} found in {path.relative_to(ROOT)}"
