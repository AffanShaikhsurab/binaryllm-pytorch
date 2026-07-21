"""Portable storage-path resolution for ``blm_ext`` artifacts.

All large artifacts (model snapshots, dataset caches, evaluation outputs,
checkpoints) live OUTSIDE the git repository under a single configurable store
root, so nothing heavy or machine-specific is ever committed.

The root is resolved from the ``BLM_STORE`` environment variable and defaults to
``~/binaryllm-store``. Using ``Path.home()`` (rather than a hardcoded absolute
path) keeps the package portable across machines -- SageMaker, GCP, a local box,
or any fresh clone -- and keeps personal absolute paths out of the public repo.

Example
-------
    export BLM_STORE=/mnt/data/binaryllm-store   # optional override
    # otherwise defaults to ~/binaryllm-store

Layout under the store root::

    <store>/models/   # sealed model snapshots (e.g. minicpm5-1b)
    <store>/cache/    # Hugging Face dataset/download caches
    <store>/data/     # downloaded corpus parts (e.g. ultrafineweb parquet)
    <store>/output/   # evaluation bundles, manifests, checkpoints
"""

from __future__ import annotations

import os
from pathlib import Path

STORE_ENV_VAR = "BLM_STORE"
DEFAULT_STORE_DIRNAME = "binaryllm-store"


def store_root() -> Path:
    """Return the configurable artifact store root (``BLM_STORE`` or ~/...)."""

    override = os.environ.get(STORE_ENV_VAR)
    if override:
        return Path(override)
    return Path.home() / DEFAULT_STORE_DIRNAME


def models_dir() -> Path:
    """Directory holding sealed model snapshots."""

    return store_root() / "models"


def cache_dir() -> Path:
    """Hugging Face dataset/download cache directory."""

    return store_root() / "cache" / "hf-datasets"


def data_dir() -> Path:
    """Directory holding downloaded corpus parts (e.g. Ultra-FineWeb parquet)."""

    return store_root() / "data"


def output_root() -> Path:
    """Directory holding evaluation bundles, manifests, and checkpoints."""

    return store_root() / "output"


def model_snapshot(name: str) -> Path:
    """Path to a named model snapshot under the store (e.g. ``"minicpm5-1b"``)."""

    return models_dir() / name


__all__ = [
    "STORE_ENV_VAR",
    "DEFAULT_STORE_DIRNAME",
    "store_root",
    "models_dir",
    "cache_dir",
    "data_dir",
    "output_root",
    "model_snapshot",
]
