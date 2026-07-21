"""Deterministic evaluation-corpus + split pipeline with sealed manifests.

First-principles design
-----------------------
This module builds a *frozen*, leakage-free language-modeling evaluation corpus
from a licensed, standard text dataset (WikiText, used ubiquitously for LM
perplexity) and seals a JSON manifest so any later evaluation can be proven to
run against exactly the same bytes.

Guarantees:

* **No import side effects.** Nothing is downloaded or read at import time; the
  network is only touched when :func:`build_corpus_splits` (or a wrapper) is
  called explicitly.
* **No leakage / no duplicates.** Documents are de-duplicated by an exact
  normalized-text SHA-256 both *within* and *across* splits, and the three
  split hash sets are asserted pairwise disjoint (fail closed otherwise).
* **Deterministic packing.** Standard concatenate-then-chunk packing for LM
  perplexity, with an explicitly recorded policy (sequence length, partial-chunk
  drop, BOS/EOS handling, attention-mask policy).
* **Sealed manifest.** A canonical JSON manifest captures dataset id/config,
  per-split document counts, a single SHA-256 over each split's sorted document
  hashes, tokenizer identity, packing policy, token counts, and a top-level
  manifest SHA-256. :func:`verify_manifest` recomputes and fails closed on any
  mismatch.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import torch
from torch import Tensor

from .paths import cache_dir as _cache_dir
from .paths import output_root as _output_root

# --------------------------------------------------------------------------- #
# Sealed defaults
# --------------------------------------------------------------------------- #

DEFAULT_DATASET_ID = "wikitext"
DEFAULT_CONFIG = "wikitext-2-raw-v1"
SUPPORTED_CONFIGS = ("wikitext-2-raw-v1", "wikitext-103-raw-v1")

DEFAULT_CACHE_DIR = str(_cache_dir())
DEFAULT_OUTPUT_ROOT = str(_output_root())

# Map our canonical split names onto the dataset's own splits. The dataset's
# validation becomes the held-out `dev`; its test becomes the sealed `blind`
# set. Deriving from the dataset's own partitioning is the most defensible way
# to keep splits leakage-free.
_SOURCE_SPLIT_FOR = {"train": "train", "dev": "validation", "blind": "test"}

# De-duplication priority when the *same* normalized document appears in more
# than one split. Held-out sets win so the evaluation sets stay pristine and any
# collision is removed from the (larger, less precious) train split.
_DEDUP_PRIORITY = ("blind", "dev", "train")

_SPLIT_NAMES = ("train", "dev", "blind")


# --------------------------------------------------------------------------- #
# Tokenizer protocol (real HF tokenizers satisfy this; tests supply a stub)
# --------------------------------------------------------------------------- #


@runtime_checkable
class TokenizerLike(Protocol):
    """Minimal surface this module needs from a tokenizer."""

    name_or_path: str
    vocab_size: int

    def __call__(self, text: str, add_special_tokens: bool = ...) -> Mapping[str, Any]: ...


def _encode(tokenizer: TokenizerLike, text: str) -> list[int]:
    """Encode a single document to raw token ids without special tokens.

    Special tokens are handled explicitly by the packing policy (see
    :class:`PackingPolicy`), never implicitly by the tokenizer, so packing stays
    reproducible and auditable.
    """

    encoded = tokenizer(text, add_special_tokens=False)
    ids = encoded["input_ids"]
    return [int(token) for token in ids]


# --------------------------------------------------------------------------- #
# Documents and hashing
# --------------------------------------------------------------------------- #


def normalize_text(text: str) -> str:
    """Collapse all runs of whitespace so hashing is stable across formatting."""

    return " ".join(text.split())


def document_hash(text: str) -> str:
    """SHA-256 hex digest of the normalized document text."""

    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class Document:
    """A single non-empty corpus document plus its normalized-text hash."""

    text: str
    hash: str

    @classmethod
    def from_text(cls, text: str) -> Document:
        return cls(text=text, hash=document_hash(text))


# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class CorpusSplits:
    """The three leakage-free splits, document order preserved from source."""

    train: tuple[Document, ...]
    dev: tuple[Document, ...]
    blind: tuple[Document, ...]

    def as_mapping(self) -> dict[str, tuple[Document, ...]]:
        return {"train": self.train, "dev": self.dev, "blind": self.blind}

    def hashes(self) -> dict[str, list[str]]:
        return {name: [doc.hash for doc in docs] for name, docs in self.as_mapping().items()}


def assert_splits_disjoint(splits: Mapping[str, Sequence[Document]]) -> None:
    """Fail closed unless every pair of split hash sets is disjoint.

    This is the last-line safety assertion. The build pipeline already removes
    cross-split duplicates deterministically, so in normal operation this never
    fires; it exists to catch any regression that would leak documents.
    """

    names = list(splits.keys())
    hash_sets = {name: {doc.hash for doc in docs} for name, docs in splits.items()}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            overlap = hash_sets[a] & hash_sets[b]
            if overlap:
                sample = sorted(overlap)[:5]
                raise ValueError(
                    f"split leakage detected between '{a}' and '{b}': "
                    f"{len(overlap)} shared document hash(es); sample={sample}"
                )


def _dedupe_across_splits(
    raw: Mapping[str, list[Document]],
    *,
    priority: Sequence[str] = _DEDUP_PRIORITY,
) -> dict[str, tuple[Document, ...]]:
    """Remove within- and cross-split duplicates deterministically.

    Splits are processed in ``priority`` order; the first split to claim a hash
    keeps it and every later split drops it. Within each split the original
    source order is preserved.
    """

    seen: set[str] = set()
    result: dict[str, tuple[Document, ...]] = {}
    for name in priority:
        kept: list[Document] = []
        for doc in raw[name]:
            if doc.hash in seen:
                continue
            seen.add(doc.hash)
            kept.append(doc)
        result[name] = tuple(kept)
    # Preserve canonical key ordering regardless of priority order.
    return {name: result[name] for name in _SPLIT_NAMES}


def _documents_from_lines(lines: Sequence[str]) -> list[Document]:
    """Drop empty lines and build hashed documents in source order."""

    documents: list[Document] = []
    for line in lines:
        if not line or not line.strip():
            continue
        documents.append(Document.from_text(line))
    return documents


def build_corpus_splits(
    config_name: str = DEFAULT_CONFIG,
    *,
    dataset_id: str = DEFAULT_DATASET_ID,
    cache_dir: str = DEFAULT_CACHE_DIR,
    priority: Sequence[str] = _DEDUP_PRIORITY,
) -> CorpusSplits:
    """Download (if needed) and build the three leakage-free splits.

    This is the only function that touches the network/disk dataset cache, and
    only when explicitly called. Downloads/caching happen under ``cache_dir``.
    """

    if config_name not in SUPPORTED_CONFIGS:
        raise ValueError(
            f"unsupported config '{config_name}'; supported: {list(SUPPORTED_CONFIGS)}"
        )

    # Imported lazily so importing this module never triggers a dataset import.
    from datasets import load_dataset

    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(dataset_id, config_name, cache_dir=cache_dir)

    raw: dict[str, list[Document]] = {}
    for split_name, source_split in _SOURCE_SPLIT_FOR.items():
        if source_split not in dataset:
            raise ValueError(
                f"dataset '{dataset_id}/{config_name}' has no '{source_split}' split "
                f"required to build '{split_name}'"
            )
        lines = list(dataset[source_split]["text"])
        raw[split_name] = _documents_from_lines(lines)

    deduped = _dedupe_across_splits(raw, priority=priority)
    splits = CorpusSplits(train=deduped["train"], dev=deduped["dev"], blind=deduped["blind"])
    assert_splits_disjoint(splits.as_mapping())
    return splits


# --------------------------------------------------------------------------- #
# Packing policy + packed corpus
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class PackingPolicy:
    """Explicit, recorded policy for concatenate-then-chunk LM packing.

    Standard perplexity packing: encode each document without special tokens,
    optionally append an EOS separator between documents, concatenate the whole
    split into one token stream, then split into fixed ``sequence_length``
    chunks. The trailing partial chunk is dropped so every packed sequence is
    full and requires no padding (attention mask is therefore all ones).
    """

    sequence_length: int = 1024
    drop_last_partial_chunk: bool = True
    append_eos_between_documents: bool = True
    prepend_bos_per_chunk: bool = False
    attention_mask_policy: str = "all_ones_packed"

    def __post_init__(self) -> None:
        if not isinstance(self.sequence_length, int) or self.sequence_length < 1:
            raise ValueError("sequence_length must be a positive integer")
        if self.attention_mask_policy != "all_ones_packed":
            raise ValueError("only the 'all_ones_packed' attention-mask policy is supported")
        if not self.drop_last_partial_chunk:
            # A retained partial chunk would need padding, which this packing
            # (and its all-ones mask) intentionally does not implement.
            raise ValueError("packing requires dropping the last partial chunk")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def pack_documents(
    documents: Sequence[Document],
    tokenizer: TokenizerLike,
    policy: PackingPolicy,
    *,
    eos_token_id: int | None = None,
    bos_token_id: int | None = None,
) -> tuple[list[list[int]], int]:
    """Concatenate-then-chunk pack documents into fixed-length token blocks.

    Returns ``(chunks, raw_token_count)`` where ``raw_token_count`` is the total
    number of tokens in the concatenated stream *before* the partial-chunk drop.
    """

    resolved_eos = (
        eos_token_id if eos_token_id is not None else getattr(tokenizer, "eos_token_id", None)
    )
    resolved_bos = (
        bos_token_id if bos_token_id is not None else getattr(tokenizer, "bos_token_id", None)
    )
    if policy.append_eos_between_documents and resolved_eos is None:
        raise ValueError("append_eos_between_documents requires a tokenizer eos_token_id")
    if policy.prepend_bos_per_chunk and resolved_bos is None:
        raise ValueError("prepend_bos_per_chunk requires a tokenizer bos_token_id")

    stream: list[int] = []
    for doc in documents:
        stream.extend(_encode(tokenizer, doc.text))
        if policy.append_eos_between_documents:
            stream.append(int(resolved_eos))

    raw_token_count = len(stream)
    seq_len = policy.sequence_length
    chunk_body = seq_len - 1 if policy.prepend_bos_per_chunk else seq_len

    chunks: list[list[int]] = []
    n_full = raw_token_count // chunk_body
    for i in range(n_full):
        body = stream[i * chunk_body : (i + 1) * chunk_body]
        chunk = ([int(resolved_bos)] + body) if policy.prepend_bos_per_chunk else body
        chunks.append(chunk)
    return chunks, raw_token_count


class PackedCorpus:
    """A packed, deterministic view over :class:`CorpusSplits` for evaluation."""

    def __init__(
        self,
        splits: CorpusSplits,
        tokenizer: TokenizerLike,
        policy: PackingPolicy | None = None,
    ) -> None:
        self.splits = splits
        self.tokenizer = tokenizer
        self.policy = policy or PackingPolicy()
        self._chunks: dict[str, list[list[int]]] = {}
        self._raw_token_counts: dict[str, int] = {}
        for name, docs in splits.as_mapping().items():
            chunks, raw = pack_documents(docs, tokenizer, self.policy)
            self._chunks[name] = chunks
            self._raw_token_counts[name] = raw

    def _require_split(self, split: str) -> None:
        if split not in self._chunks:
            raise ValueError(f"unknown split '{split}'; expected one of {_SPLIT_NAMES}")

    def chunks(self, split: str) -> list[list[int]]:
        self._require_split(split)
        return self._chunks[split]

    def num_chunks(self, split: str) -> int:
        self._require_split(split)
        return len(self._chunks[split])

    def packed_token_count(self, split: str) -> int:
        return self.num_chunks(split) * self.policy.sequence_length

    def raw_token_count(self, split: str) -> int:
        self._require_split(split)
        return self._raw_token_counts[split]

    def iter_batches(self, split: str, batch_size: int) -> Iterator[dict[str, Tensor]]:
        """Yield fixed-order batches of packed sequences.

        Each yielded dict has ``input_ids`` and ``attention_mask`` tensors of
        shape ``[batch, sequence_length]``. Chunk order is deterministic (source
        packing order); the final batch may be smaller than ``batch_size``.
        """

        self._require_split(split)
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        chunks = self._chunks[split]
        for start in range(0, len(chunks), batch_size):
            window = chunks[start : start + batch_size]
            input_ids = torch.tensor(window, dtype=torch.long)
            attention_mask = torch.ones_like(input_ids)
            yield {"input_ids": input_ids, "attention_mask": attention_mask}


# --------------------------------------------------------------------------- #
# Manifest sealing + verification
# --------------------------------------------------------------------------- #

MANIFEST_FILENAME = "data-manifest.json"
_MANIFEST_HASH_KEY = "manifest_sha256"


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _split_hashes_digest(hashes: Sequence[str]) -> str:
    """Single SHA-256 over the concatenation of a split's *sorted* hashes."""

    joined = "\n".join(sorted(hashes))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def _seal(body: dict[str, Any]) -> dict[str, Any]:
    """Attach the top-level manifest SHA-256 over the canonical body."""

    manifest_hash = hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()
    return {**body, _MANIFEST_HASH_KEY: manifest_hash}


def build_manifest(
    name: str,
    corpus: PackedCorpus,
    *,
    config_name: str,
    dataset_id: str = DEFAULT_DATASET_ID,
) -> dict[str, Any]:
    """Build the sealed manifest dict for a packed corpus."""

    hashes = corpus.splits.hashes()
    split_records: dict[str, Any] = {}
    for split_name in _SPLIT_NAMES:
        split_records[split_name] = {
            "doc_count": len(hashes[split_name]),
            "doc_hashes_sha256": _split_hashes_digest(hashes[split_name]),
            "raw_token_count": corpus.raw_token_count(split_name),
            "packed_token_count": corpus.packed_token_count(split_name),
            "chunk_count": corpus.num_chunks(split_name),
        }

    body: dict[str, Any] = {
        "name": name,
        "dataset": {"id": dataset_id, "config": config_name},
        "splits": split_records,
        "tokenizer": {
            "name": str(getattr(corpus.tokenizer, "name_or_path", "unknown")),
            "vocab_size": int(corpus.tokenizer.vocab_size),
        },
        "sequence_length": corpus.policy.sequence_length,
        "packing_policy": corpus.policy.to_dict(),
        "schema_version": 1,
    }
    return _seal(body)


def manifest_path_for(name: str, output_root: str = DEFAULT_OUTPUT_ROOT) -> Path:
    return Path(output_root) / name / MANIFEST_FILENAME


def write_manifest(
    name: str,
    manifest: Mapping[str, Any],
    *,
    output_root: str = DEFAULT_OUTPUT_ROOT,
) -> Path:
    """Write the sealed manifest as pretty JSON and return its path."""

    path = manifest_path_for(name, output_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return path


def verify_manifest(path: str | Path) -> dict[str, Any]:
    """Recompute the top-level manifest SHA-256 and fail closed on mismatch.

    Returns the parsed manifest when valid; raises ``ValueError`` otherwise.
    """

    manifest_path = Path(path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if _MANIFEST_HASH_KEY not in manifest:
        raise ValueError(f"manifest at {manifest_path} is missing '{_MANIFEST_HASH_KEY}'")
    stored = manifest[_MANIFEST_HASH_KEY]
    body = {key: value for key, value in manifest.items() if key != _MANIFEST_HASH_KEY}
    recomputed = hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()
    if recomputed != stored:
        raise ValueError(
            f"manifest integrity check failed for {manifest_path}: "
            f"stored={stored} recomputed={recomputed}"
        )
    return manifest


# --------------------------------------------------------------------------- #
# Top-level convenience orchestration
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class SealedCorpus:
    """A packed corpus plus the path to its sealed manifest."""

    corpus: PackedCorpus
    manifest: dict[str, Any] = field(default_factory=dict)
    manifest_path: Path | None = None


def build_and_seal(
    name: str,
    tokenizer: TokenizerLike,
    *,
    config_name: str = DEFAULT_CONFIG,
    sequence_length: int = 1024,
    cache_dir: str = DEFAULT_CACHE_DIR,
    output_root: str = DEFAULT_OUTPUT_ROOT,
    packing_policy: PackingPolicy | None = None,
) -> SealedCorpus:
    """Build splits, pack, and write a sealed manifest in one deterministic call."""

    splits = build_corpus_splits(config_name, cache_dir=cache_dir)
    policy = packing_policy or PackingPolicy(sequence_length=sequence_length)
    corpus = PackedCorpus(splits, tokenizer, policy)
    manifest = build_manifest(name, corpus, config_name=config_name)
    path = write_manifest(name, manifest, output_root=output_root)
    return SealedCorpus(corpus=corpus, manifest=manifest, manifest_path=path)


__all__ = [
    "DEFAULT_CACHE_DIR",
    "DEFAULT_CONFIG",
    "DEFAULT_DATASET_ID",
    "DEFAULT_OUTPUT_ROOT",
    "MANIFEST_FILENAME",
    "SUPPORTED_CONFIGS",
    "CorpusSplits",
    "Document",
    "PackedCorpus",
    "PackingPolicy",
    "SealedCorpus",
    "TokenizerLike",
    "assert_splits_disjoint",
    "build_and_seal",
    "build_corpus_splits",
    "build_manifest",
    "document_hash",
    "manifest_path_for",
    "normalize_text",
    "pack_documents",
    "verify_manifest",
    "write_manifest",
]
