"""Streaming Ultra-FineWeb training source for BinaryLLM Stage-2 training.

First-principles design
-----------------------
BinaryLLM's progressive binarization needs a *large* fine-tuning token budget
(billions of tokens; the paper uses RedPajama-scale corpora). Our earlier runs
collapsed purely from data starvation (~130K tokens reused), not from a method
bug. Ultra-FineWeb (``openbmb/Ultra-FineWeb``, public/ungated) is a TB-scale,
high-quality English web corpus. It is far too large to download, so this module
*streams* a small, explicit subset of its 2048 English parquet parts and packs
the text online into fixed-length token blocks for training.

Key guarantees:

* **No import side effects / no eager download.** ``datasets`` is imported
  lazily and the network is only touched when a returned iterator is *consumed*.
* **Only a few of 2048 parts are ever referenced.** Callers pass explicit part
  indices; we never enumerate the whole dataset.
* **Train/dev leakage protection.** :func:`assert_parts_disjoint` fails closed
  if the training and held-out dev parts overlap.
* **Deterministic replay.** The train-batch factory is *re-creatable*: each call
  builds a fresh stream and a fresh seeded RNG, so a given ``seed`` yields the
  identical micro-batch order every time (bounded-buffer shuffle, never a
  full-dataset shuffle).
* **Same packing semantics as the sealed corpus.** Concatenate-then-chunk with
  an EOS separator between documents and a dropped trailing partial chunk, so
  every packed sequence is full and the attention mask is all ones — identical
  to :func:`blm_ext.data.pack_documents`, just online.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterable, Iterator, Sequence

import torch

from .data import PackingPolicy, TokenizerLike, _encode

# --------------------------------------------------------------------------- #
# Ultra-FineWeb English subset coordinates
# --------------------------------------------------------------------------- #

ULTRAFINEWEB_REPO = "openbmb/Ultra-FineWeb"
ULTRAFINEWEB_NUM_PARTS = 2048
# Verified layout: data/ultrafineweb_en/ultrafineweb-en-part-XXXX-of-2048.parquet
ULTRAFINEWEB_EN_TEMPLATE = "data/ultrafineweb_en/ultrafineweb-en-part-{part:04d}-of-2048.parquet"
ULTRAFINEWEB_CONTENT_FIELD = "content"

# A re-creatable source of document text: calling it returns a *fresh* iterator
# over document strings. Injecting one of these lets tests drive the packer with
# a tiny fake stream and never hit the network.
TextStreamFactory = Callable[[], Iterator[str]]


# --------------------------------------------------------------------------- #
# Part selection + leakage guard
# --------------------------------------------------------------------------- #


def ultrafineweb_part_files(parts: Sequence[int]) -> list[str]:
    """Map 1-based part indices to their parquet ``data_files`` paths.

    Raises if any index is outside ``1..2048`` or if duplicates are supplied, so
    a typo can never silently widen or narrow the streamed subset.
    """

    if not parts:
        raise ValueError("at least one parquet part index is required")
    seen: set[int] = set()
    files: list[str] = []
    for part in parts:
        p = int(part)
        if not 1 <= p <= ULTRAFINEWEB_NUM_PARTS:
            raise ValueError(f"part {p} out of range 1..{ULTRAFINEWEB_NUM_PARTS}")
        if p in seen:
            raise ValueError(f"duplicate part index {p}")
        seen.add(p)
        files.append(ULTRAFINEWEB_EN_TEMPLATE.format(part=p))
    return files


def assert_parts_disjoint(train_parts: Sequence[int], dev_parts: Sequence[int]) -> None:
    """Fail closed unless the train and dev part sets are disjoint (no leakage)."""

    overlap = set(int(p) for p in train_parts) & set(int(p) for p in dev_parts)
    if overlap:
        raise ValueError(f"train/dev parquet parts overlap (leakage): {sorted(overlap)}")


# --------------------------------------------------------------------------- #
# Text source (lazy, network only on consumption)
# --------------------------------------------------------------------------- #


def ultrafineweb_text_stream_factory(
    parts: Sequence[int],
    *,
    cache_dir: str | None = None,
    content_field: str = ULTRAFINEWEB_CONTENT_FIELD,
) -> TextStreamFactory:
    """Return a re-creatable factory streaming ``content`` strings from parts.

    ``datasets`` is imported lazily inside the returned factory so importing this
    module has no side effects and the network is only touched when the iterator
    is actually consumed. Empty/whitespace-only documents are skipped.
    """

    files = ultrafineweb_part_files(parts)

    def factory() -> Iterator[str]:
        from datasets import load_dataset

        dataset = load_dataset(
            ULTRAFINEWEB_REPO,
            data_files={"train": files},
            split="train",
            streaming=True,
            cache_dir=cache_dir,
        )
        for row in dataset:
            text = row.get(content_field)
            if text and text.strip():
                yield text

    return factory


# --------------------------------------------------------------------------- #
# Online concatenate-then-chunk packing
# --------------------------------------------------------------------------- #


def stream_packed_chunks(
    text_stream: Iterable[str],
    tokenizer: TokenizerLike,
    policy: PackingPolicy,
    *,
    eos_token_id: int | None = None,
) -> Iterator[list[int]]:
    """Pack a stream of document strings into fixed ``sequence_length`` chunks.

    Mirrors :func:`blm_ext.data.pack_documents` semantics but online: each
    document is encoded without special tokens, an EOS separator is appended
    (when the policy requests it), tokens accumulate in a buffer, and every time
    the buffer reaches ``sequence_length`` a full chunk is emitted. The trailing
    partial buffer is never emitted (the stream is effectively unbounded), so
    every chunk is full and needs no padding.
    """

    resolved_eos = (
        eos_token_id if eos_token_id is not None else getattr(tokenizer, "eos_token_id", None)
    )
    if policy.append_eos_between_documents and resolved_eos is None:
        raise ValueError("append_eos_between_documents requires a tokenizer eos_token_id")
    if policy.prepend_bos_per_chunk:
        # Per-chunk BOS is a corpus-packing concern; the online packer keeps the
        # single-stream contract simple and refuses it explicitly.
        raise ValueError("streaming packer does not support prepend_bos_per_chunk")

    seq_len = policy.sequence_length
    buffer: list[int] = []
    for text in text_stream:
        buffer.extend(_encode(tokenizer, text))
        if policy.append_eos_between_documents:
            buffer.append(int(resolved_eos))
        while len(buffer) >= seq_len:
            yield buffer[:seq_len]
            del buffer[:seq_len]


def _bounded_shuffle(
    items: Iterable[list[int]], buffer_size: int, seed: int
) -> Iterator[list[int]]:
    """Yield items in a seed-deterministic, bounded-buffer shuffled order.

    A reservoir-style buffer of at most ``buffer_size`` items decorrelates the
    strictly-sequential packing order without ever materializing the whole
    (unbounded) stream. Determinism holds because the RNG is freshly seeded by
    the caller on every replay.
    """

    if buffer_size < 2:
        yield from items
        return
    rng = random.Random(seed)
    buffer: list[list[int]] = []
    for item in items:
        buffer.append(item)
        if len(buffer) >= buffer_size:
            yield buffer.pop(rng.randrange(len(buffer)))
    rng.shuffle(buffer)
    yield from buffer


# --------------------------------------------------------------------------- #
# Train micro-batch factory + fixed dev slice
# --------------------------------------------------------------------------- #


def make_streaming_train_factory(
    text_stream_factory: TextStreamFactory,
    tokenizer: TokenizerLike,
    policy: PackingPolicy,
    *,
    microbatch: int,
    max_steps: int,
    shuffle_buffer: int = 1024,
    seed: int = 0,
    eos_token_id: int | None = None,
) -> Callable[[], Iterator[dict[str, torch.Tensor]]]:
    """Return a re-creatable factory of ``{input_ids, attention_mask}`` batches.

    The returned callable matches the ``train_factory`` contract consumed by
    :func:`blm_ext.train.run_training`. Each call rebuilds a fresh text stream
    and a fresh seeded shuffle, yields at most ``max_steps`` micro-batches of
    shape ``[microbatch, sequence_length]`` (attention mask all ones), then
    stops. Replays with the same ``seed`` are identical.
    """

    if microbatch < 1:
        raise ValueError("microbatch must be a positive integer")
    if max_steps < 1:
        raise ValueError("max_steps must be a positive integer")

    def factory() -> Iterator[dict[str, torch.Tensor]]:
        chunks = stream_packed_chunks(
            text_stream_factory(), tokenizer, policy, eos_token_id=eos_token_id
        )
        shuffled = _bounded_shuffle(chunks, shuffle_buffer, seed)
        batch: list[list[int]] = []
        steps = 0
        for chunk in shuffled:
            batch.append(chunk)
            if len(batch) == microbatch:
                ids = torch.tensor(batch, dtype=torch.long)
                yield {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
                batch = []
                steps += 1
                if steps >= max_steps:
                    return

    return factory


def materialize_dev_chunks(
    text_stream_factory: TextStreamFactory,
    tokenizer: TokenizerLike,
    policy: PackingPolicy,
    *,
    max_chunks: int,
    eos_token_id: int | None = None,
) -> list[list[int]]:
    """Materialize the first ``max_chunks`` packed chunks from a held-out stream.

    Kept small and fixed (in memory) so perplexity probes are *stable* across all
    progressive phases — the probe must measure the model, not a moving corpus.
    """

    if max_chunks < 1:
        raise ValueError("max_chunks must be a positive integer")
    out: list[list[int]] = []
    for chunk in stream_packed_chunks(
        text_stream_factory(), tokenizer, policy, eos_token_id=eos_token_id
    ):
        out.append(chunk)
        if len(out) >= max_chunks:
            break
    return out


class StreamingDevCorpus:
    """Fixed in-memory dev view exposing the ``PackedCorpus`` probe surface.

    Provides ``.chunks('dev')`` and ``.policy`` so it can back
    :func:`blm_ext.orchestrate.perplexity_probe` without change, while holding a
    frozen slice materialized once from a held-out Ultra-FineWeb part.
    """

    def __init__(self, dev_chunks: Sequence[Sequence[int]], policy: PackingPolicy) -> None:
        self._chunks: list[list[int]] = [list(c) for c in dev_chunks]
        if not self._chunks:
            raise ValueError("StreamingDevCorpus requires at least one dev chunk")
        self.policy = policy

    def chunks(self, split: str = "dev") -> list[list[int]]:
        if split != "dev":
            raise ValueError("StreamingDevCorpus only holds the 'dev' split")
        return self._chunks

    def num_chunks(self, split: str = "dev") -> int:
        return len(self.chunks(split))


def build_streaming_sources(
    tokenizer: TokenizerLike,
    *,
    train_parts: Sequence[int],
    dev_parts: Sequence[int],
    policy: PackingPolicy,
    microbatch: int,
    max_steps: int,
    dev_max_chunks: int,
    shuffle_buffer: int = 1024,
    seed: int = 0,
    cache_dir: str | None = None,
) -> tuple[Callable[[], Iterator[dict[str, torch.Tensor]]], StreamingDevCorpus]:
    """Wire train/dev Ultra-FineWeb streams end-to-end for an orchestrated run.

    Returns ``(train_factory, dev_corpus)`` ready to hand to ``run_training`` and
    ``perplexity_probe`` respectively. Train and dev parts are asserted disjoint
    first so evaluation can never see training bytes.
    """

    assert_parts_disjoint(train_parts, dev_parts)
    train_source = ultrafineweb_text_stream_factory(train_parts, cache_dir=cache_dir)
    dev_source = ultrafineweb_text_stream_factory(dev_parts, cache_dir=cache_dir)

    train_factory = make_streaming_train_factory(
        train_source,
        tokenizer,
        policy,
        microbatch=microbatch,
        max_steps=max_steps,
        shuffle_buffer=shuffle_buffer,
        seed=seed,
    )
    dev_corpus = StreamingDevCorpus(
        materialize_dev_chunks(dev_source, tokenizer, policy, max_chunks=dev_max_chunks),
        policy,
    )
    return train_factory, dev_corpus


__all__ = [
    "ULTRAFINEWEB_REPO",
    "ULTRAFINEWEB_NUM_PARTS",
    "ULTRAFINEWEB_EN_TEMPLATE",
    "ULTRAFINEWEB_CONTENT_FIELD",
    "TextStreamFactory",
    "ultrafineweb_part_files",
    "assert_parts_disjoint",
    "ultrafineweb_text_stream_factory",
    "stream_packed_chunks",
    "make_streaming_train_factory",
    "materialize_dev_chunks",
    "StreamingDevCorpus",
    "build_streaming_sources",
]
