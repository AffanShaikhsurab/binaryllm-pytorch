"""CPU-only tests for the streaming Ultra-FineWeb training source.

These never touch the network: a tiny fake text stream drives the online packer
directly. They lock down packing shape, mask semantics, deterministic replay,
the max_steps bound, and the train/dev leakage guard.
"""

from __future__ import annotations

import pytest
import torch

from blm_ext.data import PackingPolicy
from blm_ext.streaming import (
    StreamingDevCorpus,
    assert_parts_disjoint,
    make_streaming_train_factory,
    materialize_dev_chunks,
    stream_packed_chunks,
    ultrafineweb_part_files,
)


class FakeTokenizer:
    """Deterministic char-code tokenizer (mirrors the corpus test stub)."""

    def __init__(self) -> None:
        self.vocab_size = 256
        self.bos_token_id = 1
        self.eos_token_id = 2

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:  # noqa: ARG002
        return {"input_ids": [ord(ch) % self.vocab_size for ch in text]}


def _fake_stream_factory(docs):
    """Return a re-creatable factory over a fixed list of document strings."""

    def factory():
        yield from docs

    return factory


DOCS = [
    "the quick brown fox jumps over the lazy dog",
    "pack my box with five dozen liquor jugs",
    "sphinx of black quartz judge my vow",
    "how vexingly quick daft zebras jump",
    "the five boxing wizards jump quickly",
]


# --------------------------------------------------------------------------- #
# Packing shape + mask semantics
# --------------------------------------------------------------------------- #


def test_stream_packed_chunks_are_exactly_seq_len():
    tok = FakeTokenizer()
    policy = PackingPolicy(sequence_length=8)
    chunks = list(stream_packed_chunks(_fake_stream_factory(DOCS)(), tok, policy))
    assert chunks, "expected at least one packed chunk"
    for chunk in chunks:
        assert len(chunk) == 8
        assert all(isinstance(t, int) for t in chunk)


def test_microbatch_shape_and_all_ones_mask():
    tok = FakeTokenizer()
    policy = PackingPolicy(sequence_length=8)
    factory = make_streaming_train_factory(
        _fake_stream_factory(DOCS),
        tok,
        policy,
        microbatch=2,
        max_steps=1,
        shuffle_buffer=1,
    )
    batch = next(iter(factory()))
    assert batch["input_ids"].shape == (2, 8)
    assert batch["attention_mask"].shape == (2, 8)
    assert torch.equal(
        batch["attention_mask"], torch.ones(2, 8, dtype=batch["attention_mask"].dtype)
    )


# --------------------------------------------------------------------------- #
# Re-creatable + deterministic
# --------------------------------------------------------------------------- #


def test_factory_is_recreatable_and_deterministic():
    tok = FakeTokenizer()
    policy = PackingPolicy(sequence_length=6)
    factory = make_streaming_train_factory(
        _fake_stream_factory(DOCS),
        tok,
        policy,
        microbatch=1,
        max_steps=5,
        shuffle_buffer=4,
        seed=123,
    )

    def collect():
        return [b["input_ids"].tolist() for b in factory()]

    first = collect()
    second = collect()
    assert first == second, "same seed must replay identical micro-batch order"
    assert len(first) <= 5


def test_different_seed_changes_order():
    tok = FakeTokenizer()
    policy = PackingPolicy(sequence_length=6)
    long_docs = DOCS * 6

    def batches(seed):
        f = make_streaming_train_factory(
            _fake_stream_factory(long_docs),
            tok,
            policy,
            microbatch=1,
            max_steps=10,
            shuffle_buffer=8,
            seed=seed,
        )
        return [b["input_ids"].tolist() for b in f()]

    assert batches(1) != batches(2)


# --------------------------------------------------------------------------- #
# max_steps bound
# --------------------------------------------------------------------------- #


def test_max_steps_bounds_microbatch_count():
    tok = FakeTokenizer()
    policy = PackingPolicy(sequence_length=4)
    long_docs = DOCS * 20  # plenty of tokens so max_steps is the binding limit
    factory = make_streaming_train_factory(
        _fake_stream_factory(long_docs),
        tok,
        policy,
        microbatch=2,
        max_steps=3,
        shuffle_buffer=1,
    )
    produced = list(factory())
    assert len(produced) == 3


# --------------------------------------------------------------------------- #
# Dev slice + StreamingDevCorpus probe surface
# --------------------------------------------------------------------------- #


def test_materialize_dev_chunks_is_fixed_length():
    tok = FakeTokenizer()
    policy = PackingPolicy(sequence_length=5)
    long_docs = DOCS * 10
    dev = materialize_dev_chunks(_fake_stream_factory(long_docs), tok, policy, max_chunks=4)
    assert len(dev) == 4
    assert all(len(c) == 5 for c in dev)


def test_streaming_dev_corpus_probe_surface():
    policy = PackingPolicy(sequence_length=5)
    corpus = StreamingDevCorpus([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], policy)
    assert corpus.num_chunks("dev") == 2
    assert corpus.policy.sequence_length == 5
    assert corpus.chunks("dev")[0] == [1, 2, 3, 4, 5]
    with pytest.raises(ValueError):
        corpus.chunks("train")


# --------------------------------------------------------------------------- #
# Part selection + leakage guard
# --------------------------------------------------------------------------- #


def test_part_files_paths_and_validation():
    files = ultrafineweb_part_files([1, 2, 2048])
    assert files[0] == "data/ultrafineweb_en/ultrafineweb-en-part-0001-of-2048.parquet"
    assert files[-1] == "data/ultrafineweb_en/ultrafineweb-en-part-2048-of-2048.parquet"
    with pytest.raises(ValueError):
        ultrafineweb_part_files([0])
    with pytest.raises(ValueError):
        ultrafineweb_part_files([2049])
    with pytest.raises(ValueError):
        ultrafineweb_part_files([1, 1])


def test_assert_parts_disjoint_rejects_overlap():
    assert_parts_disjoint([1, 2, 3], [2048])  # ok
    with pytest.raises(ValueError):
        assert_parts_disjoint([1, 2, 3], [3, 2048])
