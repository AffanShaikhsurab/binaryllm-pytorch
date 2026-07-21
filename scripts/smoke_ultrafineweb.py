"""Tiny network smoke: stream a handful of Ultra-FineWeb docs and pack them.

CPU only, no GPU model. Proves the streaming wiring + schema against the live
dataset without downloading the whole thing. Bounded to a few documents.

Run:
    source .venv/bin/activate
    export PYTHONPATH=src
    python scripts/smoke_ultrafineweb.py

The artifact store root defaults to ``~/binaryllm-store`` and can be overridden
with the ``BLM_STORE`` environment variable (see ``blm_ext.paths``).
"""

from __future__ import annotations

import itertools
import os

from blm_ext import paths as blm_paths

os.environ.setdefault("HF_HOME", str(blm_paths.cache_dir()))
os.environ.setdefault("HF_DATASETS_CACHE", str(blm_paths.cache_dir()))

from transformers import AutoTokenizer  # noqa: E402

from blm_ext.data import PackingPolicy  # noqa: E402
from blm_ext.streaming import (  # noqa: E402
    stream_packed_chunks,
    ultrafineweb_text_stream_factory,
)

MODEL_DIR = str(blm_paths.model_snapshot("minicpm5-1b"))
N_DOCS = 3


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True, trust_remote_code=False)
    print(f"tokenizer ok: vocab={tok.vocab_size} eos={tok.eos_token_id}")

    source = ultrafineweb_text_stream_factory([1])
    docs = list(itertools.islice(source(), N_DOCS))
    print(f"streamed {len(docs)} docs from part 1")
    for i, d in enumerate(docs):
        print(f"  doc[{i}] len={len(d)} preview={d[:80]!r}")

    policy = PackingPolicy(sequence_length=128)
    chunks = list(itertools.islice(stream_packed_chunks(iter(docs), tok, policy), 2))
    print(f"packed {len(chunks)} chunk(s) of len {policy.sequence_length}")
    for c in chunks:
        assert len(c) == policy.sequence_length
    print("SMOKE OK")


if __name__ == "__main__":
    main()
