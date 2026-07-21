"""One tiny real smoke: build wikitext-2 splits, pack a few chunks, seal manifest.

Run with the project venv and PYTHONPATH set to the repo src, e.g.:

    source .venv/bin/activate
    export PYTHONPATH=src
    python scripts/smoke_data.py

The artifact store root defaults to ``~/binaryllm-store`` and can be overridden
with the ``BLM_STORE`` environment variable (see ``blm_ext.paths``).
"""

from __future__ import annotations

import os

from blm_ext import paths as blm_paths

os.environ.setdefault("HF_HOME", str(blm_paths.cache_dir()))
os.environ.setdefault("HF_DATASETS_CACHE", str(blm_paths.cache_dir()))

from transformers import AutoTokenizer  # noqa: E402

from blm_ext import data  # noqa: E402

SEALED_MODEL_DIR = str(blm_paths.model_snapshot("minicpm5-1b"))


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(
        SEALED_MODEL_DIR, local_files_only=True, trust_remote_code=False
    )

    sealed = data.build_and_seal(
        "smoke-wikitext2",
        tokenizer,
        config_name="wikitext-2-raw-v1",
        sequence_length=1024,
    )
    corpus = sealed.corpus

    print("=== wikitext-2-raw-v1 smoke ===")
    print(f"tokenizer: {tokenizer.name_or_path} (vocab_size={tokenizer.vocab_size})")
    for split in ("train", "dev", "blind"):
        docs = len(corpus.splits.as_mapping()[split])
        print(
            f"  {split:>5}: docs={docs:>6}  chunks={corpus.num_chunks(split):>6}  "
            f"raw_tokens={corpus.raw_token_count(split):>9}  "
            f"packed_tokens={corpus.packed_token_count(split):>9}"
        )

    # Pull a handful of real packed chunks to prove iter_batches works.
    batch = next(corpus.iter_batches("dev", batch_size=2))
    print(
        f"  sample dev batch: input_ids={tuple(batch['input_ids'].shape)} "
        f"attention_mask={tuple(batch['attention_mask'].shape)}"
    )

    print(f"manifest path: {sealed.manifest_path}")
    verified = data.verify_manifest(sealed.manifest_path)
    print(f"manifest verified: sha256={verified['manifest_sha256'][:16]}...")


if __name__ == "__main__":
    main()
