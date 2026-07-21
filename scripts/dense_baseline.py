"""Rung 1: seal the DENSE baseline for MiniCPM5-1B.

Evaluates the untouched dense model on a frozen wikitext-2 corpus (perplexity)
and a deterministic subset of real MC benchmarks. This is the frozen reference
that every binary candidate's retention is measured against. We NEVER compare
against a number copied from a paper/website — only this local artifact.
"""

from __future__ import annotations

import json
import os
import sys

from blm_ext import paths as blm_paths

os.environ.setdefault("HF_HOME", str(blm_paths.cache_dir()))
os.environ.setdefault("HF_DATASETS_CACHE", str(blm_paths.cache_dir()))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from blm_ext import data, pipeline  # noqa: E402

SNAPSHOT = str(blm_paths.model_snapshot("minicpm5-1b"))
EXPERIMENT = "minicpm5-1b"


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    print(f"device={device} dtype={dtype}")

    tokenizer = AutoTokenizer.from_pretrained(
        SNAPSHOT, local_files_only=True, trust_remote_code=False
    )
    model = AutoModelForCausalLM.from_pretrained(
        SNAPSHOT, local_files_only=True, trust_remote_code=False, dtype=dtype
    ).to(device)
    model.eval()

    print("building + sealing wikitext-2 corpus ...")
    sealed = data.build_and_seal(
        EXPERIMENT, tokenizer, config_name="wikitext-2-raw-v1", sequence_length=1024
    )
    print("data manifest:", sealed.manifest_path)

    print("evaluating DENSE capability (perplexity + benchmark subset) ...")
    bundle = pipeline.evaluate_model_capability(
        model,
        tokenizer,
        device,
        sealed.corpus,
        tag="dense",
        ppl_split="blind",
        ppl_batch_size=4,
        bench_limit=200,
        bench_seed=0,
        bench_batch_size=16,
        experiment=EXPERIMENT,
    )
    path = pipeline.persist_bundle(bundle, name="dense-baseline", experiment=EXPERIMENT)

    print("\n=== DENSE BASELINE (MiniCPM5-1B) ===")
    print(
        f"wikitext-2 blind: loss={bundle['perplexity']['loss']:.4f} "
        f"ppl={bundle['perplexity']['perplexity']:.3f} "
        f"tokens={bundle['perplexity']['token_count']:,} finite={bundle['perplexity']['finite']}"
    )
    print("benchmarks (limit=200, seed=0):")
    for name, s in bundle["benchmark_summary"].items():
        print(
            f"  {name:14s} acc={s['acc']:.3f} acc_norm={s['acc_norm']:.3f} (primary={s['primary_metric']}, n={s['n_items']})"
        )
    print(f"elapsed={bundle['elapsed_seconds']:.1f}s peak_gpu={bundle['peak_gpu_gb']:.2f}GB")
    print("sealed bundle:", path)
    print(json.dumps(bundle["benchmark_summary"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
