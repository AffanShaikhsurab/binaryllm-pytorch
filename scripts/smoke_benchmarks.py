"""One tiny real-dataset smoke test for the benchmark loader.

Loads arc_easy (limit=4, seed=0) from the real Hugging Face dataset and scores
the sealed MiniCPM5-1B model in its dense state on CPU. This proves the real
loader + formatter + scoring path works end to end. Datasets are cached under
the configurable store (``BLM_STORE``; defaults to ``~/binaryllm-store``).

Run:
    source .venv/bin/activate
    export PYTHONPATH=src
    python scripts/smoke_benchmarks.py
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

from blm_ext.benchmarks import evaluate_benchmark, get_benchmark  # noqa: E402

SNAPSHOT = str(blm_paths.model_snapshot("minicpm5-1b"))


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    spec = get_benchmark("arc_easy")
    print(f"loading tokenizer + model from {SNAPSHOT} on {device} ...")
    tokenizer = AutoTokenizer.from_pretrained(
        SNAPSHOT, local_files_only=True, trust_remote_code=False
    )
    model = AutoModelForCausalLM.from_pretrained(
        SNAPSHOT,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch.float32,
    ).to(device)
    model.eval()

    result = evaluate_benchmark(
        spec,
        model,
        tokenizer,
        device,
        limit=4,
        seed=0,
        batch_size=1,
        tag="smoke",
    )
    printable = {k: v for k, v in result.items() if k != "records"}
    print(json.dumps(printable, indent=2))
    print("\nper-item:")
    for rec in result["records"]:
        print(
            f"  id={rec['item_id']:>16}  gold={rec['gold']}  "
            f"pred={rec['predicted']}  pred_norm={rec['predicted_norm']}  "
            f"correct={rec['correct']}"
        )
    print(f"\nacc={result['acc']:.3f}  acc_norm={result['acc_norm']:.3f}")
    print("SMOKE OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
