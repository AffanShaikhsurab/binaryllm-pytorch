"""First-principles diagnostic: operator-distortion curve WITHOUT training.

Converts MiniCPM5-1B to the binary representation and, with NO training, sweeps
the progressive parameter t and measures dev-corpus perplexity for:
  * dense_reference  (upper bound / sanity)
  * progressive @ a range of t (0 -> large)
  * sign             (the hard-binary target)

This isolates how far the UNTRAINED progressive operator can be pushed before it
collapses, and crucially whether progressive @ large-t converges to the sign
view (i.e. whether the schedule's final t must be large for the final phase to
approximate the true binary model). No optimizer, no data training, cheap.
"""

from __future__ import annotations

import os
import sys

from blm_ext import paths as blm_paths

os.environ.setdefault("HF_HOME", str(blm_paths.cache_dir()))
os.environ.setdefault("HF_DATASETS_CACHE", str(blm_paths.cache_dir()))

import torch  # noqa: E402

from binary_llm.adapters import LocalSmallModelRequest  # noqa: E402
from binary_llm.adapters.contracts import ActiveRepresentation  # noqa: E402
from binary_llm.math import paper_exponential_parameter  # noqa: E402
from blm_ext import data, orchestrate, train  # noqa: E402
from blm_ext.adapter import MiniCPM5_1BAdapter, sealed_identity_from_snapshot  # noqa: E402

SNAPSHOT = str(blm_paths.model_snapshot("minicpm5-1b"))


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    adapter = MiniCPM5_1BAdapter()
    identity = sealed_identity_from_snapshot(SNAPSHOT)
    loaded = adapter.load_local(LocalSmallModelRequest(SNAPSHOT, SNAPSHOT, identity))
    tok = loaded.tokenizer
    model = loaded.model.to(device).to(dtype)

    splits = data.build_corpus_splits("wikitext-2-raw-v1")
    corpus = data.PackedCorpus(splits, tok, data.PackingPolicy(sequence_length=1024))

    cfg = train.TrainConfig(gradient_checkpointing=False)
    train.convert_model(model, adapter, cfg)

    def probe() -> float:
        r = orchestrate.perplexity_probe(
            model, corpus, device, split="dev", batch_size=2, max_chunks=24
        )
        return float(r["loss"])

    print("=== UNTRAINED operator-distortion curve (dev loss) ===")
    adapter.set_active_representation(model, ActiveRepresentation.DENSE_REFERENCE)
    print(f"dense_reference         loss={probe():.4f}")

    # paper t for phase indices across the full 0..19 range
    for c in [0, 1, 2, 3, 5, 8, 12, 16, 19]:
        t = paper_exponential_parameter(c)
        adapter.set_active_representation(
            model, ActiveRepresentation.PROGRESSIVE, progression_parameter=t
        )
        print(f"progressive c={c:2d} t={t:8.3f} loss={probe():.4f}")

    # very large t to confirm convergence to sign
    for t in [20.0, 50.0, 100.0]:
        adapter.set_active_representation(
            model, ActiveRepresentation.PROGRESSIVE, progression_parameter=t
        )
        print(f"progressive     t={t:8.3f} loss={probe():.4f}")

    adapter.set_active_representation(model, ActiveRepresentation.SIGN)
    print(f"sign (hard binary)      loss={probe():.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
