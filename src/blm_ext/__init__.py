"""BinaryLLM extension: end-to-end dense-to-binary training on MiniCPM5-1B.

This package builds the evidence-producing pipeline on top of the core
``binary_llm`` primitives (math operators, ``BinaryLinear``, adapter contracts,
Q4 export, acquisition) without duplicating them. It adds what the core
framework does not ship on its own:

- a MiniCPM5-1B (untied Llama) adapter (``adapter.py``);
- deterministic frozen-corpus perplexity + likelihood-scored MC benchmarks
  (``evaluate.py`` / ``benchmarks.py``);
- leakage-free WikiText corpus building and streaming Ultra-FineWeb training
  data (``data.py`` / ``streaming.py``);
- Stage 1 (scale learning) + Stage 2 (progressive binarization) training with
  lean checkpoints (``train.py``);
- capability-evaluation orchestration paired against a sealed dense baseline
  (``orchestrate.py`` / ``pipeline.py``);
- exact 1-bit packing / reload with byte accounting (``export_pack.py``).

All large artifacts (model snapshots, dataset caches, checkpoints, outputs) live
outside the repository under a configurable store root; see ``paths.py``. Nothing
here downloads data or touches a model at import time.
"""

from __future__ import annotations

__all__ = ["__version__"]
__version__ = "0.0.1"
