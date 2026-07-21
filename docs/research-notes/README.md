# Research notes

Working research log for the dense-to-binary reproduction on a ~1B model
(MiniCPM5-1B) evaluated with real capability benchmarks. These are engineering
and scientific handoff notes: they record decisions, evidence, dead ends, and
the current plan so any contributor (or a fresh clone on a new machine) can pick
up exactly where the last session left off.

Read in order:

1. [`00-START-HERE.md`](00-START-HERE.md) — start here. Current working model
   (edit-the-repo-and-publish workflow), environment facts, repository map, and
   the gap analysis / experiment ladder.
2. [`01-DIRECTION-minicpm-and-benchmarks.md`](01-DIRECTION-minicpm-and-benchmarks.md)
   — why we evaluate a ~1B model with real benchmarks instead of only perplexity,
   and the confirmed target model (`openbmb/MiniCPM5-1B`, Apache-2.0, native Llama).
3. [`02-benchmark-evaluation-plan.md`](02-benchmark-evaluation-plan.md) — the
   benchmark-based evaluation methodology and preregistered retention definition.
4. [`03-implementation-log.md`](03-implementation-log.md) — milestone-by-milestone
   implementation log (adapter, eval infra, dense baseline, first end-to-end runs,
   streaming pipeline).
5. [`04-context-snapshot-and-ultrafineweb.md`](04-context-snapshot-and-ultrafineweb.md)
   — environment/persistence snapshot and the switch to the Ultra-FineWeb corpus.
6. [`05-training-budget-and-compute-plan.md`](05-training-budget-and-compute-plan.md)
   — dataset size, the paper's token budget, our target, and the compute/wall-clock
   reality (why paper-grade training needs more/stronger GPUs than a single A10G).

## Method reference

The method reproduced here is **BinaryLLM** / *Rethinking 1-bit Optimization
Leveraging Pre-trained Large Language Models* (Tu et al.). The paper is not
redistributed in this repository for licensing reasons; read it at its source:

- arXiv: https://arxiv.org/abs/2508.06974 (see also arXiv:2402.04907)

## Scope and honesty

Nothing in these notes claims a verified paper result. Retention is always defined
per metric as `binary_metric / dense_metric` for higher-is-better metrics (and a
dense-relative degradation bound for perplexity, which is never called "accuracy"),
and any capability claim requires paired, multi-seed, CI-backed evidence on a
frozen corpus/metric set. See `00-START-HERE.md` for the full guardrails.
