# Benchmark-based evaluation plan (replaces "normal testing")

Recorded: 2026-07-20
Reference studied: NVIDIA Nemotron-Cascade-8B-Thinking evaluation README
(https://huggingface.co/nvidia/Nemotron-Cascade-8B-Thinking → evaluation/README.md).
Content below is paraphrased/summarized for licensing compliance.

---

## 1. Why benchmarks instead of perplexity

The owner wants to know whether binarization **actually** improves or regresses
capability. Generic next-token loss/perplexity at small scale cannot answer
that. Standard capability benchmarks give an interpretable, comparable, and
paper-relevant signal, and they define a natural higher-is-better metric for the
90%-retention definition: `retention = binary_score / dense_score`.

## 2. Benchmark families to consider (from the Nemotron eval framework)

- Math: AIME24, AIME25 (exact-match with math-equivalence grading; extract
  `\boxed{}` answers).
- Coding: LiveCodeBench v5 / v6 (execute generated code vs test cases; pass rate
  + finish rate).
- Multiple choice / knowledge: MMLU (5-shot), MMLU-Pro (up to 16 choices), GPQA
  Diamond (graduate-level). Extract letter choice, compute accuracy, optional
  per-category breakdown.
- Instruction following: IFEval, IFBench (use official toolkits; licensing
  restricts redistribution of their eval code).
- General helpfulness: Arena-Hard (official toolkit).

### Realistic subset for a ~1B binary model on one A10G
A 1B model (especially post-binarization) will score low on hard reasoning
benchmarks (AIME/LCB). Prefer benchmarks that give usable signal at 1B scale and
are cheap to run:
- **MMLU / MMLU-Pro** (multiple choice, log-likelihood or generation scoring).
- **GPQA Diamond** (small, multiple choice).
- Optionally simpler QA / commonsense sets (e.g., ARC-easy/-challenge,
  HellaSwag, PIQA, WinoGrande) via `lm-evaluation-harness`, which are more
  discriminative at 1B than AIME/LCB.
Record the exact benchmark set + version + split hashes before final eval.

## 3. Methodology (mirrors the Nemotron framework's good practices)

- Inference: batched; vLLM optional for the dense model. For the binary/sign
  model, evaluate through the HF model with the sign-active view unless the
  packed export can be loaded by the runtime.
- **Multiple random seeds** per benchmark; report **mean ± std** (the Nemotron
  README explicitly recommends running with k seeds).
- Deterministic decoding options recorded (temperature, top-p, top-k, max output
  length, seed). For scoring capability retention, prefer greedy or fixed-seed
  sampling and keep it identical for dense and binary.
- Outputs persisted as JSONL per (model_view, benchmark, seed) with per-question
  id + output + extracted answer + correctness, enabling **paired** dense-vs-binary
  comparison on identical items.
- Scoring scripts separated from inference (grader for math equivalence, letter
  extraction for MC, code execution for coding).

## 4. Retention + statistics (preregistered)

For each selected higher-is-better benchmark metric M:
- `retention_M = M(binary) / M(dense)` (evaluate the LOCAL dense artifact, never
  a number copied from a paper/website).
- Preregister the target (e.g., retention_M >= 0.90) and the required sample
  count and seed count BEFORE looking at final/blind results.
- Report: raw dense M, raw binary M, paired delta, retention ratio, per-seed
  values, mean ± std, and a confidence interval via a preregistered procedure
  (e.g., paired bootstrap over items, or normal-approx on seed means).
- For loss/perplexity keep a SEPARATE dense-relative degradation bound; never
  call it "accuracy".

## 5. Integration sketch (do NOT put MiniCPM specifics in the public repo)

- A benchmark harness module (kept private/out-of-repo for the 1B/MiniCPM path)
  that: loads sealed model + tokenizer, runs a benchmark, writes per-item JSONL,
  and a scorer that computes paired dense-vs-binary retention + CIs.
- Reuse `binary_llm.adapters` views: evaluate `dense_reference`, `progressive`,
  and `sign` (and reloaded exported) on the SAME items.
- Content-address all evidence; store under /opt/ml/binaryllm-output, outside Git.

## 6. Tools to evaluate before committing to one

- `lm-evaluation-harness` (EleutherAI): broad MC/QA benchmark coverage, HF-model
  native, good for 1B-scale discriminative benchmarks, supports likelihood
  scoring. Likely the fastest path for meaningful 1B signal.
- The Nemotron-style custom scripts: better for generative math/coding + seed
  aggregation, but heavier and less useful at 1B.
Decision pending: start with lm-eval-harness MC/QA benchmarks for the 1B binary
vs dense paired comparison; add generative benchmarks only if the model is
strong enough to produce signal.
