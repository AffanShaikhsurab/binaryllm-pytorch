# Implementation log (end-to-end binary MiniCPM5-1B)

Private extension package: `/home/sagemaker-user/binaryllm-private/src/blm_ext/`
Run everything with the repo venv + PYTHONPATH to the private src:
```bash
cd /home/sagemaker-user/binaryllm-pytorch && source .venv/bin/activate
export PYTHONPATH=/home/sagemaker-user/binaryllm-private/src
```
Available libs (from SageMaker system-site-packages): datasets 5.0.0, pandas
2.3.3, pyarrow 21.0.0, numpy 1.26.4, scipy 1.16.3, sklearn 1.7.2. `lm_eval` NOT
installed — we build our own deterministic harness instead (control + evidence).
DO NOT reinstall/modify torch (CUDA 2.8.0 must be preserved).

---

## Milestone 1 — MiniCPM5-1B adapter (DONE, verified 2026-07-20)

`blm_ext/adapter.py`: `MiniCPM5_1BAdapter` subclasses the public
`SmolLM135MAdapter` (identical Llama role logic) and only overrides the
registration to declare `tied_weights=False`. `sealed_identity_from_snapshot`
builds a `ModelIdentity` from the acquisition manifest's per-file SHA-256.

Verification (`scripts/verify_adapter.py`) on the sealed snapshot:
- loads as LlamaForCausalLM under trust_remote_code=False, param count matches
  sealed identity (1,080,632,832).
- binary_body = **168 tensors = 24 layers x 7** (q/k/v/o + gate/up/down).
- **binary-body params = 679,477,248 (62.9%)**; excluded = 401,155,648 (37.1%,
  embeddings + untied LM head + norms).
- All 4 views forward with finite logits + shifted causal loss (labels=input_ids).
- peak GPU mem 7.37 GB (dense + dense_reference buffers), well under 23 GB.

### KEY BASELINE READINGS (single probe sentence — NOT a corpus metric yet)
| view | loss | note |
|---|---|---|
| dense_reference | 2.74 | healthy dense model |
| training (pure sign, STE fwd) | 15.45 | untrained binary |
| progressive @ t=0.32 (phase1) | 9.74 | mild operator distortion |
| progressive @ t=83.7 (phase19) | 13.58 | near-binary |
| sign (final) | 12.85 | untrained binary, Δ +10.1 vs dense |

**First-principles takeaway:** naive binarization of the 62.9% body destroys the
model (loss 2.74 → 12.85). The entire research task = use Stage 1 (learn input
scales) + Stage 2 (progressive training) to recover capability to within the
90%-retention band, measured on REAL benchmarks. This probe is the "why we must
train" evidence, not a capability metric.

### 5-whys seed (to revisit with real corpus/benchmark numbers)
1. Why is sign loss so high? Because every attn+FFN weight is forced to ±scale.
2. Why does that hurt? Pretrained weights carry fine-grained magnitude info a
   single per-row scale can't represent.
3. Why can training help? Stage 1 learns per-input-channel scales; Stage 2
   gradually (t: small→large) moves weights to a binary-friendly configuration
   while the model adapts.
4. Why progressive rather than direct? Direct sign has ~zero gradient signal;
   tanh(t*x)/tanh(t) gives smooth gradients that sharpen as t grows.
5. Why measure on benchmarks not loss alone? At 1B, benchmark accuracy is the
   interpretable capability signal; loss/PPL alone can't tell improve vs regress.

---

## Milestone 2 — eval infra (DONE, 2 sub-agents, 2026-07-20)

Private modules (all tested, ruff clean, 21 tests pass):
- `blm_ext/benchmarks.py` — deterministic likelihood-based MC harness (real
  datasets via `datasets`, no lm-eval dep). Benchmarks: arc_easy, arc_challenge,
  hellaswag, piqa(lighteval/piqa parquet mirror), winogrande(xl), openbookqa.
  Both acc (raw sum logprob) + acc_norm (per-token mean). Deterministic seeded
  subsets, per-item JSONL evidence + sha256, `paired_compare` (retention, delta,
  paired-bootstrap 95% CI, McNemar b/c). trust_remote_code NEVER used.
- `blm_ext/data.py` — wikitext-2/103 splits (train/dev/blind), cross-split
  dedup by normalized-text sha256, disjointness assert, concat-then-chunk
  packing (seqlen 1024, drop partial, eos between docs), sealed data-manifest.
- `blm_ext/evaluate.py` — frozen-corpus CE/perplexity (shifted labels, mask→-100,
  float64 accum, finite check). `paired_lm_compare` = dense-relative degradation
  bound (never calls ppl "accuracy").
- `blm_ext/pipeline.py` — `evaluate_model_capability(model,...)` runs ppl + the
  benchmark subset for ANY view; persists a bundle. Binarization-agnostic.

## Milestone 3 — DENSE BASELINE sealed (Rung 1, 2026-07-20)
`/opt/ml/binaryllm-output/minicpm5-1b/dense-baseline.json`
Device cuda, bf16. wikitext-2 corpus sealed at
`/opt/ml/binaryllm-output/minicpm5-1b/data-manifest.json`.

| metric | dense value |
|---|---|
| wikitext-2 blind loss | 3.3415 |
| wikitext-2 blind ppl | 28.26 |
| arc_easy acc | 0.700 |
| arc_challenge acc_norm | 0.385 |
| hellaswag acc_norm | 0.450 |
| piqa acc_norm | 0.680 |
| winogrande acc | 0.560 |
| openbookqa acc_norm | 0.345 |
(limit=200, seed=0; 56s; peak GPU 8.7 GB)

These are the DENOMINATORS for retention = binary_metric / dense_metric. For a
real scientific promotion we will raise sample sizes + multi-seed + CIs. This
200-item single-seed read is the development reference for fast iteration.

90%-retention targets (higher-is-better) to beat, per benchmark primary metric:
arc_easy>=0.630, arc_challenge(norm)>=0.347, hellaswag(norm)>=0.405,
piqa(norm)>=0.612, winogrande>=0.504, openbookqa(norm)>=0.311.
wikitext ppl: preregister a dense-relative degradation bound (e.g. <=1.30x of
dense loss) rather than an "accuracy".

---

## Milestone 4 — first end-to-end run + first-principles analysis (2026-07-20)

Built `blm_ext/orchestrate.py` (convert + train + evaluate capability at every
stage, paired vs sealed dense baseline) and `scripts/train_eval_run.py`.
Fixed a real bug: gradient checkpointing severed the backward graph in Stage 1
(only input-scale params trainable, embeddings frozen → checkpointed block
inputs don't require grad). Fix = non-reentrant checkpointing +
`enable_input_require_grads()` (HF/PEFT pattern). 39 private tests pass, ruff clean.

### Run `dev-smoke-v1` (4 phases, s1=40, s2=40/phase, grad_accum=4, 64 chunks wikitext-2)
peak GPU 14.1 GB, 628s. Results:
| stage | dev/blind loss | note |
|---|---|---|
| untrained sign | 14.49 | arc_easy 0.26 (dense 0.70), hellaswag 0.25 = RANDOM |
| progressive@t=0 | 3.15 | ≈ dense (operator is identity at t=0) |
| phase0 trained (t=0) | 3.54 | |
| phase1 trained (t=0.32) | 4.47 | (untrained@t=0.32 was 9.32 → training recovered) |
| phase2 trained (t=0.72) | 5.39 | (untrained@t=0.72 was 14.5 → big recovery) |
| phase3 trained (t=1.215) | 5.98 | |
| **final SIGN** | **13.99** | collapse back to ~random |

Final-sign retention: arc_easy 0.357, hellaswag 0.556, piqa 0.772, openbookqa
0.652, arc_challenge 0.636, winogrande 0.938(PASS but MEANINGLESS — dense 0.56 ≈
random 0.5, so retention there is not informative). ppl degradation ~44000x.

### Untrained operator-distortion curve (`scripts/diagnose_operator_curve.py`, NO training)
dense=3.14; t=0→3.14; t=0.32→9.32; t=0.72→14.5; t=1.2→13.1; t≥6→~14.3;
t=83→14.5; sign→14.49. i.e. the UNTRAINED operator collapses by t≈0.7 and
progressive@large-t ≈ sign (confirms convergence to hard binary).

### First-principles diagnosis (5 whys)
1. Why does final_sign (13.99) ≈ untrained (14.5) despite training recovering
   each soft phase to ~4-6? Because the schedule stopped at t=1.215 and there is
   a huge UNTRAINED gap from t=1.215 → hard sign (t≈83).
2. Why is that gap so damaging? The operator compresses large-|w| weights hard
   even at modest t; from t=1.2 to t=∞ most near-boundary weights still flip to
   ±scale in a way the t=1.2-trained weights never adapted to.
3. Why did 4 phases stop at t=1.215? paper-exponential at c=3 = 1.3e^{0.66}-1.3.
   The paper uses 20 phases → c=19 → t≈83 ≈ hard sign.
4. Why not just evaluate untrained along the schedule? Because untrained
   progressive collapses by t≈0.7; capability only survives if weights are
   TRAINED at each t (confirmed: training pulled t=0.72 from 14.5→5.39).
5. Why did per-phase dev-loss still creep up (3.5→6.0)? Too-coarse t steps +
   few steps/phase + tiny data (64 chunks); each phase lost a little ground.

### Consequences / plan
- The pipeline is CORRECT (no crashes, evidence + checkpoints + retention). The
  dev-smoke was too coarse (4 phases) and too short-range to reach binary.
- Also confirmed: Stage 1 alone barely helps (training-view loss stayed ~14):
  with a positive per-input-channel scale, sign(W/s)=sign(W), so Stage 1 can
  only rescale input channels — real recovery must come from Stage 2 latent-weight
  training as t→large.
- MEASUREMENT CAVEAT: retention on benchmarks where dense ≈ random (winogrande
  0.56) is uninformative. Trust arc_easy (0.70), piqa (0.68), hellaswag (0.45).
- Next: run the FULL 20-phase paper schedule (t→83) so the final progressive
  phase ≈ sign, with more data + per-phase benchmark trajectory. Then, if the
  sign gap closes but benchmarks stay low, the bottleneck is data
  breadth/volume (wikitext-2 is tiny/narrow) → scale data.

---

## Milestone 4b — infra fixes (2026-07-20)

- **Disk-full crash** on `torch.save`: full per-phase checkpoints were 6.2 GB
  (full 1B state + redundant `dense_reference` buffers + AdamW moments); on a
  37 GB overlay this filled the disk mid-run.
  Fix: **lean checkpoints** (`TrainConfig.checkpoint_lean=True`, keep_last=1,
  no optimizer): save ONLY trained tensors (body latent weights + scales),
  skipping embeddings/head/norms/dense_reference (recoverable from the sealed
  snapshot on a fresh convert). Load with strict=False, fail closed on unexpected
  keys or missing *trained* tensors. ~6.2 GB → ~1.4 GB. Test added.
- Sub-agent delivered `scripts/export_verify_run.py` + `tests/test_export_verify_run.py`
  (checkpoint→export→reload→parity, CPU-tested on a tiny untied Llama; tiny-model
  parity max_abs_logit_diff ~0.07, ~4.3x compression). 45 private tests pass.
- Added per-phase **benchmark trajectory** (arc_easy limit 100) to the orchestrator
  so we see the interpretable capability curve across t, not just perplexity.


---

## Streaming pipeline + persistent paths DONE (2026-07-21, verified)

Status: Task A (streaming Ultra-FineWeb), Task B (persistent paths), Task C (CPU
tests) are COMPLETE and verified. `python -m pytest -q` = 55 passed, 1 skipped;
`ruff check src tests scripts` clean. Live network smoke = `SMOKE OK`.

### Process note (delegation reliability)
A `general-task-execution` sub-agent was delegated all three tasks but reported
success WITHOUT actually persisting the streaming module or its test file, and
left most `/opt/ml` paths in place. Lesson: after any delegation, VERIFY the
actual files/functions exist (grep + file_search) before trusting the report.
The work was then done directly (it was one focused module + mechanical edits).

### Task B — persistent paths (all `/opt/ml` refs gone)
Repointed every reference to the persistent store:
- `/opt/ml/binaryllm-output` -> `/home/sagemaker-user/binaryllm-store/output`
- `/opt/ml/binaryllm-models` -> `/home/sagemaker-user/binaryllm-store/models`
- `/opt/ml/binaryllm-cache`  -> `/home/sagemaker-user/binaryllm-store/cache`
Files touched: src/blm_ext/{benchmarks,evaluate,pipeline,orchestrate}.py and
scripts/{verify_adapter,smoke_data,smoke_benchmarks,dense_baseline,train_eval_run,
diagnose_operator_curve,export_verify_run,smoke_export}.py. `grep -rn /opt/ml`
now returns NONE. (data.py already had the persistent defaults.)

### Task A — new module `src/blm_ext/streaming.py` (public API)
Reuses `_encode`, `PackingPolicy`, `TokenizerLike` from data.py; same
concatenate-then-chunk + EOS-separator + drop-partial semantics, online. Lazy
`datasets` import (no import side effects; network only on iteration). Public:
- `ultrafineweb_part_files(parts) -> list[str]` — validates 1..2048, no dups;
  path template `data/ultrafineweb_en/ultrafineweb-en-part-{XXXX}-of-2048.parquet`.
- `assert_parts_disjoint(train_parts, dev_parts)` — fails closed on overlap.
- `ultrafineweb_text_stream_factory(parts, *, cache_dir=None, content_field='content')
  -> TextStreamFactory` — re-creatable factory streaming `content` strings,
  skips empty docs.
- `stream_packed_chunks(text_stream, tokenizer, policy, *, eos_token_id=None)
  -> Iterator[list[int]]` — online packer; refuses prepend_bos_per_chunk.
- `make_streaming_train_factory(text_stream_factory, tokenizer, policy, *,
  microbatch, max_steps, shuffle_buffer=1024, seed=0, eos_token_id=None)
  -> Callable[[], Iterator[{input_ids, attention_mask}]]` — re-creatable +
  seed-deterministic; bounded-buffer shuffle; stops after max_steps microbatches.
  THIS is the `train_factory` for `train.run_training`.
- `materialize_dev_chunks(text_stream_factory, tokenizer, policy, *, max_chunks,
  eos_token_id=None) -> list[list[int]]` — fixed dev slice (stable probes).
- `StreamingDevCorpus(dev_chunks, policy)` — exposes `.chunks('dev')`, `.policy`,
  `.num_chunks('dev')`; drop-in for `orchestrate.perplexity_probe`.
- `build_streaming_sources(tokenizer, *, train_parts, dev_parts, policy,
  microbatch, max_steps, dev_max_chunks, shuffle_buffer=1024, seed=0,
  cache_dir=None) -> (train_factory, StreamingDevCorpus)` — one-call wiring;
  asserts disjoint parts first. USE THIS to wire the Stage-2 run.

### Task C — `tests/test_streaming_data.py` (9 tests, CPU-only, no network)
Uses a char-code FakeTokenizer + fake stream. Asserts: chunks exactly seq_len;
microbatch shape + all-ones mask; factory re-creatable & deterministic per seed;
different seed changes order; max_steps bounds count; dev slice fixed length;
StreamingDevCorpus probe surface; part-file validation; disjointness guard.

### Live smoke (real dataset, CPU, no GPU) — `scripts/smoke_ultrafineweb.py`
Streamed 3 docs from part 1 (schema `content` confirmed: STEMI article, ZYK530
magnesium alloy paper, EPA survey), packed 2×128 chunks -> `SMOKE OK`. Real
MiniCPM5-1B tokenizer: vocab 130072, eos_token_id=1. The GIL/thread fatal error
prints only at interpreter finalize AFTER data is read — harmless (as noted).

### NEXT (updated TODO)
1. Regenerate + seal the dense baseline to the persistent store (GPU).
2. Wire a Stage-2 run via `build_streaming_sources(...)` into orchestrate's
   run_end_to_end: pick train_parts (e.g. [1..8]) + disjoint dev_parts (e.g.
   [2048]), realistic max_steps/phase and token budget; preflight VRAM/disk/time.
3. Benchmark-probe every phase (arc_easy/piqa/hellaswag), track retention vs
   sealed dense baseline. Watch for the erosion signature; scale steps/tokens.
