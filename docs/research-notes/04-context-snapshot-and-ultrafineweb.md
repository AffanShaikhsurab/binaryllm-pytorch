# Context snapshot for future agents (2026-07-21)

> Written as a knowledge handoff. Read this together with `03-implementation-log.md`,
> `01-DIRECTION-minicpm-and-benchmarks.md`, `02-benchmark-evaluation-plan.md`, and
> `paper.txt`. This file captures the CURRENT state after the machine restart and
> the switch to the Ultra-FineWeb corpus.

## Environment (verified 2026-07-21)

- **GPU: single NVIDIA A10G, ~23 GB VRAM** (unchanged). The "upgrade" was system
  RAM (now ~62 GB) + vCPUs, which helps data streaming but NOT the training
  memory ceiling. Training VRAM is bounded by the 23 GB GPU.
- torch 2.8.0 + CUDA (preserved SageMaker wheel), BF16 supported, Python 3.12.13.
- transformers 4.57.3, datasets available.
- **PERSISTENCE (critical):**
  - `/home/sagemaker-user` = PERSISTENT 80 GB volume (~74 GB free). Survives restarts.
  - `/opt/ml` = EPHEMERAL overlay. WIPED on restart. Lost the model, dense
    baseline, and all run outputs last restart.
  - **All persistent artifacts now live under `/home/sagemaker-user/binaryllm-store/`**
    with subdirs `models/`, `cache/`, `output/`.

## Run recipe (how to operate)

```bash
source /home/sagemaker-user/binaryllm-pytorch/.venv/bin/activate
export PYTHONPATH=/home/sagemaker-user/binaryllm-private/src
export HF_HOME=/home/sagemaker-user/binaryllm-store/cache/hf-datasets
export HF_DATASETS_CACHE=/home/sagemaker-user/binaryllm-store/cache/hf-datasets
# tests: run from /home/sagemaker-user/binaryllm-private
cd /home/sagemaker-user/binaryllm-private && python -m pytest -q
ruff check src tests scripts
```

## Model (re-acquired to persistent store 2026-07-21)

- `openbmb/MiniCPM5-1B` @ `4e9de7a0778dc1c362e983e6858f0e77542cbdca`
- Apache-2.0, ungated, native `LlamaForCausalLM`, `trust_remote_code=False`.
- 1,080,632,832 params; non-embedding 679,552,512.
- hidden 1536, intermediate 4608, 24 layers, GQA 16 q / 2 kv, head_dim 128,
  vocab 130560 (tokenizer reports vocab_size 130072 + added tokens), untied head,
  ctx 131072, rope_theta 5e6, bf16. Real tokenizer eos_token_id=1.
- Located at: `/home/sagemaker-user/binaryllm-store/models/minicpm5-1b`
- Acquisition config: `/home/sagemaker-user/binaryllm-private/configs/artifact-acquisition-minicpm5-1b.json`
  (output path already points to the persistent store).

## Method recap (BinaryLLM, from paper.txt)

- Binary body = attention q/k/v/o + FFN gate/up/down matrix weights (24 layers ×
  7 = 168 tensors ≈ 680M params ≈ 63%). Excluded (kept precise) = token
  embeddings, LM head, norms, biases ≈ 400M ≈ 37%.
- Each body weight → sign (±1) × per-row scale. Paper scale S = Sl × Sa where
  Sa = mean(|W|) per row (recomputed, optimal), Sl = learnable per-row (init 1).
- Progressive operator `tanh(t*x)/tanh(t)`: t=0 → identity (dense); t large →
  hard sign. 20 phases, schedule `1.3*exp(0.22*c)-1.3`, c=0..19 → t up to ~83.
- **BinaryLLM still REQUIRES training** — it only eliminates training FROM
  SCRATCH. Needs billions of tokens of fine-tuning (OneBit ~13.5B; paper's toy
  Pythia-70M used 50B; real models trained on RedPajama seq 2048, batch 128,
  AdamW lr 1e-4→2e-6). Paper's 1.3B LLaMA3: ppl 9.8→14.7, ARC-e 60.4→47.4
  (~78%), avg zero-shot 55.2→48.7 (~88% retention). ~88-90% is the realistic bar.
- Stage 1 = binary-aware init (freeze weights, search input-channel scales; cheap).
  Stage 2 = consistent progressive training + dual-scaling (NEEDS the big dataset).

## Why our runs collapsed (root cause, confirmed)

- `dev-smoke-v1` (4 phases) and `paper20-v1` (20 phases, t→83): arc_easy eroded
  0.59→~0.29 (random=0.25). Method/pipeline are CORRECT; they were STARVED —
  only ~130K tokens (256 short WikiText chunks reused), ~15 steps/phase. Paper
  uses billions. Fix = train on a real, large corpus for many more steps/phase.

## Dense baseline numbers (from the WIPED /opt/ml run — MUST be regenerated)

- Captured during the run (now need re-sealing to persistent store):
  arc_easy 0.700, piqa 0.680, hellaswag 0.450, arc_challenge 0.385,
  openbookqa 0.345, winogrande 0.560; wikitext ppl 28.3.
- CAVEAT: winogrande dense ≈ 0.56 ≈ random 0.5, so retention on winogrande is
  UNINFORMATIVE. Trust arc_easy (0.70), piqa (0.68), hellaswag (0.45).

## Ultra-FineWeb dataset (inspected 2026-07-21) — the new training corpus

- `openbmb/Ultra-FineWeb` and `openbmb/Ultra-FineWeb-L3`: both PUBLIC, UNGATED.
- English subset: `data/ultrafineweb_en/ultrafineweb-en-part-XXXX-of-2048.parquet`
  (2048 parts, XXXX = 0001..2048). Also a Chinese subset (`ultrafineweb_zh`). It
  is TB-scale — **NEVER download it all; MUST stream** with
  `datasets.load_dataset(..., streaming=True)` selecting a small number of
  parquet parts via `data_files`.
- **Schema (verified by streaming part 1):** fields are
  - `content`: str — the document text (USE THIS).
  - `score`: float — quality score (~0.97 typical).
  - `source`: str.
- Streaming works. A harmless GIL/thread cleanup error may print at interpreter
  shutdown AFTER streaming — data reads fine; ignore it.

## Pipeline integration points (current code)

- `blm_ext/data.py`: sealed, leakage-free WikiText corpus (`build_corpus_splits`,
  `PackedCorpus`, `PackingPolicy`, `pack_documents`, `_encode`, sealed manifests).
  UNCHANGED by the streaming work (kept isolated on purpose).
- `blm_ext/streaming.py` (NEW 2026-07-21): streaming Ultra-FineWeb training
  source. Reuses data.py's `_encode`/`PackingPolicy`/`TokenizerLike`; same
  concatenate-then-chunk + EOS-separator + drop-partial packing, online. See
  `03-implementation-log.md` for the full public API. Key entry point:
  `build_streaming_sources(tokenizer, *, train_parts, dev_parts, policy,
  microbatch, max_steps, dev_max_chunks, ...) -> (train_factory, StreamingDevCorpus)`.
- `blm_ext/train.py`: `convert_model`, `run_training` (Stage1 + Stage2 phases),
  lean checkpoints, non-reentrant gradient checkpointing. `run_training` takes a
  `train_factory` callable returning an iterator of `{input_ids, attention_mask}`
  microbatches, and an `eval_fn(model)->float`. The streaming `train_factory`
  from `build_streaming_sources` is a drop-in for this.
- `blm_ext/orchestrate.py`: `run_end_to_end`, `perplexity_probe`,
  `make_train_batch_factory` (fixed-pool over PackedCorpus). `perplexity_probe`
  needs a corpus with `.chunks(split)` + `.policy` — `StreamingDevCorpus`
  satisfies this for streaming dev.
- Scripts now all point at the persistent store (no `/opt/ml` refs remain).

## Immediate TODO (for the next agents)

1. [DONE 2026-07-21] Update ALL `/opt/ml/...` paths → persistent store. Verified:
   `grep -rn /opt/ml` returns NONE across src/scripts/tests.
2. [DONE 2026-07-21] Streaming Ultra-FineWeb support added in NEW module
   `src/blm_ext/streaming.py` (NOT inside data.py, to keep the sealed-manifest
   module untouched). Public API + tests documented in `03-implementation-log.md`
   ("Streaming pipeline ... DONE"). Use `build_streaming_sources(...)` to wire
   the train_factory + StreamingDevCorpus. Live network smoke passed
   (`scripts/smoke_ultrafineweb.py` -> SMOKE OK). 55 tests pass, ruff clean.
3. [TODO] Regenerate + seal the dense baseline to the persistent store (GPU).
4. [TODO] Set up a proper Stage-2 training run: wire `build_streaming_sources`
   into `orchestrate.run_end_to_end`; pick train_parts (e.g. [1..8]) + DISJOINT
   dev_parts (e.g. [2048]); many more steps/phase, realistic token budget;
   preflight VRAM/disk/time first.
5. [ONGOING] Keep testing capability with REAL benchmarks at every phase (not
   just loss): arc_easy / piqa / hellaswag, track paired retention vs the sealed
   dense baseline; watch for the erosion signature and scale steps/tokens.

## Hard rules (do not violate)

- **[UPDATED 2026-07-21 — see `00-START-HERE.md` section 0]** The old rule
  "MiniCPM/product content NEVER committed to the public repo; keep in
  `binaryllm-private/` (untracked)" is REVOKED. We now work directly in the repo
  and PUBLISH to GitHub (the VM is ephemeral; GitHub is our durable backup; it is
  a solo-owned open-source project). The `blm_ext` package + MiniCPM
  adapter/configs are to be folded into the repo. The only remaining bar is
  SANITIZATION before every push: no secrets/keys/ARNs, no weights/corpora/large
  artifacts, no personal absolute paths — then branch, push, PR, merge to main.
- Preserve the CUDA torch wheel; never install a CPU-only torch.
- `trust_remote_code=False` always; `local_files_only=True` for model loads.
- Persist everything important under `/home/sagemaker-user/` (NOT `/opt/ml`).
- Ultra-FineWeb: stream only a few of 2048 parts; NEVER full download; train/dev
  parts MUST be disjoint (`assert_parts_disjoint` enforces this).
- Scientific honesty: no 90%-retention claims without paired, multi-seed,
  CI-backed evidence on frozen corpus/metrics. Perplexity is never "accuracy".
- After delegating to a sub-agent, VERIFY the actual files/functions exist
  before trusting its report (a sub-agent falsely reported success on 2026-07-21).
