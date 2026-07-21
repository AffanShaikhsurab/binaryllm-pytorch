# Training budget + compute reality (Ultra-FineWeb, MiniCPM5-1B, single A10G)

Recorded: 2026-07-21. Read with `paper.txt` (esp. Appendix A + Table 1) and
`04-context-snapshot-and-ultrafineweb.md`. This file answers: how big is the
dataset, how many tokens the paper trained, how many WE should train, and how
long that takes on this machine. **Bottom line up front: matching the paper's
~20B-token budget is NOT feasible in reasonable wall-clock on our single A10G.
We must either pick a much smaller development budget or get more/stronger GPUs.**

---

## 1. Two framing corrections (important)

1. **"Download the complete dataset" is not possible / not needed.** Ultra-FineWeb
   English is **~1 trillion tokens** (Chinese ~120B); on disk that is multiple
   **terabytes** — it cannot fit on our ~80 GB volume, and we should never try.
   The design is to STREAM/download only a small, explicit subset of its 2048
   English parquet parts, sized to the token budget we actually train on. We CAN
   download that bounded subset once to the home volume so we never re-fetch it.

2. **The paper does not train on a "percentage" of the base model's original
   pretraining corpus.** BinaryLLM (and the methods it compares to) use an
   ABSOLUTE fine-tuning token budget sampled from RedPajama, deliberately far
   SMALLER than the trillions of tokens the base model was originally pretrained
   on. The whole selling point is "inherit pretrained weights → need far fewer
   tokens than training from scratch." So the right question is "how many
   billions of tokens", not "what percent".

---

## 2. Dataset facts (verified via web, 2026-07-21)

- `openbmb/Ultra-FineWeb`: **~1T English tokens**, ~120B Chinese tokens
  (source: HF dataset card + arXiv:2505.05427). Public, ungated, Apache-ish.
- English layout: `data/ultrafineweb_en/ultrafineweb-en-part-XXXX-of-2048.parquet`
  (2048 parts). So **~1e12 / 2048 ≈ 488M tokens per part** (approx, uneven).
- Rough on-disk density for FineWeb-class parquet text ≈ **~3 bytes/token**
  (FineWeb: ~15T tokens ≈ 44 TB). So:
  - 1 part ≈ 488M tokens ≈ **~1.4 GB** on disk.
  - 20B tokens ≈ ~41 parts ≈ **~57 GB** (too large to keep alongside model+outputs
    on 74 GB free — do NOT stage 20B locally).
  - 1B tokens ≈ ~2–3 parts ≈ ~3–4 GB (comfortable).
  - 4B tokens ≈ ~9 parts ≈ ~12 GB (comfortable).
- NOTE: pre-tokenizing to disk is NOT cheaper: MiniCPM5 vocab (~130k) needs int32
  ids → 4 bytes/token → 20B tokens = 80 GB (worse than parquet). Keep the current
  approach: download parquet parts locally, tokenize on the fly while streaming
  from the LOCAL files (no repeated network).

---

## 3. What the paper actually trained (from paper.txt)

Table 1 (7B-scale reference settings):
| method | init | bits | data | #tokens | batch | GPU-hours |
|---|---|---|---|---|---|---|
| BitNet | scratch | 1.58 | RedPajama | **100 B** | 1M | 5.3k |
| OneBit | pre-trained | 1 | synthetic | **13.5 B** | 128 | 1.3k |
| FBI-LLM | scratch | 1 | Amber | **1.26 T** | 3.9M | 262k |

BinaryLLM's own runs (Sec 4.1 + results text):
- **SmolLM-135M → 20 billion tokens** for the 1-bit training (explicit).
- Pythia-70M toy/ablation: 50B tokens.
- Pre-trained-based 1-bit needs **"< 20B tokens"** (they cite OneBit's 13.5B as
  evidence this route is cheap vs from-scratch).
- 1.3B LLaMA3 exact budget not stated in the text we have, but it is the same
  regime (tens of billions, not trillions). Anchor = **~13.5–20B tokens**.

Training recipe (Sec 4.1 + Appendix A):
- Stage 1 (binary-aware init / scale search): weights frozen, only input-channel
  scales trained, **~50 steps, a few minutes**.
- Stage 2 (progressive): the training data is split into **20 chunks**; training
  runs in **20 phases**, one chunk per phase. So each phase consumes 1/20 of the
  total budget.
- seq len **2048**, batch size **128** (→ 262,144 tokens/optimizer-step), AdamW,
  lr **1e-4 → 2e-6 cosine**, weight decay **0.1**.
- Exponential t-scheduler `t(c) = 1.3·e^{0.22c} − 1.3`, c = chunk/phase index.

For a 20B-token run at 262k tokens/step ⇒ **~76,300 optimizer steps total**,
≈ **3,800 steps/phase** across 20 phases. (Our earlier collapsed runs did ~15
steps/phase on ~130K tokens total — i.e. ~5 orders of magnitude under-trained.
That is exactly why they eroded to random. Method was never the problem.)

---

## 4. Our target vs. our hardware — the hard numbers

Hardware: **single NVIDIA A10G, 23 GB** (peak ~125 BF16 TFLOPS tensor), 8 vCPU,
~62 GB RAM, ~74 GB free disk. Only ONE GPU.

Compute model: full fine-tune runs the whole 1.08B model fwd+bwd (body is
trained; embeddings/head frozen but still computed). Standard estimate
`FLOPs ≈ 6 · N · T`. Real cost is HIGHER here (progressive tanh operator +
`dense_reference` buffers + activation-checkpointing recompute ≈ +30–50%), so
treat the numbers below as OPTIMISTIC lower bounds.

Throughput estimate (to be replaced by a measured micro-benchmark before any
long run): realistic sustained **~1,500–4,000 tokens/sec** for a memory-bound 1B
full fine-tune on A10G with microbatch 1 + grad-accum + checkpointing + the
binary op. Using a mid ~3,000 tok/s:

| token budget | ≈ optimizer steps (bs 128×2048) | ≈ wall-clock @3k tok/s | disk for data |
|---|---|---|---|
| 100 M | ~380 | ~9 h | ~1 GB |
| 500 M | ~1,900 | ~1.9 days | ~1.5 GB |
| 1 B | ~3,800 | ~3.9 days | ~3 GB |
| 4 B | ~15,300 | ~15 days | ~12 GB |
| **20 B (paper-grade)** | ~76,300 | **~77 days** (≈ 30–48 days across the MFU range) | ~57 GB |

⇒ **20B tokens on one A10G ≈ weeks-to-months. Not feasible.** Even 4B is ~2 weeks.
A realistic *development* budget on this box is **~100M–1B tokens** (multi-hour to
~4 days) — enough to prove that more data reverses the erosion signature, without
claiming paper-grade retention.

---

## 5. Can we parallelize? (web-checked 2026-07-21)

- **On a single GPU: no true parallelism.** Data-parallel and model-parallel
  training both need multiple GPUs. On one A10G the only levers are:
  - microbatch + gradient accumulation (fits memory; does NOT speed wall-clock),
  - BF16 (already on), FlashAttention/SDPA, and `torch.compile` (~1.3–2× maybe),
  - bigger microbatch IF memory allows (we are tight at ~14 GB already).
  These give a modest constant-factor speedup, not the order-of-magnitude we need.
- **To actually parallelize we need more GPUs / a stronger GPU:**
  - SageMaker **g5.12xlarge = 4× A10G**, **g5.48xlarge = 8× A10G** → PyTorch DDP
    gives ~near-linear speedup. 8× A10G ⇒ 20B tokens in ~4–6 days (vs ~30–48).
  - A single **A100-80GB** (~2–3× A10G) or **H100** (~5–8× A10G) → 20B tokens in
    roughly ~1–2 weeks (A100) / ~4–8 days (H100), and removes the 23 GB memory
    squeeze (bigger microbatch, no aggressive checkpointing).
  - All of these cost more per hour — this is a cost/time tradeoff for the owner.

---

## 6. Recommended plan (proposed — needs owner's decision on budget/hardware)

1. **Store everything on the persistent home volume** (per owner): model already
   at `~/binaryllm-store/models/minicpm5-1b`; download the chosen Ultra-FineWeb
   parquet parts to e.g. `~/binaryllm-store/data/ultrafineweb_en/` ONCE and
   stream/tokenize from those LOCAL files. Never re-download; never use `/opt/ml`.
2. **Regenerate + seal the dense baseline** to the home store (Rung 1 evidence was
   on wiped `/opt/ml`).
3. **Measure real throughput first**: a short timed run (e.g. 50 steps) to get
   actual tok/s + peak VRAM on this A10G, then recompute the table above with the
   measured number. Do this BEFORE committing to any multi-day run.
4. **Pick a budget deliberately (owner decision):**
   - Path A — *dev proof on this A10G*: ~200M–1B tokens (~1–4 days). Goal: show
     the erosion reverses and retention climbs with real data + steps/phase. NOT
     a paper-grade claim.
   - Path B — *paper-grade ~20B tokens*: requires multi-GPU (g5.12x/48x) or an
     A100/H100. Only launch after Path A validates the loop and after a
     VRAM/disk/time/cost preflight.
5. **Wire the streaming source into the orchestrator** (`build_streaming_sources`
   → `run_end_to_end`) with disjoint train/dev parts, per-phase benchmark
   trajectory + paired retention vs sealed dense baseline; checkpoint lean.

### Open decisions for the owner
- Which budget/path (A dev vs B paper-grade)? This sets data download size + cost.
- If Path B: approve a bigger instance (which one) and the spend.
- Confirm we may spend the multi-hour/multi-day wall-clock on this A10G for Path A.

---

## 7. Hardware migration — leaving this AWS VM (decided 2026-07-21)

The owner has decided we will **not** run the real training on this AWS
SageMaker box. AWS (this space) only gives us a single A10G, which Section 4
shows is far too small for a paper-grade (~20B token) run. The plan:

- **Move training to an external cloud** (e.g. Google Cloud or another provider)
  with **H100 / A100-class or multi-GPU** capacity. This VM and its local disk
  are treated as disposable from now on.
- **GitHub `main` is the single source of truth.** This is exactly why the whole
  `blm_ext` pipeline + these research notes were consolidated into the repo and
  pushed (commit `feat: consolidate blm_ext pipeline + research notes`). On the
  new machine we simply:
  ```bash
  git clone https://github.com/AffanShaikhsurab/binaryllm-pytorch.git
  cd binaryllm-pytorch
  python3.12 -m venv .venv && source .venv/bin/activate
  pip install -e ".[huggingface,dev]"
  export BLM_STORE=/path/on/new/box/binaryllm-store   # portable artifact store
  ```
  and continue: re-acquire MiniCPM5-1B, regenerate the dense baseline, download a
  budget-sized set of Ultra-FineWeb parts to `$BLM_STORE/data`, wire
  `build_streaming_sources` into the orchestrator, and launch.
- **Portability is already in place:** all artifact paths resolve from
  `BLM_STORE` (default `~/binaryllm-store`) via `src/blm_ext/paths.py`, so no
  code change is needed to move machines — only the env var / data download.
- **On a multi-GPU box**, add PyTorch DDP / `torchrun` around the Stage-2 loop
  (the current trainer is single-process); on a single strong GPU (H100) the
  existing loop runs as-is with a larger microbatch and lighter checkpointing.

### Anything produced on THIS box is ephemeral
Do not leave important artifacts only on this VM. Model snapshot, dense baseline,
and any run outputs here can be lost. Commit code/notes to GitHub; keep large
artifacts on the new provider's persistent storage.
