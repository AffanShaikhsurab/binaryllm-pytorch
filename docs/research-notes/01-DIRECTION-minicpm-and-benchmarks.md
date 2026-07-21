# DIRECTION CHANGE — evaluate on a ~1B model with real benchmarks

> This is a deliberate research-direction decision for this project.
>
> **UPDATE 2026-07-21 (see `00-START-HERE.md` section 0):** the earlier
> instruction below to "keep this outside the repo / do NOT commit MiniCPM
> code, adapters, configs, or references" is REVOKED. MiniCPM5-1B is our real,
> Apache-2.0, chosen target and belongs in the open-source repository. This
> section's *scientific* reasoning (why ~1B + real benchmarks over 70M + PPL)
> still stands; only the "keep it private" clause is obsolete. The MiniCPM
> adapter/configs/notes should be folded into the repo and published (after the
> normal sanitize-then-branch-then-merge workflow).

Recorded: 2026-07-20 (private-split clause superseded 2026-07-21)

---

## 1. The decision

Move the scientific evaluation target away from the 70M / 135M small models and
toward a **~1 billion (up to ~1.5B) parameter MiniCPM-class model**, and judge
binarization quality using **actual top LLM benchmarks** rather than only
next-token loss / perplexity ("normal testing").

Two changes bundled together:
1. **Scale up the evaluated model** to ~1B–1.5B params.
2. **Change the measurement** from generic loss/perplexity to standard capability
   benchmarks (see file 02).

## 2. Why — the reasoning (as given by the project owner)

- A 70M model behaves **qualitatively differently** from a ~1B model. Emergent
  capabilities, calibration, and the sensitivity of attention/FFN weights to
  binarization do not transfer cleanly from tens-of-millions to billions of
  parameters. Conclusions drawn at 70M may not predict what happens at 1B.
- At 70M with only next-token loss/perplexity, we **cannot tell whether
  binarization is genuinely improving or regressing capability**. The signal is
  too weak / too generic to distinguish real capability change from noise.
- By testing at ~1B **and** using real benchmarks, we get a **much clearer read**
  on whether the binary model actually retains capability vs the dense model —
  which is the whole point of the 90%-retention objective.
- This is why we accept diverging from the public documentation's "small models
  only" guidance: the documentation's ladder is fine for engineering
  correctness, but it is insufficient for a trustworthy scientific capability
  claim. The owner has explicitly chosen the 1B + benchmark route.

## 3. What stays the SAME (non-negotiable guardrails)

- The BinaryLLM method itself: binary body = attention + FFN matrix weights;
  progressive operator `tanh(t*x)/tanh(t)`; analytical backward; higher-precision
  scales; excluded embeddings/head/norms/biases; Q4 for excluded floats.
- Scientific honesty: no "90% achieved" claim until it is measured with paired
  dense-vs-binary evidence, multiple seeds, CIs, frozen corpus/metrics, and all
  integrity gates green. Perplexity is never relabeled "accuracy".
- Reuse the existing numerical primitives (`binary_llm.math`) — do not duplicate
  the operator. Add a new explicit adapter for the 1B architecture the same way
  `Pythia70MAdapter` / `SmolLM135MAdapter` are written (strict tensor-role
  inventory, fail-closed on drift, `trust_remote_code=False`, sealed identity).
- Public-repo hygiene: MiniCPM adapter/config/notes are NOT allowed in the
  public repo per policy. If we need to keep implementation, keep it in a
  private/separate location, not tracked by the public clone.

## 4. Hardware reality check (important constraint)

- We have a **single A10G, 23 GB**. A ~1B–1.5B model:
  - fp16/bf16 weights ≈ 2–3 GB; inference is comfortable.
  - Full fine-tuning / progressive binarization training of a 1B model on 23 GB
    is tight but feasible with small microbatches + gradient accumulation +
    activation checkpointing, and short sequence lengths. Budget carefully and
    run a VRAM preflight before any real run (per the mission's OOM policy:
    reduce microbatch / raise accumulation, never silently change the sealed
    effective batch or token budget).
  - Benchmark **evaluation** of a 1B model is cheap; benchmark-driven
    **training** is where the cost is.
- vLLM (used by the Nemotron eval framework) may be used for fast benchmark
  inference of the dense and exported models, but confirm it can load our
  binary-exported artifact; otherwise evaluate through the HF model with the
  binary/sign-active view directly.

## 5. Candidate 1B-class models (to confirm licenses + revisions before use)

- **MiniCPM** family (~1B–2B): the owner's explicit target. Confirm exact model
  id, revision, license (some MiniCPM licenses have use restrictions — review
  before acquisition), and architecture (custom vs Llama-like) since that
  determines adapter complexity and whether `trust_remote_code` would be needed
  (we require `trust_remote_code=False`, so prefer a revision whose architecture
  is natively supported by transformers 4.57.3).
- Keep 135M SmolLM / 70M Pythia as **cheap plumbing tests** (Rung 0–3) to prove
  the pipeline works before spending compute on the 1B model.

## 6. Concrete next steps this direction implies

1. Do NOT throw away the small-model ladder — use it to validate the
   training/eval/export machinery cheaply (engineering correctness).
2. Add an explicit ~1B adapter mirroring the existing adapter pattern.
3. Add a benchmark-evaluation harness (see file 02) that produces paired
   dense-vs-binary per-example results with multi-seed + CI reporting.
4. Define a preregistered retention threshold per selected benchmark BEFORE
   looking at final numbers.
5. Preflight VRAM/disk/token/wall-time budgets for the 1B run on the A10G before
   launching anything expensive. Stop at the exact blocker (GPU capacity, model
   license, storage) and report it if hit.

---

## 7. CONFIRMED target model: openbmb/MiniCPM5-1B (read 2026-07-20)

Model card: https://huggingface.co/openbmb/MiniCPM5-1B
(Facts below summarized from the card; content rephrased for licensing compliance.)

### Why this is a great fit for our pipeline
- **License: Apache-2.0** — permissive, no use restrictions. Safe to acquire and
  binarize for research. (Weights + repo both Apache-2.0.)
- **Architecture: standard `LlamaForCausalLM`** — the card explicitly states
  "no custom kernels, no model-code fork"; mainstream engines load it directly.
  => We can load with **`trust_remote_code=False`** (framework requirement), and
  the existing `SmolLM135MAdapter` Llama tensor-role mapping applies directly.
  The 1B adapter is essentially the SmolLM adapter with different depth/heads.

### Key specs
- Parameters: **1,080,632,832** (~1.08B); non-embedding: **679,552,512**.
- Layers: **24**. Attention: **GQA, 16 query heads / 2 KV heads** (standard Llama GQA).
- Context length: **131,072**.
- Release dtype: **BF16** (A10G supports BF16 — good).
- Languages: English + Chinese.
- Hybrid reasoning: built-in `<think>` chat template toggled via `enable_thinking`.

### Variants (choose deliberately)
- `openbmb/MiniCPM5-1B`      — final, post-trained (SFT + RL + OPD). Best on the
  "top benchmarks" (tool use, code, reasoning) the card emphasizes.
- `openbmb/MiniCPM5-1B-SFT`  — SFT-only (before RL/OPD).
- `openbmb/MiniCPM5-1B-Base` — pretrain-only. **Cleanest scientific target** for a
  dense-vs-binary retention study (no RL/OPD confound), but lower chat scores.
- `-GGUF`, `-MLX` — not relevant for our GPU training/binarization path.

Recommendation: use **-Base** for the clean capability-retention experiment, and
optionally the final model for instruction/reasoning benchmark signal. Decide per
the benchmark set (file 02) and record the choice.

### Compatibility risks to verify BEFORE committing
- **transformers version**: card quickstart says `transformers>=5.6`; our pin is
  **4.57.3**. Because the arch is standard Llama, WEIGHTS should load on 4.57.3,
  but the tokenizer / chat template (`enable_thinking`) and some config fields may
  require the newer transformers. Action: after acquisition, test
  `AutoModelForCausalLM.from_pretrained(..., local_files_only=True, trust_remote_code=False)`
  and `AutoTokenizer` on 4.57.3. If the tokenizer/template fails, either (a) bump
  transformers in a NEW modified_development environment (do not silently change
  the pinned canonical env), or (b) for benchmark scoring use plain
  tokenization + logits (few-shot MC via lm-eval-harness) which does not need the
  chat template.
- **Revision pin**: the card does not list a commit SHA. Must resolve the exact
  revision via `HfApi().model_info(model_id, revision="main")` and pin that full
  SHA in the acquisition workflow (the framework requires a 40–64 hex revision).

### Memory sanity check on one A10G (23 GB) — feasible with care
- BF16 weights ≈ 2.16 GB (inference is easy).
- Progressive-binarization TRAINING is heavier: `BinaryLinear` keeps a
  `dense_reference_weight` buffer (a clone of each body weight), so body weights
  are stored ~2x; Adam fp32 moments on ~679M trainable ≈ ~5.4 GB; plus activations.
  Rough total ~10–13 GB depending on microbatch/seq-len. Fits 23 GB with small
  microbatch + gradient accumulation + short sequence length + activation
  checkpointing. **Run a VRAM preflight before any real 1B training run.**

### Adapter work implied (kept OUT of the public repo)
- Add an explicit `MiniCPM5_1B` Llama-family adapter mirroring `SmolLM135MAdapter`:
  same per-layer roles (`self_attn.{q,k,v,o}_proj`, `mlp.{gate,up,down}_proj`),
  `model.embed_tokens` / `lm_head` excluded, RMSNorm excluded, GQA-aware shapes
  (k_proj/v_proj are narrower due to 2 KV heads — the inventory already keys off
  actual tensor shapes, so this is handled, but VERIFY shapes on the real model).
  Confirm `tie_word_embeddings` fact from the loaded config (Llama base models are
  often tied; the adapter's tied-weight assertion must match reality).
- Keep this adapter + MiniCPM configs in a private/out-of-repo location; the public
  repo forbids MiniCPM references (hygiene test scans tracked files).

---

## 7. RESOLVED: model selection + acquisition (2026-07-20)

Owner instruction: skip the small-model warmup, use the ~1B model directly
(paying per hour).

### Hardware after the "more RAM" upgrade
- GPU UNCHANGED: single **NVIDIA A10G, ~23 GB VRAM**.
- System RAM 16→~30 GB, vCPUs 4→8  ⇒ space is now **ml.g5.2xlarge-class**.
- Key point: 1B *training* VRAM is bounded by the 23 GB GPU, not system RAM.
  1B inference/eval is easy; 1B progressive-binarization training needs small
  microbatch + grad accumulation + activation checkpointing + short seqlen.

### MiniCPM + security constraint (important)
- transformers 4.57.3 has **no native `minicpm`/`minicpm3`** module. The classic
  `openbmb/MiniCPM-1B-sft*` uses a custom `MiniCPMForCausalLM` needing
  `trust_remote_code=True`, which this framework HARD-FORBIDS.
- Resolution: **`openbmb/MiniCPM5-1B`** is a genuine MiniCPM 1B model that OpenBMB
  ships as a **standard `LlamaForCausalLM`** — loads with `trust_remote_code=False`.

### Chosen dense source model
- **`openbmb/MiniCPM5-1B`**
- revision (pinned): `4e9de7a0778dc1c362e983e6858f0e77542cbdca`
- license: **Apache-2.0**, `gated: false`
- arch: `LlamaForCausalLM`, model_type `llama`
- hidden 1536, intermediate 4608, 24 layers, 16 q-heads / 2 kv-heads (GQA),
  head_dim 128 (decoupled from hidden: q/o dim = 2048), vocab 130560,
  tie_word_embeddings=False, rope_theta 5e6, ctx 131072, bf16.
- params: **1,080,632,832 (~1.08B)**. Binary-body (attn+FFN) ≈ 680M;
  excluded embeddings+head ≈ 400M.
- transformers 4.57.3 instantiates the config + arch correctly (verified with a
  tiny 1-layer build; attention shapes q[2048,1536] k/v[256,1536] o[1536,2048]).

### Acquisition evidence
- Private acquisition workflow (NOT in public repo):
  `/home/sagemaker-user/binaryllm-private/configs/artifact-acquisition-minicpm5-1b.json`
- Sealed to: `/opt/ml/binaryllm-models/minicpm5-1b` (outside git; A10G box needed
  `sudo mkdir` + `chown sagemaker-user` on `/opt/ml/binaryllm-{cache,models,output}`
  because `/opt/ml` is root-owned).
- Dry run: disk_preflight_ok, ~39.7 GB free vs ~2.16 GB needed.
- Executed: status `sealed_snapshot`, observed_bytes 2,171,308,155, per-file
  SHA-256 manifest written (`artifact-manifest.json`). safetensors sha256
  `7ab8fd86...c8660d`.
- Load check: `AutoModelForCausalLM.from_pretrained(..., trust_remote_code=False,
  local_files_only=True, dtype=bf16)` → LlamaForCausalLM, 1,080,632,832 params,
  GPU forward pass logits (1,6,130560) all finite. (generate() needs
  `token_type_ids` popped from tokenizer output — harness detail only.)

### Adapter implication
- Reuse the existing Llama role mapping from `SmolLM135MAdapter` (q/k/v/o_proj +
  gate/up/down_proj, tied head handling). MiniCPM5-1B is UNTIED
  (tie_word_embeddings=False) — so head is a separate excluded tensor, unlike
  SmolLM. A new `MiniCPM5_1B` adapter registration is needed but the tensor-role
  logic is identical to the Llama adapter. Keep this adapter OUT of the public
  repo (private module), reusing `binary_llm` primitives.
