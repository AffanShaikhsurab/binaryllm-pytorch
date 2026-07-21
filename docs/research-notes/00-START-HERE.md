# BinaryLLM reproduction — agent handoff notes (START HERE)

Last updated: 2026-07-21
Maintainer role: senior PyTorch / Hugging Face research engineer (agent)

---

## 0. CURRENT WORKING MODEL — read this first (supersedes the old private-split)

> This section was set by the project owner on 2026-07-21 and OVERRIDES all
> earlier guidance in these notes that said to keep a separate private repo,
> keep `blm_ext` / MiniCPM / the direction out of the public repository, and
> "never commit" this work. That split is no longer how we operate.

**We work directly in the real repository and publish to GitHub.**

- Repo: `https://github.com/AffanShaikhsurab/binaryllm-pytorch`, cloned at
  `/home/sagemaker-user/binaryllm-pytorch`. This is the OWNER'S OWN open-source
  project. There is exactly one maintainer. There is no second "public" audience
  to hide direction from, so a public-vs-private divergence is pointless overhead.
- **Why we stopped the private split:**
  1. The whole point is to *build and publish* an open-source project. Keeping
     the real work in a private, unpublished folder defeats that.
  2. This machine is an ephemeral VM. If it is destroyed, everything that only
     lives on disk is GONE (we already lost `/opt/ml` artifacts once on restart).
     **GitHub is our durable backup.** Pushed work survives the VM dying.
  3. Since it is a solo-owned repo, there is nothing to reconcile between a
     "public" and a "private" copy — one repo, one history.

- **Consequence for `binaryllm-private/`:** the `blm_ext` package, the MiniCPM5-1B
  adapter/configs, and these research notes are all intended to be folded INTO
  the repository and pushed. MiniCPM is NOT forbidden — it is our real, chosen,
  Apache-2.0 target and belongs in the open-source project. (Note: the automated
  hygiene test `tests/test_repository_hygiene.py` never actually blocked MiniCPM;
  it only blocks committed weights/large artifacts and secret markers — that is
  exactly the "sanitize before publish" gate we want, so keep it.)

### The mandatory workflow for EVERY change (follow this every time)

1. **Make the change** directly in `/home/sagemaker-user/binaryllm-pytorch`.
2. **Analyze the diff** — know exactly which files changed and why (`git status`,
   `git diff`). No blind commits.
3. **Sanitize for public release.** The repo is public, so a commit must contain
   NO secrets or private material:
   - no credentials / API tokens / AWS keys / ARNs;
   - no model weights, corpora, checkpoints, generated outputs, or any file
     >1 MB / binary artifact (`.safetensors`, `.pt`, `.parquet`, `.bin`, ...);
   - no personal absolute paths or machine-identifying info — prefer configurable
     defaults / env vars over hardcoded `/home/sagemaker-user/...` paths;
   - run `python -m pytest` (incl. `tests/test_repository_hygiene.py`) + `ruff`
     BEFORE pushing. The hygiene test IS the automated sanitization gate.
4. **Branch + push.** Create a new, descriptively named branch and push it to
   `origin` (`git push -u origin <branch>`). Never push straight to `main`.
5. **PR + merge to main.** Open a PR and merge into `main` so `main` always holds
   clean, current, working code.
6. **Durability check.** `main` on GitHub is the source of truth. If this VM dies,
   a fresh `git clone` must be enough to resume. Anything not pushed does not exist.

### Practical follow-ups this direction implies (not yet done)
- Fold `binaryllm-private/src/blm_ext` into the repo (e.g. under `src/binary_llm/`
  or a sibling package) and bring its tests/scripts along.
- Make the hardcoded `/home/sagemaker-user/binaryllm-store/...` paths in `blm_ext`
  and scripts configurable (env var / config) so they are clean for publication.
- Decide where these research notes live IN the repo (e.g. `docs/research/`) so
  the direction is version-controlled and survives a VM loss.
- Confirm git push auth (HTTPS remote needs a token/credential helper) before the
  first push. Pushing is the one step that needs working credentials.

---

---

## 1. What this project is

Repository: https://github.com/AffanShaikhsurab/binaryllm-pytorch
Cloned to:  `/home/sagemaker-user/binaryllm-pytorch`
Branches:   `sagemaker-reproduction` (upstream base) → working branch
            `feat/end-to-end-binary-training` (created, checked out)

Goal of the framework: turn a dense language model into one whose **attention
and feed-forward matrix weights** use a 1-bit (binary) representation while
keeping higher-precision metadata (row/channel scales, input scales). It follows
the method in *BinaryLLM: Breaking the Size Barrier of Language Models with
One-Bit Quantization* (arXiv:2402.04907): progressive binarization with the
operator `tanh(t*x)/tanh(t)`, an analytical backward, a 20-phase exponential
schedule `1.3*exp(0.22*c) - 1.3`.

Binary body   = attention projection weights + MLP/FFN matrix weights.
Excluded      = token embeddings, LM head, normalization params, biases, buffers
                (excluded floats may be stored as grouped symmetric Q4).

**Status honesty (do NOT overstate):** the project has NOT achieved or verified
90% capability retention. "90% retention" must be defined per metric as
`binary_metric / dense_metric >= 0.90` for higher-is-better metrics; for
perplexity/loss use a preregistered dense-relative degradation bound (never call
perplexity "accuracy"). Always report raw dense + binary values, paired deltas,
CIs, seeds, sample counts, and artifact hashes.

---

## 2. Environment facts (verified 2026-07-20)

- Host: Amazon SageMaker AI Studio Code Editor space, GPU-backed.
- GPU: **NVIDIA A10G, 23 GB** (this is an ml.g5-class instance, NOT g4dn/T4).
- Driver CUDA 13.2; torch built against CUDA 12.9.
- `python --version` → **3.12.13** (python3.12 available).
- torch **2.8.0**, `torch.cuda.is_available()` = True, **BF16 supported = True**.
- Disk: `/` overlay ~37 GB free. `/opt/ml` is NOT a separate mount here — it is
  on the same overlay. Caches/outputs still go under `/opt/ml/binaryllm-cache`
  and `/opt/ml/binaryllm-output` per policy, but budget disk against ~37 GB.

Because BF16 is supported on A10G, we can use BF16 (after verifying numerical
stability). This matches the canonical `ml.g5.2xlarge` launch profile class,
though this space appears to be a smaller g5 (single A10G). If we bind an
instance-type-sensitive config, use a **new named modified_development** config
rather than mutating the canonical `pythia-70m-paper-reference-v1` identity.

### venv setup used (preserves CUDA torch — do not reinstall torch)
```bash
cd /home/sagemaker-user/binaryllm-pytorch
python3.12 -m venv .venv --system-site-packages
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[huggingface]" --no-deps
python -m pip install PyYAML==6.0.3 huggingface-hub==0.36.0 safetensors==0.8.0 \
  tokenizers==0.22.2 transformers==4.57.3 pytest==9.0.2 ruff==0.14.11 build==1.3.0
```
Note: pip prints dependency-conflict warnings for pre-existing SageMaker system
packages (autogluon-*, sagemaker-serve). These are harmless for our work and do
NOT touch torch. torch stayed 2.8.0 + CUDA after every install.

---

## 3. Rung 0 evidence (verified 2026-07-20, all PASS)

- `binaryllm verify-environment` → python 3.12.13, torch 2.8.0, cuda 12.9, cuda_available true.
- `python -m pytest` → **61 passed** in ~7s.
- `ruff check .` → all checks passed.
- `ruff format --check .` → 24 files already formatted.
- `python -m build` → sdist + wheel built successfully.
- `git status` clean (`.venv`, `build/`, `dist/`, `*.egg-info` are gitignored).

This reproduces the previously reported 61-test baseline in THIS environment.

---

## 4. Repository map (what already exists)

Layered, small, typed modules under `src/binary_llm/`:

- `math/progressive.py` — the operator `tanh(t*x)/tanh(t)` with a stable `t=0`
  branch and small-`t` series; custom autograd using the **analytical
  derivative** (never an STE for the progressive op); registered schedules
  (paper exponential, linear/cosine endpoint-matched); phase index conventions
  `0..19` / `1..20`.
- `math/scales.py` — input-channel scale (exp/softplus/signed-clamp
  parameterizations), learnable row scale, analytical row scale (detached or
  differentiable), sign view with explicit zero rule, dual-scale state, Stage-1
  scale state, finite-state diagnostics that fail closed (NaN/Inf → NumericalFailure).
- `adapters/contracts.py` — TensorRole / TensorScope enums, TensorDescriptor with
  invariant checks (binary_body ⇔ attention/FFN roles), BinaryScope inventory,
  ModelAdapter protocol, `extract_causal_logits`.
- `adapters/linear.py` — `BinaryLinear` with FOUR views: dense_reference,
  training (Stage 1), progressive (Stage 2), sign (final). Keeps a dense
  reference buffer; explicit Stage-1 gradient estimator (identity_ste vs
  detached_sign_control); `requires_grad` gating per view.
- `adapters/small_models.py` — explicit offline-only adapters:
  `Pythia70MAdapter` (GPT-NeoX, fused QKV) and `SmolLM135MAdapter` (Llama,
  tied head). Strict tensor-role inventory; fails closed on architecture drift;
  `load_local` with `trust_remote_code=False`, `local_files_only=True`,
  parameter-count == sealed identity check.
- `export/q4.py` — grouped symmetric Q4 encode/decode with SHA-256, byte
  accounting, corruption detection.
- `orchestration/acquisition.py` — offline-first HF snapshot acquisition, exact
  path/size/SHA-256 manifest sealing, dry-run report, disk preflight,
  manifest verification / mutation rejection.
- `config.py` — strict schema validation; paper_reference identity guardrails.
- `cli.py` — commands: verify-environment, validate-config, acquire,
  smoke-check (alias calibrate), run. `run` currently only writes an
  authorization manifest — **no real training yet**.

Configs:
- `configs/paper-reference-pythia.yaml` — canonical `pythia-70m-paper-reference-v1`,
  ml.g5.2xlarge, 20 phases, exponential schedule, detached analytical scale.
- `configs/modified-development.yaml` — bounded dev, 4 phases, tiny budget.
- `configs/artifact-acquisition.json` — pins EleutherAI/pythia-70m-deduped
  @555800e6c6c96e69f059cd7666c16224a60dd0b1.

Tests (61): operator forward/backward oracle, scales, adapters + drift
rejection, Q4 round trip/corruption, CLI, repo hygiene.

---

## 5. Gap analysis — what is MISSING for end-to-end

The public `run` command validates safety + writes a manifest but does NOT
train. To reach an evidence-producing pipeline we still need:

1. **Dense baseline evaluator** — load sealed local snapshot, verify against
   acquisition manifest, evaluate untouched dense model on a frozen corpus,
   persist per-example raw results + identity/seed/env.
2. **Deterministic data pipeline** — licensed corpus, train/dev/blind splits,
   leakage + duplicate prevention, sealed manifests, caches under /opt/ml.
3. **Model conversion driver** — use existing adapter to replace only declared
   attention+FFN weights, validate inventory, correct shifted-label causal loss.
4. **Stage 1 trainer** — scale-learning stage using existing primitives;
   explicit recorded gradient estimator; finite/catastrophic-loss checks;
   content-addressed resumable checkpoints.
5. **Stage 1→2 transition** — validated, hash-recorded, eval before/after.
6. **Stage 2 progressive trainer** — phase progression via existing operator;
   per-phase eval + checkpoint + RNG/opt state + boundary logits replay;
   rolling retention.
7. **Paired evaluation + statistical gates** — dense vs progressive vs
   sign-active vs exported vs reloaded on identical examples; multi-seed; CIs.
8. **Packed export** — true 1-bit packing + scales + Q4 exclusions; reload
   parity; exact byte accounting; corruption detection.
9. **Runtime/resource evidence** + preflight budgets.
10. **CLI integration** — evaluate-dense, train-stage1, transition,
    train-progressive, evaluate, export, verify-export, run (resumable).

Experiment ladder to follow (smallest first, promote only on passing gates):
Rung 0 env/tests (DONE) → Rung 1 dense baseline → Rung 2 tiny overfit →
Rung 3 modified-dev smoke → Rung 4 ablations → Rung 5 multi-seed →
Rung 6 canonical paper-reference → Rung 7 SmolLM-135M.
