# Publication report

Date: 2026-07-20

## Included scope

- Standalone `binary_llm` Python package with no source-repository history.
- Stable progressive operator and analytical backward, input/row scale
  primitives, finite-state diagnostics, and explicit binary linear views.
- Explicit local-only adapters for Pythia-70M-deduped and SmolLM-135M.
- Grouped symmetric Q4 encoding for declared non-binary exclusions.
- Full-revision-pinned, opt-in Hugging Face acquisition with exact file
  path/size/SHA-256 manifests.
- Classified paper-reference and modified-development configurations.
- Guarded CLI for environment verification, config validation, acquisition,
  exact-config environment smoke evidence, and full-run authorization.
- Linux helper scripts, thin SageMaker notebook, public documentation, tests,
  CI, community files, MIT license, citation, and attribution.

## Excluded scope

No Iris product/training code, MiniCPM adapter, product CLI, model-batch
orchestration, private evaluators, source plans/specifications, raw paper bytes,
weights, checkpoints, corpora, evidence payloads, PDFs, credentials, cloud
identifiers, local settings, transcripts, caches, or temporary files were
copied.

The initial public runner does not implement or claim a complete end-to-end
training job, packed binary runtime, or verified 90% capability-retention
result. SmolLM support is adapter-level.

## Verification

Run from the repository root:

```bash
python -m pytest -q
uvx ruff@0.14.11 check .
uvx ruff@0.14.11 format --check .
uvx --from build==1.3.0 pyproject-build
PYTHONPATH=src python -c "import binary_llm; from binary_llm.cli import build_parser"
```

Local extraction verification:

- CPU tests: 61 tests passed under Python 3.12.
- Ruff: passed after formatting.
- Package build: source distribution and universal wheel built successfully.
- Import smoke check: passed, package version `0.1.0`.
- Secret/private-path/Iris scan: no production-code matches; the hygiene test
  constructs its forbidden marker to self-test the scanner.
- Artifact extension scan: no model/checkpoint/corpus/PDF payloads found.

Generated `.pytest_cache`, `.ruff_cache`, `build`, `dist`, `*.egg-info`, and
bytecode are excluded from the commit, removed before handoff, and ignored by
Git.

## Public configuration identity

The `paper_reference` classification binds the complete canonical framework
launch-profile identity: experiment ID `pythia-70m-paper-reference-v1`, model
ID `EleutherAI/pythia-70m-deduped`, revision
`555800e6c6c96e69f059cd7666c16224a60dd0b1`, and SageMaker instance type
`ml.g5.2xlarge`. These are framework profile identity guardrails. In
particular, the instance type records this public launch profile; it is not a
claim that the paper scientifically mandates AWS or that hardware.

Alternate hardware, model identity, or revision must use an explicit new
configuration/classification or versioned profile. Those values must not be
silently changed under the canonical experiment ID. The
`modified_development` classification remains available for clearly declared
development variants.

## Exact SageMaker AI Studio terminal commands

```bash
git clone https://github.com/AffanShaikhsurab/binaryllm-pytorch.git
cd binaryllm-pytorch
python3.12 -m venv .venv --system-site-packages
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[huggingface]" --no-deps
python -m pip install PyYAML==6.0.3 huggingface-hub==0.36.0 \
  safetensors==0.8.0 tokenizers==0.22.2 transformers==4.57.3
binaryllm verify-environment
binaryllm validate-config configs/modified-development.yaml
binaryllm acquire configs/artifact-acquisition.json \
  --cache-dir /opt/ml/binaryllm-cache
binaryllm acquire configs/artifact-acquisition.json \
  --cache-dir /opt/ml/binaryllm-cache --allow-downloads --execute
binaryllm smoke-check configs/modified-development.yaml
binaryllm run configs/modified-development.yaml --acknowledge-cost
```

Paper-reference authorization (no development shortcuts):

```bash
binaryllm validate-config configs/paper-reference-pythia.yaml
binaryllm smoke-check configs/paper-reference-pythia.yaml
export BINARYLLM_ACK_FULL_RUN=I_UNDERSTAND_THE_COST
binaryllm run configs/paper-reference-pythia.yaml
```

## Remaining blockers

Before presenting an empirical BinaryLLM result, integrate and independently
review a complete training loop, freeze a licensed corpus and evaluation
protocol, run actual model/training calibration where scientifically required, and publish
content-addressed evidence with whole-artifact accounting. The guarded run
command currently stops after creating an authorization manifest.

Suggested first commit:

`feat: publish standalone experimental BinaryLLM PyTorch framework`
