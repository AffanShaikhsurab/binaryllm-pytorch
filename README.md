# binaryllm-pytorch

An experimental PyTorch/Hugging Face framework for auditable dense-to-binary
language-model research. The repository provides the numerical operator,
explicit model tensor inventories, sealed acquisition, evidence-oriented
configuration, and guarded local/SageMaker workflows.

## Research status

This project has **not** achieved or independently verified a final 1-bit model
with 90% capability retention. It must not be cited as evidence that this target
has been reached.

Two experiment classes are kept distinct:

- `paper_reference`: follows the documented reference choices and records
  unresolved ambiguities. It does not silently substitute laptop shortcuts.
- `modified_development`: bounded screening with declared
  deviations. Its results are not paper reproductions.

The representation is not “every parameter is one bit.” Attention and FFN
matrix weights form the **binary body**. Per-channel/per-row scales remain
higher precision. Token embeddings, language-model heads, normalization
parameters, biases, and buffers are excluded; the provided export primitive can
store declared floating exclusions as grouped symmetric Q4. Artifact accounting
must include binary payload, scales, metadata, and every exclusion.

## Supported models

- Pythia-70M-deduped: explicit GPT-NeoX adapter and the primary bounded
  SageMaker experiment target.
- SmolLM-135M: explicit Llama-family adapter for reference-oriented development;
  an end-to-end public training recipe is not yet claimed.

Both adapters load local snapshots only, with `trust_remote_code=False`.

## Install

Python 3.12 is required. Install PyTorch appropriate for the host first (keep
the CUDA build already supplied by SageMaker), then install this project:

```bash
python -m pip install -e ".[huggingface,dev]"
binaryllm verify-environment
```

Do not replace a working SageMaker CUDA PyTorch build with a CPU-only wheel.

## Safe workflow

```bash
# No network and no write by default
binaryllm acquire configs/artifact-acquisition.json \
  --cache-dir /opt/ml/binaryllm-cache

# Explicitly authorize model download and sealing outside Git
binaryllm acquire configs/artifact-acquisition.json \
  --cache-dir /opt/ml/binaryllm-cache --allow-downloads --execute

binaryllm validate-config configs/modified-development.yaml
binaryllm smoke-check configs/modified-development.yaml

# Requires exact-config environment smoke evidence plus explicit acknowledgement
binaryllm run configs/modified-development.yaml --acknowledge-cost
```

The current public `run` command validates the safety/evidence contract and
writes an authorization manifest; it intentionally does not claim a completed
end-to-end training implementation. Core operator and adapter APIs are usable
for research integrations.

See `docs/sagemaker.md`, `docs/paper-fidelity.md`, and
`PUBLICATION_REPORT.md` for exact scope and commands.

## License and provenance

Code is MIT licensed. Model and dataset downloads retain their own licenses;
users must review them before acquisition. Paper facts are cited by identifier
and URL rather than redistributing paper bytes. See `NOTICE` and
`docs/privacy-data-policy.md`.
