# Amazon SageMaker AI Studio guide

Use a SageMaker AI Studio terminal with Python 3.12 and a GPU image. Do not put
AWS credentials in files or commands; use the execution role and normal AWS
credential chain. Set lifecycle policies so external outputs are retained or
deleted intentionally.

```bash
git clone https://github.com/AffanShaikhsurab/binaryllm-pytorch.git
cd binaryllm-pytorch

python3.12 -m venv .venv --system-site-packages
source .venv/bin/activate
python -m pip install --upgrade pip

# Keep the image's CUDA-enabled torch; install this package without replacing it.
python -m pip install -e ".[huggingface]" --no-deps
python -m pip install PyYAML==6.0.3 huggingface-hub==0.36.0 \
  safetensors==0.8.0 tokenizers==0.22.2 transformers==4.57.3

binaryllm verify-environment
binaryllm validate-config configs/modified-development.yaml

# Dry run first, then explicitly permit network acquisition.
binaryllm acquire configs/artifact-acquisition.json \
  --cache-dir /opt/ml/binaryllm-cache
binaryllm acquire configs/artifact-acquisition.json \
  --cache-dir /opt/ml/binaryllm-cache --allow-downloads --execute

binaryllm smoke-check configs/modified-development.yaml
binaryllm run configs/modified-development.yaml --acknowledge-cost
```

For the non-shortcut reference contract:

```bash
binaryllm validate-config configs/paper-reference-pythia.yaml
binaryllm smoke-check configs/paper-reference-pythia.yaml
export BINARYLLM_ACK_FULL_RUN=I_UNDERSTAND_THE_COST
binaryllm run configs/paper-reference-pythia.yaml
```

The final command currently writes an authorized run manifest and stops; it
does not launch a managed training job or claim completed training. Integrators
must connect the public operator APIs to a reviewed training loop and preserve
the evidence/checkpoint contract. All output paths resolve under
`/opt/ml/binaryllm-output`, outside the clone.
