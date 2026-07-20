#!/usr/bin/env bash
set -euo pipefail
config="${1:-configs/modified-development.yaml}"
python -m binary_llm.cli verify-environment
python -m binary_llm.cli validate-config "${config}"
python -m binary_llm.cli acquire configs/artifact-acquisition.json \
  --cache-dir "${BINARYLLM_CACHE_DIR:-/opt/ml/binaryllm-cache}"
