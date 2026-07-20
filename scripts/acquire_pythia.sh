#!/usr/bin/env bash
set -euo pipefail
: "${BINARYLLM_CACHE_DIR:=/opt/ml/binaryllm-cache}"
python -m binary_llm.cli acquire configs/artifact-acquisition.json \
  --cache-dir "${BINARYLLM_CACHE_DIR}" "$@"
