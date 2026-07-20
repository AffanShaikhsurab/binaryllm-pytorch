#!/usr/bin/env bash
set -euo pipefail
config="${1:-configs/paper-reference-pythia.yaml}"
if [[ "${BINARYLLM_ACK_FULL_RUN:-}" != "I_UNDERSTAND_THE_COST" ]]; then
  echo "Set BINARYLLM_ACK_FULL_RUN=I_UNDERSTAND_THE_COST after the environment smoke check." >&2
  exit 2
fi
python -m binary_llm.cli run "${config}"
