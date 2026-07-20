#!/usr/bin/env bash
set -euo pipefail
config="${1:-configs/modified-development.yaml}"
echo "Deprecated: calibrate is an environment smoke-check alias; no model or training calibration is performed." >&2
python -m binary_llm.cli smoke-check "${config}"
