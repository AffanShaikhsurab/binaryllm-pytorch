#!/usr/bin/env bash
set -euo pipefail
config="${1:-configs/modified-development.yaml}"
python -m binary_llm.cli smoke-check "${config}"
