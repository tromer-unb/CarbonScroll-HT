#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
"$PYTHON" scripts/unpack_data.py
if [[ "${1:-}" == "--train" ]]; then
  "$PYTHON" code/analyze_ml.py
fi
"$PYTHON" code/make_figures.py
