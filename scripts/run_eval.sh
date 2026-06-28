#!/usr/bin/env bash
#
# Run the full SAW-Bench evaluation pipeline for one model:
#   1. generate model responses   (src/evaluate.py)
#   2. parse responses -> letters (src/parse_result.py)
#   3. score                      (src/result.py)
#
# Usage:
#   uv run bash scripts/run_eval.sh <model> [fps]
#
# Examples:
#   uv run bash scripts/run_eval.sh gemini-3-flash-preview 2
#   uv run bash scripts/run_eval.sh blind            # baseline, fps defaults to 2
#
# <model> must be listed in src/config.json. Make sure data/ and videos_compressed/
# exist first (run scripts/download_data.sh) and that your .env has the API keys.
#
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

MODEL="${1:?usage: run_eval.sh <model> [fps]}"
FPS="${2:-2}"

if [ ! -f "data/localization.json" ]; then
    echo "ERROR: data/ not found. Run: uv run bash scripts/download_data.sh" >&2
    exit 1
fi

echo "=== [1/3] generating responses: $MODEL @ ${FPS} fps ==="
python3 src/evaluate.py --model "$MODEL" --fps "$FPS"

echo "=== [2/3] parsing responses into answer letters ==="
python3 src/parse_result.py

echo "=== [3/3] scoring (per-task accuracy) ==="
python3 src/result.py --fps "$FPS"

echo "=== done: results/ and parsed_results/ updated for $MODEL ==="
