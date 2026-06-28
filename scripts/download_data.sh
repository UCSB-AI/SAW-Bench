#!/usr/bin/env bash
#
# Download SAW-Bench from the Hugging Face Hub and lay it out for evaluation.
#
#   - QA pairs  -> data/<task>.json          (converted from the Parquet shards)
#   - videos    -> videos_compressed/Scene_*/<key>.mp4
#
# Usage:
#   uv run bash scripts/download_data.sh              # data + videos (~3 GB)
#   uv run bash scripts/download_data.sh --no-videos  # QA data only
#
# Override the source repo with the SAW_BENCH_REPO env var:
#   SAW_BENCH_REPO=someorg/SAW-Bench uv run bash scripts/download_data.sh
#
set -euo pipefail

REPO_ID="${SAW_BENCH_REPO:-ucsbai/SAW-Bench}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

WITH_VIDEOS=1
[ "${1:-}" = "--no-videos" ] && WITH_VIDEOS=0

cd "$ROOT"

echo "[data] downloading QA shards from $REPO_ID ..."
hf download "$REPO_ID" --repo-type dataset --include "data/*.parquet" --local-dir "$ROOT"

echo "[data] converting Parquet -> data/<task>.json ..."
python3 - "$ROOT" <<'PY'
import sys, os, glob, json
import pandas as pd

root = sys.argv[1]
fields = ["question", "options", "ground_truth", "answer", "key", "scene_category"]

for pq in sorted(glob.glob(os.path.join(root, "data", "*.parquet"))):
    task = os.path.splitext(os.path.basename(pq))[0]
    if task == "all":           # skip the combined shard
        continue
    df = pd.read_parquet(pq)
    records = {}
    for _, row in df.iterrows():
        item = {}
        for f in fields:
            v = row[f]
            if hasattr(v, "tolist"):     # numpy array (options) -> list
                v = v.tolist()
            elif hasattr(v, "item"):     # numpy scalar (answer) -> int
                v = v.item()
            item[f] = v
        records[str(int(row["id"]))] = item
    records = {k: records[k] for k in sorted(records, key=int)}
    out = os.path.join(root, "data", f"{task}.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=4, ensure_ascii=False)
    print(f"  {task}: {len(records)} QA pairs -> data/{task}.json")
PY

# Keep only the JSON the evaluator reads; drop the downloaded Parquet shards.
rm -f "$ROOT"/data/*.parquet

if [ "$WITH_VIDEOS" -eq 1 ]; then
    echo "[videos] downloading compressed videos from $REPO_ID (~3 GB, may take a while) ..."
    hf download "$REPO_ID" --repo-type dataset --include "videos_compressed/**" --local-dir "$ROOT"
    echo "[videos] done: $(find "$ROOT/videos_compressed" -name '*.mp4' | wc -l | tr -d ' ') clips."
else
    echo "[videos] skipped (--no-videos)"
fi

echo "[done] SAW-Bench is ready under $ROOT"
