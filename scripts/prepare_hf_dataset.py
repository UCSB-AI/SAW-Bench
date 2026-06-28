#!/usr/bin/env python
"""Package SAW-Bench and upload it to the Hugging Face Hub (maintainer tool).

Run this once to populate the dataset repo. It:

  1. Converts the local ``data/<task>.json`` files into per-task Parquet shards
     (plus a combined ``all.parquet``) under a staging directory, using a stable
     schema so the HF dataset viewer renders cleanly.
  2. Uploads the Parquet shards and the local ``videos_compressed/`` folder to the
     dataset repo.

Requires a Hugging Face token with write access (``huggingface-cli login`` or the
``HF_TOKEN`` environment variable).

Usage:
    python scripts/prepare_hf_dataset.py                       # build + upload everything
    python scripts/prepare_hf_dataset.py --no-videos          # data shards only
    python scripts/prepare_hf_dataset.py --build-only         # build Parquet, don't upload
    python scripts/prepare_hf_dataset.py --repo-id someorg/SAW-Bench
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HF_REPO_ID = "ucsbai/SAW-Bench"

TASKS = ["localization", "direction", "revplan", "shape", "affordance", "memory"]

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"
DEFAULT_VIDEO_DIR = REPO_ROOT / "videos_compressed"
STAGING_DIR = REPO_ROOT / ".hf_staging"
CARD_PATH = REPO_ROOT / "scripts" / "hf_dataset_card.md"  # uploaded as the repo README.md


def _features():
    from datasets import Features, Sequence, Value

    # Stable schema so the HF viewer doesn't trip over mixed/inferred types.
    return Features(
        {
            "task": Value("string"),
            "id": Value("int32"),
            "question": Value("string"),
            "options": Sequence(Value("string")),
            "ground_truth": Value("string"),
            "answer": Value("int32"),
            "key": Value("string"),
            "scene_category": Value("string"),
        }
    )


def _rows_from_json(json_path: Path, task: str) -> list[dict]:
    with json_path.open("r", encoding="utf-8") as f:
        obj = json.load(f)

    rows = []
    for k, v in sorted(obj.items(), key=lambda kv: int(kv[0])):
        if not isinstance(v, dict):
            continue
        row = dict(v)
        row["task"] = task
        row["id"] = int(k)
        row.setdefault("question", "")
        row.setdefault("options", [])
        row.setdefault("ground_truth", "")
        row.setdefault("answer", -1)
        row.setdefault("key", "")
        row.setdefault("scene_category", "")
        rows.append(row)
    return rows


def build_parquet() -> Path:
    from datasets import Dataset

    out_dir = STAGING_DIR / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    features = _features()

    all_rows: list[dict] = []
    for task in TASKS:
        json_path = DATA_DIR / f"{task}.json"
        if not json_path.exists():
            raise SystemExit(f"Missing {json_path}; run from the repo root with data/ present.")
        rows = _rows_from_json(json_path, task)
        all_rows.extend(rows)
        Dataset.from_list(rows, features=features).to_parquet(str(out_dir / f"{task}.parquet"))
        print(f"  {task}: {len(rows)} rows -> {out_dir / f'{task}.parquet'}")

    Dataset.from_list(all_rows, features=features).to_parquet(str(out_dir / "all.parquet"))
    print(f"[build] total: {len(all_rows)} rows (also wrote all.parquet)")
    return out_dir


def upload(repo_id: str, parquet_dir: Path, video_dir: Path, include_videos: bool) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True)

    # Dataset card (README.md) drives the HF dataset viewer; upload it first.
    if CARD_PATH.exists():
        print(f"[upload] pushing dataset card -> {repo_id}/README.md ...")
        api.upload_file(
            repo_id=repo_id,
            repo_type="dataset",
            path_or_fileobj=str(CARD_PATH),
            path_in_repo="README.md",
            commit_message="Add/update dataset card",
        )

    print(f"[upload] pushing Parquet shards to {repo_id} ...")
    api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(parquet_dir),
        path_in_repo="data",
        commit_message="Add/update SAW-Bench QA shards",
    )

    if include_videos:
        if not video_dir.exists():
            raise SystemExit(f"Missing video dir {video_dir}; cannot upload videos.")
        print(f"[upload] pushing {video_dir}/ to {repo_id} (large, may take a while) ...")
        api.upload_folder(
            repo_id=repo_id,
            repo_type="dataset",
            folder_path=str(video_dir),
            path_in_repo="videos_compressed",
            allow_patterns=["**/*.mp4"],
            commit_message="Add SAW-Bench compressed videos",
        )
    else:
        print("[upload] videos skipped (--no-videos)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and upload SAW-Bench to the Hugging Face Hub.")
    parser.add_argument("--repo-id", default=HF_REPO_ID, help=f"HF dataset repo id (default: {HF_REPO_ID})")
    parser.add_argument(
        "--video-dir",
        default=str(DEFAULT_VIDEO_DIR),
        help=f"local videos_compressed/ directory to upload (default: {DEFAULT_VIDEO_DIR})",
    )
    parser.add_argument("--no-videos", action="store_true", help="upload QA shards only, skip videos")
    parser.add_argument("--build-only", action="store_true", help="build Parquet shards but do not upload")
    args = parser.parse_args()

    print("[build] converting data/*.json -> Parquet ...")
    parquet_dir = build_parquet()

    if args.build_only:
        print(f"[build] done (build-only). Shards in {parquet_dir}")
        return

    upload(args.repo_id, parquet_dir, Path(args.video_dir), include_videos=not args.no_videos)
    print("[done] upload complete.")


if __name__ == "__main__":
    main()
