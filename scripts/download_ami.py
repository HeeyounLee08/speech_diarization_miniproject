#!/usr/bin/env python3
"""Download + cache the public AMI corpus used for pipeline validation.

Dataset: ``diarizers-community/ami``, config ``ihm`` (individual headset mics,
16 kHz mono, preprocessed by the HF ``diarizers`` project from the canonical
pyannote AMI-diarization-setup).

Schema of one row (one whole meeting):

    audio             {bytes, path}  16 kHz mono WAV
    timestamps_start  float64[]      turn onsets, seconds
    timestamps_end    float64[]      turn offsets, seconds
    speakers          string[]       speaker label per turn

Official splits are preserved verbatim: train=136, validation=18, test=16
recordings.  ``validation`` is what this project calls ``dev``.

We pull the raw parquet shards with ``snapshot_download`` into ``data/hf_cache``
rather than going through ``datasets.load_dataset``.  ``load_dataset`` would
keep the parquet in the hub cache *and* materialise a second ~11 GB Arrow copy
in the datasets cache; ``prepare_ami_diarizen.py`` streams the parquet directly,
so one copy is enough.  Split membership is unambiguous from the shard names
(``ihm/train-00000-of-00019.parquet``).

IMPORTANT: caching the *train* split here is not a decision to train on it.
Nothing in this repository runs a backward pass.  The train split exists so the
future training DataLoader has something real to iterate over the day training
is actually authorised.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = PROJECT_ROOT / "data" / "hf_cache"

DATASET_REPO = "diarizers-community/ami"
DEFAULT_CONFIG = "ihm"
SPLITS = ("train", "validation", "test")


def snapshot_dir(cache_dir: Path, config: str) -> Path:
    return cache_dir / f"{DATASET_REPO.replace('/', '__')}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=DEFAULT_CONFIG, help="AMI microphone config (ihm|sdm)")
    ap.add_argument("--cache-dir", default=str(DEFAULT_CACHE))
    ap.add_argument("--splits", nargs="+", default=list(SPLITS), choices=list(SPLITS))
    ap.add_argument("--reports-dir", default=str(PROJECT_ROOT / "reports"))
    args = ap.parse_args()

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    # keep every HF artefact inside the project instead of ~/.cache/huggingface
    os.environ.setdefault("HF_HOME", str(cache_dir / "hf_home"))

    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    revision = None
    try:
        revision = api.dataset_info(DATASET_REPO).sha
    except Exception as exc:
        print(f"(could not resolve dataset revision: {exc})")

    dest = snapshot_dir(cache_dir, args.config)
    patterns = [f"{args.config}/{split}-*" for split in args.splits] + ["README.md"]
    print(f"=== {DATASET_REPO} [{args.config}] splits={args.splits}")
    print(f"    -> {dest}")

    snapshot_download(
        repo_id=DATASET_REPO,
        repo_type="dataset",
        local_dir=str(dest),
        allow_patterns=patterns,
    )

    manifest = {
        "repo_id": DATASET_REPO,
        "repo_type": "dataset",
        "config": args.config,
        "revision": revision,
        "local_dir": str(dest),
        "splits": {},
    }

    total = 0
    for split in args.splits:
        shards = sorted((dest / args.config).glob(f"{split}-*.parquet"))
        size = sum(p.stat().st_size for p in shards)
        total += size
        manifest["splits"][split] = {
            "num_shards": len(shards),
            "bytes": size,
            "shards": [p.name for p in shards],
        }
        print(f"  {split:<11} {len(shards):>3} shards  {size / 1e9:6.2f} GB")

    manifest["cache_bytes"] = total
    print(f"  {'TOTAL':<11} {'':>3}         {total / 1e9:6.2f} GB")

    reports = Path(args.reports_dir)
    reports.mkdir(parents=True, exist_ok=True)
    out = reports / "ami_download.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"manifest -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
