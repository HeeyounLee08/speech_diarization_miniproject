#!/usr/bin/env python3
"""Download every pretrained checkpoint this project needs.

Three *distinct* things get downloaded -- keeping them straight matters:

A. ``microsoft/wavlm-base-plus``  -> ``pretrained/wavlm/``
   Generic self-supervised WavLM Base+.  No diarization head, no diarization
   training.  This is the *initialisation* for future EEND training.
   DiariZen does NOT consume the HF Transformers layout: its model builds
   WavLM through ``diarizen.models.module.wav2vec2.model.wav2vec2_model`` (a
   torchaudio-style implementation), so the HF checkpoint is converted into
   DiariZen's ``{"config": ..., "state_dict": ...}`` .bin via upstream's own
   ``diarizen.models.pruning.utils.convert_wavlm``.  Both layouts are kept.

B. ``pyannote/wespeaker-voxceleb-resnet34-LM`` -> ``pretrained/wespeaker/``
   Speaker-embedding extractor used *after* EEND to turn local (per-chunk)
   speaker slots into globally comparable vectors.  Gated repo -> needs HF auth.
   Note: pyannote's ``PretrainedSpeakerEmbedding`` dispatches on the substring
   "pyannote" being present in the checkpoint path, so the directory layout
   below deliberately keeps ``pyannote`` in the path.

C. ``BUT-FIT/diarizen-wavlm-base-s80-md`` -> ``pretrained/diarizen/``
   A fully trained DiariZen system (WavLM + Conformer EEND + config.toml).
   INFERENCE VALIDATION ONLY.  It is somebody else's trained model; it is never
   evidence about anything we trained.

Explicitly NOT downloaded: ``microsoft/wavlm-base-plus-sd``.  That checkpoint is
already fine-tuned for speaker diarization downstream and would contaminate the
"frozen vs updated WavLM" comparison this project is being built for.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# Repos, pinned by name.  Resolved revisions are recorded after download so
# reports/reproducibility.json can pin the exact commits.
WAVLM_REPO = "microsoft/wavlm-base-plus"
WESPEAKER_REPO = "pyannote/wespeaker-voxceleb-resnet34-LM"
DIARIZEN_REPO = "BUT-FIT/diarizen-wavlm-base-s80-md"


def _download(repo_id: str, dest: Path, allow_patterns=None) -> dict:
    dest.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {repo_id} -> {dest}")
    path = snapshot_download(
        repo_id=repo_id,
        local_dir=str(dest),
        allow_patterns=allow_patterns,
    )
    from huggingface_hub import HfApi

    try:
        sha = HfApi().model_info(repo_id).sha
    except Exception as exc:  # network/permission hiccup shouldn't kill the run
        print(f"  (could not resolve revision: {exc})")
        sha = None
    files = sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file())
    size = sum(p.stat().st_size for p in dest.rglob("*") if p.is_file())
    print(f"  revision: {sha}")
    print(f"  files:    {len(files)}  ({size / 1e6:.1f} MB)")
    return {"repo_id": repo_id, "revision": sha, "local_dir": str(path), "files": files, "bytes": size}


def convert_wavlm_to_diarizen(hf_dir: Path, out_dir: Path) -> Path:
    """Run upstream's HF -> DiariZen WavLM conversion.

    ``convert_wavlm`` asserts that the HF directory name contains 'base' or
    'large', and writes ``<dirname>-converted.bin``.
    """
    from diarizen.models.pruning.utils import convert_wavlm

    out_dir.mkdir(parents=True, exist_ok=True)
    convert_wavlm(str(hf_dir), str(out_dir))
    produced = out_dir / f"{hf_dir.name}-converted.bin"
    if not produced.is_file():
        raise RuntimeError(f"conversion did not produce {produced}")
    return produced


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pretrained-dir", default=str(PROJECT_ROOT / "pretrained"))
    ap.add_argument("--reports-dir", default=str(PROJECT_ROOT / "reports"))
    ap.add_argument("--skip-wavlm", action="store_true")
    ap.add_argument("--skip-wespeaker", action="store_true")
    ap.add_argument("--skip-diarizen", action="store_true")
    ap.add_argument("--skip-convert", action="store_true", help="download WavLM but do not convert to DiariZen format")
    args = ap.parse_args()

    pretrained = Path(args.pretrained_dir)
    manifest: dict = {}

    if not args.skip_wavlm:
        hf_dir = pretrained / "wavlm" / "hf" / "wavlm-base-plus"
        manifest["wavlm_base_plus_hf"] = _download(
            WAVLM_REPO,
            hf_dir,
            # skip the TF/flax duplicates
            allow_patterns=["*.json", "*.bin", "*.txt", "*.md", "*.safetensors"],
        )
        if not args.skip_convert:
            print("\n=== converting HF WavLM Base+ -> DiariZen checkpoint format")
            converted = convert_wavlm_to_diarizen(hf_dir, pretrained / "wavlm" / "diarizen_format")
            manifest["wavlm_base_plus_diarizen"] = {
                "path": str(converted),
                "bytes": converted.stat().st_size,
                "source": WAVLM_REPO,
                "converter": "diarizen.models.pruning.utils.convert_wavlm",
            }
            print(f"  wrote {converted} ({converted.stat().st_size / 1e6:.1f} MB)")

    if not args.skip_wespeaker:
        # keep "pyannote" in the path: pyannote.audio dispatches on it
        manifest["wespeaker_resnet34_lm"] = _download(
            WESPEAKER_REPO,
            pretrained / "wespeaker" / "pyannote" / "wespeaker-voxceleb-resnet34-LM",
        )

    if not args.skip_diarizen:
        manifest["diarizen_wavlm_base_s80_md"] = _download(
            DIARIZEN_REPO,
            pretrained / "diarizen" / "diarizen-wavlm-base-s80-md",
        )

    reports = Path(args.reports_dir)
    reports.mkdir(parents=True, exist_ok=True)
    out = reports / "model_downloads.json"
    existing = {}
    if out.is_file():
        existing = json.loads(out.read_text())
    existing.update(manifest)
    out.write_text(json.dumps(existing, indent=2) + "\n")
    print(f"\nmanifest -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
