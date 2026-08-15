#!/usr/bin/env python3
"""Convert cached AMI IHM parquet into the DiariZen/Kaldi layout.

    data/hf_cache/diarizers-community__ami/ihm/{split}-*.parquet
        |
        v
    data/ami/raw/{split}/<rec_id>.wav          16 kHz mono
    data/ami/{train,dev,test}/wav.scp
    data/ami/{train,dev,test}/rttm
    data/ami/{train,dev,test}/all.uem

Split naming: HF ``validation`` becomes ``dev`` (what the DiariZen recipe calls
it); ``train`` and ``test`` keep their names.  Membership is never reshuffled --
the official AMI split is preserved exactly as published.

Recording IDs come from the audio filename in the parquet
(``EN2002b.Mix-Headset.wav`` -> ``EN2002b``), so they are deterministic across
runs and line up with the AMI IDs used everywhere else (including the existing
Community-1 outputs).

What is preserved, deliberately:
  * the original timeline -- turn times are copied verbatim, never re-based
  * silence -- gaps simply have no RTTM row, and the UEM still covers them
  * overlapping speakers -- simultaneous turns stay as separate rows
  * speaker labels -- the AMI speaker IDs (e.g. MEE071), not renumbered

The stored audio is already 16 kHz mono PCM WAV, so bytes are written straight
through after a header check; nothing is resampled or re-encoded unless the
header says it has to be.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path
from typing import Iterator, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.diarizen_format import Recording, turns_from_arrays, write_split  # noqa: E402
from src.utils.kaldi_io import (  # noqa: E402
    speech_and_overlap_by_recording,
    speech_and_overlap_seconds,
)

DEFAULT_PARQUET_DIR = PROJECT_ROOT / "data" / "hf_cache" / "diarizers-community__ami" / "ihm"
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "ami"
TARGET_SR = 16000

# HF split name -> our directory name
SPLIT_MAP = {"train": "train", "validation": "dev", "test": "test"}


def recording_id_from_path(path: str) -> str:
    """``EN2002b.Mix-Headset.wav`` -> ``EN2002b``."""
    stem = Path(path).name
    return stem.split(".")[0]


def write_wav(audio_bytes: bytes, dest: Path, target_sr: int = TARGET_SR) -> tuple[float, int]:
    """Write one recording to ``dest``; return ``(duration_s, sample_rate)``.

    Fast path: the parquet already stores 16 kHz mono PCM WAV, so the bytes go
    to disk unchanged.  Anything else is decoded, downmixed and resampled.
    """
    import soundfile as sf

    with sf.SoundFile(io.BytesIO(audio_bytes)) as fh:
        sr = fh.samplerate
        channels = fh.channels
        frames = len(fh)

    dest.parent.mkdir(parents=True, exist_ok=True)

    if sr == target_sr and channels == 1:
        dest.write_bytes(audio_bytes)
        return frames / sr, sr

    import numpy as np

    data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    data = data.mean(axis=1)  # downmix
    if sr != target_sr:
        import librosa

        data = librosa.resample(data, orig_sr=sr, target_sr=target_sr)
        sr = target_sr
    sf.write(str(dest), data, sr, subtype="PCM_16")
    return len(data) / sr, sr


def iter_rows(parquet_dir: Path, split: str) -> Iterator[dict]:
    """Stream one row at a time -- a whole shard can be >1 GB of audio."""
    import pyarrow.parquet as pq

    shards = sorted(parquet_dir.glob(f"{split}-*.parquet"))
    if not shards:
        raise FileNotFoundError(
            f"no parquet shards for split={split!r} in {parquet_dir}\n"
            f"Run: python scripts/download_ami.py --config ihm"
        )
    for shard in shards:
        pf = pq.ParquetFile(shard)
        for batch in pf.iter_batches(batch_size=1):
            rows = batch.to_pylist()
            for row in rows:
                yield row


def prepare_split(
    parquet_dir: Path,
    hf_split: str,
    out_dir: Path,
    raw_dir: Path,
    overwrite: bool,
) -> dict:
    our_split = SPLIT_MAP[hf_split]
    print(f"\n=== split {hf_split} -> data/ami/{our_split}")

    recordings: List[Recording] = []
    total_skipped = 0

    for row in iter_rows(parquet_dir, hf_split):
        audio = row["audio"]
        rec_id = recording_id_from_path(audio["path"])
        wav_path = raw_dir / our_split / f"{rec_id}.wav"

        if wav_path.is_file() and not overwrite:
            import soundfile as sf

            with sf.SoundFile(str(wav_path)) as fh:
                duration, sr = len(fh) / fh.samplerate, fh.samplerate
            action = "cached"
        else:
            duration, sr = write_wav(audio["bytes"], wav_path)
            action = "wrote "

        turns, skipped = turns_from_arrays(
            rec_id, row["timestamps_start"], row["timestamps_end"], row["speakers"]
        )
        total_skipped += skipped

        _, speech, overlap = speech_and_overlap_seconds(turns)
        n_spk = len({t.speaker for t in turns})
        print(
            f"  {action} {rec_id:<10} {duration:8.1f}s  {sr} Hz  "
            f"turns={len(turns):5d}  spk={n_spk}  speech={speech / duration:5.1%}  "
            f"overlap={overlap / duration:5.1%}"
        )

        recordings.append(
            Recording(recording_id=rec_id, wav_path=wav_path, duration=duration, turns=turns)
        )

    stats = write_split(out_dir / our_split, recordings)
    stats["hf_split"] = hf_split
    stats["skipped_nonpositive_turns"] = total_skipped
    stats["recording_ids"] = sorted(r.recording_id for r in recordings)

    print(
        f"  -> {stats['num_recordings']} recordings, {stats['num_turns']} turns, "
        f"{stats['num_speakers']} speakers, {stats['total_duration_s'] / 3600:.2f} h"
    )
    if total_skipped:
        print(f"  -> skipped {total_skipped} non-positive-duration turns")
    return stats


def write_summary(report: dict, out_dir: Path, parquet_dir: Path, path: Path) -> None:
    """Human-readable corpus summary -> reports/ami_dataset_summary.txt."""
    import soundfile as sf

    from src.utils.kaldi_io import group_by_recording, read_rttm, read_scp

    lines: list[str] = []
    add = lines.append
    add("=" * 78)
    add("AMI IHM DATASET SUMMARY")
    add("  source : diarizers-community/ami, config 'ihm' (individual headset mics,")
    add("           distributed as the AMI Mix-Headset signal, 16 kHz mono)")
    add("  layout : DiariZen/Kaldi (wav.scp + rttm + all.uem) per split")
    add("=" * 78)
    add("")
    add("Annotations available per recording:")
    add("  timestamps_start[]  turn onset  (seconds, float64)")
    add("  timestamps_end[]    turn offset (seconds, float64)")
    add("  speakers[]          speaker label per turn (AMI ids, e.g. MEE071)")
    add("  -> converted 1:1 into RTTM rows; overlap and silence preserved.")
    add("  No word-level or transcript annotations are used by this project.")
    add("")

    grand = {"recordings": 0, "duration": 0.0, "turns": 0, "speech": 0.0, "overlap": 0.0}

    for split in ("train", "dev", "test"):
        split_dir = out_dir / split
        if not (split_dir / "wav.scp").is_file():
            continue
        scp = read_scp(split_dir / "wav.scp")
        turns = read_rttm(split_dir / "rttm")
        by_rec = group_by_recording(turns)

        durations, rates = {}, set()
        for rec, wav in scp.items():
            with sf.SoundFile(wav) as fh:
                durations[rec] = len(fh) / fh.samplerate
                rates.add(fh.samplerate)

        total_dur = sum(durations.values())
        _, speech, overlap = speech_and_overlap_by_recording(turns)
        spk_counts = {rec: len({t.speaker for t in ts}) for rec, ts in by_rec.items()}
        disk = sum(Path(p).stat().st_size for p in scp.values())

        hf_split = report["splits"].get(split, {}).get("hf_split", "?")
        add("-" * 78)
        add(f"SPLIT: {split}   (HF split '{hf_split}')")
        add("-" * 78)
        add(f"  recordings        : {len(scp)}")
        add(f"  total duration    : {total_dur / 3600:.2f} h  ({total_dur:.0f} s)")
        add(f"  mean duration     : {total_dur / len(scp):.0f} s  "
            f"(min {min(durations.values()):.0f} s, max {max(durations.values()):.0f} s)")
        add(f"  sample rates      : {sorted(rates)} Hz")
        add(f"  channels          : 1 (mono)")
        add(f"  reference turns   : {len(turns)}")
        add(f"  distinct speakers : {len({t.speaker for t in turns})}")
        add(f"  speakers/recording: min {min(spk_counts.values())}, "
            f"max {max(spk_counts.values())}, mean {sum(spk_counts.values()) / len(spk_counts):.2f}")
        add(f"  speech time       : {speech / 3600:.2f} h  ({speech / total_dur:.1%} of audio)")
        add(f"  overlapped speech : {overlap / 3600:.2f} h  "
            f"({overlap / total_dur:.1%} of audio, {overlap / speech:.1%} of speech)")
        add(f"  wav disk usage    : {disk / 1e9:.2f} GB")
        add("")
        add("  per-recording speaker counts:")
        for rec in sorted(spk_counts):
            add(f"    {rec:<12} {durations[rec]:8.1f} s  {spk_counts[rec]} speakers  "
                f"{len(by_rec[rec]):5d} turns")
        add("")

        grand["recordings"] += len(scp)
        grand["duration"] += total_dur
        grand["turns"] += len(turns)
        grand["speech"] += speech
        grand["overlap"] += overlap

    parquet_bytes = sum(p.stat().st_size for p in parquet_dir.glob("*.parquet"))
    wav_bytes = sum(p.stat().st_size for p in (out_dir / "raw").rglob("*.wav"))

    add("=" * 78)
    add("TOTAL (all prepared splits)")
    add("=" * 78)
    add(f"  recordings        : {grand['recordings']}")
    add(f"  duration          : {grand['duration'] / 3600:.2f} h")
    add(f"  reference turns   : {grand['turns']}")
    add(f"  speech            : {grand['speech'] / 3600:.2f} h "
        f"({grand['speech'] / grand['duration']:.1%} of audio)")
    add(f"  overlapped speech : {grand['overlap'] / 3600:.2f} h "
        f"({grand['overlap'] / grand['speech']:.1%} of speech)")
    add("")
    add("DISK USAGE")
    add(f"  parquet cache     : {parquet_bytes / 1e9:.2f} GB  ({parquet_dir})")
    add(f"  extracted wavs    : {wav_bytes / 1e9:.2f} GB  ({out_dir / 'raw'})")
    add(f"  combined          : {(parquet_bytes + wav_bytes) / 1e9:.2f} GB")
    add("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet-dir", default=str(DEFAULT_PARQUET_DIR))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--splits", nargs="+", default=list(SPLIT_MAP), choices=list(SPLIT_MAP))
    ap.add_argument("--overwrite", action="store_true", help="re-extract WAVs that already exist")
    ap.add_argument("--reports-dir", default=str(PROJECT_ROOT / "reports"))
    args = ap.parse_args()

    parquet_dir = Path(args.parquet_dir)
    out_dir = Path(args.out_dir)
    raw_dir = out_dir / "raw"

    print("=" * 70)
    print("AMI IHM -> DiariZen/Kaldi preparation")
    print("=" * 70)
    print(f"  parquet : {parquet_dir}")
    print(f"  output  : {out_dir}")

    report = {"parquet_dir": str(parquet_dir), "out_dir": str(out_dir), "splits": {}}
    for hf_split in args.splits:
        report["splits"][SPLIT_MAP[hf_split]] = prepare_split(
            parquet_dir, hf_split, out_dir, raw_dir, args.overwrite
        )

    # ID leakage across splits is the one mistake that silently invalidates
    # everything downstream, so check it here as well as in validate_dataset.py.
    seen: dict[str, str] = {}
    leaks = []
    for split, stats in report["splits"].items():
        for rec in stats["recording_ids"]:
            if rec in seen:
                leaks.append((rec, seen[rec], split))
            seen[rec] = split
    report["id_leakage"] = leaks
    print(f"\n  cross-split ID leakage: {'NONE' if not leaks else leaks}")

    reports = Path(args.reports_dir)
    reports.mkdir(parents=True, exist_ok=True)
    out = reports / "ami_preparation.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"  report -> {out}")

    summary_path = reports / "ami_dataset_summary.txt"
    write_summary(report, out_dir, parquet_dir, summary_path)
    print(f"  summary -> {summary_path}")
    return 0 if not leaks else 1


if __name__ == "__main__":
    raise SystemExit(main())
