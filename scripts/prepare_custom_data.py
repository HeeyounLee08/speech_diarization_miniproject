#!/usr/bin/env python3
"""Turn YOUR OWN corpus into the DiariZen/Kaldi layout, for inference or training.

This is the entry point for real work; ``prepare_ami_diarizen.py`` is the same
job hard-wired to one public corpus.

    <out-dir>/{train,dev,test}/wav.scp    <rec_id> <abs_path_to_wav>
    <out-dir>/{train,dev,test}/rttm       SPEAKER <rec_id> 1 <start> <dur> ... <spk> ...
    <out-dir>/{train,dev,test}/all.uem    <rec_id> 1 <start_sec> <end_sec>

DATA HANDLING -- read the defaults before pointing this at confidential audio:

  * Your audio is **referenced in place**, never copied. ``wav.scp`` stores
    absolute paths, so the corpus stays exactly where it is, and this script
    opens each file read-only to read its header.
  * Nothing is uploaded, transmitted, or sent anywhere. This script makes no
    network calls at all.
  * Audio is only rewritten if you explicitly ask with ``--convert-dir``, and
    then only into the directory you name.

Annotation formats (``--format``):

  ``rttm``  one ``<rec_id>.rttm`` per recording in a directory, or a single
            combined multi-recording RTTM file. Recording id is taken from
            column 2, or from the filename for per-recording files.
  ``csv``   one CSV with a header containing ``recording_id,start,end,speaker``
            (extra columns ignored), or one ``<rec_id>.csv`` per recording with
            ``start,end,speaker``. Times in seconds.
  ``json``  a JSON list of ``{"recording_id","start","end","speaker"}`` objects,
            or ``{"<rec_id>": [{"start","end","speaker"}, ...]}``.
  ``none``  inference only -- write ``wav.scp`` and ``all.uem``, no reference.

Splitting (pick one):

  ``--train-list/--dev-list/--test-list``  text files, one recording id per line.
                                           Most explicit; use this if you can.
  ``--auto-split 0.8 0.1 0.1``             deterministic split by hash of the
                                           recording id -- stable across runs and
                                           machines, never random.
  ``--single-split test``                  put everything in one split (typical
                                           for inference on held-out data).

Examples
--------
    # inference only, audio stays where it is
    python scripts/prepare_custom_data.py \
        --audio-dir /secure/corpus/audio --format none \
        --single-split test --out-dir data/mydata

    # --audio-dir also accepts one file directly
    python scripts/prepare_custom_data.py \
        --audio-dir /secure/corpus/audio/MEETING_001.wav --format none \
        --single-split test --out-dir data/mydata

    # full train/dev/test from per-recording RTTMs
    python scripts/prepare_custom_data.py \
        --audio-dir /secure/corpus/audio \
        --annotations /secure/corpus/rttm --format rttm \
        --train-list splits/train.txt --dev-list splits/dev.txt \
        --test-list splits/test.txt --out-dir data/mydata

Then always:
    python scripts/validate_dataset.py --data-dir data/mydata
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.diarizen_format import Recording, turns_from_arrays, write_split  # noqa: E402
from src.utils.kaldi_io import (  # noqa: E402
    AUDIO_SUFFIXES,
    RttmTurn,
    read_rttm,
    speech_and_overlap_seconds,
)

TARGET_SR = 16000


# --------------------------------------------------------------------------- #
# audio discovery
# --------------------------------------------------------------------------- #
def discover_audio(audio_dir: Path, recursive: bool, suffixes: Sequence[str]) -> Dict[str, Path]:
    """``{recording_id: path}`` -- id is the filename stem.

    ``audio_dir`` may be a single audio file instead of a directory; pointing at
    one recording is common enough (a timing run, a one-off) that silently
    finding nothing -- which is what ``Path.glob`` on a file does -- is a trap.
    """
    if audio_dir.is_file():
        if audio_dir.suffix.lower() not in suffixes:
            raise SystemExit(
                f"{audio_dir} is not a recognised audio file (suffixes: {list(suffixes)}).\n"
                f"Pass --suffixes {audio_dir.suffix.lower()} to accept it anyway."
            )
        return {audio_dir.stem: audio_dir}

    if not audio_dir.is_dir():
        raise SystemExit(f"--audio-dir does not exist: {audio_dir}")

    it = audio_dir.rglob("*") if recursive else audio_dir.glob("*")
    found: Dict[str, Path] = {}
    clashes: Dict[str, List[Path]] = defaultdict(list)
    for p in sorted(it):
        if not p.is_file() or p.suffix.lower() not in suffixes:
            continue
        rec = p.stem
        if rec in found:
            clashes[rec].extend([found[rec], p])
            continue
        found[rec] = p
    if clashes:
        lines = "\n".join(f"    {rec}: {[str(x) for x in paths]}" for rec, paths in clashes.items())
        raise SystemExit(
            f"Duplicate recording ids (same filename stem in different folders):\n{lines}\n"
            f"Recording ids must be unique. Rename, or drop --recursive."
        )
    if not found:
        raise SystemExit(f"No audio found under {audio_dir} (suffixes: {list(suffixes)})")
    return found


def audio_info(path: Path) -> tuple[float, int, int]:
    import soundfile as sf

    with sf.SoundFile(str(path)) as fh:
        return len(fh) / fh.samplerate, fh.samplerate, fh.channels


def convert_audio(src: Path, dest_dir: Path, target_sr: int = TARGET_SR) -> Path:
    """Write a 16 kHz mono copy of ``src`` into ``dest_dir``. Never touches src."""
    import soundfile as sf

    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"{src.stem}.wav"
    if dest.is_file():
        return dest

    data, sr = sf.read(str(src), dtype="float32", always_2d=True)
    data = data.mean(axis=1)
    if sr != target_sr:
        import librosa

        data = librosa.resample(data, orig_sr=sr, target_sr=target_sr)
        sr = target_sr
    sf.write(str(dest), data, sr, subtype="PCM_16")
    return dest


# --------------------------------------------------------------------------- #
# annotation loading
# --------------------------------------------------------------------------- #
def load_rttm_annotations(path: Path) -> Dict[str, List[RttmTurn]]:
    out: Dict[str, List[RttmTurn]] = defaultdict(list)
    files = sorted(path.glob("*.rttm")) if path.is_dir() else [path]
    if path.is_dir() and not files:
        raise SystemExit(f"No *.rttm files in {path}")
    for f in files:
        for turn in read_rttm(f):
            out[turn.recording_id].append(turn)
    return dict(out)


def _rows_to_turns(rec: str, rows: List[dict]) -> List[RttmTurn]:
    starts = [float(r["start"]) for r in rows]
    ends = [float(r["end"]) for r in rows]
    spks = [str(r["speaker"]) for r in rows]
    turns, _ = turns_from_arrays(rec, starts, ends, spks)
    return turns


def load_csv_annotations(path: Path) -> Dict[str, List[RttmTurn]]:
    out: Dict[str, List[dict]] = defaultdict(list)
    if path.is_dir():
        files = sorted(path.glob("*.csv"))
        if not files:
            raise SystemExit(f"No *.csv files in {path}")
        for f in files:
            with open(f, newline="") as fh:
                for row in csv.DictReader(fh):
                    out[f.stem].append(row)
    else:
        with open(path, newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None or "recording_id" not in reader.fieldnames:
                raise SystemExit(
                    f"{path}: a single CSV needs a 'recording_id' column "
                    f"(found {reader.fieldnames}). Use a directory of per-recording "
                    f"CSVs if you would rather key by filename."
                )
            for row in reader:
                out[row["recording_id"]].append(row)

    result = {}
    for rec, rows in out.items():
        missing = {"start", "end", "speaker"} - set(rows[0])
        if missing:
            raise SystemExit(f"{rec}: CSV is missing column(s) {sorted(missing)}")
        result[rec] = _rows_to_turns(rec, rows)
    return result


def load_json_annotations(path: Path) -> Dict[str, List[RttmTurn]]:
    data = json.loads(Path(path).read_text())
    out: Dict[str, List[RttmTurn]] = {}
    if isinstance(data, dict):
        for rec, rows in data.items():
            out[rec] = _rows_to_turns(rec, rows)
    elif isinstance(data, list):
        grouped: Dict[str, List[dict]] = defaultdict(list)
        for row in data:
            grouped[str(row["recording_id"])].append(row)
        for rec, rows in grouped.items():
            out[rec] = _rows_to_turns(rec, rows)
    else:
        raise SystemExit(f"{path}: expected a JSON list or object at top level")
    return out


def load_annotations(fmt: str, path: Optional[Path]) -> Dict[str, List[RttmTurn]]:
    if fmt == "none":
        return {}
    if path is None:
        raise SystemExit(f"--format {fmt} requires --annotations")
    if not path.exists():
        raise SystemExit(f"--annotations path does not exist: {path}")
    return {"rttm": load_rttm_annotations, "csv": load_csv_annotations,
            "json": load_json_annotations}[fmt](path)


# --------------------------------------------------------------------------- #
# splitting
# --------------------------------------------------------------------------- #
def read_id_list(path: Path) -> List[str]:
    return [ln.strip() for ln in Path(path).read_text().splitlines() if ln.strip()]


def hash_split(rec: str, fractions: Sequence[float]) -> str:
    """Deterministic split by hash of the recording id.

    Stable across runs, machines and Python versions (md5 of the id), so a
    rerun never silently reshuffles which recordings train and which are held
    out -- the failure mode that quietly invalidates every later comparison.
    """
    digest = hashlib.md5(rec.encode()).hexdigest()
    x = int(digest[:8], 16) / 0xFFFFFFFF
    train_f, dev_f, _ = fractions
    if x < train_f:
        return "train"
    if x < train_f + dev_f:
        return "dev"
    return "test"


def assign_splits(recordings: List[str], args) -> Dict[str, str]:
    if args.single_split:
        return {rec: args.single_split for rec in recordings}

    if args.train_list or args.dev_list or args.test_list:
        mapping: Dict[str, str] = {}
        for split, listfile in (("train", args.train_list), ("dev", args.dev_list),
                                ("test", args.test_list)):
            if not listfile:
                continue
            for rec in read_id_list(Path(listfile)):
                if rec in mapping:
                    raise SystemExit(f"{rec} appears in both {mapping[rec]} and {split} lists")
                mapping[rec] = split
        unlisted = [r for r in recordings if r not in mapping]
        if unlisted:
            raise SystemExit(
                f"{len(unlisted)} recordings are in the audio directory but not in any split "
                f"list: {unlisted[:10]}{'...' if len(unlisted) > 10 else ''}\n"
                f"Add them to a list, or use --auto-split / --single-split."
            )
        missing = [r for r in mapping if r not in set(recordings)]
        if missing:
            raise SystemExit(f"Split lists name recordings with no audio: {missing[:10]}")
        return mapping

    return {rec: hash_split(rec, args.auto_split) for rec in recordings}


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio-dir", required=True,
                    help="directory containing your audio, or a single audio file (read-only)")
    ap.add_argument("--annotations", default=None, help="RTTM/CSV/JSON file or directory")
    ap.add_argument("--format", default="rttm", choices=["rttm", "csv", "json", "none"])
    ap.add_argument("--out-dir", required=True, help="where to write wav.scp / rttm / all.uem")

    ap.add_argument("--recursive", action="store_true", help="search --audio-dir recursively")
    ap.add_argument("--suffixes", nargs="+", default=list(AUDIO_SUFFIXES))

    grp = ap.add_argument_group("splitting")
    grp.add_argument("--train-list")
    grp.add_argument("--dev-list")
    grp.add_argument("--test-list")
    grp.add_argument("--auto-split", nargs=3, type=float, metavar=("TRAIN", "DEV", "TEST"),
                     default=[0.8, 0.1, 0.1],
                     help="deterministic hash split fractions (default 0.8 0.1 0.1)")
    grp.add_argument("--single-split", choices=["train", "dev", "test"],
                     help="put every recording in one split")

    aud = ap.add_argument_group("audio handling")
    aud.add_argument("--convert-dir", default=None,
                     help="write 16 kHz mono copies here for files that need it. "
                          "Without this, non-16k/non-mono audio is an error and your "
                          "originals are never rewritten.")
    aud.add_argument("--allow-any-rate", action="store_true",
                     help="reference audio as-is even if it is not 16 kHz mono (NOT recommended: "
                          "WavLM assumes 16 kHz and every target index derives from it)")

    ap.add_argument("--uem", default=None,
                    help="optional existing UEM to use instead of full-recording spans")
    ap.add_argument("--report", default=None, help="write a JSON summary here")
    args = ap.parse_args()

    audio_dir = Path(args.audio_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()

    print("=" * 78)
    print("CUSTOM DATA -> DiariZen/Kaldi layout")
    print("=" * 78)
    print(f"  audio      : {audio_dir}   (referenced in place, never copied)")
    print(f"  annotations: {args.annotations or '<none -- inference only>'}  [{args.format}]")
    print(f"  output     : {out_dir}")

    audio = discover_audio(audio_dir, args.recursive, [s.lower() for s in args.suffixes])
    print(f"\n  found {len(audio)} audio files")

    annotations = load_annotations(args.format, Path(args.annotations) if args.annotations else None)
    if annotations:
        print(f"  found annotations for {len(annotations)} recordings")
        no_audio = sorted(set(annotations) - set(audio))
        no_annot = sorted(set(audio) - set(annotations))
        if no_audio:
            raise SystemExit(
                f"\nAnnotations reference {len(no_audio)} recordings with no audio: "
                f"{no_audio[:10]}\nRecording ids must match audio filename stems."
            )
        if no_annot:
            print(f"  WARNING: {len(no_annot)} recordings have no annotations and will have "
                  f"no reference turns: {no_annot[:10]}")

    uem_override = {}
    if args.uem:
        from src.utils.kaldi_io import read_uem

        uem_override = read_uem(args.uem)
        print(f"  using supplied UEM for {len(uem_override)} recordings")

    splits = assign_splits(sorted(audio), args)
    by_split: Dict[str, List[Recording]] = defaultdict(list)

    convert_dir = Path(args.convert_dir).expanduser().resolve() if args.convert_dir else None
    problems: List[str] = []
    converted = 0

    for rec in sorted(audio):
        src = audio[rec]
        duration, sr, channels = audio_info(src)
        path = src

        if (sr != TARGET_SR or channels != 1) and not args.allow_any_rate:
            if convert_dir is None:
                problems.append(f"{rec}: {sr} Hz, {channels} ch (needs 16 kHz mono)")
                continue
            path = convert_audio(src, convert_dir)
            duration, sr, channels = audio_info(path)
            converted += 1

        by_split[splits[rec]].append(
            Recording(
                recording_id=rec,
                wav_path=path,
                duration=duration,
                turns=annotations.get(rec, []),
                uem=uem_override.get(rec),
            )
        )

    if problems:
        print(f"\n  {len(problems)} file(s) are not 16 kHz mono:")
        for p in problems[:10]:
            print(f"    {p}")
        raise SystemExit(
            "\nWavLM assumes 16 kHz mono and every training target index derives from that "
            "frame rate.\nRe-run with --convert-dir <somewhere-writable> to make 16 kHz mono "
            "copies (your originals are left untouched), or --allow-any-rate to override."
        )
    if converted:
        print(f"  converted {converted} file(s) to 16 kHz mono under {convert_dir}")

    print()
    report: dict = {
        "audio_dir": str(audio_dir),
        "annotations": args.annotations,
        "format": args.format,
        "out_dir": str(out_dir),
        "audio_copied": False,
        "splits": {},
    }

    for split in ("train", "dev", "test"):
        recs = by_split.get(split)
        if not recs:
            continue
        stats = write_split(out_dir / split, recs)
        total_speech = total_overlap = 0.0
        for r in recs:
            _, s, o = speech_and_overlap_seconds(r.turns)
            total_speech += s
            total_overlap += o
        stats["speech_seconds"] = round(total_speech, 2)
        stats["overlap_seconds"] = round(total_overlap, 2)
        stats["recording_ids"] = sorted(r.recording_id for r in recs)
        report["splits"][split] = stats

        dur = stats["total_duration_s"]
        print(f"  {split:<6} {stats['num_recordings']:>4} recordings  {dur / 3600:6.2f} h  "
              f"{stats['num_turns']:>7} turns  {stats['num_speakers']:>4} speakers  "
              f"overlap {total_overlap / total_speech:5.1%} of speech"
              if total_speech else
              f"  {split:<6} {stats['num_recordings']:>4} recordings  {dur / 3600:6.2f} h  "
              f"(no reference turns)")

    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
        print(f"\n  report -> {args.report}")

    print("\nNext:")
    print(f"  python scripts/validate_dataset.py --data-dir {out_dir}")
    if args.format == "none":
        print(f"  python scripts/infer_wavlm_eend.py --wav-scp {out_dir}/"
              f"{args.single_split or 'test'}/wav.scp --out-dir outputs/wavlm_eend_rttm/mydata")
    else:
        print(f"  python scripts/train_wavlm_eend.py --config configs/wavlm_frozen_ami_mps.toml "
              f"--data-dir {out_dir}    # validate only")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
