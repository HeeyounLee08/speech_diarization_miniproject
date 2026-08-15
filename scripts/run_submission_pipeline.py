#!/usr/bin/env python3
"""One command from a raw recording to the submission CSV/ODS.

Chains the whole pipeline, each stage delegated to the script that owns it:

    [1/5] format check    -- probe the wav; write a 16 kHz mono copy only if
                             needed (prepare_custom_data.convert_audio), and
                             never inside the repo
    [2/5] diarization     -- scripts/infer_wavlm_eend.py (DiariZen -> RTTM)
    [3/5] embeddings      -- scripts/extract_segment_embeddings.py
    [4/5] artifact filter -- scripts/postprocess_submission.py filter-rttm
    [5/5] submission      -- scripts/postprocess_submission.py build
                             (global filtering -> chunking -> per-interval
                             selection -> CSV + ODS + report JSON)

    python scripts/run_submission_pipeline.py \
        --wav /PATH/TO/RECORDING.wav --out-dir outputs/submission_pipeline

Default thresholds are the values calibrated on this project's train
recordings (see reports/postprocess/): artifact rejection self_sim > 0.8,
chunking gap 4.0 s, per-interval floor max(1.0 s, 10%).

Stage 2 is by far the slowest (RTF ~5x on a 60-minute file with the default
segmentation step; see RUNBOOK.md section D for the speed knobs, which are
passed through here). With ``--skip-existing``, finished RTTM/embeddings are
reused, so an interrupted run resumes where it stopped.

The audio is confidential: it is read in place and the only copy ever written
is the 16 kHz conversion, which goes next to the original (or --convert-dir),
never into the repo.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = PROJECT_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

EXPECTED_SR = 16_000


def run_stage(name: str, cmd: list[str]) -> None:
    print(f"\n=== {name} ===")
    print("  $ " + " ".join(cmd))
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise SystemExit(f"stage failed ({name}): exit code {result.returncode}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--wav", required=True, type=Path,
                    help="the recording (read in place, never copied into the repo)")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="default: outputs/submission_pipeline/<recording_id>")
    ap.add_argument("--convert-dir", type=Path, default=None,
                    help="where a 16 kHz mono copy goes if conversion is needed "
                         "(default: <wav's folder>/converted_16k; must be outside the repo)")
    ap.add_argument("--skip-existing", action="store_true",
                    help="reuse an existing RTTM / embeddings npz instead of recomputing")

    grp = ap.add_argument_group("postprocessing (defaults = calibrated on train)")
    grp.add_argument("--self-tau", type=float, default=0.8,
                     help="artifact rejection: reject clusters with within-cluster "
                          "self-similarity above this (default 0.8)")
    grp.add_argument("--tau", type=float, default=None,
                     help="optional extra criterion: reject clusters with max "
                          "inter-centroid similarity below this (default: off)")
    grp.add_argument("--gap", type=float, default=4.0,
                     help="chunking: merge silence gaps <= this many seconds (default 4.0)")
    grp.add_argument("--min-abs", type=float, default=1.0)
    grp.add_argument("--min-frac", type=float, default=0.1)
    grp.add_argument("--floor", choices=["min", "max"], default="min",
                     help="combine the two per-interval floors leniently (min) "
                          "or strictly (max); default min")
    grp.add_argument("--min-dur", type=float, default=0.4,
                     help="embedding extraction: skip segments shorter than this")

    grp = ap.add_argument_group("diarization (passed through to infer_wavlm_eend.py)")
    grp.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    grp.add_argument("--seg-duration", type=int, default=None)
    grp.add_argument("--segmentation-step", type=float, default=None)
    grp.add_argument("--batch-size", type=int, default=None)
    grp.add_argument("--clustering-method", default=None,
                     choices=["VBxClustering", "AgglomerativeClustering"])
    grp.add_argument("--ahc-threshold", type=float, default=None)
    grp.add_argument("--min-cluster-size", type=int, default=None)
    grp.add_argument("--start", type=float, default=None, metavar="SECONDS",
                     help="diarize only a crop (timing runs); embeddings/postprocess "
                          "still read the same wav at the RTTM's absolute times")
    grp.add_argument("--duration", type=float, default=None, metavar="SECONDS")
    args = ap.parse_args()

    wav = args.wav.expanduser().resolve()
    if not wav.is_file():
        raise SystemExit(f"no such file: {wav}")
    rec_id = wav.stem
    out_dir = (args.out_dir or PROJECT_ROOT / "outputs" / "submission_pipeline" / rec_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # [1/5] format check / conversion ---------------------------------------
    print(f"=== [1/5] format check: {wav.name} ===")
    from prepare_custom_data import audio_info, convert_audio

    duration_s, sr, channels = audio_info(wav)
    print(f"  {duration_s:.1f} s, {sr} Hz, {channels} channel(s)")
    if sr != EXPECTED_SR or channels != 1:
        convert_dir = (args.convert_dir or wav.parent / "converted_16k").expanduser().resolve()
        if convert_dir.is_relative_to(PROJECT_ROOT):
            raise SystemExit(
                f"--convert-dir {convert_dir} is inside the repo; the audio is "
                f"confidential and must not be copied into the project tree"
            )
        wav = convert_audio(wav, convert_dir)
        print(f"  converted to 16 kHz mono: {wav}")
    else:
        print("  already 16 kHz mono, using as-is")

    # [2/5] diarization ------------------------------------------------------
    rttm_dir = out_dir / "rttm"
    rttm = rttm_dir / f"{rec_id}.rttm"
    if args.skip_existing and rttm.is_file():
        print(f"\n=== [2/5] diarization: exists, skipped ({rttm}) ===")
    else:
        cmd = [sys.executable, str(SCRIPTS / "infer_wavlm_eend.py"),
               "--wav-scp", str(wav), "--out-dir", str(rttm_dir),
               "--device", args.device]
        for flag, value in [("--seg-duration", args.seg_duration),
                            ("--segmentation-step", args.segmentation_step),
                            ("--batch-size", args.batch_size),
                            ("--clustering-method", args.clustering_method),
                            ("--ahc-threshold", args.ahc_threshold),
                            ("--min-cluster-size", args.min_cluster_size),
                            ("--start", args.start),
                            ("--duration", args.duration)]:
            if value is not None:
                cmd += [flag, str(value)]
        run_stage("[2/5] diarization (DiariZen)", cmd)
        if not rttm.is_file():
            raise SystemExit(f"diarization finished but {rttm} was not written")

    # [3/5] per-segment embeddings ------------------------------------------
    emb = out_dir / f"{rec_id}_segments.npz"
    if args.skip_existing and emb.is_file():
        print(f"\n=== [3/5] embeddings: exists, skipped ({emb}) ===")
    else:
        run_stage("[3/5] per-segment embeddings", [
            sys.executable, str(SCRIPTS / "extract_segment_embeddings.py"),
            "--wav", str(wav), "--rttm", str(rttm), "--out", str(emb),
            "--min-dur", str(args.min_dur),
        ])

    # [4/5] + [5/5] postprocessing ------------------------------------------
    criterion = ["--self-tau", str(args.self_tau)]
    if args.tau is not None:
        criterion += ["--tau", str(args.tau)]

    filtered = out_dir / f"{rec_id}_filtered.rttm"
    run_stage("[4/5] artifact-filtered RTTM", [
        sys.executable, str(SCRIPTS / "postprocess_submission.py"), "filter-rttm",
        "--rttm", str(rttm), "--emb", str(emb), *criterion, "--out", str(filtered),
    ])

    submission = out_dir / f"{rec_id}_submission.csv"
    report = out_dir / f"{rec_id}_report.json"
    run_stage("[5/5] submission (filter -> chunk -> select)", [
        sys.executable, str(SCRIPTS / "postprocess_submission.py"), "build",
        "--rttm", str(rttm), "--emb", str(emb), *criterion,
        "--gap", str(args.gap), "--min-abs", str(args.min_abs),
        "--min-frac", str(args.min_frac), "--floor", args.floor,
        "--out", str(submission), "--report", str(report),
    ])

    print(f"\n=== done in {time.perf_counter() - t0:.1f} s ===")
    for p in (rttm, emb, filtered, submission, submission.with_suffix(".ods"), report):
        print(f"  {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
