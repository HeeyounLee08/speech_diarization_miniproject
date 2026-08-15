#!/usr/bin/env python3
"""Run the WavLM -> EEND -> WeSpeaker -> clustering -> RTTM pipeline over a wav.scp.

    python scripts/infer_wavlm_eend.py \
        --wav-scp data/ami/test/wav.scp \
        --out-dir outputs/wavlm_eend_rttm/test \
        --device mps

Which model runs is chosen by ``--checkpoint-dir``:

* the pretrained ``BUT-FIT/diarizen-wavlm-base-s80-md`` hub (default) -- this is
  the inference-validation path used today, and its scores belong to BUT-FIT,
  not to us;
* later, a directory produced by our own training containing ``config.toml`` +
  ``pytorch_model.bin``, which is the same shape, so this script does not change
  when we eventually have our own model.

Device policy: WavLM + Conformer AND WeSpeaker both on MPS by default (WeSpeaker
on MPS measured 3.9x faster than CPU, byte-identical output); clustering is
numpy/scipy on CPU regardless.  Override with ``--device`` / ``--embedding-device``.

Inference only.  No gradients, no parameter updates.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
import warnings
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.device import describe  # noqa: E402
from src.inference.diarizen_runner import (  # noqa: E402
    DEFAULT_DIARIZEN_HUB,
    DEFAULT_EMBEDDING,
    build_pipeline,
)
from src.utils.kaldi_io import read_scp_or_audio  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


def _fmt_hms(seconds: float) -> str:
    seconds = int(max(seconds, 0))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:d}:{s:02d}"


def _write_slice(wav: str, dest: Path, start: float, duration: float | None) -> float:
    """Write ``[start, start+duration)`` of ``wav`` to ``dest``; return its length.

    The pipeline takes a path and loads it itself, so a window is cheapest to
    express as a temporary file rather than by patching the loader.  Samples are
    read as float32 and written as float WAV, which is bit-for-bit what
    ``torchaudio.load`` would have handed the model from the original PCM file --
    the slice changes the span, not the samples.
    """
    import soundfile as sf

    with sf.SoundFile(wav) as fh:
        sr = fh.samplerate
        fh.seek(int(start * sr))
        frames = int(duration * sr) if duration is not None else -1
        data = fh.read(frames, dtype="float32", always_2d=True)
    if not len(data):
        raise ValueError(f"--start {start} is at or past the end of {wav}")
    sf.write(dest.as_posix(), data, sr, subtype="FLOAT")
    return len(data) / sr


def _shift_rttm(rttm: Path, offset: float) -> None:
    """Move every turn in ``rttm`` forward by ``offset`` seconds (field 4 = onset).

    The pipeline only ever sees the slice, so it times turns from the slice's
    own zero.  Putting them back on the full recording's clock is what lets the
    output be scored against an unmodified reference RTTM.
    """
    lines = []
    for line in rttm.read_text().splitlines():
        fields = line.split()
        if len(fields) > 3 and fields[0] == "SPEAKER":
            fields[3] = f"{float(fields[3]) + offset:.3f}"
            line = " ".join(fields)
        lines.append(line)
    rttm.write_text("\n".join(lines) + "\n" if lines else "")


def _install_progress_hook(pipeline, interval: float) -> None:
    """Print intra-recording progress from inside the pipeline.

    ``DiariZenPipeline.__call__`` does not take a ``hook``, but the two slow
    stages it calls -- ``get_segmentations`` (WavLM+Conformer over sliding
    chunks) and ``get_embeddings`` (WeSpeaker over masked crops) -- inherit
    pyannote's ``hook=`` argument.  Bind wrappers on the instance that inject
    our hook, so a 45-minute recording reports batches instead of going silent
    for minutes.  Clustering is not chunked and stays a single line.

    Output is throttled to one line per ``interval`` seconds per stage (plus a
    final 100% line) so a long nohup log stays readable.
    """
    orig_segmentations = pipeline.get_segmentations
    orig_embeddings = pipeline.get_embeddings
    state: dict = {}

    def progress_hook(step_name, step_artifact, file=None, total=None, completed=None):
        if total is None or not total:
            return
        if completed is None:
            completed = total
        now = time.perf_counter()
        if step_name != state.get("step"):
            state.update(step=step_name, t0=now, last=0.0)
        done = completed >= total
        if not done and now - state["last"] < interval:
            return
        state["last"] = now
        frac = min(completed / total, 1.0)
        spent = now - state["t0"]
        eta = f"  eta {_fmt_hms(spent / frac - spent)}" if frac > 0 else ""
        print(f"      {step_name:<12} {min(completed, total)}/{total} "
              f"({frac * 100:5.1f}%)  {spent:6.1f} s{eta}")

    def get_segmentations(file, hook=None, soft=False):
        return orig_segmentations(file, hook=hook or progress_hook, soft=soft)

    def get_embeddings(file, binary_segmentations, exclude_overlap=False, hook=None):
        return orig_embeddings(
            file, binary_segmentations,
            exclude_overlap=exclude_overlap,
            hook=hook or progress_hook,
        )

    pipeline.get_segmentations = get_segmentations
    pipeline.get_embeddings = get_embeddings


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wav-scp", required=True,
                    help="a wav.scp, or an audio file / directory of audio to diarize directly")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--checkpoint-dir", default=str(DEFAULT_DIARIZEN_HUB),
                    help="directory with config.toml + pytorch_model.bin")
    ap.add_argument("--embedding", default=str(DEFAULT_EMBEDDING))
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    ap.add_argument("--embedding-device", default="auto", choices=["auto", "mps", "cpu"],
                    help="device for WeSpeaker (default auto=MPS; 3.9x faster than cpu, "
                         "byte-identical output)")
    ap.add_argument("--recordings", nargs="+", default=None,
                    help="only diarize these recording ids")
    ap.add_argument("--limit", type=int, default=None, help="stop after N recordings")
    ap.add_argument("--skip-existing", action="store_true", help="do not redo recordings whose RTTM exists")
    ap.add_argument("--progress-interval", type=float, default=15.0,
                    help="seconds between intra-recording progress lines (0 disables). "
                         "Stdout is line-buffered, so these appear immediately in a "
                         "redirected/nohup log.")
    ap.add_argument("--start", type=float, default=0.0, metavar="SECONDS",
                    help="diarize only from this offset into each recording (default 0)")
    ap.add_argument("--duration", type=float, default=None, metavar="SECONDS",
                    help="diarize only this many seconds from --start (default: to the end). "
                         "e.g. --duration 900 for the first 15 minutes.  RTTM times stay on "
                         "the original recording's clock, so they score against the full "
                         "reference (restrict the UEM to the same window).")

    # inference / clustering overrides (default: whatever the checkpoint's config.toml says)
    ap.add_argument("--seg-duration", type=int, default=None)
    ap.add_argument("--segmentation-step", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--clustering-method", default=None, choices=["VBxClustering", "AgglomerativeClustering"])
    ap.add_argument("--ahc-threshold", type=float, default=None)
    ap.add_argument("--min-cluster-size", type=int, default=None)
    ap.add_argument("--min-speakers", type=int, default=None)
    ap.add_argument("--max-speakers", type=int, default=None)
    args = ap.parse_args()

    # Redirected stdout (`nohup ... > run.log`) is block-buffered by default, so
    # progress would only reach the log in 8 KB bursts -- useless for watching a
    # run with `tail -f`.  Line buffering costs nothing at this output volume.
    sys.stdout.reconfigure(line_buffering=True)

    import toml

    hub = Path(args.checkpoint_dir)
    base_config = toml.load((hub / "config.toml").as_posix())

    # Build an override block only if the user actually asked for one; upstream
    # replaces both [inference.args] and [clustering.args] wholesale when
    # config_parse is passed, so start from the checkpoint's own values.
    inference_args = dict(base_config["inference"]["args"])
    clustering_args = dict(base_config["clustering"]["args"])
    overridden = False
    for key, value in [
        ("seg_duration", args.seg_duration),
        ("segmentation_step", args.segmentation_step),
        ("batch_size", args.batch_size),
    ]:
        if value is not None:
            inference_args[key] = value
            overridden = True
    for key, value in [
        ("method", args.clustering_method),
        ("ahc_threshold", args.ahc_threshold),
        ("min_cluster_size", args.min_cluster_size),
        ("min_speakers", args.min_speakers),
        ("max_speakers", args.max_speakers),
    ]:
        if value is not None:
            clustering_args[key] = value
            overridden = True

    config_parse = (
        {"inference": {"args": inference_args}, "clustering": {"args": clustering_args}}
        if overridden
        else None
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import soundfile as sf

    scp = read_scp_or_audio(args.wav_scp)
    recordings = list(scp)
    if args.recordings:
        recordings = [r for r in recordings if r in set(args.recordings)]
    if args.skip_existing:
        recordings = [r for r in recordings if not (out_dir / f"{r}.rttm").is_file()]
    if args.limit:
        recordings = recordings[: args.limit]

    # Header reads only, so this is cheap even for a few hundred recordings, and
    # knowing the total audio up front is what makes an ETA possible.  With a
    # window, the ETA has to count the window, not the whole file.
    durations = {}
    for rec in recordings:
        with sf.SoundFile(scp[rec]) as fh:
            full = len(fh) / fh.samplerate
        windowed = max(full - args.start, 0.0)
        durations[rec] = min(windowed, args.duration) if args.duration else windowed
    todo_audio_s = sum(durations.values())

    print("=" * 78)
    print("WAVLM -> EEND -> WESPEAKER -> CLUSTERING -> RTTM")
    print("=" * 78)
    print(describe())
    print(f"  checkpoint : {hub}")
    print(f"  wav.scp    : {args.wav_scp}  ({len(scp)} recordings)")
    print(f"  to process : {len(recordings)}  ({todo_audio_s / 3600:.2f} h audio)")
    print(f"  out dir    : {out_dir}")
    if args.start or args.duration:
        end = "end" if args.duration is None else f"{args.start + args.duration:.0f} s"
        print(f"  window     : {args.start:.0f} s -> {end}  (RTTM on the original clock)")
    print(f"  inference  : {inference_args}")
    print(f"  clustering : {clustering_args}")

    if not recordings:
        print("\nnothing to do")
        return 0

    handles = build_pipeline(
        diarizen_hub=hub,
        embedding_model=Path(args.embedding),
        device=args.device,
        embedding_device=args.embedding_device,
        rttm_out_dir=out_dir,
        config_parse=config_parse,
        verbose=True,
    )

    if args.progress_interval > 0:
        _install_progress_hook(handles.pipeline, args.progress_interval)

    windowed = bool(args.start or args.duration)
    tmp_dir = Path(tempfile.mkdtemp(prefix="wavlm_eend_slice_")) if windowed else None

    log: list[dict] = []
    done_audio_s = 0.0
    t_start = time.perf_counter()
    for i, rec in enumerate(recordings, 1):
        wav = scp[rec]
        duration = durations[rec]
        if windowed:
            slice_wav = tmp_dir / f"{rec}.wav"
            duration = _write_slice(wav, slice_wav, args.start, args.duration)
            durations[rec] = duration
            wav = slice_wav.as_posix()
        print(f"\n[{i}/{len(recordings)}] {rec}  ({duration:.1f} s)")
        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                result = handles.pipeline(wav, sess_name=rec)
        finally:
            if windowed:
                slice_wav.unlink(missing_ok=True)
        elapsed = time.perf_counter() - t0
        if args.start:
            _shift_rttm(out_dir / f"{rec}.rttm", args.start)
        speakers = sorted(result.labels())
        n_turns = len(list(result.itertracks()))
        # ETA from the RTF observed so far, scaled by the audio still queued --
        # more stable than a per-recording rate when durations vary a lot.
        done_audio_s += duration
        overall_rtf = (time.perf_counter() - t_start) / done_audio_s
        eta = overall_rtf * (todo_audio_s - done_audio_s)
        print(f"    {elapsed:.1f} s (RTF {elapsed / duration:.2f}x)  "
              f"speakers={len(speakers)}  turns={n_turns}  -> {out_dir / (rec + '.rttm')}")
        print(f"    progress {i}/{len(recordings)} "
              f"({done_audio_s / todo_audio_s * 100:.1f}% audio)  "
              f"elapsed {_fmt_hms(time.perf_counter() - t_start)}  eta {_fmt_hms(eta)}")
        log.append({
            "recording_id": rec,
            "duration_s": round(duration, 2),
            "inference_s": round(elapsed, 2),
            "rtf": round(elapsed / duration, 3),
            "num_speakers": len(speakers),
            "num_turns": n_turns,
        })

    if tmp_dir is not None:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    total = time.perf_counter() - t_start
    audio_s = sum(e["duration_s"] for e in log)
    summary = {
        "checkpoint_dir": str(hub),
        "wav_scp": args.wav_scp,
        "out_dir": str(out_dir),
        "window_start_s": args.start,
        "window_duration_s": args.duration,
        "segmentation_device": str(handles.segmentation_device),
        "embedding_device": str(handles.embedding_device),
        "inference_args": inference_args,
        "clustering_args": clustering_args,
        "num_recordings": len(log),
        "total_audio_s": round(audio_s, 1),
        "total_wall_s": round(total, 1),
        "overall_rtf": round(total / audio_s, 3) if audio_s else None,
        "recordings": log,
        "backward_pass_run": False,
        "optimizer_step_run": False,
    }
    manifest = out_dir / "inference_summary.json"
    manifest.write_text(json.dumps(summary, indent=2) + "\n")

    print(f"\n  {len(log)} recordings, {audio_s / 3600:.2f} h audio in {total / 60:.1f} min "
          f"(RTF {summary['overall_rtf']}x)")
    print(f"  summary -> {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
