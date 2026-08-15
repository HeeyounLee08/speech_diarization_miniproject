"""Speaker diarization runner based on pyannote ``speaker-diarization-community-1``.

This script answers "who spoke when" for one or more audio recordings. Each
recording is processed independently: the pipeline detects speech regions,
segments them by speaker (including overlapping speech), and assigns anonymous
per-recording labels (SPEAKER_00, SPEAKER_01, ...). Results are written in the
standard RTTM format, one file per input recording.

Pipeline internals (for reference):
    1. Local segmentation  -- a neural model slides a 10 s window over the
       audio and predicts frame-level speaker activity (powerset classes,
       overlap-aware). This stage also acts as voice activity detection.
    2. Speaker embedding   -- for every (window, local speaker) pair, a
       speaker-embedding network summarizes "whose voice this is" as a vector.
    3. Clustering          -- embeddings are clustered across windows to link
       local labels into global, recording-level speaker identities.
    4. Aggregation         -- overlapping window predictions are merged into a
       continuous timeline and cleaned up.

Offline guarantee:
    This script is hard-wired for confidential audio: the pipeline is loaded
    from a *local directory* of already-downloaded weights, never from a
    Hugging Face repository ID. No token, no authentication, and no network
    access are involved at any point. Offline/no-telemetry environment
    variables are forced before torch/pyannote/huggingface_hub are imported
    (several of them are read at import time, so ordering is load-bearing),
    and a startup check re-verifies them before any audio is opened.

Prerequisites:
    * ``pip install "pyannote.audio>=4.0" torch torchaudio``
    * The community-1 weights present on disk. Point ``MODEL_DIR`` (or the
      ``PYANNOTE_MODEL_DIR`` environment variable) at the directory holding
      ``config.yaml`` plus the ``segmentation/``, ``embedding/`` and
      ``plda/`` subdirectories. If that directory is missing the script
      exits immediately -- it will never try to download a replacement.

Usage examples:
    # basic: diarize two files, write RTTMs to ./rttm_out
    python run_diarization.py audio1.wav audio2.wav --out-dir rttm_out

    # if the number of speakers is known exactly
    python run_diarization.py audio.wav --num-speakers 3

    # if only a plausible range is known
    python run_diarization.py audio.wav --min-speakers 2 --max-speakers 5

Output format (RTTM):
    Each line describes one speech turn:
    ``SPEAKER <uri> 1 <start> <duration> <NA> <NA> <label> <NA> <NA>``
    Times are in seconds. RTTM is the standard interchange format understood
    by all common diarization scoring tools (pyannote.metrics, dscore, ...).
"""

import argparse
import os
from pathlib import Path

#: Environment variables that switch every downstream library into
#: fully-local, no-telemetry operation. These are *forced* (not
#: ``setdefault``) so an inherited environment cannot re-enable a network
#: call, and they are applied before torch/pyannote/huggingface_hub are
#: imported because those libraries snapshot the values at import time --
#: setting them later would be a no-op.
#:
#:   HF_HUB_OFFLINE           huggingface_hub never opens a socket; any
#:                            cache miss becomes an error instead of a fetch.
#:   HF_HUB_DISABLE_TELEMETRY suppresses hub usage pings.
#:   PYANNOTE_METRICS_ENABLED disables pyannote's own telemetry exporter.
#:   DO_NOT_TRACK             the vendor-neutral opt-out honoured by both.
OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "PYANNOTE_METRICS_ENABLED": "0",
    "DO_NOT_TRACK": "1",
}
for _name, _value in OFFLINE_ENV.items():
    os.environ[_name] = _value

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
from pyannote.audio import Pipeline
from pyannote.audio.core.io import Audio
from pyannote.core import Annotation, Segment


def _default_model_dir() -> Path:
    """Locate the already-downloaded community-1 weights on this machine.

    Reads the Hugging Face cache purely as a directory layout -- ``refs/main``
    is a plain text file naming the current snapshot -- so this touches the
    filesystem only and never contacts the hub. Returning a non-existent path
    is fine: :func:`resolve_model_dir` turns that into a clear error.
    """
    root = Path(
        os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")
    ).expanduser() / "hub" / "models--pyannote--speaker-diarization-community-1"

    ref = root / "refs" / "main"
    if ref.is_file():
        snapshot = root / "snapshots" / ref.read_text().strip()
        if snapshot.is_dir():
            return snapshot

    # Fall back to the sole snapshot if refs/main is absent or stale.
    snapshots = sorted((root / "snapshots").glob("*"))
    if len(snapshots) == 1:
        return snapshots[0]

    return root


#: Local directory holding the open-weights community-1 pipeline: a
#: ``config.yaml`` next to the ``segmentation/``, ``embedding/`` and
#: ``plda/`` subdirectories it references via ``$model/...``. Override with
#: the ``PYANNOTE_MODEL_DIR`` environment variable, or edit this line.
#:
#: This must stay a *path*, never a repo ID like
#: ``"pyannote/speaker-diarization-community-1"``: a repo ID would send
#: pyannote down its hub code path. And never point it at the ``-cloud``
#: variant or ``precision-2`` when working with confidential audio -- those
#: upload the audio to a remote API.
MODEL_DIR = Path(
    os.environ.get("PYANNOTE_MODEL_DIR") or _default_model_dir()
).expanduser()


def assert_offline() -> None:
    """Verify the offline/telemetry lockdown, then report it on stdout.

    Guards against the environment block above being edited out of order or
    a library resetting a value during import. Runs before any audio file is
    opened so a misconfiguration is caught while nothing confidential has
    been read yet.

    Raises:
        SystemExit: If any variable does not hold its enforced value.
    """
    wrong = {
        name: os.environ.get(name)
        for name, value in OFFLINE_ENV.items()
        if os.environ.get(name) != value
    }
    if wrong:
        expected = ", ".join(f"{n}={OFFLINE_ENV[n]}" for n in wrong)
        raise SystemExit(
            f"[fatal] offline environment not in force (got {wrong}); "
            f"expected {expected}"
        )

    print("[info] local offline mode: "
          + ", ".join(f"{n}={v}" for n, v in OFFLINE_ENV.items()))
    print(f"[info] model dir: {MODEL_DIR}")
    print("[info] no Hugging Face access, no token, no network I/O")


def resolve_model_dir() -> Path:
    """Return :data:`MODEL_DIR`, failing loudly if it is unusable.

    There is deliberately no fallback: if the local weights are missing the
    script stops rather than reaching for the network.

    Raises:
        SystemExit: If the directory or its ``config.yaml`` is absent.
    """
    if not MODEL_DIR.is_dir():
        raise SystemExit(
            f"[fatal] MODEL_DIR does not exist: {MODEL_DIR}\n"
            "        Download the community-1 weights on a machine that is "
            "allowed network access, copy the directory here, then set "
            "PYANNOTE_MODEL_DIR (or edit MODEL_DIR in this script).\n"
            "        This script will not download anything."
        )

    config = MODEL_DIR / "config.yaml"
    if not config.is_file():
        raise SystemExit(
            f"[fatal] no config.yaml in MODEL_DIR: {MODEL_DIR}\n"
            "        Expected the pipeline directory containing config.yaml "
            "alongside segmentation/, embedding/ and plda/."
        )

    return MODEL_DIR


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the command-line interface.

    Returns:
        Configured ``argparse.ArgumentParser`` for this script.
    """
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "audio",
        nargs="*",          # optional so --show-params can run on its own
        type=Path,
        help="One or more audio files (wav/flac/mp3/...). Stereo or non-16kHz "
             "inputs are downmixed/resampled automatically by the pipeline.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("rttm_out"),
        help="Directory where one <stem>.rttm per input file is written "
             "(created if missing). Default: ./rttm_out",
    )
    ap.add_argument(
        "--start",
        type=float,
        default=0.0,
        help="Skip the first SECONDS of each input. RTTM times stay on the "
             "original recording's clock, so results line up with a reference "
             "annotated over the full file. Default: 0 (from the beginning).",
    )
    ap.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Process only SECONDS of audio starting at --start, e.g. "
             "--duration 900 for a 15-minute excerpt. Only that span is "
             "decoded into memory -- no excerpt file is written, so "
             "confidential audio is never copied to disk. Default: run to "
             "the end of the file.",
    )
    ap.add_argument(
        "--num-speakers",
        type=int,
        default=None,
        help="Exact number of speakers, if known. Constrains the clustering "
             "stage and typically reduces speaker-confusion errors. "
             "Overrides --min/--max-speakers.",
    )
    ap.add_argument(
        "--min-speakers",
        type=int,
        default=None,
        help="Lower bound on the number of speakers (used when the exact "
             "count is unknown).",
    )
    ap.add_argument(
        "--max-speakers",
        type=int,
        default=None,
        help="Upper bound on the number of speakers (used when the exact "
             "count is unknown).",
    )
    ap.add_argument(
        "--device",
        default="auto",
        choices=["auto", "mps", "cpu"],
        help="Compute device. 'auto' tries MPS first, then CPU. Default: auto.",
    )
    ap.add_argument(
        "--show-params",
        action="store_true",
        help="Print the pipeline's tunable hyperparameters (current values "
             "and their search bounds) and exit without diarizing anything.",
    )
    ap.add_argument(
        "--set",
        action="append",
        metavar="GROUP.NAME=VALUE",
        default=[],
        help="Override one hyperparameter, e.g. "
             "--set clustering.threshold=0.7. Repeatable. Names and bounds "
             "come from --show-params; values outside the bounds are "
             "rejected rather than silently clipped.",
    )
    ap.add_argument(
        "--exclusive-out-dir",
        type=Path,
        default=None,
        help="If set, also write the pipeline's *exclusive* speaker "
             "diarization (overlap removed, at most one speaker at any "
             "instant) as a second RTTM per input, using the same file names. "
             "Comes from the same forward pass, so it costs no extra "
             "inference. Useful when the reference is annotated one-speaker-"
             "at-a-time, where predicted overlap is scored as false alarm.",
    )
    return ap


def show_params(pipeline) -> None:
    """Print tunable hyperparameters with their current values and bounds.

    ``parameters(instantiated=True)`` gives the values actually in force;
    ``parameters(instantiated=False)`` gives the ``Uniform``/``Integer``
    search-space objects the pipeline was tuned over, whose ``low``/``high``
    define the range a re-tuning run is expected to stay inside.
    """
    current = pipeline.parameters(instantiated=True)
    try:
        space = pipeline.parameters(instantiated=False)
    except Exception:  # pipelines that expose no search space
        space = {}

    print(f"{'parameter':34s} {'current':>9s} {'low':>8s} {'high':>8s}")
    for group, params in current.items():
        for name, value in params.items():
            bounds = space.get(group, {}).get(name)
            low = getattr(bounds, "low", None)
            high = getattr(bounds, "high", None)
            print(f"{group + '.' + name:34s} {value:>9} "
                  f"{low if low is not None else '-':>8} "
                  f"{high if high is not None else '-':>8}")


def apply_overrides(pipeline, overrides: list[str]) -> None:
    """Apply ``group.name=value`` overrides via ``instantiate``.

    Args:
        pipeline: The loaded pipeline.
        overrides: Strings like ``clustering.threshold=0.7``.

    Raises:
        SystemExit: On malformed syntax, unknown parameter, or a value
            outside the parameter's declared search bounds.
    """
    if not overrides:
        return

    params = pipeline.parameters(instantiated=True)
    try:
        space = pipeline.parameters(instantiated=False)
    except Exception:
        space = {}

    for item in overrides:
        if "=" not in item or "." not in item.split("=", 1)[0]:
            raise SystemExit(f"--set expects GROUP.NAME=VALUE, got: {item}")
        key, raw = item.split("=", 1)
        group, name = key.split(".", 1)
        if group not in params or name not in params[group]:
            known = sorted(f"{g}.{n}" for g, d in params.items() for n in d)
            raise SystemExit(
                f"unknown parameter {key!r}; known: {', '.join(known)}"
            )
        value = type(params[group][name])(raw)

        bounds = space.get(group, {}).get(name)
        low, high = getattr(bounds, "low", None), getattr(bounds, "high", None)
        if low is not None and not (low <= value <= high):
            raise SystemExit(
                f"{key}={value} is outside its tuned range [{low}, {high}]"
            )

        params[group][name] = value
        print(f"[info] {key} = {value}")

    pipeline.instantiate(params)


def load_excerpt(pipeline, audio: Path, start: float, duration: float | None):
    """Decode ``[start, start+duration)`` of ``audio`` into memory.

    Only the requested span is decoded -- the excerpt never touches the disk,
    which keeps confidential recordings from being copied out of their
    read-only directory just to score a shorter segment.

    Cropping goes through the pipeline's own ``Audio`` reader so the excerpt
    is downmixed and resampled exactly as a whole-file run would be; feeding
    it back as a ``{"waveform": ...}`` mapping is a documented pyannote input
    form. ``uri`` is set from the file stem so the RTTM carries the recording
    name rather than the placeholder ``"waveform"``.

    Args:
        pipeline: The loaded pipeline, used for its audio reader settings.
        audio: Path to the recording.
        start: Offset in seconds.
        duration: Length in seconds, or ``None`` to read to end of file.

    Returns:
        Tuple of the pipeline input mapping and the excerpt's end time.

    Raises:
        SystemExit: If the requested span lies outside the recording.
    """
    reader = getattr(pipeline, "_audio", None)
    if reader is None:  # pragma: no cover -- private attr moved
        reader = Audio(mono="downmix")

    total = reader.get_duration(str(audio))
    if start >= total:
        raise SystemExit(
            f"--start {start}s is at or past the end of {audio.name} "
            f"({total:.1f}s long)"
        )

    # Clamp rather than zero-pad: a --duration overshooting the file should
    # quietly stop at the end, not diarize manufactured silence.
    end = total if duration is None else min(start + duration, total)

    waveform, sample_rate = reader.crop(str(audio), Segment(start, end))
    return (
        {"waveform": waveform, "sample_rate": sample_rate, "uri": audio.stem},
        end,
    )


def shift(annotation: Annotation, offset: float) -> Annotation:
    """Move every segment later by ``offset`` seconds.

    A cropped waveform starts the pipeline's clock at zero, so without this
    an excerpt taken from 10:00 would be reported as starting at 00:00.
    Rebuilding the annotation is the way to do it -- ``Annotation`` exposes
    no in-place shift -- and preserves track names and labels.
    """
    if not offset:
        return annotation

    shifted = Annotation(uri=annotation.uri, modality=annotation.modality)
    for segment, track, label in annotation.itertracks(yield_label=True):
        moved = Segment(segment.start + offset, segment.end + offset)
        shifted[moved, track] = label
    return shifted


def main() -> None:
    """Load the pipeline once, then diarize every input file sequentially."""
    args = build_arg_parser().parse_args()

    if not args.audio and not args.show_params:
        raise SystemExit("no audio files given (or use --show-params)")

    # --- 1. Confirm the lockdown holds, then load the pipeline from disk.
    # Both checks run before any audio file is touched.
    assert_offline()
    model_dir = resolve_model_dir()

    pipeline = Pipeline.from_pretrained(str(model_dir))
    if pipeline is None:
        raise SystemExit(
            f"[fatal] pyannote returned no pipeline for {model_dir}; "
            "the local checkpoint looks incomplete or corrupt"
        )

    if args.show_params:
        show_params(pipeline)
        return

    apply_overrides(pipeline, args.set)

    if args.device == "auto":
        if torch.backends.mps.is_available():
            try:
                # MPS requires macOS 14.0+; probe with a small tensor
                torch.zeros(1, device="mps")
                device = "mps"
            except RuntimeError:
                device = "cpu"
        else:
            device = "cpu"
    else:
        device = args.device
    pipeline.to(torch.device(device))
    print(f"[info] pipeline loaded on {device}")

    # --- 2. Speaker-count constraints.
    # Pass only what the user actually specified: an exact count takes
    # precedence over a min/max range.
    kwargs = {}
    if args.num_speakers is not None:
        kwargs["num_speakers"] = args.num_speakers
    else:
        if args.min_speakers is not None:
            kwargs["min_speakers"] = args.min_speakers
        if args.max_speakers is not None:
            kwargs["max_speakers"] = args.max_speakers

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.exclusive_out_dir is not None:
        args.exclusive_out_dir.mkdir(parents=True, exist_ok=True)

    # --- 3. Process each recording independently.
    excerpting = args.start > 0 or args.duration is not None

    for audio in args.audio:
        if excerpting:
            source, end = load_excerpt(pipeline, audio, args.start, args.duration)
            print(f"[info] processing {audio} "
                  f"[{args.start:.1f}s - {end:.1f}s] ...")
        else:
            source = str(audio)
            print(f"[info] processing {audio} ...")

        output = pipeline(source, **kwargs)

        # pyannote.audio 4.x wraps results in an object whose
        # ``.speaker_diarization`` attribute holds the Annotation timeline;
        # 3.x returned the Annotation directly. Support both.
        annotation = shift(getattr(output, "speaker_diarization", output),
                           args.start)

        # Write the machine-readable result ...
        rttm_path = args.out_dir / f"{audio.stem}.rttm"
        with open(rttm_path, "w") as f:
            annotation.write_rttm(f)

        if args.exclusive_out_dir is not None:
            exclusive = getattr(output, "exclusive_speaker_diarization", None)
            if exclusive is None:
                raise SystemExit(
                    "--exclusive-out-dir was requested but this pipeline "
                    "returned no 'exclusive_speaker_diarization' "
                    "(needs community-1 on pyannote.audio 4.x)"
                )
            with open(args.exclusive_out_dir / f"{audio.stem}.rttm", "w") as f:
                shift(exclusive, args.start).write_rttm(f)

        # ... and a human-readable summary on stdout.
        n_spk = len(annotation.labels())
        print(f"[done] {audio.name}: {n_spk} speakers -> {rttm_path}")
        for turn, _, speaker in annotation.itertracks(yield_label=True):
            print(f"    {turn.start:8.2f}s - {turn.end:8.2f}s  {speaker}")


if __name__ == "__main__":
    main()
