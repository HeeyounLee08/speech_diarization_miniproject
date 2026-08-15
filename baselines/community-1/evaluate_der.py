"""Score speaker-diarization output against ground truth using DER.

DER (Diarization Error Rate) is the standard metric for "who spoke when"
systems. It is the fraction of total speech time that the system got wrong,
decomposed into three additive components:

    * missed detection  -- reference says someone is speaking, system says no
    * false alarm       -- system claims speech where the reference has none
    * speaker confusion -- speech detected, but attributed to the wrong speaker

Because system labels (SPEAKER_00, ...) and reference labels (Speaker 1, ...)
are arbitrary names, scoring first finds the optimal one-to-one mapping
between them (Hungarian algorithm) and then counts errors -- this is handled
internally by ``pyannote.metrics``.

Conventions worth knowing:
    * collar       -- a forgiveness window around each reference boundary that
                      is excluded from scoring, absorbing small annotation
                      imprecision. 0.25 s is a common choice; 0.0 (default
                      here) is the strict convention used by e.g. DIHARD.
    * skip-overlap -- optionally exclude overlapped-speech regions, an older
                      lenient convention. Modern reporting keeps overlap in.

Expected directory layout:
    Reference and hypothesis RTTMs are matched by file stem:
    ``ref/meeting01.rttm``  <->  ``hyp/meeting01.rttm``

Usage examples:
    # strict scoring (collar 0, overlap included)
    python evaluate_der.py --ref labels_rttm/ --hyp rttm_out/

    # lenient scoring, as sometimes reported in older papers
    python evaluate_der.py --ref labels_rttm/ --hyp rttm_out/ \
        --collar 0.25 --skip-overlap

Output:
    One row per recording with DER and its three components (all in % of
    total reference speech time), followed by the aggregate DER over all
    recordings pooled together.
"""

import argparse
from pathlib import Path

from pyannote.database.util import load_rttm
from pyannote.metrics.diarization import DiarizationErrorRate


def load_single(path: Path):
    """Load an RTTM file that is assumed to describe exactly one recording.

    RTTM files can in principle interleave several recordings (URIs); this
    project's convention is one recording per file, so only the first URI's
    annotation is returned.

    Args:
        path: Path to the ``.rttm`` file.

    Returns:
        ``pyannote.core.Annotation`` with the recording's speaker turns.

    Raises:
        ValueError: If the file contains no annotation at all.
    """
    annotations = load_rttm(str(path))
    if not annotations:
        raise ValueError(f"empty RTTM: {path}")
    return next(iter(annotations.values()))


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
        "--ref",
        type=Path,
        required=True,
        help="Directory containing ground-truth RTTMs (one per recording).",
    )
    ap.add_argument(
        "--hyp",
        type=Path,
        required=True,
        help="Directory containing system-output RTTMs, matched to --ref "
             "files by identical file stem.",
    )
    ap.add_argument(
        "--collar",
        type=float,
        default=0.0,
        help="Forgiveness collar in seconds applied on EACH side of every "
             "reference boundary (0.25 is common; 0.0 = strict).",
    )
    ap.add_argument(
        "--skip-overlap",
        action="store_true",
        help="Exclude overlapped-speech regions from scoring (lenient, "
             "older convention). Off by default.",
    )
    return ap


def main() -> None:
    """Score every matched (reference, hypothesis) pair and print a table."""
    args = build_arg_parser().parse_args()

    # pyannote's ``collar`` parameter is the TOTAL excluded width around each
    # boundary, i.e. both sides combined -- hence the factor of two, so that
    # our --collar flag matches the per-side convention used in the
    # literature (e.g. "0.25 s collar").
    metric = DiarizationErrorRate(
        collar=2 * args.collar,
        skip_overlap=args.skip_overlap,
    )

    ref_files = sorted(args.ref.glob("*.rttm"))
    if not ref_files:
        raise SystemExit(f"no RTTMs found in {args.ref}")

    print(f"{'file':30s} {'DER%':>7s} {'miss%':>7s} {'fa%':>7s} {'conf%':>7s}")
    for ref_path in ref_files:
        hyp_path = args.hyp / ref_path.name
        if not hyp_path.exists():
            print(f"{ref_path.stem:30s} [missing hypothesis, skipped]")
            continue

        reference = load_single(ref_path)
        hypothesis = load_single(hyp_path)

        # ``detailed=True`` returns the raw error durations (in seconds),
        # which we normalize by total reference speech time to report
        # percentages that sum (approximately) to the DER.
        detail = metric(reference, hypothesis, detailed=True)
        total = detail["total"] or 1.0  # guard against zero-speech references
        der = 100 * detail["diarization error rate"]
        miss = 100 * detail["missed detection"] / total
        fa = 100 * detail["false alarm"] / total
        conf = 100 * detail["confusion"] / total
        print(f"{ref_path.stem:30s} {der:7.2f} {miss:7.2f} {fa:7.2f} {conf:7.2f}")

    # Accumulated over all files: pyannote metrics aggregate internally, and
    # ``abs(metric)`` yields the pooled (duration-weighted) overall DER.
    print("-" * 62)
    print(f"{'OVERALL':30s} {100 * abs(metric):7.2f}")


if __name__ == "__main__":
    main()
