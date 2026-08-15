"""RTTM scoring: DER and its components, per recording and overall.

Two independent engines, on purpose:

``pyannote.metrics``  -- primary.  Gives the DER *decomposition* (miss, false
    alarm, speaker confusion) natively, honours a UEM, a collar and
    overlap inclusion/exclusion, and is the same library the Community-1
    pipeline is scored with, so A-vs-B comparisons use identical arithmetic.

``dscore`` (``external/DiariZen/dscore``) -- cross-check.  This is the scorer
    the upstream DiariZen recipe reports with, so agreeing with it is evidence
    the numbers are comparable to the published DiariZen results.

Scoring convention for this project (see README):
    collar = 0.0 s, overlap INCLUDED.
That is the strict setting; it is what DiariZen's own AMI table uses
("DER is evaluated without applying a collar") and it refuses to hide the
overlap errors that are the whole point of an EEND system.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

from pyannote.core import Annotation, Segment, Timeline

from src.utils.kaldi_io import read_rttm, read_uem

DSCORE_DIR = Path(__file__).resolve().parents[2] / "external" / "DiariZen" / "dscore"


@dataclass
class Score:
    """DER and its components for one recording (or the pooled total).

    All rates are fractions of ``total`` (reference speech time inside the UEM),
    expressed in percent -- the usual diarization convention where the parts sum
    to the DER.
    """

    recording_id: str
    der: float
    miss: float
    false_alarm: float
    confusion: float
    total_s: float
    miss_s: float
    false_alarm_s: float
    confusion_s: float
    correct_s: float
    num_reference_speakers: int
    num_hypothesis_speakers: int
    duration_s: float
    jer: Optional[float] = None

    def as_dict(self) -> dict:
        return asdict(self)


def rttm_to_annotations(path: str | Path) -> Dict[str, Annotation]:
    """Load an RTTM (possibly multi-recording) into per-recording Annotations."""
    annotations: Dict[str, Annotation] = {}
    # A monotonic per-recording counter, not len(annotation): Annotation.__len__
    # counts *segments*, so two rows sharing a segment would collide on the key
    # and the second would silently overwrite the first.
    counters: Dict[str, int] = {}
    for turn in read_rttm(path):
        rec = turn.recording_id
        ann = annotations.setdefault(rec, Annotation(uri=rec))
        n = counters.get(rec, 0)
        counters[rec] = n + 1
        ann[Segment(turn.start, turn.end), f"{turn.speaker}_{n}"] = turn.speaker
    return annotations


def load_hypotheses(path: str | Path) -> Dict[str, Annotation]:
    """Load hypotheses from either one multi-recording RTTM or a directory of them."""
    path = Path(path)
    if path.is_dir():
        merged: Dict[str, Annotation] = {}
        for rttm in sorted(path.glob("*.rttm")):
            for rec, ann in rttm_to_annotations(rttm).items():
                if rec in merged:
                    raise ValueError(f"recording {rec!r} appears in more than one RTTM under {path}")
                merged[rec] = ann
        return merged
    return rttm_to_annotations(path)


def uem_timelines(path: Optional[str | Path]) -> Optional[Dict[str, Timeline]]:
    if path is None:
        return None
    spans = read_uem(path)
    return {
        rec: Timeline([Segment(start, end)], uri=rec) for rec, (start, end) in spans.items()
    }


def score(
    reference: Dict[str, Annotation],
    hypothesis: Dict[str, Annotation],
    uem: Optional[Dict[str, Timeline]] = None,
    collar: float = 0.0,
    skip_overlap: bool = False,
    compute_jer: bool = False,
    recordings: Optional[List[str]] = None,
) -> tuple[List[Score], Score]:
    """Score hypothesis against reference.

    Returns ``(per_recording_scores, overall_score)``.  The overall score pools
    the raw seconds across recordings (the standard corpus-level DER), which is
    NOT the mean of the per-recording DERs.

    A recording present in the reference but missing from the hypothesis is
    scored against an empty hypothesis -- i.e. 100% miss -- rather than skipped,
    because silently dropping it would flatter the system.
    """
    from pyannote.metrics.diarization import DiarizationErrorRate, JaccardErrorRate

    metric = DiarizationErrorRate(collar=collar, skip_overlap=skip_overlap)
    jer_metric = JaccardErrorRate(collar=collar, skip_overlap=skip_overlap) if compute_jer else None

    if recordings is None:
        recordings = sorted(reference)

    results: List[Score] = []
    pooled = {"total": 0.0, "missed detection": 0.0, "false alarm": 0.0, "confusion": 0.0, "correct": 0.0}
    pooled_duration = 0.0

    for rec in recordings:
        ref = reference[rec]
        hyp = hypothesis.get(rec, Annotation(uri=rec))
        kwargs = {"detailed": True}
        if uem is not None and rec in uem:
            kwargs["uem"] = uem[rec]

        components = metric(ref, hyp, **kwargs)
        total = components["total"]
        miss_s = components["missed detection"]
        fa_s = components["false alarm"]
        conf_s = components["confusion"]
        correct_s = components.get("correct", 0.0)

        jer = None
        if jer_metric is not None:
            jkwargs = {}
            if uem is not None and rec in uem:
                jkwargs["uem"] = uem[rec]
            jer = 100.0 * float(jer_metric(ref, hyp, **jkwargs))

        if uem is not None and rec in uem:
            duration = sum(s.duration for s in uem[rec])
        else:
            duration = max([s.end for s in ref.itersegments()] or [0.0])

        def pct(x: float) -> float:
            return 100.0 * x / total if total > 0 else 0.0

        results.append(
            Score(
                recording_id=rec,
                der=pct(miss_s + fa_s + conf_s),
                miss=pct(miss_s),
                false_alarm=pct(fa_s),
                confusion=pct(conf_s),
                total_s=total,
                miss_s=miss_s,
                false_alarm_s=fa_s,
                confusion_s=conf_s,
                correct_s=correct_s,
                num_reference_speakers=len(ref.labels()),
                num_hypothesis_speakers=len(hyp.labels()),
                duration_s=duration,
                jer=jer,
            )
        )

        pooled["total"] += total
        pooled["missed detection"] += miss_s
        pooled["false alarm"] += fa_s
        pooled["confusion"] += conf_s
        pooled["correct"] += correct_s
        pooled_duration += duration

    t = pooled["total"]

    def ppct(x: float) -> float:
        return 100.0 * x / t if t > 0 else 0.0

    overall = Score(
        recording_id="OVERALL",
        der=ppct(pooled["missed detection"] + pooled["false alarm"] + pooled["confusion"]),
        miss=ppct(pooled["missed detection"]),
        false_alarm=ppct(pooled["false alarm"]),
        confusion=ppct(pooled["confusion"]),
        total_s=t,
        miss_s=pooled["missed detection"],
        false_alarm_s=pooled["false alarm"],
        confusion_s=pooled["confusion"],
        correct_s=pooled["correct"],
        num_reference_speakers=sum(r.num_reference_speakers for r in results),
        num_hypothesis_speakers=sum(r.num_hypothesis_speakers for r in results),
        duration_s=pooled_duration,
        jer=(sum(r.jer for r in results) / len(results)) if compute_jer and results else None,
    )
    return results, overall


def run_dscore(
    ref_rttm: str | Path,
    sys_rttms: List[str | Path],
    uem: Optional[str | Path] = None,
    collar: float = 0.0,
    ignore_overlaps: bool = False,
    dscore_dir: Path = DSCORE_DIR,
) -> str:
    """Run the upstream dscore scorer and return its stdout table."""
    cmd = [sys.executable, str(dscore_dir / "score.py"), "-r", str(ref_rttm), "-s"]
    cmd += [str(p) for p in sys_rttms]
    cmd += ["--collar", str(collar)]
    if uem is not None:
        cmd += ["-u", str(uem)]
    if ignore_overlaps:
        cmd += ["--ignore_overlaps"]
    out = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if out.returncode != 0:
        return f"<dscore failed rc={out.returncode}>\n{out.stderr}"
    return out.stdout


def format_table(rows: List[Score], overall: Score, show_jer: bool = False) -> str:
    """Render scores as a fixed-width table."""
    header = (
        f"{'recording':<14}{'DER':>8}{'MISS':>8}{'FA':>8}{'CONF':>8}"
        f"{'ref_spk':>9}{'hyp_spk':>9}{'dur(s)':>10}"
    )
    if show_jer:
        header += f"{'JER':>8}"
    lines = [header, "-" * len(header)]
    for r in list(rows) + [overall]:
        if r is overall:
            lines.append("-" * len(header))
        line = (
            f"{r.recording_id:<14}{r.der:>8.2f}{r.miss:>8.2f}{r.false_alarm:>8.2f}"
            f"{r.confusion:>8.2f}{r.num_reference_speakers:>9}"
            f"{r.num_hypothesis_speakers:>9}{r.duration_s:>10.1f}"
        )
        if show_jer:
            line += f"{r.jer:>8.2f}" if r.jer is not None else f"{'-':>8}"
        lines.append(line)
    return "\n".join(lines)
