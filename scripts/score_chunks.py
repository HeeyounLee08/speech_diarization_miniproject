#!/usr/bin/env python3
"""Score system RTTMs against ground-truth RTTMs, chunk by chunk, and plot it.

    python scripts/score_chunks.py \
        --reference-dir  data/ground_truth_labels \
        --hypothesis-dir outputs/wavlm_eend_rttm/val_rttm \
        --chunks-dir     audacity_labels/gt \
        --out-dir        reports/chunk_der

Only parts of these recordings were annotated by hand, and the annotated parts
are marked in the Audacity label files as rows whose label starts with
``chunk`` (``<start>\\t<end>\\tchunk2``).  Those rows are the unit of analysis
here: every chunk is scored as its own mini-recording, so a system that does
well on a two-speaker live segment and badly on a TV-audio segment shows that
split instead of hiding it in one pooled number.

Scoring a chunk means scoring the recording restricted to the chunk, exactly as
a UEM would: the reference is cropped to the chunk, the hypothesis is cropped to
the chunk, and DER is computed over what is left.

``--mapping`` decides the one thing that is genuinely ambiguous here -- where
the speaker permutation is fitted -- and the two answers measure different
things:

``local`` (default)
    Re-optimise the permutation inside each chunk.  Answers "how well were the
    speakers separated *here*", independent of what the system called them
    anywhere else.  Speaker ``0`` may therefore map to a different reference
    speaker in each chunk, and a system that reuses one label for two different
    people is not charged for it.

``global``
    Fit one permutation per recording, over the union of the chunks, and hold
    it fixed.  Answers "did the system keep one identity per speaker across the
    whole recording".  A label reused for a second reference speaker can only
    be right about one of them; the other one's speech becomes confusion.  This
    is the only way the reuse shows up in a number at all.

``both``
    Report the pair.  Their difference is the cross-chunk identity cost.

Neither is more correct -- they answer different questions -- but a comparison
between systems must use the same one, which the report records and
``compare_chunk_der.py`` enforces.

``--merge-speakers CLASS=REGEX`` collapses reference speakers into one class
before scoring (``--merge-speakers 'tv=tv_.*'``), for when the annotation makes
a distinction the evaluation should not insist on.  It never edits the RTTM,
and the rules land in the report so a merged number cannot be mistaken for a
strict one.

Arithmetic comes from ``src.evaluation.scoring`` -- the same pyannote.metrics
engine as ``scripts/score_rttm.py`` -- so these numbers are comparable to the
whole-recording ones.  Project convention is collar 0.0 with overlap INCLUDED.

Outputs under ``--out-dir``:

``chunk_der.csv`` / ``chunk_der.json``
    One row per chunk, plus a pooled row per recording and one overall row.
    Pooled rows add up raw seconds (the standard corpus-level DER); they are
    not the mean of the per-chunk DERs.

``<rec>_chunks.png``
    One panel per chunk: a lane per reference speaker, a lane per system
    speaker (coloured by the speaker it was mapped onto), and underneath them
    an error ribbon painting each instant as correct / missed speech / false
    alarm / speaker confusion.  The ribbon is where the DER number becomes a
    picture -- a solid orange band is a system talking over silence.

``chunk_der_summary.png``
    Every chunk as one stacked bar, split into the three DER components.

``<rec>_speaker_reuse.png`` (``--mapping global``/``both``)
    One matrix per chunk, sharing rows and columns: seconds of each reference
    speaker's speech covered by each system speaker.  A system label that means
    one person in one chunk and another person in the next moves down its
    column -- the thing no per-chunk score can show.

READ-ONLY with respect to the inputs: reads RTTM and Audacity label files,
writes only into --out-dir.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from pyannote.core import Annotation, Segment, Timeline  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.scoring import rttm_to_annotations, score  # noqa: E402

#: DER components.  Categorical slots 1, 2 and 7 of the validated palette:
#: they clear the all-pairs CVD and normal-vision floors as a trio, and they
#: are disjoint from the speaker slots below so an error band can never be
#: misread as a speaker identity.
COLOR_MISS = "#2a78d6"
COLOR_FA = "#eb6834"
COLOR_CONF = "#4a3aa7"
#: Correctly attributed speech: deliberately the quietest thing on the plot.
COLOR_CORRECT = "#c9c8c1"

#: Speaker lanes, slots 3-6 and 8.  Recordings here can carry more speakers
#: than that (one test recording has seven), so the list cycles; every lane is
#: named on the y-axis, which is what actually identifies it -- colour is a
#: redundant encoding and is only load-bearing for the reference/system pairing.
SPEAKER_COLORS = ["#1baf7a", "#eda100", "#e87ba4", "#008300", "#e34948"]

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_MUTED = "#52514e"
GRID = "#e4e3de"

COMPONENTS = (("miss", COLOR_MISS), ("false alarm", COLOR_FA), ("confusion", COLOR_CONF))

#: How each --mapping choice is described in the report, and therefore what
#: compare_chunk_der.py checks before subtracting two systems' numbers.
MAPPING_DESCRIPTION = {
    "local": "optimal, per chunk",
    "global": "optimal, per recording (fixed across chunks)",
    "both": "optimal, per chunk (primary) and per recording",
}


@dataclass
class ChunkScore:
    """DER and its components over one chunk of one recording.

    Rates are percentages of ``total_s`` (reference speech inside the chunk),
    the usual diarization convention where the three components sum to the DER.
    ``der`` is ``None`` for a chunk holding no reference speech, where the rate
    is undefined rather than zero.
    """

    recording_id: str
    chunk: str
    chunk_start_s: float
    chunk_end_s: float
    chunk_duration_s: float
    der: Optional[float]
    miss: Optional[float]
    false_alarm: Optional[float]
    confusion: Optional[float]
    total_s: float
    miss_s: float
    false_alarm_s: float
    confusion_s: float
    correct_s: float
    num_reference_speakers: int
    num_hypothesis_speakers: int

    def as_dict(self) -> dict:
        return {
            "recording_id": self.recording_id,
            "chunk": self.chunk,
            "chunk_start_s": round(self.chunk_start_s, 3),
            "chunk_end_s": round(self.chunk_end_s, 3),
            "chunk_duration_s": round(self.chunk_duration_s, 3),
            "der": None if self.der is None else round(self.der, 2),
            "miss": None if self.miss is None else round(self.miss, 2),
            "false_alarm": None if self.false_alarm is None else round(self.false_alarm, 2),
            "confusion": None if self.confusion is None else round(self.confusion, 2),
            "total_s": round(self.total_s, 3),
            "miss_s": round(self.miss_s, 3),
            "false_alarm_s": round(self.false_alarm_s, 3),
            "confusion_s": round(self.confusion_s, 3),
            "correct_s": round(self.correct_s, 3),
            "num_reference_speakers": self.num_reference_speakers,
            "num_hypothesis_speakers": self.num_hypothesis_speakers,
        }


# --------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------


def read_chunks(path: Path) -> List[Tuple[float, float, str]]:
    """Read chunk spans from an Audacity label file.

    A chunk is any row whose label starts with ``chunk``; every other row is a
    speaker turn and is ignored here (the turns are read from the RTTM, which
    is the same annotation in the scorer's own format).

    Returns:
        ``[(start_s, end_s, name), ...]`` in time order.
    """
    chunks: List[Tuple[float, float, str]] = []
    for lineno, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split("\t")
        if len(fields) != 3:
            print(f"  [warn] {path.name}:{lineno}: expected 3 tab-separated fields, skipped")
            continue
        start, end, label = fields
        if not label.startswith("chunk"):
            continue
        try:
            chunks.append((float(start), float(end), label))
        except ValueError:
            print(f"  [warn] {path.name}:{lineno}: unparsable chunk time, skipped")
    return sorted(chunks)


def load_one(path: Path) -> Annotation:
    """Load an RTTM that is expected to hold exactly one recording."""
    annotations = rttm_to_annotations(path)
    if len(annotations) != 1:
        raise SystemExit(f"expected exactly one recording in {path}, found {len(annotations)}")
    return next(iter(annotations.values()))


def chunks_for(recording_id: str, chunks_dir: Path, fallback_end: float) -> List[Tuple[float, float, str]]:
    """Chunk spans for one recording, or one whole-recording chunk as a fallback."""
    label_file = chunks_dir / f"{recording_id}_gt.txt"
    if label_file.exists():
        chunks = read_chunks(label_file)
        if chunks:
            return chunks
        print(f"  [warn] {label_file.name} declares no chunk rows -- scoring the whole recording")
    else:
        print(f"  [warn] no {label_file.name} -- scoring the whole recording")
    return [(0.0, fallback_end, "full")]


def parse_merge_rules(specs: Optional[List[str]]) -> List[Tuple[str, "re.Pattern"]]:
    """Parse ``CLASS=REGEX`` rules for collapsing reference speakers."""
    import re

    rules = []
    for spec in specs or []:
        if "=" not in spec:
            raise SystemExit(f"--merge-speakers expects CLASS=REGEX, got {spec!r}")
        name, pattern = spec.split("=", 1)
        rules.append((name.strip(), re.compile(pattern)))
    return rules


def merge_reference_speakers(reference: Annotation, rules) -> Annotation:
    """Collapse reference speakers matching a rule into one class.

    For asking a different question of the same annotation: with
    ``--merge-speakers tv='tv_.*'`` every TV voice becomes one speaker, so
    telling two TV voices apart is no longer required and whatever DER remains
    is the error that does not depend on that distinction.  The annotation on
    disk is never modified -- this only changes what is being scored, and the
    rules are recorded in the report so a merged number is never mistaken for a
    strict one.
    """
    if not rules:
        return reference
    renamed = {}
    for label in reference.labels():
        for name, pattern in rules:
            if pattern.fullmatch(label):
                renamed[label] = name
                break
    return reference.rename_labels(renamed) if renamed else reference


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------


def score_chunk(
    recording_id: str,
    reference: Annotation,
    hypothesis: Annotation,
    chunk: Tuple[float, float, str],
    collar: float,
    skip_overlap: bool,
) -> ChunkScore:
    """Score one chunk with the permutation re-optimised inside that chunk.

    This is the local view: how well the system separated the speakers *here*,
    ignoring what it called them anywhere else.
    """
    start, end, name = chunk
    uem = {recording_id: Timeline([Segment(start, end)], uri=recording_id)}
    rows, _ = score(
        {recording_id: reference},
        {recording_id: hypothesis},
        uem=uem,
        collar=collar,
        skip_overlap=skip_overlap,
        recordings=[recording_id],
    )
    row = rows[0]
    scored = row.total_s > 0
    return ChunkScore(
        recording_id=recording_id,
        chunk=name,
        chunk_start_s=start,
        chunk_end_s=end,
        chunk_duration_s=end - start,
        der=row.der if scored else None,
        miss=row.miss if scored else None,
        false_alarm=row.false_alarm if scored else None,
        confusion=row.confusion if scored else None,
        total_s=row.total_s,
        miss_s=row.miss_s,
        false_alarm_s=row.false_alarm_s,
        confusion_s=row.confusion_s,
        correct_s=row.correct_s,
        # Speakers actually appearing inside the chunk, not in the whole file.
        num_reference_speakers=len(reference.crop(Segment(start, end)).labels()),
        num_hypothesis_speakers=len(hypothesis.crop(Segment(start, end)).labels()),
    )


def recording_mapping(
    reference: Annotation,
    hypothesis: Annotation,
    chunks: List[Tuple[float, float, str]],
    collar: float,
    skip_overlap: bool,
) -> Dict[str, str]:
    """One speaker permutation for the whole recording: hyp label -> ref label.

    Fitted over the union of the chunks -- the only annotated time -- and then
    held fixed while every chunk is scored.  This is what makes cross-chunk
    identity errors visible: if the system reuses one label for two different
    reference speakers, at most one of them can be the label's global identity
    and the other one's speech is counted as confusion.  Under the per-chunk
    mapping the same output looks perfect in both chunks.
    """
    from pyannote.metrics.diarization import DiarizationErrorRate

    metric = DiarizationErrorRate(collar=collar, skip_overlap=skip_overlap)
    union = Timeline([Segment(s, e) for s, e, _ in chunks], uri=reference.uri).support()
    return metric.optimal_mapping(reference, hypothesis, uem=union)


def apply_mapping(hypothesis: Annotation, mapping: Dict[str, str]) -> Annotation:
    """Rename hypothesis speakers onto reference names, keeping the rest distinct.

    A hypothesis speaker with no reference counterpart is renamed to something
    that cannot collide with a reference name, so its speech is scored as an
    error rather than accidentally matching a reference speaker that happens to
    share its label text.
    """
    full = {
        label: mapping.get(label, f"__unmapped_{label}__")
        for label in hypothesis.labels()
    }
    return hypothesis.rename_labels(full)


def score_chunk_fixed(
    recording_id: str,
    reference: Annotation,
    hypothesis: Annotation,
    chunk: Tuple[float, float, str],
    collar: float,
    skip_overlap: bool,
    mapping: Dict[str, str],
) -> ChunkScore:
    """Score one chunk under a mapping decided elsewhere, with no re-optimisation.

    Uses ``IdentificationErrorRate`` rather than ``DiarizationErrorRate``: the
    two compute the same components, but DER would re-solve the permutation and
    throw away the fixed mapping, which is the entire point here.  (DER is
    exactly IER minimised over permutations, so with the locally optimal
    mapping this reproduces ``score_chunk``.)
    """
    from pyannote.metrics.identification import IdentificationErrorRate

    start, end, name = chunk
    window = Segment(start, end)
    uem = Timeline([window], uri=recording_id)
    metric = IdentificationErrorRate(collar=collar, skip_overlap=skip_overlap)
    components = metric(reference, apply_mapping(hypothesis, mapping), uem=uem, detailed=True)

    total = components["total"]
    miss_s = components["missed detection"]
    fa_s = components["false alarm"]
    conf_s = components["confusion"]

    def pct(x: float) -> Optional[float]:
        return 100.0 * x / total if total > 0 else None

    return ChunkScore(
        recording_id=recording_id,
        chunk=name,
        chunk_start_s=start,
        chunk_end_s=end,
        chunk_duration_s=end - start,
        der=pct(miss_s + fa_s + conf_s),
        miss=pct(miss_s),
        false_alarm=pct(fa_s),
        confusion=pct(conf_s),
        total_s=total,
        miss_s=miss_s,
        false_alarm_s=fa_s,
        confusion_s=conf_s,
        correct_s=components.get("correct", 0.0),
        num_reference_speakers=len(reference.crop(window).labels()),
        num_hypothesis_speakers=len(hypothesis.crop(window).labels()),
    )


def pool(rows: List[ChunkScore], recording_id: str, chunk_name: str) -> ChunkScore:
    """Pool chunk scores by summing seconds -- the corpus-level DER, not a mean."""
    total = sum(r.total_s for r in rows)
    miss_s = sum(r.miss_s for r in rows)
    fa_s = sum(r.false_alarm_s for r in rows)
    conf_s = sum(r.confusion_s for r in rows)

    def pct(x: float) -> Optional[float]:
        return 100.0 * x / total if total > 0 else None

    return ChunkScore(
        recording_id=recording_id,
        chunk=chunk_name,
        chunk_start_s=min((r.chunk_start_s for r in rows), default=0.0),
        chunk_end_s=max((r.chunk_end_s for r in rows), default=0.0),
        chunk_duration_s=sum(r.chunk_duration_s for r in rows),
        der=pct(miss_s + fa_s + conf_s),
        miss=pct(miss_s),
        false_alarm=pct(fa_s),
        confusion=pct(conf_s),
        total_s=total,
        miss_s=miss_s,
        false_alarm_s=fa_s,
        confusion_s=conf_s,
        correct_s=sum(r.correct_s for r in rows),
        num_reference_speakers=max((r.num_reference_speakers for r in rows), default=0),
        num_hypothesis_speakers=max((r.num_hypothesis_speakers for r in rows), default=0),
    )


def optimal_mapping(
    reference: Annotation,
    hypothesis: Annotation,
    chunk: Tuple[float, float, str],
    collar: float,
    skip_overlap: bool,
) -> Dict[str, str]:
    """The chunk-local speaker permutation DER scored with: hyp label -> ref label."""
    from pyannote.metrics.diarization import DiarizationErrorRate

    metric = DiarizationErrorRate(collar=collar, skip_overlap=skip_overlap)
    window = Timeline([Segment(chunk[0], chunk[1])], uri=reference.uri)
    return metric.optimal_mapping(reference, hypothesis, uem=window)


# --------------------------------------------------------------------------
# error ribbon
# --------------------------------------------------------------------------


def error_ribbon(
    reference: Annotation,
    hypothesis: Annotation,
    mapping: Dict[str, str],
    chunk: Tuple[float, float, str],
    frame: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Classify every frame of a chunk as silence / correct / miss / FA / confusion.

    Frame-level speaker counting, which is what DER *is* at collar 0 with
    overlap included::

        miss    = max(0, n_ref - n_hyp)
        FA      = max(0, n_hyp - n_ref)
        confusion = min(n_ref, n_hyp) - n_matched

    A frame can hold several of these at once (one speaker found, one missed);
    it is painted with the largest term, and with ``correct`` only when no
    error term is non-zero.  So the ribbon shows where the errors are, while
    the table above it stays the authority on how much.  With ``--collar > 0``
    the ribbon still paints the collar region, which the score forgives.

    Returns:
        ``(times, codes)`` -- frame centres, and 0=silence 1=correct 2=miss
        3=false alarm 4=confusion.
    """
    start, end, _ = chunk
    n = max(int(round((end - start) / frame)), 1)
    times = start + (np.arange(n) + 0.5) * frame

    def masks(annotation: Annotation, rename: bool) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        for label in annotation.labels():
            key = mapping.get(label, f"__unmatched__{label}") if rename else label
            mask = out.setdefault(key, np.zeros(n, dtype=bool))
            for segment in annotation.label_timeline(label):
                lo = int(np.ceil((segment.start - start) / frame - 0.5))
                hi = int(np.floor((segment.end - start) / frame - 0.5)) + 1
                lo, hi = max(lo, 0), min(hi, n)
                if hi > lo:
                    mask[lo:hi] = True
        return out

    ref_masks = masks(reference, rename=False)
    hyp_masks = masks(hypothesis, rename=True)

    n_ref = np.sum(list(ref_masks.values()), axis=0) if ref_masks else np.zeros(n, dtype=int)
    n_hyp = np.sum(list(hyp_masks.values()), axis=0) if hyp_masks else np.zeros(n, dtype=int)
    matched = np.zeros(n, dtype=int)
    for label, ref_mask in ref_masks.items():
        if label in hyp_masks:
            matched += ref_mask & hyp_masks[label]

    miss = np.maximum(0, n_ref - n_hyp)
    fa = np.maximum(0, n_hyp - n_ref)
    conf = np.minimum(n_ref, n_hyp) - matched

    codes = np.zeros(n, dtype=int)
    codes[(n_ref > 0) | (n_hyp > 0)] = 1
    errors = np.stack([miss, fa, conf])
    worst = errors.max(axis=0)
    codes[worst > 0] = 2 + errors[:, worst > 0].argmax(axis=0)
    return times, codes


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------


def mmss(seconds: float) -> str:
    return f"{int(seconds) // 60:02d}:{int(seconds) % 60:02d}"


def draw_lane(ax, segments, y: float, height: float, color: str, window: Segment, min_width: float) -> None:
    """Draw segments clipped to ``window`` as one horizontal lane."""
    spans = []
    for segment in segments:
        lo, hi = max(segment.start, window.start), min(segment.end, window.end)
        if hi > lo:
            spans.append((lo, max(hi - lo, min_width)))
    if spans:
        ax.broken_barh(spans, (y, height), facecolors=color, edgecolors="none")


def draw_ribbon(ax, times: np.ndarray, codes: np.ndarray, y: float, height: float, frame: float) -> None:
    """Paint the frame codes as one lane, merging equal neighbours into runs."""
    palette = {1: COLOR_CORRECT, 2: COLOR_MISS, 3: COLOR_FA, 4: COLOR_CONF}
    if len(codes) == 0:
        return
    edges = np.flatnonzero(np.diff(codes)) + 1
    for lo, hi in zip(np.r_[0, edges], np.r_[edges, len(codes)]):
        code = int(codes[lo])
        if code == 0:
            continue
        left = times[lo] - frame / 2
        ax.broken_barh([(left, times[hi - 1] + frame / 2 - left)], (y, height),
                       facecolors=palette[code], edgecolors="none")


def tick_step(duration: float) -> float:
    """A round tick spacing giving roughly eight to twelve ticks."""
    for step in (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800):
        if duration / step <= 12:
            return float(step)
    return 3600.0


def plot_recording(
    recording_id: str,
    reference: Annotation,
    hypothesis: Annotation,
    chunk_rows: List[Tuple[Tuple[float, float, str], ChunkScore, Dict[str, str]]],
    frame: float,
    out_path: Path,
    width: float,
    dpi: int,
    mapping_scope: str = "chunk",
) -> None:
    """One panel per chunk: reference lanes, system lanes, error ribbon.

    Panels are placed in absolute inches rather than by ``tight_layout``: chunk
    panels differ in lane count by a factor of several, and a relative layout
    turns that into either collided titles or acres of white space.
    """
    lane_in = 0.26      # height of one speaker/ribbon lane
    title_in = 0.46     # panel title above the axes
    xaxis_in = 0.42     # tick labels below the axes
    top_in, bottom_in = 1.06, 0.52   # figure title block, legend row
    left_in, right_in = 1.75, 0.28   # lane names, and breathing room at the end

    panels = []
    for chunk, row, mapping in chunk_rows:
        window = Segment(chunk[0], chunk[1])
        ref_labels = sorted(reference.crop(window).labels())
        hyp_labels = sorted(hypothesis.crop(window).labels())
        # Lanes plus the two spacers drawn between the three lane groups.
        units = len(ref_labels) + len(hyp_labels) + 1 + 0.9
        panels.append((chunk, row, mapping, window, ref_labels, hyp_labels, units * lane_in))

    fig_h = top_in + bottom_in + sum(p[6] + title_in + xaxis_in for p in panels)
    fig = plt.figure(figsize=(width, fig_h), dpi=dpi, facecolor=SURFACE)

    cursor = fig_h - top_in  # walk downward from the title block
    for chunk, row, mapping, window, ref_labels, hyp_labels, axes_in in panels:
        cursor -= title_in + axes_in
        ax = fig.add_axes([
            left_in / width,
            cursor / fig_h,
            (width - left_in - right_in) / width,
            axes_in / fig_h,
        ])
        cursor -= xaxis_in
        # Anything thinner than a pixel would vanish; widen it and say so.
        min_width = window.duration / ((width - left_in - right_in) * dpi)

        # Colour by reference speaker; a system speaker inherits the colour of
        # the reference speaker it was mapped onto, so a swap reads as a colour
        # change rather than as a renamed lane.
        ref_color = {lab: SPEAKER_COLORS[j % len(SPEAKER_COLORS)] for j, lab in enumerate(ref_labels)}
        spare = len(ref_labels)
        hyp_color = {}
        for lab in hyp_labels:
            matched = mapping.get(lab)
            if matched in ref_color:
                hyp_color[lab] = ref_color[matched]
            else:
                hyp_color[lab] = SPEAKER_COLORS[spare % len(SPEAKER_COLORS)]
                spare += 1

        # One y unit per lane, 0.45 between the three groups; this is the same
        # bookkeeping the panel height was computed from.
        bar = 0.68
        y, ticks, names = 0.0, [], []
        draw_ribbon(ax, *error_ribbon(reference, hypothesis, mapping, chunk, frame), y, bar, frame)
        ticks.append(y + bar / 2)
        names.append("errors")
        y += 1.45

        for lab in reversed(hyp_labels):
            draw_lane(ax, hypothesis.label_timeline(lab), y, bar, hyp_color[lab], window, min_width)
            ticks.append(y + bar / 2)
            names.append(f"sys {lab}")
            y += 1.0
        y += 0.45
        for lab in reversed(ref_labels):
            draw_lane(ax, reference.label_timeline(lab), y, bar, ref_color[lab], window, min_width)
            ticks.append(y + bar / 2)
            names.append(f"ref {lab}")
            y += 1.0

        ax.set_ylim(-0.16, y - 0.16)
        ax.set_yticks(ticks)
        ax.set_yticklabels(names, fontsize=8, color=INK)
        ax.set_xlim(window.start, window.end)
        ax.set_facecolor(SURFACE)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        step = tick_step(window.duration)
        positions = np.arange(np.ceil(window.start / step) * step, window.end + 1e-6, step)
        ax.set_xticks(positions)
        ax.set_xticklabels([mmss(t) for t in positions], fontsize=8, color=INK_MUTED)
        ax.tick_params(axis="both", length=3, color=GRID)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)

        der = "n/a" if row.der is None else f"{row.der:.1f}%"
        ax.set_title(
            f"{row.chunk}   {mmss(window.start)}–{mmss(window.end)}  "
            f"({window.duration:.1f}s)   ·   DER {der}"
            + ("" if row.der is None else
               f"  =  miss {row.miss:.1f} + FA {row.false_alarm:.1f} + conf {row.confusion:.1f}")
            + f"   ·   {row.total_s:.1f}s ref speech   ·   "
              f"{row.num_reference_speakers} ref / {row.num_hypothesis_speakers} sys speakers",
            fontsize=9.5, color=INK, loc="left", pad=7,
        )

    x0 = 0.4 / width
    fig.text(x0, (fig_h - 0.34) / fig_h, f"{recording_id} — per-chunk diarization errors",
             fontsize=13, color=INK, ha="left", va="baseline")
    scope = ("Mapping: re-optimised inside each chunk."
             if mapping_scope == "chunk" else
             "Mapping: one permutation per recording, held across all chunks — a label reused "
             "for a second speaker reads as confusion.")
    fig.text(x0, (fig_h - 0.60) / fig_h,
             "Reference and system lanes share a colour when DER mapped them onto each other.  "
             f"Segments thinner than one pixel are widened to stay visible.  "
             f"Ribbon frame {frame * 1000:.0f} ms.",
             fontsize=8.5, color=INK_MUTED, ha="left", va="baseline")
    fig.text(x0, (fig_h - 0.80) / fig_h, scope,
             fontsize=8.5, color=INK_MUTED, ha="left", va="baseline")
    fig.legend(
        handles=[
            mpatches.Patch(facecolor=COLOR_CORRECT, label="correct"),
            mpatches.Patch(facecolor=COLOR_MISS, label="missed speech"),
            mpatches.Patch(facecolor=COLOR_FA, label="false alarm"),
            mpatches.Patch(facecolor=COLOR_CONF, label="speaker confusion"),
        ],
        loc="lower left", bbox_to_anchor=(x0, 0.1 / fig_h), ncol=4, frameon=False,
        fontsize=8.5, labelcolor=INK_MUTED,
    )
    fig.savefig(out_path, facecolor=SURFACE)
    plt.close(fig)
    print(f"  [ok] {out_path}")


def plot_speaker_reuse(
    recording_id: str,
    reference: Annotation,
    hypothesis: Annotation,
    chunks: List[Tuple[float, float, str]],
    mapping: Dict[str, str],
    out_path: Path,
    dpi: int,
) -> None:
    """Which system speaker covered which reference speaker, chunk by chunk.

    One matrix per chunk, all sharing the same rows and columns on purpose: a
    system label that means one reference speaker in one chunk and a different
    one in the next shows up as its column lighting up in a different row.
    That is speaker-label reuse, and it is invisible in any per-chunk score
    because a chunk-local mapping simply renames it away.

    Cells outlined in ink are the pairs the recording-level mapping chose, i.e.
    the identity each system label is held to everywhere; shaded mass anywhere
    else in that column is time the system attributed to the wrong person.
    """
    from matplotlib.colors import LinearSegmentedColormap

    # Sequential blue ramp, steps 100 -> 700 of the validated palette: one hue,
    # light to dark, because the cell value is a magnitude in seconds.
    ramp = LinearSegmentedColormap.from_list(
        "blues", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
    )

    ref_labels, hyp_labels = [], []
    for start, end, _ in chunks:
        window = Segment(start, end)
        for label in sorted(reference.crop(window).labels()):
            if label not in ref_labels:
                ref_labels.append(label)
        for label in sorted(hypothesis.crop(window).labels()):
            if label not in hyp_labels:
                hyp_labels.append(label)
    if not ref_labels or not hyp_labels:
        return

    grids = []
    for start, end, name in chunks:
        window = Segment(start, end)
        ref_c, hyp_c = reference.crop(window), hypothesis.crop(window)
        grid = np.zeros((len(ref_labels), len(hyp_labels)))
        for i, r in enumerate(ref_labels):
            timeline = ref_c.label_timeline(r)
            for j, h in enumerate(hyp_labels):
                grid[i, j] = sum(
                    s.duration for s in timeline.crop(hyp_c.label_timeline(h)).support()
                )
        grids.append((name, grid))
    vmax = max(g.max() for _, g in grids) or 1.0

    cell = 0.46
    left_in, top_in, bottom_in = 1.85, 1.60, 0.95
    panel_w = cell * len(hyp_labels)
    gap_in = 0.75
    # A few speakers over a few chunks makes a narrow figure; the caption still
    # has to fit, so the panels get the width they need and the figure gets a floor.
    fig_w = max(left_in + len(grids) * panel_w + (len(grids) - 1) * gap_in + 0.4, 13.0)
    fig_h = top_in + cell * len(ref_labels) + bottom_in
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi, facecolor=SURFACE)

    for k, (name, grid) in enumerate(grids):
        x = (left_in + k * (panel_w + gap_in)) / fig_w
        ax = fig.add_axes([x, bottom_in / fig_h, panel_w / fig_w, (cell * len(ref_labels)) / fig_h])
        ax.imshow(np.ma.masked_where(grid <= 0.05, grid), cmap=ramp, vmin=0, vmax=vmax,
                  aspect="auto", interpolation="nearest")
        ax.set_facecolor(SURFACE)

        for i in range(len(ref_labels)):
            for j in range(len(hyp_labels)):
                value = grid[i, j]
                if value <= 0.05:
                    continue
                ax.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=7.5,
                        color="#ffffff" if value > 0.55 * vmax else INK)
        # The identity this system label is held to everywhere in the recording.
        for j, h in enumerate(hyp_labels):
            target = mapping.get(h)
            if target in ref_labels:
                ax.add_patch(mpatches.Rectangle(
                    (j - 0.5, ref_labels.index(target) - 0.5), 1, 1,
                    fill=False, edgecolor=INK, linewidth=1.6))

        ax.set_xticks(range(len(hyp_labels)))
        ax.set_xticklabels(hyp_labels, fontsize=8, color=INK_MUTED, rotation=45, ha="right")
        ax.set_yticks(range(len(ref_labels)))
        ax.set_yticklabels(ref_labels if k == 0 else [], fontsize=8.5, color=INK)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_color(GRID)
        ax.set_title(name, fontsize=9.5, color=INK, loc="left", pad=6)

    x0 = 0.4 / fig_w
    fig.text(x0, 1 - 0.34 / fig_h, f"{recording_id} — system speaker reuse across chunks",
             fontsize=13, color=INK, ha="left", va="baseline")
    for k, line in enumerate((
        "Seconds of reference speech (rows) covered by each system speaker (columns).",
        "Outlined cell = the identity the recording-level mapping assigns to that system label; "
        "shading elsewhere in the same column is that label used for someone else.",
        "Rows and columns are shared across the panels, so a label that changes identity between "
        "chunks moves down its column.",
    )):
        fig.text(x0, 1 - (0.58 + 0.20 * k) / fig_h, line,
                 fontsize=8.5, color=INK_MUTED, ha="left", va="baseline")
    fig.savefig(out_path, facecolor=SURFACE)
    plt.close(fig)
    print(f"  [ok] {out_path}")


def plot_summary(rows: List[ChunkScore], out_path: Path, width: float, dpi: int) -> None:
    """Every chunk as one stacked bar, split into the three DER components."""
    rows = [r for r in rows if r.der is not None]
    if not rows:
        print("  [warn] no scorable chunk -- summary figure skipped")
        return

    # Chronological within a recording: chunk order is time order, and reading
    # it that way is the point.  Bars grow downward from the top.
    labels = [f"{r.recording_id}\n{r.chunk}" for r in rows]
    ys = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(width, 1.05 + 0.44 * len(rows)), dpi=dpi, facecolor=SURFACE)

    left = np.zeros(len(rows))
    for name, color in COMPONENTS:
        values = np.array([getattr(r, name.replace(" ", "_")) for r in rows])
        # 2px of surface between stacked segments keeps the split readable.
        ax.barh(ys, values, left=left, height=0.62, color=color, edgecolor=SURFACE,
                linewidth=1.0, label=name, zorder=3)
        left += values

    for y, r in zip(ys, rows):
        ax.text(r.der + max(left) * 0.012, y, f"{r.der:.1f}%", va="center", ha="left",
                fontsize=9, color=INK, zorder=4)
        ax.text(r.der + max(left) * 0.012, y - 0.34,
                f"{r.total_s:.0f}s ref speech · {r.num_reference_speakers} ref / "
                f"{r.num_hypothesis_speakers} sys spk",
                va="center", ha="left", fontsize=7.5, color=INK_MUTED, zorder=4)

    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=8.5, color=INK)
    ax.set_xlim(0, max(left) * 1.22)
    ax.set_xlabel("DER (%) — miss + false alarm + speaker confusion", fontsize=9, color=INK_MUTED)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", length=3, color=GRID, labelsize=8.5)
    ax.grid(axis="x", color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)

    ax.set_title("DER per annotated chunk", fontsize=13, color=INK, loc="left", pad=22)
    # Above the plot, not inside it: bars reach far to the right and any in-axes
    # corner would sooner or later sit on top of one.
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.005), frameon=False,
              fontsize=8.5, labelcolor=INK_MUTED, ncol=3)
    fig.tight_layout()
    fig.savefig(out_path, facecolor=SURFACE)
    plt.close(fig)
    print(f"  [ok] {out_path}")


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------


def format_table(rows: List[ChunkScore], global_rows: Optional[List[ChunkScore]] = None) -> str:
    """Render the per-chunk scores, optionally beside the global-mapping ones."""
    header = (
        f"{'recording':<16}{'chunk':<24}{'span':>16}{'DER':>8}{'MISS':>8}{'FA':>8}"
        f"{'CONF':>8}{'ref_s':>9}{'ref_spk':>9}{'sys_spk':>9}"
    )
    if global_rows is not None:
        # The gap between the two is the cost of the system's cross-chunk
        # identity errors -- everything the per-chunk mapping renamed away.
        header += f"{'DERglob':>10}{'CONFglob':>10}{'Δ':>9}"
    lines = [header, "-" * len(header)]
    for i, r in enumerate(rows):
        if r.chunk in ("ALL CHUNKS", "OVERALL"):
            lines.append("-" * len(header))
        span = f"{mmss(r.chunk_start_s)}-{mmss(r.chunk_end_s)}" if r.chunk != "OVERALL" else ""
        cells = "".join(
            f"{'-':>8}" if v is None else f"{v:>8.2f}"
            for v in (r.der, r.miss, r.false_alarm, r.confusion)
        )
        line = (
            f"{r.recording_id:<16}{r.chunk:<24}{span:>16}{cells}"
            f"{r.total_s:>9.1f}{r.num_reference_speakers:>9}{r.num_hypothesis_speakers:>9}"
        )
        if global_rows is not None:
            g = global_rows[i]
            line += (f"{'-':>10}" if g.der is None else f"{g.der:>10.2f}")
            line += (f"{'-':>10}" if g.confusion is None else f"{g.confusion:>10.2f}")
            line += (f"{'-':>9}" if g.der is None or r.der is None
                     else f"{g.der - r.der:>+9.2f}")
        lines.append(line)
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference-dir", default="data/ground_truth_labels",
                    help="directory of ground-truth <rec_id>.rttm files")
    ap.add_argument("--hypothesis-dir", default="outputs/wavlm_eend_rttm/val_rttm",
                    help="directory of system <rec_id>.rttm files")
    ap.add_argument("--chunks-dir", default="audacity_labels/gt",
                    help="directory of Audacity <rec_id>_gt.txt files holding the chunk rows")
    ap.add_argument("--out-dir", default="reports/chunk_der")
    ap.add_argument("--collar", type=float, default=0.0, help="forgiveness collar in seconds (default 0.0)")
    ap.add_argument("--ignore-overlaps", action="store_true",
                    help="exclude overlapped speech from scoring (default: included)")
    ap.add_argument("--recordings", nargs="*", default=None,
                    help="score only these recording ids (default: all in --reference-dir)")
    ap.add_argument("--mapping", choices=("local", "global", "both"), default="local",
                    help="speaker permutation: 'local' re-optimises it inside each chunk "
                         "(how well speakers were separated here); 'global' fits one "
                         "permutation per recording and holds it, so reusing a label for "
                         "two reference speakers is counted as confusion; 'both' reports "
                         "the pair and their gap (default: local)")
    ap.add_argument("--merge-speakers", action="append", metavar="CLASS=REGEX", default=None,
                    help="collapse reference speakers matching REGEX into one CLASS before "
                         "scoring, e.g. --merge-speakers 'tv=tv_.*' to stop requiring that "
                         "two TV voices be told apart; repeatable, never edits the RTTM")
    ap.add_argument("--frame", type=float, default=0.01,
                    help="error-ribbon resolution in seconds (default 0.01)")
    ap.add_argument("--width", type=float, default=15.0, help="figure width in inches")
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--no-figures", action="store_true", help="write the tables only")
    args = ap.parse_args()

    reference_dir = Path(args.reference_dir)
    hypothesis_dir = Path(args.hypothesis_dir)
    chunks_dir = Path(args.chunks_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    reference_files = sorted(reference_dir.glob("*.rttm"))
    if args.recordings:
        wanted = set(args.recordings)
        reference_files = [p for p in reference_files if p.stem in wanted]
    if not reference_files:
        raise SystemExit(f"no reference RTTM found in {reference_dir}")

    print("=" * 100)
    print("CHUNK-WISE RTTM SCORING")
    print("=" * 100)
    print(f"  reference   : {reference_dir}")
    print(f"  hypothesis  : {hypothesis_dir}")
    print(f"  chunks      : {chunks_dir}")
    print(f"  collar      : {args.collar} s")
    print(f"  overlap     : {'EXCLUDED' if args.ignore_overlaps else 'INCLUDED'}")
    print(f"  mapping     : {MAPPING_DESCRIPTION[args.mapping]}")
    merge_rules = parse_merge_rules(args.merge_speakers)
    if merge_rules:
        print(f"  merged ref  : " + ", ".join(f"{n} <- /{p.pattern}/" for n, p in merge_rules))
    print()

    # 'local' is the primary column and stays first, so the flat fields written
    # to the report keep meaning what they meant before --mapping existed.
    wants_global = args.mapping in ("global", "both")
    primary_is_global = args.mapping == "global"

    table: List[ChunkScore] = []
    global_table: List[ChunkScore] = []
    all_chunk_rows: List[ChunkScore] = []
    all_global_rows: List[ChunkScore] = []

    for reference_file in reference_files:
        recording_id = reference_file.stem
        hypothesis_file = hypothesis_dir / f"{recording_id}.rttm"
        reference = merge_reference_speakers(load_one(reference_file), merge_rules)
        if hypothesis_file.exists():
            hypothesis = load_one(hypothesis_file)
        else:
            # Scored as an empty hypothesis -- 100% miss -- rather than skipped,
            # because dropping it would flatter the system.
            print(f"  [warn] no hypothesis for {recording_id}: scoring as 100% miss")
            hypothesis = Annotation(uri=recording_id)

        extent = reference.get_timeline().extent()
        chunks = chunks_for(recording_id, chunks_dir, fallback_end=extent.end if extent else 0.0)

        recording_map = None
        if wants_global:
            recording_map = recording_mapping(reference, hypothesis, chunks,
                                              args.collar, args.ignore_overlaps)
            print(f"  {recording_id}: recording-level mapping {recording_map}")

        per_recording: List[ChunkScore] = []
        per_recording_global: List[ChunkScore] = []
        panels = []
        for chunk in chunks:
            row = score_chunk(recording_id, reference, hypothesis, chunk,
                              args.collar, args.ignore_overlaps)
            per_recording.append(row)
            if wants_global:
                per_recording_global.append(score_chunk_fixed(
                    recording_id, reference, hypothesis, chunk,
                    args.collar, args.ignore_overlaps, recording_map))
            # Lanes, ribbon and panel title all come from the same mapping, so
            # the picture and the number it is captioned with cannot disagree.
            # Whenever a global mapping was computed the figure shows that one:
            # it is the view the per-chunk score cannot give.
            mapping = (recording_map if wants_global
                       else optimal_mapping(reference, hypothesis, chunk,
                                            args.collar, args.ignore_overlaps))
            panels.append((chunk, per_recording_global[-1] if wants_global else row, mapping))

        table.extend(per_recording)
        all_chunk_rows.extend(per_recording)
        if wants_global:
            global_table.extend(per_recording_global)
            all_global_rows.extend(per_recording_global)
        if len(per_recording) > 1:
            table.append(pool(per_recording, recording_id, "ALL CHUNKS"))
            if wants_global:
                global_table.append(pool(per_recording_global, recording_id, "ALL CHUNKS"))

        if not args.no_figures:
            plot_recording(recording_id, reference, hypothesis, panels, args.frame,
                           out_dir / f"{recording_id}_chunks.png", args.width, args.dpi,
                           mapping_scope="recording" if (primary_is_global or args.mapping == "both")
                                         else "chunk")
            if wants_global and len(chunks) > 1:
                plot_speaker_reuse(recording_id, reference, hypothesis, chunks, recording_map,
                                   out_dir / f"{recording_id}_speaker_reuse.png", args.dpi)

    overall = pool(all_chunk_rows, "OVERALL", "OVERALL")
    table.append(overall)
    overall_global = None
    if wants_global:
        overall_global = pool(all_global_rows, "OVERALL", "OVERALL")
        global_table.append(overall_global)

    print()
    print(format_table(table, global_table if wants_global else None))
    if overall.der is not None:
        print(f"\n  OVERALL DER {overall.der:.2f}%  = MISS {overall.miss:.2f}% "
              f"+ FA {overall.false_alarm:.2f}% + CONF {overall.confusion:.2f}%   (local mapping)")
        if overall_global is not None and overall_global.der is not None:
            print(f"  OVERALL DER {overall_global.der:.2f}%  = MISS {overall_global.miss:.2f}% "
                  f"+ FA {overall_global.false_alarm:.2f}% + CONF {overall_global.confusion:.2f}%"
                  f"   (recording-level mapping)")
            print(f"  cross-chunk identity cost: {overall_global.der - overall.der:+.2f} DER points "
                  f"-- speech the system attributed to a label that means someone else "
                  f"elsewhere in the recording")
        print(f"  pooled over {len(all_chunk_rows)} chunks, "
              f"{overall.total_s:.1f}s of reference speech in {overall.chunk_duration_s:.1f}s of chunk time")

    payload = {
        "reference_dir": str(reference_dir),
        "hypothesis_dir": str(hypothesis_dir),
        "chunks_dir": str(chunks_dir),
        "protocol": {
            "collar": args.collar,
            "overlap": "excluded" if args.ignore_overlaps else "included",
            "scorer": "pyannote.metrics.DiarizationErrorRate",
            "mapping": MAPPING_DESCRIPTION[args.mapping],
            "merged_reference_speakers": [f"{n}={p.pattern}" for n, p in merge_rules] or None,
        },
        "rows": [r.as_dict() for r in (global_table if primary_is_global else table)],
    }
    if args.mapping == "both":
        payload["rows_global_mapping"] = [r.as_dict() for r in global_table]
    (out_dir / "chunk_der.json").write_text(json.dumps(payload, indent=2) + "\n")

    # The CSV carries the primary mapping; when both were computed the
    # global-mapping DER rides alongside so the gap is one subtraction away.
    primary_table = global_table if primary_is_global else table
    with open(out_dir / "chunk_der.csv", "w", newline="") as fh:
        extra = ["der_global_mapping", "confusion_global_mapping"] if args.mapping == "both" else []
        writer = csv.DictWriter(fh, fieldnames=list(primary_table[0].as_dict()) + extra)
        writer.writeheader()
        for i, r in enumerate(primary_table):
            row = r.as_dict()
            if extra:
                row["der_global_mapping"] = global_table[i].as_dict()["der"]
                row["confusion_global_mapping"] = global_table[i].as_dict()["confusion"]
            writer.writerow(row)

    if not args.no_figures:
        plot_summary(all_global_rows if primary_is_global else all_chunk_rows,
                     out_dir / "chunk_der_summary.png", args.width, args.dpi)

    print(f"\n  wrote {out_dir}/chunk_der.json and {out_dir}/chunk_der.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
