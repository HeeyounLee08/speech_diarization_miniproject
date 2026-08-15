#!/usr/bin/env python3
"""Draw two diarization hypotheses on a shared time axis and diff them.

    python scripts/plot_rttm_timeline.py \
        --rttm-a baselines/community-1/diar_out/REC_ID.rttm \
        --rttm-b outputs/wavlm_eend_rttm/custom/REC_ID.rttm \
        --label-a community-1 --label-b wavlm-eend \
        --out-dir reports/timeline

Emits two kinds of figure:

``<rec>_overview.png``
    The whole recording, folded into N stacked row-blocks so that a full hour
    still renders at a useful seconds-per-pixel.  Each block carries one lane
    per system (colored by speaker) plus a ``diff`` lane.  Segments thinner
    than one pixel are widened to stay visible -- presence is faithful,
    individual widths in this figure are not.

``<rec>_zoom_<mmss>.png``
    A short window at true scale, one lane per speaker, exact boundaries.  By
    default the windows are centred on the longest stretches where B claims
    speech and A claims silence, i.e. where the two systems disagree most.

The ``diff`` lane is the point of the whole plot: it collapses both systems to
speech/non-speech and paints each instant as ``both``, ``A only`` or ``B
only``, so a coverage gap between the systems shows up as a solid band.

Speakers matched by the DER optimal mapping share a color across the two
systems; an unmatched speaker takes its own.  Colors are the validated
categorical palette -- speaker slots and diff slots are drawn from disjoint
parts of it so a diff band is never mistaken for a speaker.

READ-ONLY: reads RTTM files, writes only PNGs under --out-dir.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from pyannote.core import Segment, Timeline  # noqa: E402
from pyannote.database.util import load_rttm  # noqa: E402
from pyannote.metrics.diarization import DiarizationErrorRate  # noqa: E402

#: Categorical slots 2-7 of the validated palette, reserved for speakers.
#: Slot 1 (blue) and slot 8 (red) are deliberately held back for the diff
#: lane, so no diff band can read as a speaker identity.
SPEAKER_COLORS = ["#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7"]

#: Diff lane: agreement is the neutral midpoint, the two disagreements are the
#: documented diverging poles (blue <-> red).
COLOR_BOTH = "#c9c8c1"
COLOR_A_ONLY = "#2a78d6"
COLOR_B_ONLY = "#e34948"

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_MUTED = "#52514e"
GRID = "#e4e3de"


def load_single(path: Path):
    """Load an RTTM assumed to hold exactly one recording."""
    annotations = load_rttm(str(path))
    if not annotations:
        raise SystemExit(f"empty RTTM: {path}")
    return next(iter(annotations.values()))


def mmss(seconds: float) -> str:
    """Format seconds as mm:ss for axis ticks and file names."""
    return f"{int(seconds) // 60:02d}:{int(seconds) % 60:02d}"


def speaker_colors(ann_a, ann_b) -> tuple[dict, dict]:
    """Assign one color per speaker identity, shared across the two systems.

    The DER optimal mapping tells us which of B's labels corresponds to which
    of A's; matched pairs get the same hue so that a speaker swap between the
    systems is visible as a color change rather than a label change.

    Returns:
        ``(colors_a, colors_b)``, each mapping label -> hex color.
    """
    mapping = DiarizationErrorRate().optimal_mapping(ann_a, ann_b)  # b_label -> a_label

    a_labels = sorted(ann_a.labels(), key=lambda x: -ann_a.label_duration(x))
    colors_a = {lab: SPEAKER_COLORS[i % len(SPEAKER_COLORS)] for i, lab in enumerate(a_labels)}

    colors_b, spare = {}, len(a_labels)
    for lab in sorted(ann_b.labels(), key=lambda x: -ann_b.label_duration(x)):
        matched = mapping.get(lab)
        if matched in colors_a:
            colors_b[lab] = colors_a[matched]
        else:
            colors_b[lab] = SPEAKER_COLORS[spare % len(SPEAKER_COLORS)]
            spare += 1
    return colors_a, colors_b


def diff_tracks(ann_a, ann_b) -> dict[str, Timeline]:
    """Collapse both systems to speech and split the union three ways."""
    sa, sb = ann_a.get_timeline().support(), ann_b.get_timeline().support()
    return {
        "both": sa.crop(sb).support(),
        "a_only": sa.extrude(sb).support(),
        "b_only": sb.extrude(sa).support(),
    }


def bars(ax, segments, y, height, color, window: Segment, min_width: float) -> None:
    """Draw segments clipped to ``window`` as one horizontal lane.

    ``min_width`` widens sub-pixel segments so they stay visible; pass 0.0 for
    a true-scale plot.
    """
    spans = []
    for seg in segments:
        start, end = max(seg.start, window.start), min(seg.end, window.end)
        if end <= start:
            continue
        spans.append((start, max(end - start, min_width)))
    if spans:
        ax.broken_barh(spans, (y, height), facecolors=color, edgecolors="none")


def style_axis(ax, window: Segment, ticks: float) -> None:
    """Apply the recessive grid / tick treatment shared by both figure kinds."""
    ax.set_xlim(window.start, window.end)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)

    tick = window.start - (window.start % ticks)
    positions = []
    while tick <= window.end:
        if tick >= window.start:
            positions.append(tick)
        tick += ticks
    ax.set_xticks(positions)
    ax.set_xticklabels([mmss(t) for t in positions], fontsize=8, color=INK_MUTED)
    ax.tick_params(axis="x", length=3, color=GRID)
    ax.grid(axis="x", color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


def legend_handles(colors_a, colors_b, label_a, label_b, mapping):
    """Speaker swatches (matched speakers listed once) plus the diff key."""
    handles, seen = [], set()
    for lab, color in colors_a.items():
        partner = [b for b, a in mapping.items() if a == lab]
        name = f"{label_a} {lab}" + (f"  =  {label_b} {partner[0]}" if partner else "  (unmatched)")
        handles.append(mpatches.Patch(facecolor=color, label=name))
        seen.add(color)
    for lab, color in colors_b.items():
        if color not in seen:
            handles.append(mpatches.Patch(facecolor=color, label=f"{label_b} {lab}  (unmatched)"))
            seen.add(color)
    handles += [
        mpatches.Patch(facecolor=COLOR_BOTH, label="diff: both detect speech"),
        mpatches.Patch(facecolor=COLOR_A_ONLY, label=f"diff: {label_a} only"),
        mpatches.Patch(facecolor=COLOR_B_ONLY, label=f"diff: {label_b} only"),
    ]
    return handles


def plot_overview(ann_a, ann_b, colors_a, colors_b, tracks, args, out_path: Path) -> None:
    """Whole recording, folded into stacked row-blocks."""
    extent = max(ann_a.get_timeline().extent().end, ann_b.get_timeline().extent().end)
    duration = args.duration or extent
    rows = args.overview_rows
    span = duration / rows

    # Widen anything narrower than a pixel, or it silently disappears.
    axes_px = args.width * args.dpi * 0.85
    min_width = span / axes_px

    fig, axes = plt.subplots(
        rows, 1, figsize=(args.width, 1.55 * rows + 2.2), dpi=args.dpi, facecolor=SURFACE
    )
    for i, ax in enumerate(axes):
        window = Segment(i * span, (i + 1) * span)
        for lab, color in colors_a.items():
            bars(ax, ann_a.label_timeline(lab), 2.35, 0.6, color, window, min_width)
        for lab, color in colors_b.items():
            bars(ax, ann_b.label_timeline(lab), 1.55, 0.6, color, window, min_width)
        bars(ax, tracks["both"], 0.75, 0.5, COLOR_BOTH, window, min_width)
        bars(ax, tracks["a_only"], 0.75, 0.5, COLOR_A_ONLY, window, min_width)
        bars(ax, tracks["b_only"], 0.75, 0.5, COLOR_B_ONLY, window, min_width)

        ax.set_ylim(0.55, 3.15)
        ax.set_yticks([2.65, 1.85, 1.0])
        ax.set_yticklabels([args.label_a, args.label_b, "diff"], fontsize=9, color=INK)
        style_axis(ax, window, ticks=max(30.0, round(span / 10 / 30) * 30))

    speech_a = sum(s.duration for s in ann_a.get_timeline().support())
    speech_b = sum(s.duration for s in ann_b.get_timeline().support())
    fig.suptitle(
        f"{args.recording_id} — speech coverage, {args.label_a} vs {args.label_b}",
        fontsize=13, color=INK, x=0.012, ha="left", y=0.995,
    )
    fig.text(
        0.012, 0.968,
        f"{duration:.0f}s total   ·   {args.label_a} {speech_a:.0f}s speech "
        f"({100 * speech_a / duration:.0f}%)   ·   {args.label_b} {speech_b:.0f}s speech "
        f"({100 * speech_b / duration:.0f}%)   ·   overview only: segments below "
        f"{min_width:.2f}s are widened to stay visible, so widths here are not to scale",
        fontsize=8.5, color=INK_MUTED, ha="left",
    )
    mapping = DiarizationErrorRate().optimal_mapping(ann_a, ann_b)
    fig.legend(
        handles=legend_handles(colors_a, colors_b, args.label_a, args.label_b, mapping),
        loc="lower left", bbox_to_anchor=(0.012, 0.0), ncol=3, frameon=False,
        fontsize=8.5, labelcolor=INK_MUTED,
    )
    fig.tight_layout(rect=(0.0, 0.075, 1.0, 0.955))
    fig.savefig(out_path, facecolor=SURFACE)
    plt.close(fig)
    print(f"[ok] {out_path}")


def plot_zoom(ann_a, ann_b, colors_a, colors_b, tracks, window, args, out_path: Path) -> None:
    """One window at true scale, one lane per speaker."""
    a_labels = sorted(ann_a.labels(), key=lambda x: -ann_a.label_duration(x))
    b_labels = sorted(ann_b.labels(), key=lambda x: -ann_b.label_duration(x))

    lanes, y = [], 0.0
    for lab in reversed(b_labels):
        lanes.append((y, f"{lab}", colors_b[lab], ann_b.label_timeline(lab)))
        y += 1.0
    y += 0.6
    for lab in reversed(a_labels):
        lanes.append((y, f"{lab}", colors_a[lab], ann_a.label_timeline(lab)))
        y += 1.0

    height = 0.34 * (len(lanes) + 3) + 1.5
    fig, ax = plt.subplots(figsize=(args.width, height), dpi=args.dpi, facecolor=SURFACE)
    fig.subplots_adjust(left=0.135, right=0.995, top=0.88, bottom=0.13)

    for y0, _, color, timeline in lanes:
        bars(ax, timeline, y0 + 0.2, 0.6, color, window, 0.0)

    diff_y = -1.5
    bars(ax, tracks["both"], diff_y, 0.6, COLOR_BOTH, window, 0.0)
    bars(ax, tracks["a_only"], diff_y, 0.6, COLOR_A_ONLY, window, 0.0)
    bars(ax, tracks["b_only"], diff_y, 0.6, COLOR_B_ONLY, window, 0.0)

    top = y + 0.4
    bottom = diff_y - 0.6
    ax.set_ylim(bottom, top)
    ax.set_yticks([y0 + 0.5 for y0, *_ in lanes] + [diff_y + 0.3])
    ax.set_yticklabels([lab for _, lab, *_ in lanes] + ["diff"], fontsize=9, color=INK)

    # System names sit outside the tick labels, in axes coordinates, so they
    # cannot collide with the speaker labels however long those get.
    def system_label(text: str, y_lo: float, y_hi: float) -> None:
        centre = ((y_lo + y_hi) / 2 - bottom) / (top - bottom)
        ax.text(-0.115, centre, text, transform=ax.transAxes, fontsize=10, color=INK,
                ha="center", va="center", weight="bold", rotation=90)

    system_label(args.label_b, lanes[0][0], lanes[len(b_labels) - 1][0] + 1.0)
    system_label(args.label_a, lanes[len(b_labels)][0], lanes[-1][0] + 1.0)
    ax.axhline(lanes[len(b_labels)][0] - 0.3, color=GRID, linewidth=1.0)

    style_axis(ax, window, ticks=max(5.0, round((window.end - window.start) / 12 / 5) * 5))
    ax.set_title(
        f"{args.recording_id}   {mmss(window.start)}–{mmss(window.end)}  (true scale)",
        fontsize=12, color=INK, loc="left", pad=10,
    )
    fig.savefig(out_path, facecolor=SURFACE)
    plt.close(fig)
    print(f"[ok] {out_path}")


def pick_windows(tracks, args) -> list[Segment]:
    """Windows centred on the longest B-only stretches, i.e. peak disagreement."""
    if args.zoom:
        out = []
        for spec in args.zoom:
            start, end = (float(x) for x in spec.split(":"))
            out.append(Segment(start, end))
        return out

    half = args.zoom_window / 2
    chosen: list[Segment] = []
    for seg in sorted(tracks["b_only"], key=lambda s: -s.duration):
        centre = seg.middle
        window = Segment(max(0.0, centre - half), max(0.0, centre - half) + args.zoom_window)
        if any(window.intersects(w) for w in chosen):
            continue
        chosen.append(window)
        if len(chosen) >= args.num_zooms:
            break
    return chosen


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--rttm-a", type=Path, required=True, help="First system's RTTM.")
    ap.add_argument("--rttm-b", type=Path, required=True, help="Second system's RTTM.")
    ap.add_argument("--label-a", default="system A")
    ap.add_argument("--label-b", default="system B")
    ap.add_argument("--out-dir", type=Path, default=Path("reports/timeline"))
    ap.add_argument("--recording-id", default=None, help="Defaults to the RTTM stem.")
    ap.add_argument("--duration", type=float, default=None,
                    help="Recording length in seconds; defaults to the annotated extent.")
    ap.add_argument("--overview-rows", type=int, default=6,
                    help="Row-blocks the overview is folded into (default 6).")
    ap.add_argument("--zoom", action="append", default=None, metavar="START:END",
                    help="Explicit zoom window in seconds; repeatable. "
                         "Default: auto-pick the biggest disagreements.")
    ap.add_argument("--zoom-window", type=float, default=60.0)
    ap.add_argument("--num-zooms", type=int, default=4)
    ap.add_argument("--width", type=float, default=16.0, help="Figure width in inches.")
    ap.add_argument("--dpi", type=int, default=200)
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    args.recording_id = args.recording_id or args.rttm_a.stem

    ann_a, ann_b = load_single(args.rttm_a), load_single(args.rttm_b)
    colors_a, colors_b = speaker_colors(ann_a, ann_b)
    tracks = diff_tracks(ann_a, ann_b)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_overview(ann_a, ann_b, colors_a, colors_b, tracks, args,
                  args.out_dir / f"{args.recording_id}_overview.png")
    for window in pick_windows(tracks, args):
        plot_zoom(ann_a, ann_b, colors_a, colors_b, tracks, window, args,
                  args.out_dir / f"{args.recording_id}_zoom_{mmss(window.start).replace(':', '')}.png")

    for name, key in (("both agree", "both"), (f"{args.label_a} only", "a_only"),
                      (f"{args.label_b} only", "b_only")):
        tl = tracks[key]
        print(f"[stat] {name:22s} {sum(s.duration for s in tl):8.1f}s  in {len(tl):5d} regions")


if __name__ == "__main__":
    main()
