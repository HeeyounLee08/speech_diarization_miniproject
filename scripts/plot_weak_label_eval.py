#!/usr/bin/env python3
"""Visualize the weak-label interval evaluation produced by eval_weak_label_sets.py.

    python scripts/plot_weak_label_eval.py \
        --csv "data/REC_ID_weak_label.csv" \
        --rttm outputs/wavlm_eend_rttm/val_rttm/REC_ID.rttm \
        --rttm outputs/community1_rttm/REC_ID.rttm \
        --out-dir reports/weak_label_eval

Emits, per system:

``<system>_timeline.png``
    The structural view.  One lane per annotated speaker ID; the pale wash marks
    where the weak label says that ID is present, the solid bar marks where the
    system's matched cluster actually speaks.  Wash without bar = a missed
    speaker (FN); bar without wash = a spurious one (FP).  Unmapped clusters get
    their own gray lanes at the bottom.

``<system>_interval_matrix.png``
    Metric 1 in full.  Rows are annotated intervals, columns are speaker IDs;
    every cell is hit / missed / spurious, with the detected seconds printed in
    it, and per-interval P/R/F1 plus the subset test in the right margin.

``<system>_consistency.png``
    Metric 2.  One stacked bar per single-speaker occurrence of an ID, split by
    system cluster.  If the same ID keeps drawing the same color across its
    occurrences, the system's IDs are consistent across intervals.

and, when more than one RTTM is given, ``summary.png`` comparing the systems.

Colors are the validated categorical palette (identity), with the fixed status
palette for hit/missed/spurious -- every mark is also direct-labeled, so no
meaning rests on hue alone.

READ-ONLY: reads the CSV and the RTTMs, writes only PNGs under --out-dir.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_weak_label_sets import (  # noqa: E402
    consistency,
    evaluate,
    load_intervals,
    load_rttm,
)

#: The validated categorical palette, in its fixed slot order (never cycled).
#: Identity only -- speaker IDs and clusters; status never borrows from here.
SERIES_LIGHT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
SERIES_DARK = ["#3987e5", "#d95926", "#199e70", "#c98500",
               "#d55181", "#008300", "#9085e9", "#e66767"]

#: Status palette (fixed in both modes), always shipped with a glyph + label.
GOOD, WARNING, CRITICAL = "#0ca30c", "#fab219", "#d03b3b"

THEME = {
    "light": dict(surface="#fcfcfb", plane="#f9f9f7", ink="#0b0b0b", ink2="#52514e",
                  muted="#898781", grid="#e1e0d9", axis="#c3c2b7", wash="#e6e5df",
                  series=SERIES_LIGHT, spare="#898781"),
    "dark": dict(surface="#1a1a19", plane="#0d0d0d", ink="#ffffff", ink2="#c3c2b7",
                 muted="#898781", grid="#2c2c2a", axis="#383835", wash="#2c2c2a",
                 series=SERIES_DARK, spare="#898781"),
}


def mmss(seconds: float) -> str:
    return f"{int(seconds) // 60:02d}:{int(seconds) % 60:02d}"


def style(t: dict) -> None:
    plt.rcParams.update({
        "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "figure.facecolor": t["plane"],
        "axes.facecolor": t["surface"],
        "savefig.facecolor": t["plane"],
        "text.color": t["ink"],
        "axes.labelcolor": t["ink2"],
        "xtick.color": t["muted"],
        "ytick.color": t["muted"],
        "axes.edgecolor": t["axis"],
        "axes.linewidth": 0.8,
        "xtick.major.size": 3,
        "ytick.major.size": 0,
        "font.size": 9,
    })


def entity_colors(names: list[str], t: dict) -> dict[str, str]:
    """Fixed slot per entity, assigned by sorted name so a color never moves.

    Past the eight validated slots the palette is not extended (a generated 9th
    hue is indistinguishable under CVD); the tail takes a neutral gray and
    leans on its always-present direct label.
    """
    out = {}
    for i, n in enumerate(sorted(names)):
        out[n] = t["series"][i] if i < len(t["series"]) else t["spare"]
    return out


def ink_on(hex_color: str) -> str:
    """Readable ink for a label sitting on top of a filled mark."""
    r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
    lum = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    return "#0b0b0b" if lum > 0.42 else "#ffffff"


def subtitle(ax, text: str, t: dict, pad_pt: float = 14) -> None:
    """One line of context under the title, placed in points so it never
    collides with the title or with axis labels parked on top."""
    ax.annotate(text, xy=(0, 1), xycoords="axes fraction",
                xytext=(0, pad_pt), textcoords="offset points",
                ha="left", va="bottom", fontsize=9, color=t["muted"])


def bare(ax, t: dict, keep_bottom: bool = True) -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_visible(keep_bottom)
    ax.spines["bottom"].set_color(t["axis"])
    ax.tick_params(length=3 if keep_bottom else 0)


def timespan(intervals) -> tuple[float, float]:
    return min(i["start"] for i in intervals), max(i["end"] for i in intervals)


# --------------------------------------------------------------------------- #
# Figure 1 -- structural timeline
# --------------------------------------------------------------------------- #
def fig_timeline(intervals, segs, res, name: str, rec: str, out: Path, t: dict) -> None:
    cl2ann = res["mapping"]
    ann2cl = {a: c for c, a in cl2ann.items()}
    ann_ids = res["ann_ids"]
    span = (min(i["start"] for i in intervals), max(i["end"] for i in intervals))
    unmapped = [c for c in res["unmapped_clusters"]
                if any(lab == c and e > span[0] and s < span[1] for s, e, lab in segs)]
    colors = entity_colors(ann_ids, t)

    by_label: dict[str, list] = {}
    for s, e, lab in segs:
        by_label.setdefault(lab, []).append((s, e))

    lanes = [(a, "ann") for a in ann_ids] + [(c, "unmapped") for c in unmapped]
    t0, t1 = timespan(intervals)
    #: sub-pixel segments are widened to stay visible -- presence is faithful,
    #: individual widths at this zoom are not.
    thin = (t1 - t0) / 1400.0
    width = min(24.0, max(11.0, (t1 - t0) / 34.0))
    height = 1.9 + 0.42 * len(lanes)
    fig, ax = plt.subplots(figsize=(width, height))
    style(t)
    fig.patch.set_facecolor(t["plane"])
    ax.set_facecolor(t["surface"])

    # interval boundaries: solid hairlines, one shade off the surface
    for itv in intervals:
        for x in (itv["start"], itv["end"]):
            ax.axvline(x, color=t["grid"], lw=0.8, zorder=0)

    for y, (key, kind) in enumerate(reversed(lanes)):
        if kind == "ann":
            col = colors[key]
            # annotated presence
            for itv, r in zip(intervals, res["rows"]):
                if key not in itv["id_set"]:
                    continue
                ax.add_patch(mpatches.Rectangle(
                    (itv["start"], y - 0.34), itv["dur"], 0.68,
                    facecolor=t["wash"], edgecolor="none", zorder=1))
                if key in r["missed"]:
                    ax.text((itv["start"] + itv["end"]) / 2, y, "✗",
                            color=CRITICAL, ha="center", va="center",
                            fontsize=11, fontweight="bold", zorder=5)
            # system detection (the cluster this ID was matched to)
            cl = ann2cl.get(key)
            for s, e in by_label.get(cl, []):
                ax.add_patch(mpatches.Rectangle((s, y - 0.16), max(e - s, thin), 0.32,
                                                facecolor=col, edgecolor="none", zorder=3))
            for itv, r in zip(intervals, res["rows"]):
                if key in r["spurious"]:
                    ax.text((itv["start"] + itv["end"]) / 2, y + 0.30, "!",
                            color=WARNING, ha="center", va="center",
                            fontsize=12, fontweight="bold", zorder=5)
        else:
            for s, e in by_label.get(key, []):
                ax.add_patch(mpatches.Rectangle((s, y - 0.16), max(e - s, thin), 0.32,
                                                facecolor=t["spare"], edgecolor="none",
                                                hatch="///", zorder=3))

    labels = []
    for key, kind in reversed(lanes):
        if kind == "ann":
            cl = ann2cl.get(key)
            labels.append(f"{key}  ← {cl}" if cl else f"{key}  (no cluster)")
        else:
            labels.append(f"{key}  (unmapped)")
    ax.set_yticks(range(len(lanes)))
    ax.set_yticklabels(labels, fontsize=9, color=t["ink"])
    ax.set_ylim(-0.7, len(lanes) - 0.3)
    ax.set_xlim(t0, t1)
    ticks = ax.get_xticks()
    ax.set_xticks([x for x in ticks if t0 <= x <= t1])
    ax.set_xticklabels([mmss(x) for x in ax.get_xticks()])
    ax.set_xlabel("time (mm:ss)", color=t["ink2"])
    bare(ax, t)

    m = res["micro"]
    ax.set_title(f"{rec} · {name} — annotated speaker presence vs. system detection",
                 loc="left", fontsize=12, color=t["ink"], pad=30)
    subtitle(ax, f"micro P {m['precision']:.2f} · R {m['recall']:.2f} · F1 {m['f1']:.2f}"
                 f"   –   lane = one annotated ID, matched to one cluster "
                 f"by global Hungarian mapping", t)

    fig.legend(handles=[
        mpatches.Patch(facecolor=t["wash"], label="annotated as present (weak label)"),
        mpatches.Patch(facecolor=t["series"][0], label="system speech, matched cluster"),
        mpatches.Patch(facecolor=t["spare"], hatch="///", label="unmapped cluster"),
        mpatches.Patch(facecolor="none", edgecolor="none", label="✗ missed speaker (FN)"),
        mpatches.Patch(facecolor="none", edgecolor="none", label="!  spurious speaker (FP)"),
    ], loc="lower left", bbox_to_anchor=(0.005, 0.0), ncol=5, frameon=False,
        fontsize=8.5, labelcolor=t["ink2"], handlelength=1.6, columnspacing=1.4)

    fig.tight_layout(rect=(0, 0.055, 1, 1))
    path = out / f"{rec}_{name}_timeline.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    print(f"  wrote {path}")


# --------------------------------------------------------------------------- #
# Figure 2 -- interval x speaker matrix
# --------------------------------------------------------------------------- #
def fig_matrix(res, name: str, rec: str, out: Path, t: dict) -> None:
    rows = res["rows"]
    extra = sorted({s for r in rows for s in r["spurious"] if s.startswith("?")})
    cols = res["ann_ids"] + extra
    ncol, nrow = len(cols), len(rows)

    fig, ax = plt.subplots(figsize=(max(9.0, 1.35 * ncol + 6.0), 1.9 + 0.52 * nrow))
    style(t)
    fig.patch.set_facecolor(t["plane"])
    ax.set_facecolor(t["surface"])

    for ri, r in enumerate(rows):
        y = nrow - 1 - ri
        for ci, c in enumerate(cols):
            ann = c in r["ann"]
            det = c in r["pred"]
            dur = r["cluster_dur"].get(  # seconds for the cluster behind this name
                {v: k for k, v in res["mapping"].items()}.get(c, c.lstrip("?")), None)
            if ann and det:
                face, glyph, ink = GOOD, "✓", "#ffffff"
            elif ann and not det:
                face, glyph, ink = CRITICAL, "✗", "#ffffff"
            elif det:
                face, glyph, ink = WARNING, "!", "#3a2c00"
            else:
                face, glyph, ink = None, "", t["muted"]
            # 2px surface gap between cells instead of borders
            if face:
                ax.add_patch(mpatches.FancyBboxPatch(
                    (ci + 0.035, y + 0.06), 0.93, 0.88,
                    boxstyle="round,pad=0,rounding_size=0.06",
                    facecolor=face, edgecolor="none"))
                txt = f"{glyph}  {dur:.0f}s" if dur else glyph
                ax.text(ci + 0.5, y + 0.5, txt, ha="center", va="center",
                        fontsize=9.5, fontweight="bold", color=ink)
            else:
                ax.add_patch(mpatches.Rectangle((ci + 0.035, y + 0.06), 0.93, 0.88,
                                                facecolor=t["surface"],
                                                edgecolor=t["grid"], lw=0.8))
        # right margin: the per-interval scores
        ax.text(ncol + 0.35, y + 0.5, f"{r['precision']:.2f}", ha="center", va="center",
                fontsize=9, color=t["ink2"])
        ax.text(ncol + 1.05, y + 0.5, f"{r['recall']:.2f}", ha="center", va="center",
                fontsize=9, color=t["ink2"])
        ax.text(ncol + 1.75, y + 0.5, f"{r['f1']:.2f}", ha="center", va="center",
                fontsize=9, color=t["ink"], fontweight="bold")
        ax.text(ncol + 2.55, y + 0.5, "✓" if r["subset"] else "✗",
                ha="center", va="center", fontsize=10,
                color=GOOD if r["subset"] else CRITICAL, fontweight="bold")

    ax.set_xlim(0, ncol + 3.0)
    ax.set_ylim(0, nrow + 0.15)
    ax.set_xticks([c + 0.5 for c in range(ncol)] + [ncol + 0.35, ncol + 1.05, ncol + 1.75, ncol + 2.55])
    ax.set_xticklabels(cols + ["P", "R", "F1", "⊆ ann"], fontsize=9, color=t["ink"])
    ax.xaxis.set_ticks_position("top")
    ax.set_yticks([nrow - 1 - i + 0.5 for i in range(nrow)])
    ax.set_yticklabels(
        [f"{mmss(r['start'])}–{mmss(r['end'])}  ({len(r['ann'])} spk)" for r in rows],
        fontsize=9, color=t["ink"])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)

    m, M = res["micro"], res["macro"]
    n = res["n_intervals"]
    ax.set_title(f"{rec} · {name} — interval-level speaker-set match",
                 loc="left", fontsize=12, color=t["ink"], pad=48)
    subtitle(ax, f"micro P {m['precision']:.2f} / R {m['recall']:.2f} / F1 {m['f1']:.2f}"
                 f"   ·   macro F1 {M['f1']:.2f}"
                 f"   ·   predicted ⊆ annotated in {res['n_subset']}/{n}"
                 f"   ·   exact set match {res['n_exact']}/{n}"
                 f"   ·   missed {m['fn']} · spurious {m['fp']}", t, pad_pt=30)

    fig.legend(handles=[
        mpatches.Patch(facecolor=GOOD, label="✓ hit — annotated & detected (TP)"),
        mpatches.Patch(facecolor=CRITICAL, label="✗ missed — annotated, not detected (FN)"),
        mpatches.Patch(facecolor=WARNING, label="!  spurious — detected, not annotated (FP)"),
    ], loc="lower left", bbox_to_anchor=(0.005, 0.0), ncol=3, frameon=False,
        fontsize=8.5, labelcolor=t["ink2"], handlelength=1.6)

    fig.tight_layout(rect=(0, 0.05, 1, 1))
    path = out / f"{rec}_{name}_interval_matrix.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    print(f"  wrote {path}")


# --------------------------------------------------------------------------- #
# Figure 3 -- cross-interval ID consistency
# --------------------------------------------------------------------------- #
def fig_consistency(cons, res, name: str, rec: str, out: Path, t: dict) -> None:
    speakers = cons["speakers"]
    if not speakers:
        print("  [skip] no single-speaker intervals -> no consistency figure")
        return
    clusters = sorted({c for v in speakers.values() for o in v["occurrences"] for c in o["dist"]})
    colors = entity_colors(clusters, t)

    n_bars = sum(len(v["occurrences"]) for v in speakers.values())
    # one unit per occurrence, one more per speaker heading
    units = n_bars + 1.35 * len(speakers)
    fig, ax = plt.subplots(figsize=(11.5, 1.7 + 0.34 * units))
    style(t)
    fig.patch.set_facecolor(t["plane"])
    ax.set_facecolor(t["surface"])

    y, yticks, ylabels, group_marks = 0.0, [], [], []
    gap = 0.006  # 2px-equivalent surface gap between stacked segments
    for spk, v in speakers.items():
        # speaker heading sits on its own line above the group's bars
        ax.text(0.0, y, spk, ha="left", va="center", fontsize=10.5,
                color=t["ink"], fontweight="bold")
        y += 0.75
        top = y
        for o in v["occurrences"]:
            total = sum(o["dist"].values())
            if total <= 0:
                ax.text(0.004, y, "no speech detected in this interval", va="center",
                        ha="left", fontsize=9, color=CRITICAL, fontweight="bold")
            left = 0.0
            for c, d in o["dist"].items():
                w = d / total if total else 0.0
                ax.add_patch(mpatches.Rectangle((left, y - 0.21), max(w - gap, 0.001), 0.42,
                                                facecolor=colors[c], edgecolor="none"))
                if w > 0.13:
                    ax.text(left + w / 2, y, c, ha="center", va="center", fontsize=8.5,
                            color=ink_on(colors[c]), fontweight="bold")
                left += w
            yticks.append(y)
            ylabels.append(f"{mmss(o['start'])}–{mmss(o['end'])}  ({o['total_dur']:.0f}s)")
            y += 1.0
        group_marks.append((spk, top, y - 1.0, v))
        y += 0.6

    for spk, top, bottom, v in group_marks:
        mid = (top + bottom) / 2
        if v["n_with_speech"] >= 2:
            note = (f"consistency {v['interval_consistency']:.2f}  ·  "
                    f"purity {v['duration_purity']:.2f}")
            col = GOOD if v["interval_consistency"] == 1.0 else CRITICAL
            mark = "✓ same cluster" if v["interval_consistency"] == 1.0 else "✗ switches cluster"
            ax.text(1.015, mid, f"{mark}\n{note}", ha="left", va="center", fontsize=8.5,
                    color=col, transform=ax.get_yaxis_transform())
        else:
            why = ("single occurrence\n(not scored)" if v["n_intervals"] < 2 else
                   f"only {v['n_with_speech']} of {v['n_intervals']} occurrences\n"
                   f"have speech (not scored)")
            ax.text(1.015, mid, why, ha="left", va="center",
                    fontsize=8.5, color=t["muted"], transform=ax.get_yaxis_transform())

    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=8.5, color=t["ink2"])
    ax.set_ylim(y - 0.9, -0.9)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "25", "50", "75", "100%"])
    ax.set_xlabel("share of the interval's detected speech time, by system cluster", color=t["ink2"])
    bare(ax, t)

    head = (f"micro consistency {cons['micro_interval_consistency']:.2f} over "
            f"{cons['n_speakers_multi_interval']} recurring ID(s)"
            if cons["n_speakers_multi_interval"] else
            "no annotated ID recurs in 2+ single-speaker intervals with detected speech — "
            "consistency undefined")
    ax.set_title(f"{rec} · {name} — cross-interval ID consistency "
                 f"(single-speaker intervals)", loc="left", fontsize=12, color=t["ink"], pad=26)
    subtitle(ax, head, t)

    fig.legend(handles=[mpatches.Patch(facecolor=colors[c], label=c) for c in clusters],
               loc="lower left", bbox_to_anchor=(0.005, 0.0), ncol=min(len(clusters), 8),
               frameon=False, fontsize=8.5, labelcolor=t["ink2"], handlelength=1.6)
    fig.tight_layout(rect=(0.02, 0.05, 0.86, 1))
    path = out / f"{rec}_{name}_consistency.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    print(f"  wrote {path}")


# --------------------------------------------------------------------------- #
# Figure 4 -- system comparison
# --------------------------------------------------------------------------- #
def _bars(ax, results, metrics, getval, t, colors, fmt="{:.2f}", note=None):
    """One grouped-bar panel on a 0–1 axis, every bar direct-labeled."""
    w = 0.8 / len(results)
    for si, item in enumerate(results):
        name = item[0]
        vals = [getval(item, m) for m in metrics]
        xs = [i - 0.4 + w * (si + 0.5) for i in range(len(metrics))]
        ax.bar(xs, [v if v is not None else 0.0 for v in vals],
               width=w * 0.62, color=colors[name], label=name, zorder=3)
        for x, v, m in zip(xs, vals, metrics):
            txt = "n/a" if v is None else (note(item, m) if note and note(item, m)
                                           else fmt.format(v))
            ax.text(x, (v or 0.0) + 0.025, txt, ha="center", fontsize=8.5, color=t["ink2"])
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(metrics, fontsize=9, color=t["ink"])
    ax.set_ylim(0, 1.14)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.grid(axis="y", color=t["grid"], lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    bare(ax, t)


def fig_summary(results, rec: str, out: Path, t: dict) -> None:
    """Three panels, because the measures are not interchangeable.

    Left, the identity metrics: they depend on the 1:1 cluster -> ID matching, so
    they carry a hard recall ceiling (drawn on the micro-R bar) and they punish a
    system for emitting more speech.  Middle, the speaker-count metrics: no
    mapping, so they stay valid when the system has far fewer clusters than the
    recording has speakers.  Right, count MAE, which is lower-is-better and gets
    its own axis rather than being mixed into a 0-1 "higher is better" panel --
    with the constant-predictor baseline drawn in, because on a broadcast full of
    single-speaker intervals that baseline is hard to beat and a system that
    loses to it has demonstrated nothing.
    """
    ident = ["micro P", "micro R", "micro F1", "macro F1", "⊆ annotated", "ID consistency"]
    cnt = ["exact\n(raw)", "exact\n(balanced)", "'many' bound\nsatisfied"]

    style(t)
    fig = plt.figure(figsize=(15.0, 5.2))   # plain figure: add_gridspec owns the axes
    gs = fig.add_gridspec(1, 3, width_ratios=[3.15, 1.6, 0.85], wspace=0.22,
                          left=0.045, right=0.995, top=0.80, bottom=0.11)
    axI, axC, axM = (fig.add_subplot(gs[0, i]) for i in range(3))
    fig.patch.set_facecolor(t["plane"])
    for ax in (axI, axC, axM):
        ax.set_facecolor(t["surface"])

    names = [n for n, _, _ in results]
    colors = entity_colors(names, t)

    def ident_val(item, m):
        _, res, cons = item
        return {
            "micro P": res["micro"]["precision"], "micro R": res["micro"]["recall"],
            "micro F1": res["micro"]["f1"], "macro F1": res["macro"]["f1"],
            "⊆ annotated": res["subset_rate"],
            "ID consistency": (cons["micro_interval_consistency"]
                               if cons["n_speakers_multi_interval"] else None),
        }[m]

    def ident_note(item, m):
        cons = item[2]
        if m == "ID consistency" and cons["n_speakers_multi_interval"] < 3:
            return ("n/a" if not cons["n_speakers_multi_interval"]
                    else f"{cons['micro_interval_consistency']:.2f}*")
        return None

    def cnt_val(item, m):
        k = item[1]["count"]
        return {"exact\n(raw)": k["exact_rate"],
                "exact\n(balanced)": k["balanced_exact_rate"],
                "'many' bound\nsatisfied": k["censored_satisfied_rate"]}[m]

    _bars(axI, results, ident, ident_val, t, colors, note=ident_note)
    _bars(axC, results, cnt, cnt_val, t, colors)

    # recall ceiling: the bar can physically not go above this
    ceil = max(res["recall_ceiling"] for _, res, _ in results)
    axI.plot([0.6, 1.4], [ceil, ceil], color=CRITICAL, lw=1.6, ls=(0, (4, 2)), zorder=6)
    # sits in the empty band directly above the micro-R pair, so it cannot collide
    # with the neighbouring bars' value labels
    axI.annotate(f"recall ceiling {ceil:.2f} — the micro-R bar\n"
                 f"physically cannot rise above this", xy=(1.0, ceil),
                 xytext=(0, 16), textcoords="offset points", ha="center", va="bottom",
                 fontsize=8, color=CRITICAL, fontweight="bold", linespacing=1.35)

    # count MAE -- lower is better, so its own axis
    k0 = results[0][1]["count"]
    maes = [item[1]["count"]["mae"] for item in results]
    top = max(maes + [k0["baseline_mae"] or 0.0]) * 1.55   # headroom for the caption
    for si, item in enumerate(results):
        axM.bar([si], [item[1]["count"]["mae"]], width=0.42,
                color=colors[item[0]], zorder=3)
        axM.text(si, item[1]["count"]["mae"] + top * 0.02, f"{item[1]['count']['mae']:.2f}",
                 ha="center", fontsize=8.5, color=t["ink2"])
    if k0["baseline_mae"] is not None:
        axM.axhline(k0["baseline_mae"], color=CRITICAL, lw=1.6, ls=(0, (4, 2)), zorder=6)
        # caption parked in the empty band above every bar, not across them
        axM.text(0.5, 0.995, f"dashed = baseline “always say {k0['baseline_best_k']}”"
                             f" ({k0['baseline_mae']:.2f})\na bar above it beats nothing",
                 transform=axM.transAxes, ha="center", va="top",
                 fontsize=8, color=CRITICAL, fontweight="bold", linespacing=1.35)
    axM.set_xticks(range(len(results)))
    axM.set_xticklabels(["count MAE\n(lower better)"] + [""] * (len(results) - 1),
                        fontsize=9, color=t["ink"])
    axM.set_xlim(-0.6, len(results) - 0.4)
    axM.set_ylim(0, top)
    axM.grid(axis="y", color=t["grid"], lw=0.8, zorder=0)
    axM.set_axisbelow(True)
    bare(axM, t)

    axI.set_title("identity — needs 1:1 cluster→ID matching", loc="left",
                  fontsize=10, color=t["ink2"], pad=8)
    axC.set_title("speaker count — mapping-free", loc="left",
                  fontsize=10, color=t["ink2"], pad=8)
    axM.set_title("count error", loc="left", fontsize=10, color=t["ink2"], pad=8)

    fig.suptitle(f"{rec} — weak-label evaluation, system comparison",
                 x=0.006, y=0.975, ha="left", fontsize=13, color=t["ink"])
    fig.text(0.006, 0.918,
             "left panel is capped by the recall ceiling and penalises a system for "
             "emitting more speech — read it with that caveat; the right two panels do not "
             "use the matching at all.  * = fewer than 3 recurring IDs, so barely sampled.",
             ha="left", va="top", fontsize=8.5, color=t["muted"])
    axI.legend(frameon=False, fontsize=9, labelcolor=t["ink2"], ncol=len(results),
               loc="lower left", bbox_to_anchor=(0.0, 1.06))

    path = out / f"{rec}_summary.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    print(f"  wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--rttm", required=True, action="append")
    ap.add_argument("--recording", default=None)
    ap.add_argument("--min-dur", type=float, default=0.5)
    ap.add_argument("--min-ratio", type=float, default=0.0)
    ap.add_argument("--out-dir", default="reports/weak_label_eval")
    ap.add_argument("--theme", choices=["light", "dark"], default="light")
    args = ap.parse_args()

    t = THEME[args.theme]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    intervals = load_intervals(args.csv, args.recording)
    rec = args.recording or intervals[0]["recording"] or "recording"

    results = []
    for rttm in args.rttm:
        name = Path(rttm).parent.name or Path(rttm).stem
        segs = load_rttm(rttm, args.recording)
        res = evaluate(intervals, segs, args.min_dur, args.min_ratio)
        cons = consistency(intervals, res.pop("per_interval_dur"), dict(res["mapping"]))
        print(f"{name}:")
        fig_timeline(intervals, segs, res, name, rec, out, t)
        fig_matrix(res, name, rec, out, t)
        fig_consistency(cons, res, name, rec, out, t)
        results.append((name, res, cons))

    if len(results) > 1:
        fig_summary(results, rec, out, t)


if __name__ == "__main__":
    main()
