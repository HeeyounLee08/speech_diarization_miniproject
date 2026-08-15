#!/usr/bin/env python3
"""Compare two or more systems chunk by chunk, from ``score_chunks.py`` output.

    python scripts/score_chunks.py --hypothesis-dir outputs/wavlm_eend_rttm/val_rttm \
                                   --out-dir reports/chunk_der
    python scripts/score_chunks.py --hypothesis-dir outputs/community1_rttm \
                                   --out-dir reports/chunk_der_community1
    python scripts/compare_chunk_der.py \
        --system diarizen=reports/chunk_der \
        --system community-1=reports/chunk_der_community1 \
        --out-dir reports/chunk_der_compare

The same command also compares *scoring conditions* rather than systems -- one
system scored with and without ``--merge-speakers``, which answers how much of
its error depends on a distinction the annotation makes:

    python scripts/score_chunks.py --out-dir reports/chunk_der
    python scripts/score_chunks.py --merge-speakers 'tv=(tv_.*|.*_tv)' \
                                   --out-dir reports/chunk_der_tvmerged
    python scripts/compare_chunk_der.py \
        --system strict=reports/chunk_der \
        --system tv-merged=reports/chunk_der_tvmerged \
        --out-dir reports/chunk_der_tvmerged_compare

This script does no scoring of its own -- it joins the ``chunk_der.json`` files
``score_chunks.py`` already wrote, on ``(recording, chunk)``.  Keeping the two
steps apart is the point: every run in the comparison is then guaranteed to
have been measured by one code path, and the join can *verify* that rather than
assume it.  Before comparing anything it checks that the runs used

  * the same reference directory and the same chunk definitions,
  * the same protocol -- collar, overlap handling, scorer, mapping scope,
  * the same set of chunks,

and that exactly one axis varies: either the hypothesis (a system comparison)
or the reference speaker merging (a condition comparison), never both, since a
difference that could come from either explains nothing.  A DER measured at
collar 0.25 is not comparable to one at collar 0.0, and silently subtracting
them would invent a result.

Outputs under ``--out-dir``:

``chunk_der_compare.csv``
    One row per chunk: reference speech, then DER and its three components for
    each system, then the delta between the first two.

``chunk_der_compare.png``
    Left: every chunk as one grouped bar per system, split into the DER
    components -- so a system that is worse *for a different reason* (miss
    rather than confusion) reads differently, not just longer.  Right: the
    per-chunk delta for the first two systems, a diverging bar around zero.

READ-ONLY: reads the report JSONs, writes only into --out-dir.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

#: Same component colours as score_chunks.py, deliberately: a reader moving
#: between the two reports should not have to relearn what orange means.
COLOR_MISS = "#2a78d6"
COLOR_FA = "#eb6834"
COLOR_CONF = "#4a3aa7"

#: Delta panel: the validated diverging pair.  Blue and red are opposite poles
#: around a zero that means "no difference"; they are the same two hues the
#: component palette uses for miss and (nearly) false alarm, which is safe here
#: because the two panels never share an axis or a legend.
COLOR_BETTER = "#2a78d6"
COLOR_WORSE = "#d03b3b"

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_MUTED = "#52514e"
GRID = "#e4e3de"

COMPONENTS = (("miss", "miss", COLOR_MISS),
              ("false_alarm", "false alarm", COLOR_FA),
              ("confusion", "confusion", COLOR_CONF))

#: Rows score_chunks.py adds as pooled summaries; they are not chunks and must
#: not become bars, or a recording would be counted twice in one figure.
POOLED = {"ALL CHUNKS", "OVERALL"}


def load_system(spec: str) -> Tuple[str, dict]:
    """Parse a ``label=path`` argument and read that system's chunk_der.json."""
    if "=" not in spec:
        raise SystemExit(f"--system expects label=path, got {spec!r}")
    label, path = spec.split("=", 1)
    path = Path(path)
    if path.is_dir():
        path = path / "chunk_der.json"
    if not path.exists():
        raise SystemExit(
            f"{path} not found -- run scripts/score_chunks.py for {label!r} first:\n"
            f"    python scripts/score_chunks.py --hypothesis-dir <rttm dir> "
            f"--out-dir {path.parent}"
        )
    return label.strip(), json.loads(path.read_text())


#: Protocol fields that decide what a DER number *means*.  Two runs that differ
#: on any of these are measuring different quantities and must never be
#: subtracted.  ``merged_reference_speakers`` is deliberately not here: varying
#: it is a legitimate comparison (see check_comparable).
HARD_PROTOCOL_FIELDS = ("collar", "overlap", "scorer", "mapping")


def check_comparable(systems: List[Tuple[str, dict]]) -> str:
    """Refuse to compare numbers that were not produced the same way.

    Two comparison axes are allowed, one at a time:

    ``system``
        Same reference under every protocol, different hypothesis directories.
        The usual question: which system is better.

    ``reference``
        Same hypothesis, different ``--merge-speakers`` rules.  Asks how much
        of a system's error depends on a distinction the annotation makes --
        e.g. whether two TV voices have to be told apart.

    ``factorial``
        Both axes vary, but every combination is present -- each system under
        each reference condition.  A full grid is fine: any single difference
        holds one axis fixed, so it is still attributable.  A *partial* grid is
        refused, because then some difference would mix the two.

    Returns which axis is in play.
    """
    base_label, base = systems[0]
    for label, payload in systems[1:]:
        for field in ("reference_dir", "chunks_dir"):
            if payload[field] != base[field]:
                raise SystemExit(
                    f"{label!r} was scored with {field}={payload[field]!r} but "
                    f"{base_label!r} used {base[field]!r} -- not comparable"
                )
        for field in HARD_PROTOCOL_FIELDS:
            if payload["protocol"].get(field) != base["protocol"].get(field):
                raise SystemExit(
                    f"{label!r} was scored with {field}={payload['protocol'].get(field)!r} "
                    f"but {base_label!r} used {base['protocol'].get(field)!r} -- these are "
                    f"different quantities, not two measurements of one\n"
                    "  re-run scripts/score_chunks.py with matching "
                    "--collar / --ignore-overlaps / --mapping"
                )

    cells = [(p["hypothesis_dir"], json.dumps(p["protocol"].get("merged_reference_speakers")))
             for _, p in systems]
    merges = {m for _, m in cells}
    hypotheses = {h for h, _ in cells}
    if len(merges) > 1 and len(hypotheses) > 1:
        expected = {(h, m) for h in hypotheses for m in merges}
        if set(cells) != expected or len(cells) != len(expected):
            missing = sorted(expected - set(cells))
            raise SystemExit(
                "these runs vary BOTH the hypothesis and the reference speaker merging "
                "without covering every combination, so some difference between them would "
                "mix the two axes and explain nothing.\n"
                f"  missing runs: {missing}\n"
                "  either vary one axis at a time, or pass the full grid"
            )
        return "factorial"
    return "reference" if len(merges) > 1 else "system"


def merge_effect_pairs(systems: List[Tuple[str, dict]]) -> List[Tuple[str, int, int]]:
    """In a factorial set, pair each hypothesis's unmerged run with its merged one.

    Returns ``[(system_name, baseline_index, merged_index), ...]`` so the merge
    effect can be shown per system, which is the only subtraction in a 2x2 that
    holds the other axis fixed.
    """
    by_hypothesis: Dict[str, Dict[bool, int]] = {}
    for i, (_, payload) in enumerate(systems):
        merged = payload["protocol"].get("merged_reference_speakers") is not None
        by_hypothesis.setdefault(payload["hypothesis_dir"], {})[merged] = i

    pairs = []
    for hypothesis, cells in by_hypothesis.items():
        if False in cells and True in cells:
            # Name the pair after what its two runs share.  The caller's own
            # labels ("diarizen-strict" / "diarizen-tvmerged") carry that in
            # their common prefix; the hypothesis directory is the fallback,
            # and it is usually the less recognisable of the two.
            a, b = systems[cells[False]][0], systems[cells[True]][0]
            prefix = "".join(x for x, y in zip(a, b) if x == y).rstrip("-_ .")
            pairs.append((prefix or Path(hypothesis).name, cells[False], cells[True]))
    return pairs


def chunk_rows(payload: dict, use_mapping: str = "primary") -> Dict[Tuple[str, str], dict]:
    """Index a run's real chunk rows by ``(recording, chunk)``.

    ``use_mapping="global"`` reads the recording-level-mapping rows that
    ``score_chunks.py --mapping both`` writes alongside the primary ones.  That
    is the column where a system's cross-chunk speaker identity shows up, so it
    is the one to compare when the question is about identity rather than about
    how well speakers were separated inside each chunk.
    """
    if use_mapping == "global":
        rows = payload.get("rows_global_mapping")
        if rows is None:
            raise SystemExit(
                "--use-mapping global needs a report written with "
                "'scripts/score_chunks.py --mapping both'; this one has no "
                "rows_global_mapping"
            )
    else:
        rows = payload["rows"]
    return {(r["recording_id"], r["chunk"]): r for r in rows if r["chunk"] not in POOLED}


def align(systems: List[Tuple[str, dict]], axis: str = "system",
          use_mapping: str = "primary") -> List[Tuple[str, str]]:
    """Keys present in every system, in the first system's order, with warnings."""
    indexed = [chunk_rows(p, use_mapping) for _, p in systems]
    shared = set(indexed[0])
    for idx in indexed[1:]:
        shared &= set(idx)

    for (label, _), idx in zip(systems, indexed):
        missing = sorted(set(idx) - shared)
        if missing:
            print(f"  [warn] chunks only in {label!r}, dropped from the comparison: {missing}")

    keys = [k for k in indexed[0] if k in shared]
    # Same chunk, same reference speech -- otherwise the two runs did not read
    # the same annotation and a delta between them is meaningless.  Merging
    # reference speakers is the one case where a change is expected: collapsing
    # two speakers who overlap each other folds that overlap into one speaker's
    # time, so the denominator legitimately shrinks.
    base = indexed[0]
    for (label, _), idx in zip(systems[1:], indexed[1:]):
        for key in keys:
            if abs(idx[key]["total_s"] - base[key]["total_s"]) > 0.01:
                message = (
                    f"chunk {key} holds {base[key]['total_s']}s of reference speech for "
                    f"{systems[0][0]!r} but {idx[key]['total_s']}s for {label!r}"
                )
                if axis == "reference":
                    print(f"  [warn] {message} -- expected from merging overlapping "
                          f"speakers; the two DERs have different denominators")
                else:
                    raise SystemExit(f"{message} -- the systems were scored against "
                                     "different references")
    return keys


def pooled(rows: List[dict]) -> dict:
    """Pool chunk rows by summing seconds -- the corpus-level DER, not a mean."""
    total = sum(r["total_s"] for r in rows)
    out = {"total_s": total}
    for field in ("miss_s", "false_alarm_s", "confusion_s"):
        out[field] = sum(r[field] for r in rows)
    for field, source in (("miss", "miss_s"), ("false_alarm", "false_alarm_s"),
                          ("confusion", "confusion_s")):
        out[field] = 100.0 * out[source] / total if total else None
    out["der"] = (out["miss"] + out["false_alarm"] + out["confusion"]) if total else None
    return out


def format_table(keys, systems, indexed) -> str:
    labels = [label for label, _ in systems]
    # Each system cell is "<DER>  (miss/FA/conf)"; the component group is a
    # fixed 19 characters, so the column only has to grow with the header text.
    width = max(len(l) for l in labels) + 21
    delta_header = f"Δ ({labels[1]}-{labels[0]})" if len(labels) >= 2 else ""
    delta_width = len(delta_header) + 2
    header = f"{'recording':<16}{'chunk':<24}{'ref_s':>8}"
    for label in labels:
        header += f"{label + ' DER (miss/FA/conf)':>{width}}"
    if len(labels) >= 2:
        header += f"{delta_header:>{delta_width}}"
    lines = [header, "-" * len(header)]

    def cell(row) -> str:
        if row["der"] is None:
            return f"{'n/a':>{width}}"
        return (f"{row['der']:>{width - 21}.2f}  "
                f"({row['miss']:5.2f}/{row['false_alarm']:5.2f}/{row['confusion']:5.2f})")

    for key in keys:
        rec, chunk = key
        base = indexed[0][key]
        line = f"{rec:<16}{chunk:<24}{base['total_s']:>8.1f}"
        for idx in indexed:
            line += cell(idx[key])
        if len(labels) >= 2:
            a, b = indexed[0][key]["der"], indexed[1][key]["der"]
            line += (f"{'-':>{delta_width}}" if a is None or b is None
                     else f"{b - a:>+{delta_width}.2f}")
        lines.append(line)

    lines.append("-" * len(header))
    totals = [pooled([idx[k] for k in keys]) for idx in indexed]
    line = f"{'OVERALL':<16}{'':<24}{totals[0]['total_s']:>8.1f}"
    for row in totals:
        line += cell(row)
    if len(labels) >= 2:
        line += f"{totals[1]['der'] - totals[0]['der']:>+{delta_width}.2f}"
    lines.append(line)
    return "\n".join(lines)


def plot_comparison(keys, systems, indexed, out_path: Path, width: float, dpi: int,
                    axis: str = "system") -> None:
    """Grouped component bars per chunk, plus the head-to-head delta."""
    labels = [label for label, _ in systems]
    n_sys = len(labels)
    # In a 2x2 the useful subtraction is the merge effect *within* each system;
    # in a plain comparison it is the head-to-head of the first two runs.  With
    # more than two runs and no grid there is no single defensible delta.
    pairs = merge_effect_pairs(systems) if axis == "factorial" else []
    show_delta = bool(pairs) if axis == "factorial" else n_sys == 2

    group_h = 0.30 * n_sys + 0.30           # inches per chunk group
    fig_h = 1.95 + group_h * len(keys)
    fig = plt.figure(figsize=(width, fig_h), dpi=dpi, facecolor=SURFACE)
    gs = fig.add_gridspec(1, 2 if show_delta else 1,
                          width_ratios=[2.6, 1] if show_delta else [1],
                          wspace=0.32, left=0.155, right=0.985,
                          top=1 - 1.25 / fig_h, bottom=0.62 / fig_h)

    # Groups run top to bottom in chunk order; within a group the systems are
    # listed in the order they were passed on the command line.
    centres = np.arange(len(keys))[::-1].astype(float)
    bar_h = 0.74 / n_sys
    offsets = [(n_sys - 1) / 2 * bar_h - i * bar_h for i in range(n_sys)]

    ax = fig.add_subplot(gs[0])
    reach = np.zeros(len(keys))
    for i, idx in enumerate(indexed):
        left = np.zeros(len(keys))
        ys = centres + offsets[i]
        for field, name, color in COMPONENTS:
            values = np.array([idx[k][field] or 0.0 for k in keys])
            ax.barh(ys, values, left=left, height=bar_h * 0.86, color=color,
                    edgecolor=SURFACE, linewidth=1.0, zorder=3,
                    label=name if i == 0 else None)
            left += values
        reach = np.maximum(reach, left)
        for y, value, key in zip(ys, left, keys):
            # The system name rides on its own bar: with several bars per group
            # a legend of positions would be one more thing to decode.
            ax.text(value + 0.9, y, f"{labels[i]}  {idx[key]['der']:.1f}%",
                    va="center", ha="left", fontsize=7.8, color=INK_MUTED, zorder=4)

    ax.set_yticks(centres)
    ax.set_yticklabels([f"{rec}\n{chunk}" for rec, chunk in keys], fontsize=8.5, color=INK)
    ax.set_xlim(0, max(reach.max() * 1.30, 10))
    ax.set_xlabel("DER (%) — miss + false alarm + speaker confusion", fontsize=9, color=INK_MUTED)
    ax.set_title(f"DER per chunk, by {'scoring condition' if axis == 'reference' else 'system'}",
                 fontsize=11, color=INK, loc="left", pad=8)
    style(ax, centres)
    ax.legend(handles=[mpatches.Patch(facecolor=c, label=n) for _, n, c in COMPONENTS],
              loc="lower right", bbox_to_anchor=(1.0, 1.005), frameon=False,
              fontsize=8.5, labelcolor=INK_MUTED, ncol=3)

    if show_delta:
        ax2 = fig.add_subplot(gs[1])
        # Each series is one subtraction that holds every other axis fixed.
        if pairs:
            series = [(name, np.array([indexed[b][k]["der"] - indexed[a][k]["der"] for k in keys]))
                      for name, a, b in pairs]
            delta_title = "merge effect, per system"
            left_note, right_note = "merging helps", "merging hurts"
        else:
            series = [("", np.array([indexed[1][k]["der"] - indexed[0][k]["der"] for k in keys]))]
            delta_title = f"{labels[1]} − {labels[0]}"
            left_note, right_note = f"{labels[1]} better", f"{labels[0]} better"

        sub_h = 0.62 / len(series)
        sub_offsets = [(len(series) - 1) / 2 * sub_h - i * sub_h for i in range(len(series))]
        span = max(max(abs(d).max() for _, d in series), 1.0)
        for (name, deltas), offset in zip(series, sub_offsets):
            ys = centres + offset
            ax2.barh(ys, deltas, height=sub_h * 0.82,
                     color=[COLOR_WORSE if d > 0 else COLOR_BETTER for d in deltas], zorder=3)
            for y, d in zip(ys, deltas):
                text = f"{d:+.1f}" + (f"  {name}" if name else "")
                ax2.text(d + span * 0.05 * (1 if d >= 0 else -1), y, text,
                         va="center", ha="left" if d >= 0 else "right",
                         fontsize=7.5, color=INK, zorder=4)
        ax2.axvline(0, color=INK_MUTED, linewidth=0.9, zorder=4)
        ax2.set_xlim(-span * 1.9, span * 1.9)
        ax2.set_yticks(centres)
        ax2.set_yticklabels([])
        # The direction of "better" belongs on the axis, not in a floating
        # caption that would sooner or later land on the tick labels.
        ax2.set_xlabel(f"DER points   ◀ {left_note}    ·    {right_note} ▶",
                       fontsize=8.5, color=INK_MUTED)
        ax2.set_title(delta_title, fontsize=11, color=INK, loc="left", pad=8)
        style(ax2, centres)

    if axis == "reference":
        title = "Chunk-wise comparison of scoring conditions"
        subtitle = ("One system, one set of chunks, one protocol — the only thing that differs is "
                    "which reference speakers have to be told apart.")
    elif axis == "factorial":
        title = "Chunk-wise comparison — every system under every scoring condition"
        subtitle = ("Same chunks and protocol throughout.  The grid is complete, so each "
                    "comparison holds one axis fixed: read down a system's two bars for the "
                    "merge effect, across systems for the system effect.")
    else:
        title = "Chunk-wise system comparison"
        subtitle = "Same reference, same chunks, same scoring protocol — verified before plotting."
    fig.text(0.015, 1 - 0.34 / fig_h, title, fontsize=13, color=INK, ha="left", va="baseline")
    fig.text(0.015, 1 - 0.60 / fig_h, subtitle,
             fontsize=8.5, color=INK_MUTED, ha="left", va="baseline")
    fig.text(0.015, 1 - 0.80 / fig_h,
             "Pooled totals are in the table, not here: a chunk holding four seconds of speech "
             "gets the same bar length as one holding four hundred.",
             fontsize=8.5, color=INK_MUTED, ha="left", va="baseline")
    fig.savefig(out_path, facecolor=SURFACE)
    plt.close(fig)
    print(f"  [ok] {out_path}")


def style(ax, centres) -> None:
    ax.set_ylim(centres.min() - 0.62, centres.max() + 0.62)
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", length=3, color=GRID, labelsize=8.5, colors=INK_MUTED)
    ax.grid(axis="x", color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", action="append", metavar="LABEL=DIR", default=None,
                    help="a system to compare, as label=<score_chunks.py --out-dir>; "
                         "repeat for each system (the first two get the delta)")
    ap.add_argument("--use-mapping", choices=("primary", "global"), default="primary",
                    help="which column of the reports to compare: 'primary' is whatever each "
                         "run reported as its DER, 'global' is the recording-level-mapping "
                         "column that 'score_chunks.py --mapping both' also writes -- the one "
                         "that charges a system for reusing a speaker label across chunks")
    ap.add_argument("--out-dir", default="reports/chunk_der_compare")
    ap.add_argument("--width", type=float, default=15.0, help="figure width in inches")
    ap.add_argument("--dpi", type=int, default=150)
    ap.add_argument("--no-figures", action="store_true", help="write the table only")
    args = ap.parse_args()

    specs = args.system or [
        "diarizen=reports/chunk_der",
        "community-1=reports/chunk_der_community1",
    ]
    if len(specs) < 2:
        raise SystemExit("need at least two --system arguments to compare")

    systems = [load_system(s) for s in specs]
    axis = check_comparable(systems)

    print("=" * 110)
    print("CHUNK-WISE COMPARISON — varying the " + axis)
    print("=" * 110)
    print(f"  reference   : {systems[0][1]['reference_dir']}")
    print(f"  chunks      : {systems[0][1]['chunks_dir']}")
    protocol = systems[0][1]["protocol"]
    print(f"  protocol    : collar {protocol['collar']} s, overlap {protocol['overlap']}, "
          f"mapping {protocol['mapping']}")
    print(f"  comparing   : the {'recording-level-mapping' if args.use_mapping == 'global' else 'primary'} DER column")
    for label, payload in systems:
        merged = payload["protocol"].get("merged_reference_speakers")
        print(f"  run         : {label:<14} {payload['hypothesis_dir']}"
              + (f"   merged ref: {', '.join(merged)}" if merged else ""))
    print()

    keys = align(systems, axis, args.use_mapping)
    if not keys:
        raise SystemExit("no chunk is present in every system")
    indexed = [chunk_rows(p, args.use_mapping) for _, p in systems]

    print(format_table(keys, systems, indexed))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = [label for label, _ in systems]
    fields = ["der", "miss", "false_alarm", "confusion"]
    with open(out_dir / "chunk_der_compare.csv", "w", newline="") as fh:
        columns = (["recording_id", "chunk", "chunk_start_s", "chunk_end_s", "ref_speech_s"]
                   + [f"{label}_{f}" for label in labels for f in fields]
                   + ([f"delta_der_{labels[1]}_minus_{labels[0]}"] if len(labels) >= 2 else []))
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for key in keys:
            base = indexed[0][key]
            row = {
                "recording_id": key[0],
                "chunk": key[1],
                "chunk_start_s": base["chunk_start_s"],
                "chunk_end_s": base["chunk_end_s"],
                "ref_speech_s": base["total_s"],
            }
            for label, idx in zip(labels, indexed):
                for field in fields:
                    row[f"{label}_{field}"] = idx[key][field]
            if len(labels) >= 2:
                a, b = indexed[0][key]["der"], indexed[1][key]["der"]
                row[f"delta_der_{labels[1]}_minus_{labels[0]}"] = (
                    None if a is None or b is None else round(b - a, 2)
                )
            writer.writerow(row)

    if not args.no_figures:
        # A chunk with no reference speech has no DER to compare; it is in the
        # table as n/a but cannot be a bar.
        plottable = [k for k in keys if all(idx[k]["der"] is not None for idx in indexed)]
        if plottable:
            plot_comparison(plottable, systems, indexed,
                            out_dir / "chunk_der_compare.png", args.width, args.dpi, axis)
        else:
            print("  [warn] no chunk is scorable in every system -- figure skipped")

    print(f"\n  wrote {out_dir}/chunk_der_compare.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
