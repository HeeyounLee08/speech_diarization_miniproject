#!/usr/bin/env python3
"""Turn a diarization RTTM into the submission spreadsheet format.

Three stages, in this order:

1. **Global artifact-cluster rejection.** Some clusters are not speakers at
   all (e.g. a repeated beep). We reject them by an explicit criterion in the
   WeSpeaker embedding space instead of editing the output by hand, using
   per-segment embeddings from ``scripts/extract_segment_embeddings.py``.
   Two statistics per cluster (both printed by ``inspect-clusters``):

   * ``self_sim`` -- duration-weighted mean cosine similarity of the
     cluster's segments to their own centroid. A real speaker's segments
     vary in phonetic content and prosody, so self_sim sits well below 1;
     a repeated mechanical artifact is near-identical every time it occurs,
     so its self_sim is close to 1. Rejected iff ``self_sim > --self-tau``.
   * ``max_inter_sim`` -- maximum cosine similarity of the cluster centroid
     to any other cluster centroid. Rejected iff ``max_inter_sim < --tau``.

   On this project's test file the *tightness* statistic is the
   discriminating one (the beep cluster reads self_sim 0.97 vs 0.54-0.61
   for real speakers, while shared channel acoustics keep its centroid
   moderately similar to speech centroids, so ``max_inter_sim`` alone does
   not separate it). Calibrate the cutoff on the labeled train file's
   clusters: their self_sim range is the genuine-speaker null distribution;
   put the cutoff above it with a margin. At least one criterion must be
   given; a cluster is rejected if it fails any given criterion.

2. **Chunking.** The union of the surviving speakers' activity is merged into
   intervals wherever the silence gap is <= ``--gap`` seconds. Calibrate the
   gap on the labeled train file with ``calibrate-gap`` so interval
   granularity matches the annotator's (interval count / median duration of
   the ``labels.ods`` rows), rather than picking a number by feel.

3. **Per-interval speaker selection.** Within each interval, a speaker is
   listed iff its talk time clears the floor built from ``--min-abs`` seconds
   and ``--min-frac`` of the interval's total speech -- by default the lenient
   ``min`` of the two (clearing either is enough: a short reply still counts
   as taking part), or the strict ``max`` with ``--floor max``. The
   loudest-by-time speaker is always kept so no interval ends up empty. Speaker *identities* are global (spk1 =
   most total talk time after filtering), while the Speaker 1 / Speaker 2
   *columns* are ordered by talk time within the interval, mirroring how the
   annotation sheet uses them.

Subcommands:

    inspect-clusters --emb A.npz [--emb B.npz ...]
    calibrate-gap    --rttm train.rttm --labels-csv labels_clean.csv
    filter-rttm      --rttm test.rttm --emb test.npz --self-tau T --out filtered.rttm
    build            --rttm test.rttm --emb test.npz --self-tau T --gap G \
                     --out submission.csv --report report.json

``--labels-csv`` is the output of ``scripts/extract_annotation_columns.py``.
No audio is read anywhere in this script.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

SUBMISSION_COLUMNS = [
    "Recording ID",
    "Start (s)",
    "End (s)",
    "N speaker",
    "Speaker 1 ID",
    "Speaker 2 ID",
]

# Columns whose cells are written as numbers in the .ods output.
NUMERIC_COLUMNS = {"Start (s)", "End (s)"}


# --------------------------------------------------------------------------- io

ODS_MIMETYPE = "application/vnd.oasis.opendocument.spreadsheet"
_TABLE_NS = "urn:oasis:names:tc:opendocument:xmlns:table:1.0"
_OFFICE_NS = "urn:oasis:names:tc:opendocument:xmlns:office:1.0"
_TEXT_NS = "urn:oasis:names:tc:opendocument:xmlns:text:1.0"


def write_ods(path: Path, columns: list[str], rows: list[dict[str, str]]) -> None:
    """Write rows as a one-sheet .ods, standard library only.

    An .ods file is a zip whose first entry is an uncompressed ``mimetype``,
    plus a manifest and a ``content.xml`` (same layout that
    ``extract_annotation_columns.py`` reads back).
    """
    import xml.sax.saxutils as sx
    import zipfile

    def cell(value: str, numeric: bool) -> str:
        text = f"<text:p>{sx.escape(value)}</text:p>" if value else ""
        if numeric and value:
            return (f'<table:table-cell office:value-type="float" '
                    f'office:value="{value}">{text}</table:table-cell>')
        return f'<table:table-cell office:value-type="string">{text}</table:table-cell>'

    body = []
    body.append("<table:table-row>"
                + "".join(cell(c, False) for c in columns)
                + "</table:table-row>")
    for row in rows:
        body.append("<table:table-row>"
                    + "".join(cell(row.get(c, ""), c in NUMERIC_COLUMNS) for c in columns)
                    + "</table:table-row>")
    content = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<office:document-content xmlns:office="{_OFFICE_NS}" '
        f'xmlns:table="{_TABLE_NS}" xmlns:text="{_TEXT_NS}" office:version="1.2">'
        '<office:body><office:spreadsheet>'
        '<table:table table:name="Sheet1">'
        + "".join(body) +
        '</table:table></office:spreadsheet></office:body></office:document-content>'
    )
    manifest = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<manifest:manifest '
        'xmlns:manifest="urn:oasis:names:tc:opendocument:xmlns:manifest:1.0" '
        'manifest:version="1.2">'
        f'<manifest:file-entry manifest:full-path="/" manifest:media-type="{ODS_MIMETYPE}"/>'
        '<manifest:file-entry manifest:full-path="content.xml" manifest:media-type="text/xml"/>'
        '</manifest:manifest>'
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        # The mimetype entry must come first and be stored uncompressed.
        zf.writestr(zipfile.ZipInfo("mimetype"), ODS_MIMETYPE,
                    compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/manifest.xml", manifest)
        zf.writestr("content.xml", content)


def read_rttm(path: Path) -> list[tuple[str, float, float]]:
    """[(speaker, start, duration)] for every SPEAKER line."""
    segments = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) >= 8 and fields[0] == "SPEAKER":
            segments.append((fields[7], float(fields[3]), float(fields[4])))
    if not segments:
        raise SystemExit(f"no SPEAKER lines in {path}")
    return segments


def load_embeddings(path: Path):
    data = np.load(path, allow_pickle=False)
    emb = data["embedding"].astype(np.float64)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    return emb, data["speaker"], data["duration"], json.loads(str(data["meta"]))


# ----------------------------------------------------------- stage 1: clusters


def cluster_stats(emb: np.ndarray, speakers: np.ndarray, durations: np.ndarray) -> dict:
    """Per-cluster centroid geometry: inter-centroid similarity and tightness."""
    stats: dict[str, dict] = {}
    centroids: dict[str, np.ndarray] = {}
    for spk in sorted(set(speakers.tolist())):
        mask = speakers == spk
        w = durations[mask]
        c = (emb[mask] * w[:, None]).sum(axis=0)
        c /= np.linalg.norm(c)
        centroids[spk] = c
        self_sim = float(np.average(emb[mask] @ c, weights=w))
        stats[spk] = {
            "num_segments": int(mask.sum()),
            "total_dur_s": round(float(w.sum()), 2),
            "self_sim": round(self_sim, 4),
        }
    for spk, c in centroids.items():
        sims = {o: round(float(c @ oc), 4) for o, oc in centroids.items() if o != spk}
        stats[spk]["inter_sim"] = sims
        stats[spk]["max_inter_sim"] = max(sims.values()) if sims else None
    return stats


def print_cluster_stats(name: str, stats: dict) -> None:
    print(f"\n=== {name} ===")
    print(f"{'cluster':>8} {'segs':>5} {'dur(s)':>8} {'self_sim':>9} "
          f"{'max_inter_sim':>14}   inter_sim")
    for spk, s in sorted(stats.items(), key=lambda kv: -kv[1]["total_dur_s"]):
        inter = "  ".join(f"{o}:{v:+.3f}" for o, v in sorted(s["inter_sim"].items()))
        print(f"{spk:>8} {s['num_segments']:>5} {s['total_dur_s']:>8.1f} "
              f"{s['self_sim']:>9.3f} {s['max_inter_sim']:>14.3f}   {inter}")


# ----------------------------------------------------------- stage 2: chunking


def union_intervals(segments: list[tuple[str, float, float]], gap: float) -> list[tuple[float, float]]:
    """Merge all speakers' activity into intervals, bridging gaps <= ``gap``."""
    spans = sorted((start, start + dur) for _, start, dur in segments)
    merged: list[list[float]] = []
    for s, e in spans:
        if merged and s - merged[-1][1] <= gap:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def read_labels_csv(path: Path) -> list[tuple[float, float]]:
    with path.open(newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit(f"no rows in {path}")
    return [(float(r["Start (s)"]), float(r["End (s)"])) for r in rows]


def calibrate_gap(args) -> int:
    segments = read_rttm(args.rttm)
    annot = read_labels_csv(args.labels_csv)
    span = (min(s for s, _ in annot), max(e for _, e in annot))
    annot_durs = np.array([e - s for s, e in annot])
    print(f"annotation: {len(annot)} intervals over [{span[0]:.0f}, {span[1]:.0f}] s, "
          f"median {np.median(annot_durs):.1f} s, mean {annot_durs.mean():.1f} s")
    print(f"\n{'gap(s)':>7} {'chunks':>7} {'median(s)':>10} {'mean(s)':>8} {'max(s)':>8} {'score':>7}")
    best = None
    for gap in args.gaps:
        chunks = [
            (s, e) for s, e in union_intervals(segments, gap)
            if span[0] <= (s + e) / 2 <= span[1]  # compare within the annotated span
        ]
        durs = np.array([e - s for s, e in chunks])
        # Granularity mismatch: symmetric log-error on interval count and on
        # median duration, equally weighted.
        score = (abs(np.log(len(chunks) / len(annot)))
                 + abs(np.log(np.median(durs) / np.median(annot_durs))))
        print(f"{gap:>7.2f} {len(chunks):>7} {np.median(durs):>10.1f} "
              f"{durs.mean():>8.1f} {durs.max():>8.1f} {score:>7.3f}")
        if best is None or score < best[0]:
            best = (score, gap, len(chunks))
    print(f"\nbest granularity match (count + median duration, log error): "
          f"gap={best[1]:g} s -> {best[2]} chunks vs {len(annot)} annotated intervals")
    return 0


# ---------------------------------------------- stage 1 driver + stage 3: build


def apply_artifact_filter(args, segments):
    """Run the artifact-rejection criterion; returns (kept, rejected, stats)."""
    emb, spk_arr, dur_arr, meta = load_embeddings(args.emb)
    if Path(meta["rttm"]).name != args.rttm.name:
        print(f"warning: embeddings were extracted from {Path(meta['rttm']).name}, "
              f"postprocessing {args.rttm.name}")
    stats = cluster_stats(emb, spk_arr, dur_arr)
    print_cluster_stats(args.rttm.stem, stats)

    if args.tau is None and args.self_tau is None:
        raise SystemExit("give at least one rejection criterion: --tau and/or --self-tau")

    def reasons(s: str) -> list[str]:
        out = []
        if (args.tau is not None and stats[s]["max_inter_sim"] is not None
                and stats[s]["max_inter_sim"] < args.tau):
            out.append(f"max_inter_sim {stats[s]['max_inter_sim']:.3f} < {args.tau}")
        if args.self_tau is not None and stats[s]["self_sim"] > args.self_tau:
            out.append(f"self_sim {stats[s]['self_sim']:.3f} > {args.self_tau}")
        return out

    all_speakers = sorted({s for s, _, _ in segments})
    rejected = [s for s in all_speakers if s in stats and reasons(s)]
    no_embedding = [s for s in all_speakers if s not in stats]
    if no_embedding:
        print(f"warning: cluster(s) {no_embedding} have no embedded segments "
              f"(all shorter than the extractor's --min-dur); kept, but check them")
    kept = [s for s in all_speakers if s not in rejected]
    criteria_txt = " OR ".join(
        c for c, on in [(f"max_inter_sim < {args.tau}", args.tau is not None),
                        (f"self_sim > {args.self_tau}", args.self_tau is not None)] if on)
    print(f"\nartifact criterion: reject iff {criteria_txt}")
    for s in rejected:
        print(f"  rejected cluster {s}: {'; '.join(reasons(s))} "
              f"({stats[s]['total_dur_s']:.1f} s in {stats[s]['num_segments']} segments)")
    if not rejected:
        print("  no cluster rejected")
    if not kept:
        raise SystemExit("every cluster was rejected -- tau is too high")
    return kept, rejected, stats, no_embedding


def filter_rttm(args) -> int:
    """Write a copy of the RTTM with the rejected clusters' lines removed."""
    segments = read_rttm(args.rttm)
    kept, rejected, _, _ = apply_artifact_filter(args, segments)

    kept_lines, dropped = [], 0
    for line in args.rttm.read_text().splitlines():
        fields = line.split()
        if len(fields) >= 8 and fields[0] == "SPEAKER" and fields[7] in rejected:
            dropped += 1
            continue
        kept_lines.append(line)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(kept_lines) + "\n")
    print(f"\nwrote {args.out}  ({len(kept_lines)} lines kept, {dropped} dropped, "
          f"clusters kept: {', '.join(kept)})")
    return 0


def build(args) -> int:
    segments = read_rttm(args.rttm)
    recording_id = args.rttm.read_text().split()[1]

    kept, rejected, stats, no_embedding = apply_artifact_filter(args, segments)
    segments = [(s, st, d) for s, st, d in segments if s in kept]

    # Global identities: spk1 = most total talk time after filtering.
    totals: dict[str, float] = {}
    for s, _, d in segments:
        totals[s] = totals.get(s, 0.0) + d
    global_rank = sorted(kept, key=lambda s: -totals[s])
    name_of = {s: f"spk{i + 1}" for i, s in enumerate(global_rank)}
    print("\nglobal identities (by total talk time after filtering):")
    for s in global_rank:
        print(f"  {name_of[s]} = cluster {s} ({totals[s]:.1f} s)")

    # Stage 2: chunking.
    intervals = union_intervals(segments, args.gap)
    if args.min_chunk_speech > 0:
        def speech_in(iv):
            s0, e0 = iv
            return sum(min(st + d, e0) - max(st, s0)
                       for _, st, d in segments if st < e0 and st + d > s0)
        intervals = [iv for iv in intervals if speech_in(iv) >= args.min_chunk_speech]

    # Stage 3: per-interval speaker selection.
    rows, detail = [], []
    for s0, e0 in intervals:
        talk: dict[str, float] = {}
        for s, st, d in segments:
            ov = min(st + d, e0) - max(st, s0)
            if ov > 0:
                talk[s] = talk.get(s, 0.0) + ov
        total = sum(talk.values())
        combine = min if args.floor == "min" else max
        thr = combine(args.min_abs, args.min_frac * total)
        ranked = sorted(talk, key=lambda s: -talk[s])
        selected = [s for i, s in enumerate(ranked) if i == 0 or talk[s] >= thr]
        if len(selected) > 2:
            # Annotation-sheet convention: >2 speakers -> N speaker is "many"
            # and all IDs are comma-joined in the Speaker 1 ID column.
            n_speaker = "many"
            speaker1 = ", ".join(name_of[s] for s in selected)
            speaker2 = ""
        else:
            n_speaker = str(len(selected))
            speaker1 = name_of[selected[0]]
            speaker2 = name_of[selected[1]] if len(selected) > 1 else ""
        row = {
            "Recording ID": recording_id,
            "Start (s)": f"{s0:.2f}",
            "End (s)": f"{e0:.2f}",
            "N speaker": n_speaker,
            "Speaker 1 ID": speaker1,
            "Speaker 2 ID": speaker2,
        }
        rows.append(row)
        detail.append({
            "start": round(s0, 3), "end": round(e0, 3),
            "talk_time": {name_of[s]: round(t, 2) for s, t in sorted(talk.items())},
            "threshold": round(thr, 2),
            "selected": [name_of[s] for s in selected],
        })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUBMISSION_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    ods_path = args.out.with_suffix(".ods")
    write_ods(ods_path, SUBMISSION_COLUMNS, rows)
    print(f"\nwrote {args.out}  ({len(rows)} intervals)")
    print(f"wrote {ods_path}")

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps({
            "rttm": str(args.rttm),
            "embeddings": str(args.emb),
            "criteria": {
                "artifact_tau": args.tau,
                "artifact_self_tau": args.self_tau,
                "chunk_gap_s": args.gap,
                "min_abs_s": args.min_abs,
                "min_frac": args.min_frac,
                "floor_mode": args.floor,
                "min_chunk_speech_s": args.min_chunk_speech,
            },
            "cluster_stats": stats,
            "rejected_clusters": rejected,
            "clusters_without_embeddings": no_embedding,
            "global_identities": {name_of[s]: s for s in global_rank},
            "intervals": detail,
        }, indent=2))
        print(f"wrote {args.report}")
    return 0


# ----------------------------------------------------------------------- main


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("inspect-clusters",
                       help="print centroid-geometry stats for one or more .npz files")
    p.add_argument("--emb", type=Path, action="append", required=True)

    p = sub.add_parser("calibrate-gap",
                       help="sweep chunking gaps on a labeled file")
    p.add_argument("--rttm", type=Path, required=True)
    p.add_argument("--labels-csv", type=Path, required=True,
                   help="output of extract_annotation_columns.py for the same recording")
    p.add_argument("--gaps", type=float, nargs="+",
                   default=[0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.5, 10.0])

    def add_filter_args(p) -> None:
        p.add_argument("--rttm", type=Path, required=True)
        p.add_argument("--emb", type=Path, required=True,
                       help=".npz from extract_segment_embeddings.py for the same RTTM")
        p.add_argument("--tau", type=float, default=None,
                       help="reject clusters with max inter-centroid cosine similarity "
                            "below this (pick from inspect-clusters)")
        p.add_argument("--self-tau", type=float, default=None,
                       help="reject clusters whose within-cluster self-similarity exceeds "
                            "this (repeated-artifact tightness; pick above the labeled "
                            "train file's genuine-speaker range)")

    p = sub.add_parser("filter-rttm",
                       help="write a copy of the RTTM with artifact clusters removed")
    add_filter_args(p)
    p.add_argument("--out", type=Path, required=True, help="filtered RTTM path")

    p = sub.add_parser("build", help="produce the submission CSV/ODS")
    add_filter_args(p)
    p.add_argument("--gap", type=float, required=True,
                   help="merge silence gaps <= this many seconds (from calibrate-gap)")
    p.add_argument("--min-abs", type=float, default=1.0,
                   help="per-interval absolute talk-time floor in seconds (default 1.0)")
    p.add_argument("--min-frac", type=float, default=0.1,
                   help="per-interval relative talk-time floor (default 0.1)")
    p.add_argument("--floor", choices=["min", "max"], default="min",
                   help="combine the two floors leniently (min: clearing either "
                        "one is enough; a short reply still counts as taking part) "
                        "or strictly (max: must clear both). default: min")
    p.add_argument("--min-chunk-speech", type=float, default=0.0,
                   help="drop intervals with less total speech than this (default: keep all)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--report", type=Path, default=None)

    args = ap.parse_args()
    if args.cmd == "inspect-clusters":
        for path in args.emb:
            emb, spk, dur, meta = load_embeddings(path)
            print_cluster_stats(path.stem, cluster_stats(emb, spk, dur))
        return 0
    if args.cmd == "calibrate-gap":
        return calibrate_gap(args)
    if args.cmd == "filter-rttm":
        return filter_rttm(args)
    return build(args)


if __name__ == "__main__":
    raise SystemExit(main())
