#!/usr/bin/env python3
"""Side-by-side comparison: Community-1 (System A) vs WavLM+EEND (System B).

    python scripts/compare_with_community1.py \
        --reference-rttm      data/ami/test/rttm \
        --uem                 data/ami/test/all.uem \
        --community1-rttm-dir baselines/community-1/samples/hyp_ami \
        --wavlm-eend-rttm-dir outputs/wavlm_eend_rttm/test \
        --out outputs/metrics/comparison

Both systems are scored by the *same* code path, against the same reference,
the same UEM and the same protocol, so the difference between the two columns
is a difference between the systems and not between two scorers.

READ-ONLY with respect to Community-1.  This script never writes into the
Community-1 project, never re-runs it, and never modifies it; it only reads
RTTM files that pipeline already produced.

By default only recordings present in BOTH systems' output are compared -- a
recording that one system was never run on would otherwise be scored as 100%
miss and would poison the pooled totals.  Use ``--score-all`` to override.

Output CSV columns:
    recording_id, duration, num_reference_speakers,
    community1_der, community1_miss, community1_fa, community1_confusion,
    wavlm_eend_der, wavlm_eend_miss, wavlm_eend_fa, wavlm_eend_confusion
(plus JER columns with --jer)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.scoring import (  # noqa: E402
    Score,
    load_hypotheses,
    rttm_to_annotations,
    score,
    uem_timelines,
)

SYSTEM_A = "community1"
SYSTEM_B = "wavlm_eend"


def index(scores: List[Score]) -> Dict[str, Score]:
    return {s.recording_id: s for s in scores}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference-rttm", required=True)
    ap.add_argument("--uem", default=None)
    ap.add_argument("--community1-rttm-dir", required=True,
                    help="directory of Community-1 RTTMs (or a single multi-recording RTTM)")
    ap.add_argument("--wavlm-eend-rttm-dir", required=True,
                    help="directory of WavLM+EEND RTTMs (or a single multi-recording RTTM)")
    ap.add_argument("--collar", type=float, default=0.0)
    ap.add_argument("--ignore-overlaps", action="store_true")
    ap.add_argument("--jer", action="store_true")
    ap.add_argument("--score-all", action="store_true",
                    help="score every reference recording, counting a missing hypothesis "
                         "as 100%% miss, instead of only the intersection")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "outputs" / "metrics" / "comparison"),
                    help="output prefix; writes <prefix>.csv and <prefix>.json")
    args = ap.parse_args()

    reference = rttm_to_annotations(args.reference_rttm)
    hyp_a = load_hypotheses(args.community1_rttm_dir)
    hyp_b = load_hypotheses(args.wavlm_eend_rttm_dir)
    uem = uem_timelines(args.uem)

    if args.score_all:
        recordings = sorted(reference)
    else:
        recordings = sorted(set(reference) & set(hyp_a) & set(hyp_b))

    print("=" * 96)
    print("SYSTEM A (Community-1)  vs  SYSTEM B (WavLM + EEND/Conformer + WeSpeaker)")
    print("=" * 96)
    print(f"  reference       : {args.reference_rttm}  ({len(reference)} recordings)")
    print(f"  A community1    : {args.community1_rttm_dir}  ({len(hyp_a)} recordings)")
    print(f"  B wavlm_eend    : {args.wavlm_eend_rttm_dir}  ({len(hyp_b)} recordings)")
    print(f"  uem             : {args.uem or '<none>'}")
    print(f"  collar          : {args.collar} s")
    print(f"  overlap         : {'EXCLUDED' if args.ignore_overlaps else 'INCLUDED'}")
    print(f"  comparing       : {len(recordings)} recordings "
          f"({'all reference' if args.score_all else 'present in both systems'})")

    only_a = sorted(set(hyp_a) - set(hyp_b))
    only_b = sorted(set(hyp_b) - set(hyp_a))
    if only_a:
        print(f"  NOTE: only in A: {only_a[:6]}{'...' if len(only_a) > 6 else ''}")
    if only_b:
        print(f"  NOTE: only in B: {only_b[:6]}{'...' if len(only_b) > 6 else ''}")

    if not recordings:
        print("\n  no recordings in common -- nothing to compare")
        return 1

    kwargs = dict(
        uem=uem,
        collar=args.collar,
        skip_overlap=args.ignore_overlaps,
        compute_jer=args.jer,
        recordings=recordings,
    )
    rows_a, overall_a = score(reference, hyp_a, **kwargs)
    rows_b, overall_b = score(reference, hyp_b, **kwargs)
    a, b = index(rows_a), index(rows_b)

    # ---- table ------------------------------------------------------------
    head = (
        f"{'recording':<12}{'dur(s)':>9}{'ref_spk':>8} | "
        f"{'A_DER':>7}{'A_MISS':>8}{'A_FA':>7}{'A_CONF':>8} | "
        f"{'B_DER':>7}{'B_MISS':>8}{'B_FA':>7}{'B_CONF':>8} | {'B-A':>7}"
    )
    print("\n" + head)
    print("-" * len(head))
    for rec in recordings:
        ra, rb = a[rec], b[rec]
        delta = rb.der - ra.der
        print(
            f"{rec:<12}{ra.duration_s:>9.1f}{ra.num_reference_speakers:>8} | "
            f"{ra.der:>7.2f}{ra.miss:>8.2f}{ra.false_alarm:>7.2f}{ra.confusion:>8.2f} | "
            f"{rb.der:>7.2f}{rb.miss:>8.2f}{rb.false_alarm:>7.2f}{rb.confusion:>8.2f} | "
            f"{delta:>+7.2f}"
        )
    print("-" * len(head))
    delta = overall_b.der - overall_a.der
    print(
        f"{'OVERALL':<12}{overall_a.duration_s:>9.1f}{overall_a.num_reference_speakers:>8} | "
        f"{overall_a.der:>7.2f}{overall_a.miss:>8.2f}{overall_a.false_alarm:>7.2f}"
        f"{overall_a.confusion:>8.2f} | "
        f"{overall_b.der:>7.2f}{overall_b.miss:>8.2f}{overall_b.false_alarm:>7.2f}"
        f"{overall_b.confusion:>8.2f} | {delta:>+7.2f}"
    )
    if args.jer:
        print(f"\n  JER: A={overall_a.jer:.2f}%  B={overall_b.jer:.2f}%")

    better = "B (WavLM+EEND)" if delta < 0 else "A (Community-1)" if delta > 0 else "tie"
    print(f"\n  pooled DER: A={overall_a.der:.2f}%  B={overall_b.der:.2f}%  "
          f"(B-A = {delta:+.2f} pts, better: {better})")

    # ---- csv --------------------------------------------------------------
    prefix = Path(args.out)
    prefix.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "recording_id", "duration", "num_reference_speakers",
        f"{SYSTEM_A}_der", f"{SYSTEM_A}_miss", f"{SYSTEM_A}_fa", f"{SYSTEM_A}_confusion",
        f"{SYSTEM_B}_der", f"{SYSTEM_B}_miss", f"{SYSTEM_B}_fa", f"{SYSTEM_B}_confusion",
    ]
    if args.jer:
        fields += [f"{SYSTEM_A}_jer", f"{SYSTEM_B}_jer"]

    def row_for(rec: str, ra: Score, rb: Score) -> dict:
        row = {
            "recording_id": rec,
            "duration": round(ra.duration_s, 3),
            "num_reference_speakers": ra.num_reference_speakers,
            f"{SYSTEM_A}_der": round(ra.der, 4),
            f"{SYSTEM_A}_miss": round(ra.miss, 4),
            f"{SYSTEM_A}_fa": round(ra.false_alarm, 4),
            f"{SYSTEM_A}_confusion": round(ra.confusion, 4),
            f"{SYSTEM_B}_der": round(rb.der, 4),
            f"{SYSTEM_B}_miss": round(rb.miss, 4),
            f"{SYSTEM_B}_fa": round(rb.false_alarm, 4),
            f"{SYSTEM_B}_confusion": round(rb.confusion, 4),
        }
        if args.jer:
            row[f"{SYSTEM_A}_jer"] = round(ra.jer, 4) if ra.jer is not None else None
            row[f"{SYSTEM_B}_jer"] = round(rb.jer, 4) if rb.jer is not None else None
        return row

    csv_path = prefix.parent / f"{prefix.name}.csv"
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for rec in recordings:
            writer.writerow(row_for(rec, a[rec], b[rec]))
        writer.writerow(row_for("OVERALL", overall_a, overall_b))

    json_path = prefix.parent / f"{prefix.name}.json"
    json_path.write_text(json.dumps({
        "reference_rttm": args.reference_rttm,
        "uem": args.uem,
        "systems": {
            SYSTEM_A: {"rttm": args.community1_rttm_dir, "overall": overall_a.as_dict()},
            SYSTEM_B: {"rttm": args.wavlm_eend_rttm_dir, "overall": overall_b.as_dict()},
        },
        "protocol": {
            "collar": args.collar,
            "overlap": "excluded" if args.ignore_overlaps else "included",
            "scorer": "pyannote.metrics.DiarizationErrorRate",
            "scored_recordings": recordings,
        },
        "delta_der_b_minus_a": round(delta, 4),
        "per_recording": [row_for(rec, a[rec], b[rec]) for rec in recordings],
    }, indent=2) + "\n")

    print(f"\n  wrote {csv_path}")
    print(f"  wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
