#!/usr/bin/env python3
"""Validate a prepared DiariZen-format dataset (and optionally a generated RTTM).

    python scripts/validate_dataset.py --data-dir data/ami
    python scripts/validate_dataset.py --rttm outputs/pretrained_smoke_test/ES2004a.rttm

Split checks:
  * wav.scp / rttm / all.uem exist
  * every wav loads, is 16 kHz and mono
  * recording ids agree across all three files
  * every RTTM turn has positive duration and non-negative start
  * no turn extends past the end of its audio
  * UEM spans are positive and match the audio duration
  * every recording carries speaker annotations
  * overlapping speech survived preparation (was not collapsed)
  * no recording id appears in more than one split

Exit status is non-zero if any check fails, so this is usable in a Makefile.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.validation import check_id_leakage, validate_rttm, validate_split  # noqa: E402
from src.utils.kaldi_io import read_scp  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(PROJECT_ROOT / "data" / "ami"))
    ap.add_argument("--splits", nargs="+", default=["train", "dev", "test"])
    ap.add_argument("--rttm", default=None, help="also validate this generated RTTM file")
    ap.add_argument("--no-audio", action="store_true", help="skip opening every wav (much faster)")
    ap.add_argument("--tolerance", type=float, default=0.5,
                    help="seconds an annotation may exceed the audio duration (default 0.5)")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "dataset_validation.json"))
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    all_passed = True
    report: dict = {"data_dir": str(data_dir), "splits": {}, "checks": {}}
    split_ids: dict[str, list[str]] = {}

    print("=" * 78)
    print("DATASET VALIDATION")
    print("=" * 78)

    for split in args.splits:
        split_dir = data_dir / split
        print(f"\n-- {split_dir}")
        if not split_dir.is_dir():
            print(f"  [SKIP] directory does not exist")
            continue

        results, stats = validate_split(
            split_dir, load_audio=not args.no_audio, tolerance=args.tolerance
        )
        for r in results:
            print(r.line())
            for err in r.errors:
                print(f"           - {err}")
            all_passed &= r.blocking

        report["splits"][split] = stats
        report["checks"][split] = [
            {"name": r.name, "passed": r.passed, "severity": r.severity,
             "detail": r.detail, "errors": r.errors} for r in results
        ]
        if (split_dir / "wav.scp").is_file():
            split_ids[split] = list(read_scp(split_dir / "wav.scp"))

    if len(split_ids) > 1:
        print("\n-- cross-split")
        leak = check_id_leakage(split_ids)
        print(leak.line())
        for err in leak.errors:
            print(f"           - {err}")
        all_passed &= leak.blocking
        report["checks"]["cross_split"] = [
            {"name": leak.name, "passed": leak.passed, "severity": leak.severity,
             "detail": leak.detail, "errors": leak.errors}
        ]

    if args.rttm:
        print(f"\n-- generated RTTM: {args.rttm}")
        expected = {rec for ids in split_ids.values() for rec in ids} or None
        results = validate_rttm(args.rttm, expected_recording_ids=expected, tolerance=args.tolerance)
        for r in results:
            print(r.line())
            for err in r.errors:
                print(f"           - {err}")
            all_passed &= r.blocking
        report["checks"]["generated_rttm"] = [
            {"name": r.name, "passed": r.passed, "severity": r.severity,
             "detail": r.detail, "errors": r.errors} for r in results
        ]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    report["all_passed"] = all_passed
    out.write_text(json.dumps(report, indent=2) + "\n")

    print("\n" + "=" * 78)
    warned = sum(1 for group in report["checks"].values() for c in group
                 if not c["passed"] and c.get("severity") == "warning")
    verdict = "ALL CHECKS PASSED" if all_passed else "SOME CHECKS FAILED"
    if all_passed and warned:
        verdict += f" ({warned} warning{'s' if warned != 1 else ''})"
    print(f"RESULT: {verdict}")
    print(f"report -> {out}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
