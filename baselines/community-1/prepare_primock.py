"""Build overlap-aware reference RTTMs from PriMock57 TextGrid transcripts.

PriMock57 (https://github.com/babylonhealth/primock57, CC BY 4.0) records each
consultation on two separate channels -- one per speaker -- and ships one
Praat TextGrid per channel with utterance-level timings.

Because the two speakers are annotated independently, merging the two tiers
recovers *genuine simultaneous speech*: wherever a doctor interval and a
patient interval intersect in time, both were really talking at once. This is
what makes the corpus useful for exercising the overlap side of DER, unlike
corpora annotated under a one-speaker-at-a-time convention.

Empty-text intervals are silence and are dropped. ``<UNSURE>`` and ``<UNIN/>``
mark uncertain or unintelligible speech, but somebody is still speaking, so
those intervals are kept.

Usage:
    python prepare_primock.py --tg-dir samples/primock/tg \
        --out-dir samples/ref_primock --stems day1_consultation01 ...
"""

import argparse
import pathlib
import re

#: Praat long-form ("ooTextFile") interval record. Text may contain doubled
#: quotes ("") to escape a literal quote, hence the alternation.
INTERVAL = re.compile(
    r'intervals \[\d+\]:\s*xmin = ([\d.eE+-]+)\s*xmax = ([\d.eE+-]+)\s*'
    r'text = "((?:[^"]|"")*)"',
    re.DOTALL,
)


def parse_textgrid(path: pathlib.Path) -> list[tuple[float, float]]:
    """Extract (start, end) for every interval that contains speech.

    Args:
        path: Praat ``.TextGrid`` file for a single speaker channel.

    Returns:
        Speech intervals in seconds, in file order.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    segs = []
    for m in INTERVAL.finditer(text):
        start, end, label = float(m.group(1)), float(m.group(2)), m.group(3)
        if label.strip():
            segs.append((start, end))
    return segs


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--tg-dir", type=pathlib.Path, required=True,
                    help="Directory holding <stem>_doctor/_patient.TextGrid.")
    ap.add_argument("--out-dir", type=pathlib.Path, required=True,
                    help="Where to write one <stem>.rttm per consultation.")
    ap.add_argument("--stems", nargs="*", default=None,
                    help="Consultation stems to convert. Default: all pairs "
                         "found in --tg-dir.")
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    stems = args.stems or sorted(
        {p.name.rsplit("_", 1)[0] for p in args.tg_dir.glob("*.TextGrid")}
    )

    for stem in stems:
        rows = []
        for role in ("doctor", "patient"):
            tg = args.tg_dir / f"{stem}_{role}.TextGrid"
            if not tg.exists():
                raise SystemExit(f"missing TextGrid: {tg}")
            for start, end in parse_textgrid(tg):
                # RTTM field 2 is the URI; this project's convention is that
                # it equals the file stem so evaluate_der.py can match files.
                rows.append(
                    f"SPEAKER {stem} 1 {start:.3f} {end - start:.3f} "
                    f"<NA> <NA> {role} <NA> <NA>"
                )
        rows.sort(key=lambda r: float(r.split()[3]))
        (args.out_dir / f"{stem}.rttm").write_text("\n".join(rows) + "\n")
        print(f"[done] {stem}: {len(rows)} turns -> {args.out_dir/f'{stem}.rttm'}")


if __name__ == "__main__":
    main()
