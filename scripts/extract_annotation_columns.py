#!/usr/bin/env python3
"""Keep only the diarization-relevant columns of an annotation spreadsheet.

Point it at an ``.ods`` (or ``.csv``/``.tsv``) file and it writes a CSV with just

    Recording ID, Start (s), End (s), N speaker,
    Speaker 1 ID, Speaker 1 type, Speaker 2 ID, Speaker 2 type

dropping the rest (Source, Sound, Notes, ...). ``Recording ID`` is expected on
every row; blank ones are reported. If your sheet instead types it once per
recording and leaves the rest blank, pass ``--ffill`` to carry it down.

No third-party packages are needed: an ``.ods`` file is a zip archive holding
``content.xml``, and both are in the standard library.

    python scripts/extract_annotation_columns.py labels.ods
    python scripts/extract_annotation_columns.py labels.ods -o out.csv
    python scripts/extract_annotation_columns.py labels.ods --ffill
    python scripts/extract_annotation_columns.py labels.ods --sheet "Sheet2"
    python scripts/extract_annotation_columns.py labels.ods --list-sheets
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

TABLE_NS = "urn:oasis:names:tc:opendocument:xmlns:table:1.0"
OFFICE_NS = "urn:oasis:names:tc:opendocument:xmlns:office:1.0"
TEXT_NS = "urn:oasis:names:tc:opendocument:xmlns:text:1.0"

DEFAULT_COLUMNS = [
    "Recording ID",
    "Start (s)",
    "End (s)",
    "N speaker",
    "Speaker 1 ID",
    "Speaker 1 type",
    "Speaker 2 ID",
    "Speaker 2 type",
]

# Cap the per-row repeat expansion: spreadsheets pad rows out to a full
# 1024-column sheet, and expanding that verbatim wastes time and memory.
MAX_REPEAT = 1024


def norm(name: str) -> str:
    """Normalize a header for matching: casefold, collapse whitespace/punctuation."""
    return re.sub(r"[^a-z0-9]+", "", name.casefold())


def cell_text(cell: ET.Element) -> str:
    """The displayed text of a cell, falling back to its stored value."""
    parts = []
    for para in cell.iter(f"{{{TEXT_NS}}}p"):
        parts.append("".join(para.itertext()))
    text = "\n".join(parts).strip()
    if text:
        return text
    # Empty display text but a stored value (rare: hidden formatting).
    value = cell.get(f"{{{OFFICE_NS}}}value")
    if value is not None:
        return value.rstrip("0").rstrip(".") if "." in value else value
    return ""


def read_ods(path: Path) -> dict[str, list[list[str]]]:
    """Return {sheet name: rows of cell strings} for an .ods file."""
    with zipfile.ZipFile(path) as zf:
        with zf.open("content.xml") as fh:
            tree = ET.parse(fh)

    sheets: dict[str, list[list[str]]] = {}
    for table in tree.iter(f"{{{TABLE_NS}}}table"):
        name = table.get(f"{{{TABLE_NS}}}name", f"Sheet{len(sheets) + 1}")
        rows: list[list[str]] = []
        for row in table.findall(f"{{{TABLE_NS}}}table-row"):
            cells: list[str] = []
            for cell in row:
                tag = cell.tag
                if tag not in (
                    f"{{{TABLE_NS}}}table-cell",
                    f"{{{TABLE_NS}}}covered-table-cell",
                ):
                    continue
                repeat = int(cell.get(f"{{{TABLE_NS}}}number-columns-repeated", 1))
                cells.extend([cell_text(cell)] * min(repeat, MAX_REPEAT))
            while cells and not cells[-1]:
                cells.pop()
            row_repeat = int(row.get(f"{{{TABLE_NS}}}number-rows-repeated", 1))
            if not cells and row_repeat > MAX_REPEAT:
                continue  # trailing padding rows
            rows.extend([list(cells) for _ in range(min(row_repeat, MAX_REPEAT))])
        while rows and not any(rows[-1]):
            rows.pop()
        sheets[name] = rows
    return sheets


def read_delimited(path: Path) -> dict[str, list[list[str]]]:
    """Return {"": rows} for a .csv/.tsv file, so callers can treat it like an .ods."""
    delimiter = "\t" if path.suffix.lower() in (".tsv", ".tab") else ","
    with path.open(newline="", encoding="utf-8-sig") as fh:
        rows = [[c.strip() for c in row] for row in csv.reader(fh, delimiter=delimiter)]
    while rows and not any(rows[-1]):
        rows.pop()
    return {path.stem: rows}


def load(path: Path) -> dict[str, list[list[str]]]:
    if path.suffix.lower() == ".ods":
        return read_ods(path)
    if path.suffix.lower() in (".csv", ".tsv", ".tab"):
        return read_delimited(path)
    raise SystemExit(f"unsupported file type: {path.suffix} (expected .ods, .csv, .tsv)")


def pick_sheet(
    sheets: dict[str, list[list[str]]], wanted: str | None
) -> tuple[str, list[list[str]]]:
    if wanted is not None:
        if wanted in sheets:
            return wanted, sheets[wanted]
        if wanted.isdigit() and int(wanted) < len(sheets):
            name = list(sheets)[int(wanted)]
            return name, sheets[name]
        raise SystemExit(
            f"no sheet named {wanted!r}; available: {', '.join(sheets) or '(none)'}"
        )
    for name, rows in sheets.items():
        if any(any(cell for cell in row) for row in rows):
            return name, rows
    raise SystemExit("the file has no non-empty sheet")


def find_header(rows: list[list[str]], columns: list[str]) -> int:
    """Index of the first row that looks like the header (matches >= 2 wanted names)."""
    targets = {norm(c) for c in columns}
    for i, row in enumerate(rows[:20]):
        if sum(1 for cell in row if norm(cell) in targets) >= 2:
            return i
    raise SystemExit(
        "could not find a header row; expected one containing "
        f"{', '.join(columns[:3])}, ... in the first 20 rows"
    )


def extract(
    rows: list[list[str]], columns: list[str], ffill: list[str]
) -> list[dict[str, str]]:
    header_idx = find_header(rows, columns)
    header = rows[header_idx]

    index_of = {}
    for i, cell in enumerate(header):
        key = norm(cell)
        if key and key not in index_of:
            index_of[key] = i

    missing = [c for c in columns if norm(c) not in index_of]
    if missing:
        print(
            f"warning: column(s) not in the sheet, emitted empty: {', '.join(missing)}",
            file=sys.stderr,
        )

    carried = {c: "" for c in ffill}
    out: list[dict[str, str]] = []
    for row_no, row in enumerate(rows[header_idx + 1 :], start=header_idx + 2):
        record = {}
        for col in columns:
            i = index_of.get(norm(col))
            record[col] = row[i].strip() if i is not None and i < len(row) else ""
        if not any(record.values()):
            continue  # blank separator row
        for col in ffill:
            if col in record:
                if record[col]:
                    carried[col] = record[col]
                else:
                    record[col] = carried[col]
        record["_row"] = str(row_no)
        out.append(record)
    return out


def report_blank_ids(records: list[dict[str, str]], columns: list[str]) -> None:
    """Warn about rows whose Recording ID is blank -- they cannot be attributed."""
    col = next((c for c in columns if norm(c) == norm("Recording ID")), None)
    if col is None:
        return
    blank = [r["_row"] for r in records if not r[col]]
    if blank:
        shown = ", ".join(blank[:10]) + (" ..." if len(blank) > 10 else "")
        print(
            f"warning: {len(blank)} row(s) have a blank {col} (sheet rows {shown}); "
            "pass --ffill to carry the previous value down",
            file=sys.stderr,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("input", type=Path, help="path to the .ods (or .csv/.tsv) file")
    parser.add_argument(
        "-o",
        "--out",
        type=Path,
        help="output CSV (default: <input>_clean.csv next to the input; '-' for stdout)",
    )
    parser.add_argument("--sheet", help="sheet name or 0-based index (default: first non-empty)")
    parser.add_argument("--list-sheets", action="store_true", help="print sheet names and exit")
    parser.add_argument(
        "--columns",
        nargs="+",
        default=DEFAULT_COLUMNS,
        help="columns to keep, in output order (default: the 8 diarization columns)",
    )
    parser.add_argument(
        "--ffill",
        action="store_true",
        help="carry Recording ID down into blank rows (for sheets that type it once "
        "per recording); off by default, so a blank stays blank and is reported",
    )
    args = parser.parse_args()

    if not args.input.is_file():
        raise SystemExit(f"no such file: {args.input}")

    sheets = load(args.input)
    if args.list_sheets:
        for i, (name, rows) in enumerate(sheets.items()):
            print(f"{i}\t{name}\t({len(rows)} rows)")
        return

    sheet_name, rows = pick_sheet(sheets, args.sheet)
    ffill = [c for c in args.columns if norm(c) == norm("Recording ID")] if args.ffill else []
    records = extract(rows, args.columns, ffill)
    report_blank_ids(records, args.columns)
    for record in records:
        record.pop("_row", None)

    if args.out is not None and str(args.out) == "-":
        writer = csv.DictWriter(sys.stdout, fieldnames=args.columns)
        writer.writeheader()
        writer.writerows(records)
        return

    out_path = args.out or args.input.with_name(f"{args.input.stem}_clean.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=args.columns)
        writer.writeheader()
        writer.writerows(records)

    print(f"sheet {sheet_name!r}: {len(records)} rows -> {out_path}")


if __name__ == "__main__":
    main()
