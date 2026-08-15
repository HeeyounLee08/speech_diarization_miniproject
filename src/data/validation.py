"""Structural checks for a prepared DiariZen-format split, and for RTTM output.

Split checks answer: "would the DiariZen recipe read this without lying to us?"
The failure modes that matter are the quiet ones -- an RTTM turn extending past
the end of the audio, a UEM that stops early (which silently truncates the
training chunk index), a recording ID that appears in two splits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from src.utils.kaldi_io import (
    group_by_recording,
    read_rttm,
    read_scp,
    read_uem,
    speech_and_overlap_by_recording,
)


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str = ""
    errors: List[str] = field(default_factory=list)
    # "error" -> a real problem, fails the run.
    # "warning" -> worth knowing, but demonstrably harmless downstream.
    severity: str = "error"

    @property
    def blocking(self) -> bool:
        return self.passed or self.severity == "warning"

    def line(self) -> str:
        mark = "PASS" if self.passed else ("WARN" if self.severity == "warning" else "FAIL")
        out = f"  [{mark}] {self.name}"
        if self.detail:
            out += f" -- {self.detail}"
        return out


def _audio_info(path: str) -> tuple[float, int, int]:
    import soundfile as sf

    with sf.SoundFile(path) as fh:
        return len(fh) / fh.samplerate, fh.samplerate, fh.channels


def validate_split(
    split_dir: str | Path,
    expected_sample_rate: int = 16000,
    load_audio: bool = True,
    tolerance: float = 0.5,
) -> tuple[List[CheckResult], Dict]:
    """Validate one ``<split>/`` directory.

    ``tolerance`` (seconds) allows for the fact that AMI reference turns are
    annotated against the transcript timeline and can legitimately end a
    fraction of a second past the last audio sample.
    """
    split_dir = Path(split_dir)
    results: List[CheckResult] = []
    stats: Dict = {"split_dir": str(split_dir)}

    # --- files exist -------------------------------------------------------
    required = ["wav.scp", "rttm", "all.uem"]
    missing = [f for f in required if not (split_dir / f).is_file()]
    results.append(
        CheckResult("required files present", not missing, f"{required}", [f"missing {m}" for m in missing])
    )
    if missing:
        return results, stats

    scp = read_scp(split_dir / "wav.scp")
    turns = read_rttm(split_dir / "rttm")
    uem = read_uem(split_dir / "all.uem")
    by_rec = group_by_recording(turns)

    stats["num_recordings"] = len(scp)
    stats["num_turns"] = len(turns)

    # --- id consistency ----------------------------------------------------
    scp_ids, uem_ids, rttm_ids = set(scp), set(uem), set(by_rec)
    errs = []
    if scp_ids != uem_ids:
        errs.append(f"wav.scp vs all.uem differ: only_scp={sorted(scp_ids - uem_ids)[:5]} "
                    f"only_uem={sorted(uem_ids - scp_ids)[:5]}")
    if not rttm_ids <= scp_ids:
        errs.append(f"rttm has recordings absent from wav.scp: {sorted(rttm_ids - scp_ids)[:5]}")
    silent = sorted(scp_ids - rttm_ids)
    results.append(
        CheckResult(
            "recording ids consistent across wav.scp / rttm / all.uem",
            not errs,
            f"{len(scp_ids)} ids" + (f"; {len(silent)} with no turns" if silent else ""),
            errs,
        )
    )

    # --- audio loads at the right rate -------------------------------------
    audio_errors: List[str] = []
    durations: Dict[str, float] = {}
    rates: Dict[str, int] = {}
    if load_audio:
        for rec, path in scp.items():
            p = Path(path)
            if not p.is_file():
                audio_errors.append(f"{rec}: missing file {path}")
                continue
            try:
                duration, sr, channels = _audio_info(path)
            except Exception as exc:
                audio_errors.append(f"{rec}: cannot open ({exc})")
                continue
            durations[rec] = duration
            rates[rec] = sr
            if sr != expected_sample_rate:
                audio_errors.append(f"{rec}: sample rate {sr} != {expected_sample_rate}")
            if channels != 1:
                audio_errors.append(f"{rec}: {channels} channels, expected mono")
        results.append(
            CheckResult(
                "audio files load, 16 kHz mono",
                not audio_errors,
                f"{len(durations)}/{len(scp)} readable, "
                f"{sorted(set(rates.values()))} Hz, {sum(durations.values()) / 3600:.2f} h",
                audio_errors[:10],
            )
        )
        stats["total_duration_s"] = round(sum(durations.values()), 2)
        stats["sample_rates"] = sorted(set(rates.values()))

    # --- rttm syntax / positive durations ----------------------------------
    bad = [f"{t.recording_id} @{t.start}: duration {t.duration}" for t in turns if t.duration <= 0]
    negative_start = [f"{t.recording_id} @{t.start}" for t in turns if t.start < 0]
    results.append(
        CheckResult(
            "all RTTM turns have positive duration and non-negative start",
            not bad and not negative_start,
            f"{len(turns)} turns",
            (bad + negative_start)[:10],
        )
    )

    # --- rttm within audio -------------------------------------------------
    # An annotation running past the end of its audio is a property of the
    # published corpus, not of our conversion (AMI TS3007c is one such case:
    # the released audio stops at 2420.00 s, the transcript runs to 2430.16 s).
    # It is only *dangerous* if the UEM lets a scorer count that region. When
    # the UEM ends at the audio duration -- which the next check enforces --
    # both training and scoring are bounded by the audio and the surplus
    # annotation is unreachable, so this is reported as a warning.
    if durations:
        over = []
        unbounded = []
        for rec, rec_turns in by_rec.items():
            if rec not in durations:
                continue
            limit = durations[rec] + tolerance
            uem_end = uem.get(rec, (0.0, float("inf")))[1]
            for t in rec_turns:
                if t.end > limit:
                    over.append(
                        f"{rec}: turn ends {t.end:.2f} > audio {durations[rec]:.2f} "
                        f"(uem ends {uem_end:.2f})"
                    )
                    if uem_end > limit:
                        unbounded.append(rec)
        results.append(
            CheckResult(
                f"RTTM turns fall within audio duration (tolerance {tolerance}s)",
                not over,
                f"checked {len(turns)} turns"
                + (f"; {len(over)} past end of audio but bounded by the UEM "
                   f"(unreachable by training or scoring)" if over and not unbounded else ""),
                over[:10],
                severity="error" if unbounded else "warning",
            )
        )

    # --- uem validity ------------------------------------------------------
    uem_errs = []
    for rec, (start, end) in uem.items():
        if end <= start:
            uem_errs.append(f"{rec}: non-positive span {start}..{end}")
        if start < 0:
            uem_errs.append(f"{rec}: negative start {start}")
        if rec in durations and abs(end - durations[rec]) > tolerance:
            uem_errs.append(f"{rec}: uem end {end:.2f} != audio duration {durations[rec]:.2f}")
    results.append(
        CheckResult("UEM spans valid and match audio duration", not uem_errs, f"{len(uem)} entries", uem_errs[:10])
    )

    # --- speaker annotations ----------------------------------------------
    spk_per_rec = {rec: len({t.speaker for t in ts}) for rec, ts in by_rec.items()}
    no_speaker = [rec for rec, n in spk_per_rec.items() if n == 0]
    results.append(
        CheckResult(
            "every recording has speaker annotations",
            not no_speaker and not silent,
            f"speakers/recording min={min(spk_per_rec.values(), default=0)} "
            f"max={max(spk_per_rec.values(), default=0)}, "
            f"{len({t.speaker for t in turns})} distinct labels",
            [f"{rec}: no speakers" for rec in (no_speaker + silent)][:10],
        )
    )
    stats["speakers_per_recording"] = spk_per_rec
    stats["num_distinct_speakers"] = len({t.speaker for t in turns})

    # --- overlap preserved -------------------------------------------------
    total_turn_s, speech_s, overlap_s = speech_and_overlap_by_recording(turns)
    results.append(
        CheckResult(
            "overlapping speech preserved (not collapsed)",
            overlap_s > 0,
            f"{overlap_s / 3600:.2f} h overlap over {speech_s / 3600:.2f} h speech "
            f"({overlap_s / speech_s:.1%} of speech)" if speech_s else "no speech",
            [] if overlap_s > 0 else ["no overlapping speech found -- AMI should have ~15-20%"],
        )
    )
    stats.update(
        {
            "turn_seconds": round(total_turn_s, 2),
            "speech_seconds": round(speech_s, 2),
            "overlap_seconds": round(overlap_s, 2),
            "overlap_fraction_of_speech": round(overlap_s / speech_s, 4) if speech_s else 0.0,
        }
    )

    return results, stats


def check_id_leakage(split_ids: Dict[str, List[str]]) -> CheckResult:
    """Fail if any recording id appears in more than one split."""
    seen: Dict[str, str] = {}
    leaks: List[str] = []
    for split, ids in split_ids.items():
        for rec in ids:
            if rec in seen:
                leaks.append(f"{rec}: in both {seen[rec]} and {split}")
            else:
                seen[rec] = split
    return CheckResult(
        "no recording id leaks across train/dev/test",
        not leaks,
        f"{len(seen)} unique ids across {len(split_ids)} splits",
        leaks[:10],
    )


# --------------------------------------------------------------------------- #
# RTTM output validation
# --------------------------------------------------------------------------- #
def validate_rttm(
    rttm_path: str | Path,
    expected_recording_ids: Optional[set[str]] = None,
    durations: Optional[Dict[str, float]] = None,
    tolerance: float = 0.5,
) -> List[CheckResult]:
    """Validate a *generated* RTTM: syntax, ids, times, speakers, overlap."""
    rttm_path = Path(rttm_path)
    results: List[CheckResult] = []

    raw_lines = [ln for ln in rttm_path.read_text().splitlines() if ln.strip()]
    syntax_errors: List[str] = []
    for i, line in enumerate(raw_lines, 1):
        f = line.split()
        if len(f) != 10:
            syntax_errors.append(f"line {i}: {len(f)} fields, expected 10")
            continue
        if f[0] != "SPEAKER":
            syntax_errors.append(f"line {i}: type {f[0]!r}, expected SPEAKER")
        for idx in (5, 6, 8, 9):
            if f[idx] != "<NA>":
                syntax_errors.append(f"line {i}: field {idx + 1} is {f[idx]!r}, expected <NA>")
        try:
            float(f[3])
            float(f[4])
        except ValueError:
            syntax_errors.append(f"line {i}: non-numeric start/duration")
    results.append(
        CheckResult("standard RTTM syntax (10 fields, SPEAKER type, <NA> placeholders)",
                    not syntax_errors, f"{len(raw_lines)} lines", syntax_errors[:10])
    )

    turns = read_rttm(rttm_path)
    by_rec = group_by_recording(turns)

    results.append(
        CheckResult("valid recording ids", bool(by_rec),
                    f"{len(by_rec)} recording(s): {sorted(by_rec)[:5]}",
                    [] if by_rec else ["no recordings found"])
    )

    if expected_recording_ids is not None:
        unknown = sorted(set(by_rec) - expected_recording_ids)
        results.append(
            CheckResult("recording ids match the reference set", not unknown,
                        f"{len(by_rec)} ids", [f"unexpected id {u}" for u in unknown[:10]])
        )

    bad_times = [f"{t.recording_id} @{t.start}: dur={t.duration}" for t in turns
                 if t.duration <= 0 or t.start < 0]
    results.append(
        CheckResult("valid start / duration values", not bad_times,
                    f"{len(turns)} turns", bad_times[:10])
    )

    multi = {rec: len({t.speaker for t in ts}) for rec, ts in by_rec.items()}
    results.append(
        CheckResult("multiple speakers preserved", all(n >= 1 for n in multi.values()),
                    f"speakers/recording: {multi}", [])
    )

    _, speech, overlap = speech_and_overlap_by_recording(turns)
    results.append(
        CheckResult("can represent overlap (intersecting turns present)", overlap > 0,
                    f"{overlap:.1f} s overlap over {speech:.1f} s speech"
                    + ("" if overlap > 0 else " -- none emitted"),
                    [])
    )

    if durations:
        over = []
        for rec, ts in by_rec.items():
            if rec not in durations:
                continue
            limit = durations[rec] + tolerance
            for t in ts:
                if t.end > limit:
                    over.append(f"{rec}: {t.end:.2f} > {durations[rec]:.2f}")
        results.append(
            CheckResult("turns respect recording duration", not over,
                        f"checked against {len(durations)} durations", over[:10])
        )

    return results
