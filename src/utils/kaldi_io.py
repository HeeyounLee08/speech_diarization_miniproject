"""Readers/writers for the Kaldi-style files the DiariZen recipe consumes.

Three plain-text formats, one line per record:

``wav.scp``   ``<recording_id> <absolute_path_to_wav>``
``rttm``      ``SPEAKER <rec_id> <chan> <start> <dur> <NA> <NA> <spk> <NA> <NA>``
``all.uem``   ``<recording_id> <chan> <start_sec> <end_sec>``

The DiariZen dataset loader (``recipes/diar_ssl/dataset.py``) reads ``all.uem``
as ``{rec: [start, end]}`` and uses it to decide where chunks may start, so the
UEM doubles as the recording-duration table during training.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

AUDIO_SUFFIXES = (".wav", ".flac", ".ogg", ".mp3", ".m4a", ".sph", ".opus")


@dataclass(frozen=True)
class RttmTurn:
    """One speaker turn."""

    recording_id: str
    start: float
    duration: float
    speaker: str
    channel: str = "1"

    @property
    def end(self) -> float:
        return self.start + self.duration

    def to_line(self) -> str:
        return (
            f"SPEAKER {self.recording_id} {self.channel} "
            f"{self.start:.3f} {self.duration:.3f} <NA> <NA> {self.speaker} <NA> <NA>"
        )


# --------------------------------------------------------------------------- #
# wav.scp
# --------------------------------------------------------------------------- #
def read_scp(path: str | Path) -> Dict[str, str]:
    """``{recording_id: wav_path}``, preserving file order."""
    out: Dict[str, str] = {}
    with open(path) as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) != 2:
                raise ValueError(f"{path}:{lineno}: expected '<id> <path>', got {line!r}")
            rec, wav = parts
            if rec in out:
                raise ValueError(f"{path}:{lineno}: duplicate recording id {rec!r}")
            out[rec] = wav
    return out


def read_scp_or_audio(path: str | Path) -> Dict[str, str]:
    """``read_scp``, but a path to audio (one file, or a directory of them) also works.

    Handing a ``.wav`` straight to a ``--wav-scp`` flag is a natural mistake, and
    ``read_scp`` would meet it by trying to decode the audio as text.  Recording
    ids come from the filename stem, exactly as ``prepare_custom_data.py``
    assigns them, so both routes name a recording the same way.
    """
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        found = {
            p.stem: str(p)
            for p in sorted(path.iterdir())
            if p.is_file() and p.suffix.lower() in AUDIO_SUFFIXES
        }
        if not found:
            raise SystemExit(f"No audio found in {path} (suffixes: {list(AUDIO_SUFFIXES)})")
        return found
    if path.suffix.lower() in AUDIO_SUFFIXES:
        return {path.stem: str(path)}
    return read_scp(path)


def write_scp(path: str | Path, entries: Dict[str, str]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for rec in sorted(entries):
            fh.write(f"{rec} {entries[rec]}\n")


# --------------------------------------------------------------------------- #
# rttm
# --------------------------------------------------------------------------- #
def read_rttm(path: str | Path) -> List[RttmTurn]:
    turns: List[RttmTurn] = []
    with open(path) as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line or line.startswith(";;"):
                continue
            f = line.split()
            if len(f) < 9 or f[0] != "SPEAKER":
                raise ValueError(f"{path}:{lineno}: malformed RTTM line {line!r}")
            turns.append(
                RttmTurn(
                    recording_id=f[1],
                    channel=f[2],
                    start=float(f[3]),
                    duration=float(f[4]),
                    speaker=f[7],
                )
            )
    return turns


def write_rttm(path: str | Path, turns: Iterable[RttmTurn]) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w") as fh:
        for turn in turns:
            fh.write(turn.to_line() + "\n")
            n += 1
    return n


def group_by_recording(turns: Iterable[RttmTurn]) -> Dict[str, List[RttmTurn]]:
    grouped: Dict[str, List[RttmTurn]] = {}
    for turn in turns:
        grouped.setdefault(turn.recording_id, []).append(turn)
    return grouped


# --------------------------------------------------------------------------- #
# uem
# --------------------------------------------------------------------------- #
def read_uem(path: str | Path) -> Dict[str, Tuple[float, float]]:
    """``{recording_id: (start_sec, end_sec)}``."""
    out: Dict[str, Tuple[float, float]] = {}
    with open(path) as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            f = line.split()
            if len(f) != 4:
                raise ValueError(f"{path}:{lineno}: expected 4 fields, got {line!r}")
            out[f[0]] = (float(f[2]), float(f[3]))
    return out


def write_uem(path: str | Path, spans: Dict[str, Tuple[float, float]], channel: str = "1") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        for rec in sorted(spans):
            start, end = spans[rec]
            fh.write(f"{rec} {channel} {start:.3f} {end:.6f}\n")


# --------------------------------------------------------------------------- #
# derived quantities
# --------------------------------------------------------------------------- #
def speech_and_overlap_seconds(turns: Iterable[RttmTurn]) -> Tuple[float, float, float]:
    """Return ``(total_turn_seconds, speech_seconds, overlap_seconds)`` for turns
    that all belong to **one** recording.

    Callers with turns from several recordings must use
    :func:`speech_and_overlap_by_recording` -- every recording's timeline starts
    at 0, so pooling them here makes unrelated recordings look like they overlap
    each other and caps the union at the length of the longest one.

    ``speech_seconds`` is the union of all turns (a region counts once no
    matter how many speakers are in it); ``overlap_seconds`` is the part of the
    timeline covered by two or more simultaneous speakers.  The difference
    between ``total_turn_seconds`` and ``speech_seconds`` is exactly the
    duplicated time introduced by overlap.
    """
    events: List[Tuple[float, int]] = []
    total = 0.0
    for turn in turns:
        if turn.duration <= 0:
            continue
        total += turn.duration
        events.append((turn.start, 1))
        events.append((turn.end, -1))
    if not events:
        return 0.0, 0.0, 0.0

    events.sort()
    speech = 0.0
    overlap = 0.0
    active = 0
    prev = events[0][0]
    for time, delta in events:
        if time > prev:
            span = time - prev
            if active >= 1:
                speech += span
            if active >= 2:
                overlap += span
            prev = time
        active += delta
    return total, speech, overlap


def speech_and_overlap_by_recording(turns: Iterable[RttmTurn]) -> Tuple[float, float, float]:
    """Same three totals as :func:`speech_and_overlap_seconds`, summed correctly
    over a collection spanning multiple recordings.
    """
    total = speech = overlap = 0.0
    for rec_turns in group_by_recording(turns).values():
        t, s, o = speech_and_overlap_seconds(rec_turns)
        total += t
        speech += s
        overlap += o
    return total, speech, overlap
