"""Write a dataset split in the Kaldi-style layout the DiariZen recipe reads.

    <split>/wav.scp    <rec_id> <abs_path_to_16k_wav>
    <split>/rttm       SPEAKER <rec_id> 1 <start> <dur> <NA> <NA> <spk> <NA> <NA>
    <split>/all.uem    <rec_id> 1 <start_sec> <end_sec>

This module is deliberately corpus-agnostic.  ``prepare_ami_diarizen.py`` is
just one producer of :class:`Recording` objects; a future private corpus only
has to yield the same objects to get an identical, validated layout.  See
"Plugging in your own data" in the README.

Design rules that matter for diarization correctness:

* Turns are written **as given**.  No merging of adjacent turns from the same
  speaker, no dropping of simultaneous turns.  Overlap is represented the only
  way RTTM can represent it -- as two rows whose intervals intersect -- and
  collapsing it would silently change the reference.
* Silence is implicit.  A gap between turns is non-speech; there is no row for
  it, and the UEM still covers it, so misses in silence are scored.
* The UEM spans the full recording (0 .. duration) unless the caller overrides
  it.  DiariZen's training dataset loader also reads ``all.uem`` as its
  recording-duration table, so a truncated UEM silently truncates training data.
* Recording IDs are deterministic and sorted, so re-running produces
  byte-identical files.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from src.utils.kaldi_io import RttmTurn, write_rttm, write_scp, write_uem


@dataclass
class Recording:
    """One recording plus its reference speaker turns."""

    recording_id: str
    wav_path: Path
    duration: float
    turns: List[RttmTurn] = field(default_factory=list)
    uem: Optional[Tuple[float, float]] = None

    def uem_span(self) -> Tuple[float, float]:
        return self.uem if self.uem is not None else (0.0, self.duration)


def turns_from_arrays(
    recording_id: str,
    starts: Sequence[float],
    ends: Sequence[float],
    speakers: Sequence[str],
    min_duration: float = 0.0,
) -> Tuple[List[RttmTurn], int]:
    """Build RTTM turns from parallel start/end/speaker arrays.

    Returns ``(turns, n_skipped)``.  Turns with non-positive duration are
    skipped and counted rather than silently written -- a zero-length row is
    legal RTTM syntax but meaningless as a reference, and dscore treats it
    inconsistently.
    """
    if not (len(starts) == len(ends) == len(speakers)):
        raise ValueError(
            f"{recording_id}: array lengths differ "
            f"(starts={len(starts)}, ends={len(ends)}, speakers={len(speakers)})"
        )

    turns: List[RttmTurn] = []
    skipped = 0
    for start, end, spk in zip(starts, ends, speakers):
        start = float(start)
        end = float(end)
        duration = end - start
        if duration <= min_duration:
            skipped += 1
            continue
        turns.append(
            RttmTurn(recording_id=recording_id, start=start, duration=duration, speaker=str(spk))
        )

    # sort by (start, speaker) so the file is deterministic; ordering is not
    # semantically meaningful in RTTM but reproducibility is.
    turns.sort(key=lambda t: (t.start, t.speaker, t.duration))
    return turns, skipped


def write_split(split_dir: str | Path, recordings: Iterable[Recording]) -> Dict[str, int]:
    """Write ``wav.scp`` / ``rttm`` / ``all.uem`` for one split.

    Returns a small stats dict for the preparation report.
    """
    split_dir = Path(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)

    recordings = sorted(recordings, key=lambda r: r.recording_id)
    if not recordings:
        raise ValueError(f"no recordings to write into {split_dir}")

    ids = [r.recording_id for r in recordings]
    if len(set(ids)) != len(ids):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"duplicate recording ids in {split_dir}: {dupes}")

    write_scp(split_dir / "wav.scp", {r.recording_id: str(r.wav_path.resolve()) for r in recordings})

    all_turns: List[RttmTurn] = []
    for rec in recordings:
        all_turns.extend(rec.turns)
    n_turns = write_rttm(split_dir / "rttm", all_turns)

    write_uem(split_dir / "all.uem", {r.recording_id: r.uem_span() for r in recordings})

    speakers = {t.speaker for t in all_turns}
    return {
        "num_recordings": len(recordings),
        "num_turns": n_turns,
        "num_speakers": len(speakers),
        "total_duration_s": round(sum(r.duration for r in recordings), 2),
    }
