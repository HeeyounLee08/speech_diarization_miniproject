#!/usr/bin/env python3
"""Extract one WeSpeaker embedding per RTTM segment, for post-hoc cluster QC.

Motivation: the diarization output on the test file contains a cluster that is
suspected to be a non-speech artifact (a repeated beep). Rather than deleting
it by hand, we quantify how far each cluster sits from the others in the
speaker-embedding space and reject artifact clusters by an explicit criterion
(see ``scripts/postprocess_submission.py``). This script produces the raw
material for that: an embedding for every RTTM segment, saved as ``.npz``.

The audio is confidential: it is read in place from the external path you give
(never copied into the repo), and only derived embeddings are stored.

    python scripts/extract_segment_embeddings.py \
        --wav  /PATH/TO/REC_ID.wav \
        --rttm outputs/wavlm_eend_rttm/custom/REC_ID.rttm \
        --out  outputs/embeddings/REC_ID_segments.npz

Segments shorter than ``--min-dur`` (default 0.4 s) are skipped -- fbank
features on shorter crops are unreliable -- and reported per speaker so you
can see that no cluster was silently emptied.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.device import resolve_device  # noqa: E402
from src.inference.diarizen_runner import DEFAULT_EMBEDDING  # noqa: E402

EXPECTED_SR = 16_000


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


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--wav", required=True, type=Path,
                    help="audio file (read in place, never copied)")
    ap.add_argument("--rttm", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path, help="output .npz path")
    ap.add_argument("--embedding", type=Path, default=DEFAULT_EMBEDDING,
                    help="WeSpeaker checkpoint (default: the one used for diarization)")
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cpu"])
    ap.add_argument("--min-dur", type=float, default=0.4,
                    help="skip segments shorter than this many seconds (default 0.4)")
    args = ap.parse_args()

    for p in (args.wav, args.rttm, args.embedding):
        if not p.is_file():
            raise SystemExit(f"no such file: {p}")

    import soundfile as sf
    import torch
    from pyannote.audio.pipelines.speaker_verification import PretrainedSpeakerEmbedding

    segments = read_rttm(args.rttm)
    device = resolve_device(args.device)
    model = PretrainedSpeakerEmbedding(str(args.embedding), device=device)

    audio = sf.SoundFile(str(args.wav))
    if audio.samplerate != EXPECTED_SR:
        raise SystemExit(
            f"{args.wav} has sample rate {audio.samplerate}, expected {EXPECTED_SR} "
            f"(use the converted_16k copy)"
        )

    embeddings, speakers, starts, durations = [], [], [], []
    skipped: dict[str, int] = {}
    t0 = time.perf_counter()
    with torch.inference_mode():
        for i, (speaker, start, duration) in enumerate(segments):
            if duration < args.min_dur:
                skipped[speaker] = skipped.get(speaker, 0) + 1
                continue
            first = int(round(start * EXPECTED_SR))
            n = int(round(duration * EXPECTED_SR))
            audio.seek(first)
            crop = audio.read(n, dtype="float32", always_2d=True).mean(axis=1)
            waveform = torch.from_numpy(crop).reshape(1, 1, -1)
            emb = model(waveform)  # (1, D) numpy
            if not np.isfinite(emb).all():
                skipped[speaker] = skipped.get(speaker, 0) + 1
                continue
            embeddings.append(emb[0].astype(np.float32))
            speakers.append(speaker)
            starts.append(start)
            durations.append(duration)
            if (i + 1) % 50 == 0:
                print(f"  {i + 1}/{len(segments)} segments  "
                      f"({time.perf_counter() - t0:.1f} s)")
    audio.close()

    if not embeddings:
        raise SystemExit("every segment was skipped -- lower --min-dur?")

    meta = {
        "wav": str(args.wav.resolve()),
        "rttm": str(args.rttm.resolve()),
        "embedding_model": str(args.embedding),
        "device": str(device),
        "min_dur": args.min_dur,
        "num_segments_rttm": len(segments),
        "num_segments_embedded": len(embeddings),
        "skipped_per_speaker": skipped,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        embedding=np.stack(embeddings),
        speaker=np.array(speakers),
        start=np.array(starts, dtype=np.float64),
        duration=np.array(durations, dtype=np.float64),
        meta=json.dumps(meta),
    )

    per_spk: dict[str, list[float]] = {}
    for spk, dur in zip(speakers, durations):
        per_spk.setdefault(spk, []).append(dur)
    print(f"\nwrote {args.out}  ({len(embeddings)}/{len(segments)} segments embedded, "
          f"{time.perf_counter() - t0:.1f} s)")
    for spk in sorted(per_spk):
        print(f"  speaker {spk:>4}: {len(per_spk[spk]):4d} segments "
              f"({sum(per_spk[spk]):7.1f} s), {skipped.get(spk, 0)} skipped as < "
              f"{args.min_dur} s")
    only_skipped = set(skipped) - set(per_spk)
    for spk in sorted(only_skipped):
        print(f"  speaker {spk:>4}: 0 embedded, ALL {skipped[spk]} segments skipped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
