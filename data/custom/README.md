# Your data goes here (placeholder)

Nothing in this directory is real yet. Replace the `*_PLACEHOLDER` folders — or
better, leave your corpus where it is and just point the scripts at it, since
`wav.scp` stores absolute paths and your audio is **never copied**.

## What you provide

```
/PATH/TO/YOUR/AUDIO/            60-minute WAV files, one per recording
    MEETING_001.wav
    MEETING_002.wav
    ...

/PATH/TO/YOUR/ANNOTATIONS/      one per recording (RTTM, or CSV, or JSON)
    MEETING_001.rttm
    MEETING_002.rttm
    ...
```

**The recording ID is the audio filename stem.** `MEETING_001.wav` →
`MEETING_001`, and its annotation must use that same ID. That is the only
naming rule.

### Audio requirements
* **16 kHz mono.** WavLM's convolutional stack assumes 16 kHz, and every
  training target index is derived from that frame rate.
* If yours is a different rate or stereo, pass `--convert-dir` and 16 kHz mono
  copies are written there. **Your originals are never modified.**
* 60-minute files are fine for training (they are read in 8-second slices, never
  loaded whole). See the throughput note in `RUNBOOK.md` for inference.

### Annotation formats — pick whichever you already have

`rttm` (one file per recording, or one combined file):
```
SPEAKER MEETING_001 1 12.340 3.910 <NA> <NA> Alice <NA> <NA>
SPEAKER MEETING_001 1 15.100 2.005 <NA> <NA> Bob   <NA> <NA>
```

`csv` (single file with a `recording_id` column, or one `<rec_id>.csv` each):
```
recording_id,start,end,speaker
MEETING_001,12.34,16.25,Alice
MEETING_001,15.10,17.105,Bob
```

`json`:
```json
[{"recording_id": "MEETING_001", "start": 12.34, "end": 16.25, "speaker": "Alice"}]
```

`none` — inference only, no reference needed.

### Rules that matter
* Times in **seconds**, absolute from the start of the recording.
* **Do not merge overlapping turns.** Two people talking at once = two rows with
  intersecting intervals. Collapsing them removes exactly what the EEND head
  models.
* Silence needs no rows — a gap is non-speech.
* Speaker labels only need to be consistent *within* a recording.
* No recording ID may appear in two splits. `validate_dataset.py` enforces this.

## Splits

Put one recording ID per line in `splits/train.txt`, `splits/dev.txt`,
`splits/test.txt`. If you don't have a split in mind, `--auto-split 0.8 0.1 0.1`
assigns them deterministically by hash of the ID (stable across runs — it will
never silently reshuffle between runs and invalidate a comparison).
