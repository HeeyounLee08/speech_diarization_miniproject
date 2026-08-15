# Speaker Diarization — pyannote/speaker-diarization-community-1

Local speaker diarization (who-spoke-when) using the pyannote open-weights community pipeline.

## Setup

```bash
python3 -m venv diar-env
source diar-env/bin/activate
pip install -r requirements.txt
```

Or use the Makefile:

```bash
make setup
```

### One-time model download

The weights are gated, so fetching them once needs a Hugging Face account with
the model's terms accepted and a read token:

```bash
hf auth login          # one-time, download only
hf download pyannote/speaker-diarization-community-1
```

This is the **only** step that touches the network, and it is deliberately not
part of `run_diarization.py` — see [Offline mode](#offline-mode). Once the
directory exists on disk, diarization never needs an account, a token, or a
connection again.

## Usage

Activate the venv first:

```bash
source diar-env/bin/activate
```

### Diarize audio files

```bash
python run_diarization.py audio1.wav audio2.wav --out-dir rttm_out
```

Options: `--num-speakers N`, `--min-speakers N`, `--max-speakers N`, `--device cpu|mps|auto`.

### Processing only part of a recording

`--start` and `--duration` (both in seconds) diarize a span instead of the
whole file — useful for a quick sanity check on a long recording before
committing to the full run:

```bash
python run_diarization.py audio.wav --duration 900 --out-dir rttm_out   # first 15 min
python run_diarization.py audio.wav --start 600 --duration 300          # 10:00–15:00
```

Two properties matter for confidential material:

- **No excerpt file is written.** Only the requested span is decoded into
  memory and handed to the pipeline as a waveform, so the audio is never
  copied out of its read-only directory. Cropping goes through the
  pipeline's own audio reader, so the excerpt is downmixed and resampled
  exactly as a whole-file run would be.
- **RTTM times stay on the original recording's clock.** With `--start 600`,
  a turn 3 s into the excerpt is written as `603`, not `3`, so the output
  scores directly against a reference annotated over the full file.

A `--duration` past the end of the file stops at the end rather than padding
with silence. A `--start` at or past the end is an error.

Hyperparameters can be inspected and overridden:

```bash
python run_diarization.py --show-params
python run_diarization.py audio.wav --set clustering.threshold=0.7
```

See [TUNING.md](TUNING.md) for the four tunable parameters, what each one
trades off, and the annotation-convention pitfalls that make a lower DER
misleading.

### Compute device (CPU vs MPS)

MPS (Apple GPU) requires macOS 14.0+. This machine now runs macOS 26.6.1, so
MPS is enabled and is the default for `make` (`DEVICE := mps`).

Measured on `smoke_test.wav` (22.16 s, mono 16 kHz), best of 3 inference runs
with model load excluded:

| Device | Pipeline load | Inference | Speed vs. audio |
| ------ | ------------- | --------- | --------------- |
| CPU    | 2.88 s        | 17.09 s   | 0.77× real time |
| MPS    | 2.52 s        | 3.24 s    | 0.15× real time |

MPS is ~5.3× faster on inference and its RTTM is **byte-for-byte identical**
to the CPU output (same 2 speakers, same boundaries to the millisecond), so
the speedup costs nothing in accuracy.

`--device auto` probes MPS with a real tensor allocation and falls back to CPU
if it is unavailable, which keeps the scripts portable to older machines.
`PYTORCH_ENABLE_MPS_FALLBACK=1` is set in `run_diarization.py` so any op
lacking an MPS kernel silently runs on CPU instead of erroring.

### Evaluate DER against reference RTTMs

```bash
python evaluate_der.py --ref labels_rttm/ --hyp rttm_out/
```

Options: `--collar 0.25`, `--skip-overlap`.

## Language support

The pipeline is **language-agnostic by construction**. Nothing in it consumes
text, phonemes, or a language ID — `config.yaml` chains a powerset
segmentation model, a WeSpeaker embedding model, and VBx/PLDA clustering, all
of which work on acoustic speaker characteristics only. There is no language
parameter to set.

The model card states no supported-language list and has no `language:` tag.
The only evidence of coverage is indirect, via its benchmark table:

| Benchmark   | Language          | `community-1` DER |
| ----------- | ----------------- | ----------------- |
| REPERE      | **French**        | 8.9 %             |
| AMI (IHM)   | English           | 17.0 %            |
| VoxConverse | English           | 11.2 %            |
| AISHELL-4   | Mandarin          | 11.7 %            |
| AliMeeting  | Mandarin          | 20.3 %            |
| RAMC        | Mandarin          | 20.8 %            |
| CALLHOME    | multilingual, tel | 26.7 %            |

French is directly represented (REPERE). **German is not benchmarked
anywhere on the card** — no German-specific number is published for
`community-1`, so German performance is unverified rather than unsupported.

### French benchmark (Simsamu)

`samples/audio_fr/` holds 8 recordings (~38 min) from
[Simsamu](https://huggingface.co/datasets/medkit/simsamu) — French
medical-dispatch phone dialogues, MIT licensed, 8 kHz mono telephone audio.
Measured 2026-08-08 on MPS:

| Scoring                             | DER     |
| ----------------------------------- | ------- |
| Strict (collar 0, overlap included) | 20.13 % |
| Strict, excluding `dj_2022_arme_2`  | 16.69 % |
| Lenient (collar 0.25, skip overlap) | 14.37 % |

Seven of the eight recordings score 13–20 % strict with **speaker confusion
under 1.6 %** — errors are almost entirely missed speech and false alarm, i.e.
voice-activity boundaries rather than getting speakers mixed up. That lands
sensibly between the card's French broadcast number (REPERE, 8.9 %) and its
telephone number (CALLHOME, 26.7 %), which is what 8 kHz dispatch audio should
do.

`dj_2022_arme_2` is an outlier at 61.6 %: it is the only 3-speaker file, and
the pipeline merges the two main speakers into a single cluster (39.5 %
confusion). Forcing `--num-speakers 3` recovers some of it (41.2 %) but does
not fix the merge.

> **Gotcha when adding Simsamu data:** its RTTMs ship with `<NA>` in the URI
> column. `pyannote.database.util.load_rttm` parses that as null and returns
> an empty dict, so `evaluate_der.py` fails with "empty RTTM". Stamp the file
> stem into field 2 of each reference RTTM before scoring.

## Offline mode

Offline operation is **enforced by `run_diarization.py` itself**, not left to
the caller. There is nothing to export and no flag to remember:

```bash
python run_diarization.py audio.wav --out-dir rttm_out
```

```
[info] local offline mode: HF_HUB_OFFLINE=1, HF_HUB_DISABLE_TELEMETRY=1, PYANNOTE_METRICS_ENABLED=0, DO_NOT_TRACK=1
[info] model dir: /Users/<you>/.cache/huggingface/hub/models--pyannote--speaker-diarization-community-1/snapshots/<sha>
[info] no Hugging Face access, no token, no network I/O
```

Four things make that guarantee hold:

1. **The pipeline loads from a local directory, never a repo ID.** `MODEL_DIR`
   points at the directory holding `config.yaml` plus `segmentation/`,
   `embedding/` and `plda/`; it is passed to `Pipeline.from_pretrained()` as a
   path. A repo ID would send pyannote down its hub code path instead.
2. **Four environment variables are forced before `torch`/`pyannote` are
   imported** — `HF_HUB_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`,
   `PYANNOTE_METRICS_ENABLED=0`, `DO_NOT_TRACK=1`. Ordering is load-bearing:
   pyannote reads `PYANNOTE_METRICS_ENABLED` at import time, so setting it
   afterwards would be a no-op. They are assigned, not `setdefault`-ed, so an
   inherited environment cannot re-enable a network call.
3. **A startup check re-verifies all four** and fails before any audio file is
   opened, so a misconfiguration is caught while nothing confidential has been
   read.
4. **A missing `MODEL_DIR` is a hard error.** There is no download fallback.

There is no `--token` option and no token handling anywhere in the script.

Override the model location when the weights live outside the HF cache:

```bash
export PYANNOTE_MODEL_DIR=/path/to/speaker-diarization-community-1
```

By default the script resolves the cache snapshot by reading `refs/main` as a
plain text file — filesystem access only, no hub contact, and no hard-coded
snapshot hash to go stale after a re-download.

### Verifying the guarantee

Point the hub at a dead port and hand it a bad token; a successful run proves
nothing reached the network:

```bash
HF_ENDPOINT=http://127.0.0.1:1 HF_TOKEN=invalid \
    python run_diarization.py audio.wav --out-dir rttm_out
```

## Long runs that outlive the terminal

Diarization runs at roughly 0.15× real time on MPS (0.77× on CPU), so a long
recording — or a large batch — can still outlast a session. `run_ami_bg.sh` is
the pattern for that: it is resumable (each stage is skipped if its output
already exists). It also exports `HF_HUB_OFFLINE=1`, now redundant with the
script's own enforcement but harmless as belt-and-braces.

Launch it into its own session so no SIGHUP can reach it (macOS has no
`setsid`, hence the `perl` shim; `caffeinate -i` blocks idle sleep):

```bash
nohup perl -e 'use POSIX; POSIX::setsid(); exec @ARGV' \
    caffeinate -i bash run_ami_bg.sh </dev/null >/dev/null 2>&1 &
```

Check on it at any time from any shell:

```bash
./check_ami.sh
```

Note: `caffeinate -i` prevents *idle* sleep only. Closing the lid suspends the
machine anyway; that pauses the run rather than killing it, and it resumes on
wake. To keep working with the lid shut, clamshell sleep has to be disabled
separately — `sleepless_until_done.sh` does that and restores the setting once
the run finishes (or on Ctrl-C, or after a 2 h hard stop):

```bash
sudo ./sleepless_until_done.sh
```

Stay on AC power, and don't put the machine in a bag while it runs — the CPU is
pegged and the lid is shut.

## Confidential data

`DATA_DIR` contains confidential audio. It is **read-only** — never copy, move, upload, or transmit its contents. Never pass it to any cloud API or hosted service.

Confidential audio is read and processed entirely on this machine; see
[Offline mode](#offline-mode) for how `run_diarization.py` enforces that.

Two model variants must never be used with this data: the **`-cloud`** variant
and **`precision-2`**. Both upload the audio to a remote API. Only the
open-weights `community-1` pipeline used here runs locally.
