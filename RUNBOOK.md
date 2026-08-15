# Runbook — your own 60-minute recordings

Copy-paste commands. Replace `/PATH/TO/YOUR/...` with real paths when you have
them. **Everything here is unrun placeholder scaffolding** — no training has
happened in this project, and these commands are for you to run locally.

Your audio is **referenced in place, never copied** (`wav.scp` holds absolute
paths). Nothing here makes a network call.

```bash
conda activate wavlm-eend
cd /PATH/TO/THIS/REPO
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

---

## 0. Placeholders to replace

| Placeholder | Meaning |
|---|---|
| `/PATH/TO/YOUR/AUDIO` | folder of 60-min WAVs, one per recording |
| `/PATH/TO/YOUR/ANNOTATIONS` | folder of `<rec_id>.rttm` (or a CSV/JSON — see `data/custom/README.md`) |
| `/PATH/TO/CONVERTED` | only if your audio is not already 16 kHz mono |

**Recording ID = audio filename stem.** `MEETING_001.wav` → `MEETING_001`, and
the annotation must use the same ID.

---

## A. Inference only (no labels yet)

```bash
python scripts/prepare_custom_data.py \
    --audio-dir /PATH/TO/YOUR/AUDIO \
    --format none \
    --single-split test \
    --out-dir data/custom

python scripts/validate_dataset.py --data-dir data/custom --splits test

python scripts/infer_wavlm_eend.py \
    --wav-scp data/custom/test/wav.scp \
    --out-dir outputs/wavlm_eend_rttm/custom \
    --device mps \
    --skip-existing            # safe to re-run; finished files are not redone
```

Both scripts also take a **single audio file** where they take a folder, which
is the quickest way to time one recording:

```bash
python scripts/infer_wavlm_eend.py \
    --wav-scp /PATH/TO/YOUR/AUDIO/MEETING_001.wav \
    --out-dir outputs/wavlm_eend_rttm/custom --device mps
```

The recording id is the filename stem either way, so this and the `wav.scp`
route produce identical RTTM.

Read §D first — the defaults are slow on 60-minute files.

---

## B. With labels: prepare → validate → (later) train

```bash
python scripts/prepare_custom_data.py \
    --audio-dir    /PATH/TO/YOUR/AUDIO \
    --annotations  /PATH/TO/YOUR/ANNOTATIONS \
    --format       rttm \
    --out-dir      data/custom \
    --train-list   data/custom/splits/train.txt \
    --dev-list     data/custom/splits/dev.txt \
    --test-list    data/custom/splits/test.txt \
    --report       reports/custom_preparation.json
    # no split lists yet? swap the three --*-list flags for:
    #   --auto-split 0.8 0.1 0.1

python scripts/validate_dataset.py --data-dir data/custom
```

Do not skip the validation step. It catches the quiet mistakes: a UEM that
stops before the audio ends (silently truncates training data), overlap
accidentally collapsed, a recording ID in two splits.

Then **validate the training setup without training**:

```bash
python scripts/train_wavlm_eend.py --config configs/wavlm_frozen_custom_mps.toml
python scripts/train_wavlm_eend.py --config configs/wavlm_updated_custom_mps.toml
```

That instantiates the model, datasets, dataloaders and optimizers and prints
the exact launch command. It runs **no** forward pass, **no** backward pass and
**no** optimizer step.

Already-prepared data somewhere else? Skip the custom configs entirely:

```bash
python scripts/train_wavlm_eend.py \
    --config configs/wavlm_frozen_ami_mps.toml --data-dir /PATH/TO/PREPARED
```

---

## C. Training — NOT RUN, and deliberately double-gated

```bash
# frozen WavLM (train the Conformer only) — cheaper, run this first
python scripts/train_wavlm_eend.py \
    --config configs/wavlm_frozen_custom_mps.toml --mode launch --yes-train

# updated WavLM (fine-tune everything, dual optimizer)
python scripts/train_wavlm_eend.py \
    --config configs/wavlm_updated_custom_mps.toml --mode launch --yes-train
```

Without `--yes-train` the script refuses and exits 2. Before your first real
run, read "Memory mitigations, in the order to try them" in the README — the
configs start at `batch_size = 1` with gradient accumulation because training
memory on MPS has **not** been profiled here (profiling it needs a backward
pass, which was out of scope).

Afterwards, your trained model is a drop-in for inference:

```bash
python scripts/infer_wavlm_eend.py \
    --checkpoint-dir outputs/checkpoints/<your_run> \
    --wav-scp data/custom/test/wav.scp \
    --out-dir outputs/wavlm_eend_rttm/custom_trained
```

---

## D. Throughput on 60-minute files — read this before a big batch

**Measured on this M1**, pretrained DiariZen, `seg_duration=16`,
`segmentation_step=0.1`, VBx clustering, WavLM+Conformer on MPS:

| Audio | WeSpeaker device | Wall time | RTF |
|---|---|---|---|
| 30 s | cpu | 31.5 s | 1.05× |
| 30 s | **mps** | **8.0 s** | **0.27×** |
| 17.5 min (AMI ES2004a) | cpu | 4331 s (72 min) | 4.13× |
| 17.5 min (AMI ES2004a) | mps | see `outputs/wavlm_eend_rttm/es2004a_mps/` | — |

WeSpeaker on MPS is **3.9× faster than CPU on the 30 s example, with
byte-identical output** — that is now the default. The whole pipeline was also
verified to produce byte-identical RTTM on MPS vs CPU.

### The important caveat: RTF gets *worse* with length, and MPS does not fix it

```
30 s      RTF 0.27×      (fast)
17.5 min  RTF 4.13×      (15x worse per second of audio)
```

Two costs scale differently. `segmentation_step=0.1` advances the 16 s window
by 1.6 s, so **chunk count grows linearly** with duration — that part MPS
accelerates. But **VBx clustering grows super-linearly** in the number of
embeddings, and it is numpy/scipy on CPU, so no GPU setting touches it. As
recordings get longer, clustering takes over as the bottleneck.

**Do not extrapolate a short-file RTF to a 60-minute file.** Scaling the 30 s
number would predict ~16 s for an hour of audio; the real 17.5-min measurement
is ~270× that. I made exactly this mistake during the build.

For a **60-minute** file expect on the order of **2 250 windows and ~9 000
embedding passes**, with clustering over 9 000 vectors. Budget generously and
**measure one of your own files before committing to a batch.**

### Knobs, cheapest first

```bash
# 1. Coarser segmentation step: 5x fewer windows AND a 5x smaller clustering
#    problem. Attacks both bottlenecks — the biggest single win.
--segmentation-step 0.5

# 2. Cheaper clustering than VBx. Also what upstream's own AMI recipe uses.
--clustering-method AgglomerativeClustering --ahc-threshold 0.70 --min-cluster-size 30

# 3. Larger inference batch (16 GB unified memory is the ceiling).
--batch-size 64
```

Knobs 1–3 are **untested here**; only the device comparison above was measured.
Time one of your own files both ways before a long batch:

```bash
python scripts/infer_wavlm_eend.py \
    --wav-scp data/custom/test/wav.scp --limit 1 \
    --out-dir /tmp/timing_default --device mps

python scripts/infer_wavlm_eend.py \
    --wav-scp data/custom/test/wav.scp --limit 1 \
    --out-dir /tmp/timing_fast --device mps \
    --segmentation-step 0.5 --clustering-method AgglomerativeClustering \
    --ahc-threshold 0.70 --min-cluster-size 30
```

Each writes `inference_summary.json` with per-recording wall time and RTF. With
labels, score both against the same reference to see what the speedup costs:

```bash
python scripts/score_rttm.py \
    --reference-rttm data/custom/test/rttm --uem data/custom/test/all.uem \
    --hypothesis /tmp/timing_fast --collar 0.0
```

Long runs survive a closed terminal with `nohup`:

```bash
nohup python scripts/infer_wavlm_eend.py ... > outputs/logs/custom_infer.log 2>&1 &
```

`--skip-existing` makes an interrupted batch resumable.

---

## E. Comparing against Community-1

Both systems must see **identical audio** or the comparison measures the audio,
not the systems.

```bash
python scripts/compare_with_community1.py \
    --reference-rttm      data/custom/test/rttm \
    --uem                 data/custom/test/all.uem \
    --community1-rttm-dir /PATH/TO/COMMUNITY1/RTTMS \
    --wavlm-eend-rttm-dir outputs/wavlm_eend_rttm/custom \
    --out outputs/metrics/custom_comparison
```

Writes a CSV with per-recording DER / Miss / FA / Confusion for both systems.
By default only recordings present in both are scored, so a file one system
never saw cannot silently count as 100% miss.

Convention: `--collar 0.0`, overlap included.

---

## F. Confidential data

* Audio is referenced by absolute path and **never copied**; the only exception
  is `--convert-dir`, which writes 16 kHz mono copies into the directory you
  name and leaves your originals untouched.
* No script here uploads or transmits anything. Model/dataset downloads are
  separate one-off scripts (`download_models.py`, `download_ami.py`) and touch
  none of your data.
* Once the models are cached, the whole pipeline runs offline:
  `export HF_HUB_OFFLINE=1`.
* `.gitignore` excludes all audio, everything under `data/` (except
  `data/custom/README.md`) and `audacity_labels/`, and every recording-derived
  artifact (`outputs/`, `reports/`, `baselines/community-1/diar_out*/`), so
  neither your audio, your labels, the manifests holding absolute paths, nor
  anything computed from the recordings is committed by accident. Audio and
  ground-truth labels are submitted separately; everything else is regenerable
  from them (see `MANIFEST.md`).
