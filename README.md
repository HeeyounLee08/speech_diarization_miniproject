# WavLM + EEND speaker diarization — submission release

Speaker diarization system built on **DiariZen** (WavLM → Conformer/EEND →
WeSpeaker → clustering), plus a **submission postprocessing pipeline** that
turns the raw diarization output into the interval-level submission
spreadsheet, and an evaluation method that scores it side by side with the
**pyannote `speaker-diarization-community-1`** baseline under one protocol.

Everything needed to run the pipeline end to end and to regenerate every report. 
See [MANIFEST.md](MANIFEST.md) for exactly what is (and is not) in
git. All derived artifacts are regenerable with the scripts below.

---

## 1. Pipeline overview

One command takes a raw recording to the submission CSV/ODS:

```
raw recording (.wav, read in place — never copied into the repo)
  │
  [1/5] format check          probe sample rate / channels; write a 16 kHz mono
  │                           copy only if needed, always outside the repo
  [2/5] diarization           DiariZen: WavLM Base+ → Conformer/EEND (powerset,
  │                           per-chunk local speaker activity) → WeSpeaker
  │                           ResNet34-LM embeddings → global clustering
  │                           (VBx / AHC)  →  RTTM
  [3/5] segment embeddings    one WeSpeaker embedding per RTTM segment (.npz)
  │
  [4/5] artifact filter       reject non-speech clusters (e.g. a repeated beep)
  │                           by an explicit criterion in embedding space
  [5/5] submission build      chunk the timeline, select speakers per interval
  │                           → submission CSV + ODS + report JSON
  ▼
outputs/submission_pipeline/<REC_ID>/
```

Stages 2–3 are the neural part (DiariZen inference + WeSpeaker); stages 4–5 are
pure postprocessing on the RTTM + embeddings and read no audio at all. 
Each stage is owned by its own script,so any stage can also be run (or re-run) on its own, and
`--skip-existing` resumes an interrupted run.

### Diarization core (stage 2)

Implementation comes from upstream **DiariZen** (`BUTSpeechFIT/DiariZen`,
vendored at `external/DiariZen/`, unmodified). The inference model is the
pretrained `BUT-FIT/diarizen-wavlm-base-s80-md` checkpoint
(`pretrained/diarizen/`):

* **WavLM Base+** encodes the waveform into 50 Hz, 768-d representations; a
  learned weighted sum over all 13 layer outputs feeds the backend.
* **Conformer/EEND head** predicts per-frame speaker activity per 16 s chunk
  with a **powerset** classifier (up to 4 speakers per chunk, 2 simultaneous),
  so overlapping speech is a first-class output.
* Chunk-local speaker slots carry no identity across chunks, so each local
  speaker gets a **WeSpeaker ResNet34-LM** embedding (256-d, cosine, overlap
  excluded from the crops), and **global clustering** (VBx with PLDA, or
  constrained AHC) turns local slots into recording-wide speakers.
* Output is a standard **RTTM** (one row per speaker turn; overlap = two
  intersecting rows).


### Postprocessing (stages 4–5, `postprocess_submission.py`)

Three steps

1. **Artifact-cluster rejection.** A repeated mechanical artifact is
   nearly identical every time it occurs, so its segments are almost identical to each other. The filter is implemented in this stage so that the lusters with too high self-similarity (`self_sim > 0.8`) are rejected. The cutoff was calibrated on
   the train recording's clusters.
2. **Chunking.** Surviving speech is merged into intervals wherever the silence
   gap is ≤ **4.0 s**.
3. **Per-interval speaker selection.** A speaker is listed in an interval iff
   its talk time clears a floor of `min(1.0 s, 10%` of the interval's speech`)`;
   the most-talkative speaker is always kept. Speaker *identities* are global
   (spk1 = most total talk time); the Speaker 1 / Speaker 2 *columns* are
   ordered by talk time within the interval, mirroring the annotation sheet.

The output CSV/ODS has the columns
`Recording ID, Start (s), End (s), N speaker, Speaker 1 ID, Speaker 2 ID`,
and every run writes a report JSON recording the thresholds and what they did.

---

## 2. Setup

```bash
conda env create -f environment.yml        # creates `wavlm-eend` (or activate it)
conda activate wavlm-eend
pip install -r requirements-macos.txt -c constraints-macos.txt
pip install -e external/DiariZen
pip install -e "external/DiariZen/pyannote-audio"

python scripts/check_environment.py        # sanity-check imports/devices
```

Model weights for the main system ship in `pretrained/` (DiariZen hub +
WeSpeaker). `scripts/download_models.py` re-fetches anything missing (the
WeSpeaker repo is gated on Hugging Face — accept its terms and
`huggingface-cli login` once).

---

## 3. Running the pipeline — example commands

**Full pipeline, one command** (wav → RTTM → embeddings → filter → submission):

```bash
python scripts/run_submission_pipeline.py \
    --wav /PATH/TO/RECORDING.wav \
    --out-dir outputs/submission_pipeline
```

Everything lands under `outputs/submission_pipeline/<REC_ID>/`: the RTTM, the
segment embeddings, the artifact-filtered RTTM, `<REC_ID>_submission.csv`,
`.ods`, and the report JSON. Useful flags: `--skip-existing` (resume),
`--self-tau / --gap / --min-abs / --min-frac` (postprocess thresholds;
defaults are the calibrated values above), `--segmentation-step /
--clustering-method / --batch-size` (speed knobs for stage 2 — the slow stage;
see [RUNBOOK.md](RUNBOOK.md) §D), `--start / --duration` (crop for quick
timing runs).

**Individual stages**, when iterating on one part:

```bash
# diarization only: wav -> RTTM
python scripts/infer_wavlm_eend.py \
    --wav-scp /PATH/TO/RECORDING.wav \
    --out-dir outputs/wavlm_eend_rttm/custom

# per-segment embeddings: wav + RTTM -> npz
python scripts/extract_segment_embeddings.py \
    --wav  /PATH/TO/RECORDING.wav \
    --rttm outputs/wavlm_eend_rttm/custom/REC_ID.rttm \
    --out  outputs/embeddings/REC_ID_segments.npz

# look at the cluster statistics that drive the artifact filter
python scripts/postprocess_submission.py inspect-clusters \
    --emb outputs/embeddings/REC_ID_segments.npz

# postprocess only (reuses the RTTM + embeddings above)
python scripts/postprocess_submission.py build \
    --rttm outputs/wavlm_eend_rttm/custom/REC_ID.rttm \
    --emb  outputs/embeddings/REC_ID_segments.npz \
    --out  outputs/submission/REC_ID_submission.csv \
    --report reports/postprocess/REC_ID_report.json
```

The audio is confidential: every script reads it in place from the external
path you give and refuses to copy it into the repo (the only audio ever
written is an optional 16 kHz conversion, next to the original or at
`--convert-dir`).

---

## 4. Evaluation and the Community-1 comparison

community-1 baseline and Diarizen are scored by the *same* code path, against the same references, the same
chunk definitions and the same protocol (collar 0.0, overlap **included**), so
a delta between them is a difference between systems, not between scorers.

The baseline lives at `baselines/community-1/` as a self-contained copy of the
separate pyannote project (`make setup` creates its own venv; its model is
gated on HF — see [MANIFEST.md](MANIFEST.md)). Run it there to produce its
RTTMs; this project only ever *reads* them.

**Chunk-level DER** — only parts of the recordings are hand-annotated, and the
annotated chunks (Audacity label files) are the unit of analysis; each chunk is
scored as its own mini-recording so per-condition behaviour isn't hidden in
one pooled number:

```bash
# score this system
python scripts/score_chunks.py \
    --reference-dir  data/ground_truth_labels \
    --hypothesis-dir outputs/wavlm_eend_rttm/val_rttm \
    --chunks-dir     audacity_labels/gt \
    --mapping both \
    --out-dir        reports/chunk_der

# score the baseline the same way
python scripts/score_chunks.py \
    --reference-dir  data/ground_truth_labels \
    --hypothesis-dir baselines/community-1/diar_out \
    --chunks-dir     audacity_labels/gt \
    --mapping both \
    --out-dir        reports/chunk_der_community1

# join them: per-chunk DER decomposition + deltas, tables and plots
python scripts/compare_chunk_der.py \
    --system diarizen=reports/chunk_der \
    --system community-1=reports/chunk_der_community1 \
    --out-dir reports/chunk_der_compare
```

`--mapping local` re-fits the speaker permutation inside each chunk ("how well
separated *here*"); `--mapping global` fits one permutation per recording
("did the system keep one identity per speaker"); `both` reports the pair, and
their difference is the cross-chunk identity cost. `compare_chunk_der.py` does
no scoring itself — it joins the reports and *verifies* both runs used the same
references, chunks and protocol before it will print a delta.
`--merge-speakers 'tv=tv_.*'` scores under a relaxed condition (e.g. all TV
speakers as one class) without touching the RTTMs.

**Other evaluation views:**

```bash
# weak-label (interval-level) metrics: speaker-set P/R/F1, ID consistency,
# speaker-count accuracy — both systems in one report
python scripts/eval_weak_label_sets.py \
    --csv  data/REC_ID_weak_label.csv \
    --rttm outputs/wavlm_eend_rttm/val_rttm/REC_ID.rttm \
    --rttm outputs/community1_rttm/REC_ID.rttm

# visual diff of the two systems on one time axis (+ auto-zoomed disagreements)
python scripts/plot_rttm_timeline.py \
    --rttm-a baselines/community-1/diar_out/REC_ID.rttm \
    --rttm-b outputs/wavlm_eend_rttm/custom/REC_ID.rttm \
    --label-a community-1 --label-b wavlm-eend \
    --out-dir reports/timeline

# stage-by-stage diagnosis: where does a rarely-speaking (e.g. TV) speaker
# disappear — segmentation, embedding filtering, or clustering?
python scripts/diagnose_diarizen_stages.py \
    --wav /path/outside/repo/REC_ID.wav --session REC_ID \
    --csv data/REC_ID_weak_label.csv \
    --out-dir reports/stage_diagnosis/REC_ID

# whole-recording comparison on a corpus with full references + UEM (e.g. AMI)
python scripts/compare_with_community1.py \
    --reference-rttm      data/ami/test/rttm \
    --uem                 data/ami/test/all.uem \
    --community1-rttm-dir baselines/community-1/diar_out \
    --wavlm-eend-rttm-dir outputs/wavlm_eend_rttm/test \
    --out outputs/metrics/comparison
```

All scoring reports DER **with its decomposition** (miss + false alarm +
confusion), per chunk/recording and pooled over raw seconds.

---

## 5. Repository layout

```
submission_release/
├── scripts/                    pipeline + report-producing scripts
│   ├── run_submission_pipeline.py    the one-command wrapper
│   ├── infer_wavlm_eend.py           DiariZen -> RTTM
│   ├── extract_segment_embeddings.py per-segment WeSpeaker embeddings
│   ├── postprocess_submission.py     filter / chunk / select -> CSV+ODS
│   ├── score_chunks.py, compare_chunk_der.py, compare_with_community1.py,
│   │   eval_weak_label_sets.py, diagnose_diarizen_stages.py,
│   │   plot_rttm_timeline.py         evaluation & diagnostics
│   └── prepare_custom_data.py, extract_annotation_columns.py,
│       download_models.py, check_environment.py, ...
├── src/                        shared library (device, DiariZen runner, I/O, scoring)
├── external/DiariZen/          vendored upstream @ 844f5555, unmodified
├── pretrained/{diarizen,wespeaker}/   model weights (in git)
├── baselines/community-1/      pyannote community-1 baseline project (code only)
├── configs/                    paths + training configs (training prepared, never run)
├── data/, audacity_labels/     confidential labels — submitted separately, not in git
├── outputs/, reports/          derived artifacts — not in git, fully regenerable
├── MANIFEST.md                 what ships where + how to regenerate everything
└── RUNBOOK.md                  copy-paste runbook for long recordings (speed knobs, etc.)
```

Notes:

* **Training was prepared but never run.** `configs/wavlm_{frozen,updated}_*.toml`
  and `scripts/train_wavlm_eend.py` exist and validate statically; no parameter
  in this project was ever modified by training. All reported numbers come from
  the pretrained BUT-FIT checkpoint plus this project's pipeline.
* **AMI support** (`download_ami.py`, `prepare_ami_diarizen.py`,
  `validate_dataset.py`) exists for public-benchmark validation of the
  plumbing; it is not the target data.

## Licensing

* Project code: follows DiariZen's MIT licence for derived portions.
* `BUT-FIT/diarizen-*` **weights: CC BY-NC 4.0** — research/academic use only.
* `pyannote` / `wespeaker` checkpoints: per their model cards (gated on HF).
