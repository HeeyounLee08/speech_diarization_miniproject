# Submission release — manifest

Curated copy of `wavlm_eend_diarization` containing everything needed to run the
**submission postprocessing pipeline** end-to-end, plus every script that
produces the contents of `reports/`. Code and pipeline logic are unchanged; only
the folder was pruned. Assembled 2026-08-15.

**Confidentiality policy (what git carries):** this repository ships **code,
configs, docs and model weights only**. The audio and the ground-truth labels
are confidential and are submitted separately, outside git. Everything derived
from the recordings — predicted RTTMs, speaker embeddings, submission CSV/ODS,
evaluation reports — is likewise excluded by `.gitignore` and is **fully
regenerable** from audio + labels with the scripts below. Recording IDs are
treated as sensitive and do not appear in committed files.

## Layout

| Path | What it is | In git? |
|---|---|---|
| `scripts/` | Pipeline + report-producing scripts (see below) | yes |
| `src/` | Shared library code (device handling, DiariZen runner, I/O, scoring) | yes |
| `external/DiariZen/` | Vendored upstream DiariZen @ `844f5555` (`.git` stripped; commit pinned in `requirements-macos.txt`) | yes |
| `pretrained/diarizen/` | `BUT-FIT/diarizen-wavlm-base-s80-md` hub (segmentation model, WavLM weights embedded) | yes |
| `pretrained/wespeaker/` | WeSpeaker ResNet34-LM speaker embedding checkpoint | yes |
| `configs/` | Path + training configs | yes |
| `baselines/community-1/` | The pyannote `speaker-diarization-community-1` baseline project used for comparison (scripts + pinned `requirements.txt`) | code only — its RTTM outputs (`diar_out*/`) are excluded |
| `data/` | Labels/annotations (ground-truth RTTMs, weak-label CSV, manual annotations, splits) | **no** — only `data/custom/README.md` (format docs); labels are submitted separately |
| `audacity_labels/gt/` | Ground-truth chunk boundaries (`score_chunks.py --chunks-dir` input) | **no** — part of the separately submitted labels |
| `outputs/` | Diarization RTTMs, per-segment embeddings (npz), submission CSV/ODS | **no** — regenerate (see below) |
| `reports/` | Generated reports (calibration, DER scoring, diagnostics, environment) | **no** — regenerate (see below) |
| `README.md`, `RUNBOOK.md` | Original project docs (paths in them refer to this same layout) | yes |

## Environment

```bash
conda env create -f environment.yml   # or: conda activate wavlm-eend
pip install -r requirements-macos.txt -c constraints-macos.txt
pip install -e external/DiariZen
pip install -e "external/DiariZen/pyannote-audio"
```

## Running the submission pipeline

The audio is confidential and lives **outside** this folder; scripts read it in
place and never copy it into the tree.

```bash
# full pipeline: wav -> RTTM -> embeddings -> filter -> submission CSV/ODS
python scripts/run_submission_pipeline.py --wav /PATH/TO/RECORDING.wav

# postprocess only (reuses the RTTM + embeddings the two steps above produced):
python scripts/postprocess_submission.py build \
    --rttm outputs/wavlm_eend_rttm/custom/REC_ID.rttm \
    --emb  outputs/embeddings/REC_ID_segments.npz \
    --out  outputs/submission/REC_ID_submission.csv \
    --report reports/postprocess/REC_ID_report.json
```

Calibrated defaults (see `reports/postprocess/` after a run): artifact filter
`self_sim > 0.8`, chunk gap `4.0 s`, per-interval floor `min(1.0 s, 10%)`.

## Regenerating everything that is not in git

Given the separately submitted audio + labels, place the labels back at the
paths the scripts expect (`data/ground_truth_labels/`, `data/*_weak_label.csv`,
`audacity_labels/gt/`, and `data/custom/` via `prepare_custom_data.py` — see
`data/custom/README.md`), then:

| Excluded artifact | Producer |
|---|---|
| `outputs/wavlm_eend_rttm/` | `run_submission_pipeline.py` / `infer_wavlm_eend.py` |
| `outputs/embeddings/` | `extract_segment_embeddings.py` |
| `outputs/submission/` | `postprocess_submission.py` |
| `baselines/community-1/diar_out*/`, `outputs/community1_rttm/` | baseline `run_diarization.py` (see below) |
| `reports/chunk_der*` | `score_chunks.py`, `compare_chunk_der.py` |
| `reports/timeline/`, `reports/weak_label_eval/` | `plot_rttm_timeline.py`, `eval_weak_label_sets.py` + `plot_weak_label_eval.py` |
| `reports/stage_diagnosis/` | `diagnose_diarizen_stages.py` |
| `reports/postprocess/` | `postprocess_submission.py` |
| dataset/env reports | `validate_dataset.py`, `check_environment.py` |

## Scripts included

**Submission pipeline:** `run_submission_pipeline.py` (wrapper),
`infer_wavlm_eend.py` (DiariZen → RTTM), `extract_segment_embeddings.py`,
`postprocess_submission.py`, `prepare_custom_data.py` (audio probe/convert),
`extract_annotation_columns.py` (turns the raw annotation export into the
cleaned manual-annotation CSV), `download_models.py`, `check_environment.py`.

**Report producers:** `score_chunks.py`, `compare_chunk_der.py`,
`compare_with_community1.py`, `diagnose_diarizen_stages.py`,
`plot_rttm_timeline.py`, `eval_weak_label_sets.py`, `plot_weak_label_eval.py`,
`validate_dataset.py`, `download_ami.py`, `prepare_ami_diarizen.py`,
`train_wavlm_eend.py`.

## Community-1 baseline (`baselines/community-1/`)

Self-contained copy of the separate baseline project (originally
`~/Desktop/community-1`). The `[community1]` block in `configs/paths.toml`
points at this vendored copy with root-relative paths; note that no code parses
that block — the comparison scripts take the baseline's RTTM paths as CLI
arguments. Its RTTM outputs (`diar_out*/`) are **not committed** (recording
IDs + derived predictions); regenerate them with the baseline itself, then
score against this project's system:

```bash
python scripts/score_chunks.py \
    --reference-dir  data/ground_truth_labels \
    --hypothesis-dir baselines/community-1/diar_out \
    --chunks-dir     audacity_labels/gt \
    --mapping both \
    --out-dir        reports/chunk_der_community1
```

(Swap `--hypothesis-dir` for `outputs/wavlm_eend_rttm/...` to score this
project's system the same way. The `reports/*_collar025` variants add
`--collar 0.5` — pyannote's collar is the *total* excluded width per boundary,
so 0.5 reproduces the literature's ±0.25 s per-side collar.)

- **Setup:** `cd baselines/community-1 && make setup` (creates the `diar-env`
  venv from the pinned `requirements.txt`; the 1 GB venv itself is not shipped).
- **Model weights are NOT bundled** (gated Hugging Face repo
  `pyannote/speaker-diarization-community-1`, ~31 MB): on a new machine, accept
  the model's conditions on Hugging Face and log in with an HF token once so the
  weights land in the HF cache — `run_diarization.py` then runs fully offline
  from that cache (see its `MODEL_DIR` / `HF_HOME` notes).

## Deliberately excluded (via `.gitignore`)

- **All audio** (confidential; submitted separately, referenced by absolute
  path only)
- **All labels/annotations** (`data/` except `data/custom/README.md`,
  `audacity_labels/`) — confidential; submitted separately
- **All recording-derived artifacts** (`outputs/`, `reports/`,
  `baselines/community-1/diar_out*/`) — regenerable, see table above
- `pretrained/wavlm/` (720 MB; training-only — inference reads WavLM weights
  from the DiariZen hub checkpoint; re-fetch with `scripts/download_models.py`)
- `data/ami/`, `data/hf_cache/` (~20 GB; re-fetch with `scripts/download_ami.py`)
- `external/DiariZen/.git` (52 MB; commit hash pinned above)
- Dev-only junk: `__pycache__`, `.DS_Store`, venvs (`.venv/`, `diar-env/`)
