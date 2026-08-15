# Hyperparameter tuning — `speaker-diarization-community-1`

Reference for the tunable hyperparameters exposed by the pipeline, the CLI
added to `run_diarization.py` for inspecting and overriding them, and the
pitfalls that matter when interpreting a tuning result.

No sweep has been run yet. The numbers quoted below are baselines from the
default configuration, measured 2026-08-08.

---

## 1. CLI additions to `run_diarization.py`

### `--show-params`

Prints every tunable hyperparameter with its current value and its search
bounds, then exits without loading or diarizing any audio.

```bash
python run_diarization.py --show-params
```

```
parameter                            current      low     high
segmentation.min_duration_off            0.0      0.0      1.0
clustering.threshold                     0.6      0.5      0.8
clustering.Fa                           0.07     0.01      0.5
clustering.Fb                            0.8     0.01     15.0
```

`current` comes from `pipeline.parameters(instantiated=True)` — the values
actually in force. `low`/`high` come from `pipeline.parameters(instantiated=
False)`, which returns the `Uniform` search-space objects the pipeline was
originally tuned over. Those bounds are the range pyannote itself explored, so
they are a sensible box for a re-tuning run.

The audio argument is optional so this flag can run standalone. `--show-params`
returns before any override is applied, so combining it with `--set` shows the
stored values, not the overridden ones.

### `--set GROUP.NAME=VALUE`

Overrides one hyperparameter. Repeatable.

```bash
python run_diarization.py audio.wav \
    --set clustering.threshold=0.7 \
    --set segmentation.min_duration_off=0.3
```

Each applied override is echoed as `[info] clustering.threshold = 0.7` so the
run log records the configuration that produced the RTTMs.

Values are validated rather than silently accepted:

```
$ ... --set clustering.threshold=0.95
clustering.threshold=0.95 is outside its tuned range [0.5, 0.8]

$ ... --set clustering.nope=1
unknown parameter 'clustering.nope'; known: clustering.Fa, clustering.Fb,
clustering.threshold, segmentation.min_duration_off
```

This matters more than it looks. A typo'd parameter name that is silently
ignored produces a "tuning run" where every configuration is secretly
identical — the sweep looks flat and the wrong conclusion gets drawn.

Overrides are applied through `pipeline.instantiate()`. Verified as effective:
on `dj_2022_arme_2.wav`, `threshold=0.8` produces a different RTTM checksum
than `0.5`/`0.6`.

### `--exclusive-out-dir DIR`

Also writes the pipeline's *exclusive* speaker diarization — the same result
with overlap removed, so at most one speaker is active at any instant. It comes
from the same forward pass as the regular output, so it costs no extra
inference. See §4 for when it helps.

---

## 2. The four parameters

| Parameter | Default | Range | What it does |
| --------- | ------- | ----- | ------------ |
| `segmentation.min_duration_off` | 0.0 | 0.0 – 1.0 | Non-speech gaps shorter than this are filled in and treated as speech. |
| `clustering.threshold` | 0.6 | 0.5 – 0.8 | Speaker-merging threshold. Higher merges more aggressively → fewer speakers. |
| `clustering.Fa` | 0.07 | 0.01 – 0.5 | VBx weight on acoustic evidence. Higher follows the embeddings more closely. |
| `clustering.Fb` | 0.8 | 0.01 – 15.0 | VBx speaker-transition penalty. Higher discourages switching → longer turns. |

There is **no language parameter**, and no tunable knob for overlap detection —
overlap comes out of the powerset segmentation model, which is fixed.

### Which DER component each one moves

DER = (miss + false alarm + confusion) / total reference speech.

- **`min_duration_off`** trades **miss against false alarm**. Raising it
  bridges pauses inside a turn, recovering missed speech but claiming speech
  where there is silence. It does not affect *who* is speaking.
- **`threshold`** primarily moves **confusion**, via the predicted speaker
  count. Too low splits one speaker into several; too high merges two speakers
  into one.
- **`Fa` / `Fb`** also move **confusion**, but through the VBx HMM rather than
  the merge decision: `Fa` controls how much the embeddings drive assignment,
  `Fb` how reluctant the model is to switch speaker.

Tune in that order — `min_duration_off` first (it is independent of the
clustering stage), then `threshold`, then `Fa`/`Fb` together. `Fa` and `Fb`
interact, so a 1-D sweep of either alone can be misleading.

### Cost

Every configuration requires a full re-run: segmentation and embedding are
recomputed even when only a clustering parameter changed, because the pipeline
exposes no intermediate cache. Budget accordingly — on MPS this machine runs
at roughly **0.15× real time**, so one pass over 38 min of audio is ~9 min.
A 12-configuration sweep over that set is ~2 h.

---

## 3. The main pitfall: tuning against the annotation convention

**A better DER is not automatically a better pipeline.** Some of what looks
like model error is the reference's annotation convention, and a sweep will
happily optimise for the convention.

Two concrete cases measured on this project's data:

### Simsamu (French) annotates no overlap at all

The reference contains **0.00 s** of simultaneous speech — confirmed by
`get_overlap()` and by a brute-force pairwise segment check. Consequences:

- Every overlap the pipeline predicts is scored as false alarm. Of the 6.27 %
  pooled FA, **4.19 points (two thirds) is predicted overlap**, not
  over-detection of noise.
- `--skip-overlap` is a no-op on this data (it excludes regions where the
  *reference* has overlap). Verified: 20.13 % with and without the flag.
- Tuning here will therefore push toward *suppressing* overlap, which is
  fitting the annotation style rather than improving diarization.

### PriMock57 (English) annotates at utterance level

Utterance intervals include the pauses inside them. Measured acoustically
against a per-channel silence floor, **23.6 % of annotated "speech" time sits
at silence level**. Consequences:

- This inflates missed detection: pooled miss is 24.24 %, of which 15.60
  points is pure VAD miss — largely the model correctly not firing during
  annotated pauses.
- `min_duration_off` is exactly the knob that papers over this. Raising it
  will improve DER on PriMock57 substantially, but the gain is *specific to
  utterance-level annotation* and will show up as pure false alarm on any
  frame-accurate reference.

**Practical rule:** before tuning, measure the reference's overlap load and its
intra-utterance pause fraction. If tuning is run against a corpus with either
quirk, validate the winning parameters on a *different* corpus before adopting
them. A parameter set that only wins on its own tuning set has learned the
annotator, not the task.

---

## 4. Regular vs exclusive output

Whether removing overlap helps depends entirely on the reference convention,
not on the model:

| Reference | Regular DER | Exclusive DER | Better |
| --------- | ----------- | ------------- | ------ |
| PriMock57 (overlap annotated, 10.6 % of speech) | **25.81 %** | 26.65 % | regular |
| Simsamu (no overlap annotated) | 20.13 % | not run — expected to help | — |

On PriMock57 the exclusive output is *worse*: discarding overlap raises
overlap-miss from 8.64 to 9.60 points while saving only 0.14 points of false
alarm. On a reference like Simsamu the trade runs the other way, because
predicted overlap can only ever be penalised.

Use `--exclusive-out-dir` to score both from a single inference pass rather
than guessing which convention a new corpus follows.

---

## 5. Baselines to beat

Default configuration, strict scoring (collar 0, overlap included), MPS.

| Dataset | Files | Audio | DER | miss | FA | conf |
| ------- | ----- | ----- | --- | ---- | -- | ---- |
| Simsamu (fr) | 8 | ~38 min | 20.13 % | 10.04 | 6.27 | ~3.8 |
| Simsamu, excl. `dj_2022_arme_2` | 7 | ~35 min | 16.69 % | — | — | — |
| PriMock57 (en) | 6 | ~58 min | 25.81 % | 24.24 | 0.16 | 1.40 |

Known hard case: `dj_2022_arme_2` (61.58 %) is the only 3-speaker Simsamu file
and the pipeline merges its two main speakers. `--num-speakers 3` improves it
to 41.22 % but does not fix the merge — a candidate for `threshold`/`Fa`/`Fb`
tuning specifically.

The PriMock57 number is **not comparable** to the model card's benchmarks
because of the annotation issue in §3.

---

## 6. Sweep recipe

When real data is available, a 1-D sweep looks like this:

```bash
REF=samples/ref_fr
AUDIO="samples/audio_fr/*.wav"

for t in 0.50 0.55 0.60 0.65 0.70 0.75 0.80; do
    python run_diarization.py $AUDIO \
        --out-dir "sweep/thr_$t" \
        --set clustering.threshold=$t \
        --device mps
    echo -n "threshold=$t  "
    python evaluate_der.py --ref $REF --hyp "sweep/thr_$t" | tail -1
done
```

Report strict DER (collar 0, overlap included) as the headline — that is the
model card's convention — and keep the component breakdown, since a flat DER
can hide miss and false alarm moving in opposite directions.

Long sweeps should be launched detached so they survive a disconnect; see the
"Long runs that outlive the terminal" section of [README.md](README.md).
