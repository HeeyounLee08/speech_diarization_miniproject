#!/usr/bin/env python3
"""Stage-by-stage diagnosis of DiariZen: where do one-off (esp. TV) speakers die?

The pipeline has exactly three places a rarely-speaking voice can disappear,
and this script instruments all of them:

  A. segmentation   local EEND powerset activity per 16 s chunk
                    -> if a speaker is already silent here, it is a
                       VAD/segmentation-sensitivity problem.
  B. embedding filtering
                    ``filter_embeddings(min_frames_ratio=0.1)`` keeps only
                    (chunk, local speaker) embeddings with >=10% *clean*
                    (non-overlapped) frames for AHC/VBx *training*; everything
                    else is later force-assigned to the nearest surviving
                    centroid -> a speaker that only talks over others can never
                    form its own cluster.
  C. AHC + VBx      AHC merges under ``ahc_threshold``; VBx then drops clusters
                    whose posterior weight ``sp <= 1e-7`` -> small clusters are
                    absorbed into dominant ones.

Per weak-label interval verdicts (single-speaker intervals get the sharpest ones):

  SEG_MISS          no speech activity at the segmentation stage
                    -> experiment with segmentation sensitivity / chunk step
  NO_EMBEDDING      activity exists but too weak/short to yield any embedding
  NOT_IN_TRAINSET   embeddings exist but ALL were filtered out of clustering
                    training (overlap / <10% clean frames) and force-assigned
  AHC_MERGED        embeddings trained, but AHC already merged them into a
                    cluster owned by other speech -> lower --ahc-threshold
  CLUSTER_DROPPED   AHC gave them a (mostly) own cluster, but VBx/assignment
                    merged it away -> raise Fa / inspect sp gate
  ABSORBED          fallback: final cluster is shared with other speech
  DETECTED          the interval owns a final cluster

CONFIDENTIALITY: audio stays outside the repo. ``--wav`` must point outside the
project tree; audio is sliced in memory and never written anywhere. Only derived
artifacts (activity matrices, embeddings, plots, RTTMs) are stored.

Typical use (run by the user; heavy stages are cached, so re-analysis is instant):

  # 1) full run on one recording (slow: neural stages; cached afterwards)
  python scripts/diagnose_diarizen_stages.py \
      --wav /path/outside/repo/REC_ID.wav \
      --session REC_ID \
      --csv data/REC_ID_weak_label.csv \
      --out-dir reports/stage_diagnosis/REC_ID

  # 2) windowed quick look (e.g. the 319-476 s block of one-off TV speakers)
  ... --start 300 --duration 200

  # 3) clustering-threshold sweep, reusing the cache (fast, no audio needed)
  ... --sweep 0.40,0.45,0.50,0.55,0.60,0.65,0.70

Inference only; no gradients, no parameter updates.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# palette (dataviz reference instance, light mode -- PNGs commit to one look)
# ---------------------------------------------------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
               "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
OVERFLOW = "#898781"  # 9th+ cluster folds to gray, never a generated hue
SEQ_BLUES = ["#fcfcfb", "#9ec5f4", "#5598e7", "#2a78d6", "#184f95"]  # count 0..4+
STATUS = {"good": "#0ca30c", "warning": "#fab219",
          "serious": "#ec835a", "critical": "#d03b3b"}

VERDICT_COLOR = {
    "DETECTED": STATUS["good"],
    "ABSORBED": STATUS["serious"],
    "AHC_MERGED": STATUS["serious"],
    "CLUSTER_DROPPED": STATUS["serious"],
    "NOT_IN_TRAINSET": STATUS["warning"],
    "NO_EMBEDDING": STATUS["warning"],
    "SEG_MISS": STATUS["critical"],
    "NO_SPEECH_ANNOTATED": GRID,
    "MULTI": "#b7d3f6",  # multi-speaker interval: counts reported, no verdict
    "OUT_OF_WINDOW": GRID,  # interval (mostly) outside the analyzed window
}


def cluster_color(k: int) -> str:
    return CATEGORICAL[k] if 0 <= k < len(CATEGORICAL) else OVERFLOW


# ---------------------------------------------------------------------------
# weak-label CSV
# ---------------------------------------------------------------------------
@dataclass
class Interval:
    t0: float
    t1: float
    n_label: str          # "1", "2", ... or "many"
    ids: List[str]

    @property
    def dur(self) -> float:
        return self.t1 - self.t0

    @property
    def n_int(self) -> Optional[int]:
        try:
            return int(self.n_label)
        except ValueError:
            return None  # "many"


def parse_ids(*cells: str) -> List[str]:
    out: List[str] = []
    for cell in cells:
        if not cell:
            continue
        for tok in cell.split(","):
            tok = " ".join(tok.split())  # normalize whitespace
            if tok:
                out.append(tok)
    return out


def load_weak_csv(path: Path, session: str) -> List[Interval]:
    rows: List[Interval] = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["Recording ID"].strip() != session:
                continue
            rows.append(Interval(
                t0=float(r["Start (s)"]),
                t1=float(r["End (s)"]),
                n_label=r["N speaker"].strip(),
                ids=parse_ids(r.get("Speaker 1 ID", ""), r.get("Speaker 2 ID", "")),
            ))
    rows.sort(key=lambda iv: iv.t0)
    return rows


def one_off_ids(intervals: Sequence[Interval]) -> Dict[str, int]:
    """id -> number of intervals it appears in; one-off == 1."""
    counts: Dict[str, int] = {}
    for iv in intervals:
        for sid in iv.ids:
            counts[sid] = counts.get(sid, 0) + 1
    return counts


# ---------------------------------------------------------------------------
# stage A/B cache: segmentation + count + embeddings (the slow neural part)
# ---------------------------------------------------------------------------
@dataclass
class StageCache:
    seg_raw: np.ndarray        # (chunks, frames, local_spk) uint8, pre median filter
    seg: np.ndarray            # same, post median filter (what clustering sees)
    chunk_sw: Tuple[float, float, float]   # start, duration, step (seconds)
    count: np.ndarray          # (total_frames,) int
    count_sw: Tuple[float, float, float]
    embeddings: np.ndarray     # (chunks, local_spk, dim) float32, NaN = not extracted
    meta: dict = field(default_factory=dict)

    def save(self, cache_dir: Path) -> None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_dir / "stage_cache.npz",
            seg_raw=self.seg_raw.astype(np.uint8),
            seg=self.seg.astype(np.uint8),
            chunk_sw=np.array(self.chunk_sw, dtype=np.float64),
            count=self.count.astype(np.int16),
            count_sw=np.array(self.count_sw, dtype=np.float64),
            embeddings=self.embeddings.astype(np.float32),
        )
        (cache_dir / "meta.json").write_text(json.dumps(self.meta, indent=2))

    @classmethod
    def load(cls, cache_dir: Path) -> "StageCache":
        z = np.load(cache_dir / "stage_cache.npz")
        meta = json.loads((cache_dir / "meta.json").read_text())
        return cls(
            seg_raw=z["seg_raw"], seg=z["seg"],
            chunk_sw=tuple(z["chunk_sw"]),
            count=z["count"], count_sw=tuple(z["count_sw"]),
            embeddings=z["embeddings"], meta=meta,
        )

    # -- time helpers (all ABSOLUTE seconds: window offset already applied) --
    @property
    def offset(self) -> float:
        return float(self.meta.get("start", 0.0))

    def count_times(self) -> np.ndarray:
        s, d, st = self.count_sw
        return self.offset + s + st * np.arange(len(self.count)) + d / 2

    def chunk_start(self, c: int) -> float:
        s, d, st = self.chunk_sw
        return self.offset + s + st * c

    def frame_step(self) -> float:
        _, d, _ = self.chunk_sw
        return d / self.seg.shape[1]

    def active_frame_times(self, c: int, s_idx: int, raw: bool = False) -> np.ndarray:
        data = self.seg_raw if raw else self.seg
        f = np.flatnonzero(data[c, :, s_idx])
        return self.chunk_start(c) + (f + 0.5) * self.frame_step()


def _load_window(wav: Path, start: float, duration: Optional[float]):
    """Read [start, start+duration) as a mono float32 torch tensor, in memory only."""
    import soundfile as sf
    import torch

    with sf.SoundFile(str(wav)) as fh:
        sr = fh.samplerate
        fh.seek(int(start * sr))
        frames = int(duration * sr) if duration is not None else -1
        data = fh.read(frames, dtype="float32", always_2d=True)
    if not len(data):
        raise ValueError(f"--start {start} is at or past the end of {wav}")
    waveform = torch.from_numpy(data[:, 0]).unsqueeze(0)  # SDM channel 0, (1, N)
    return waveform, sr, len(data) / sr


def run_neural_stages(pipeline, wav: Path, start: float, duration: Optional[float],
                      meta: dict) -> StageCache:
    """Replicates DiariZenPipeline.__call__ up to (and excluding) clustering."""
    import torch
    from scipy.ndimage import median_filter

    waveform, sr, real_dur = _load_window(wav, start, duration)
    file = {"waveform": waveform, "sample_rate": sr}

    with torch.inference_mode():
        t0 = time.time()
        print(f"[stage A] segmentation over {real_dur:.1f}s ...", flush=True)
        segmentations = pipeline.get_segmentations(file, soft=False)
        print(f"[stage A] done in {time.time()-t0:.1f}s "
              f"(chunks={segmentations.data.shape[0]})", flush=True)

        seg_raw = segmentations.data.copy()
        if pipeline.apply_median_filtering:
            segmentations.data = median_filter(
                segmentations.data, size=(1, 11, 1), mode="reflect")

        count = pipeline.speaker_count(
            segmentations,
            pipeline._segmentation.model._receptive_field,
            warm_up=(0.0, 0.0),
        )

        t0 = time.time()
        print("[stage B] embeddings (slowest stage) ...", flush=True)
        embeddings = pipeline.get_embeddings(
            file, segmentations, exclude_overlap=pipeline.embedding_exclude_overlap)
        print(f"[stage B] done in {time.time()-t0:.1f}s", flush=True)

    csw = segmentations.sliding_window
    ksw = count.sliding_window
    meta = dict(meta, sample_rate=sr, real_duration=real_dur)
    return StageCache(
        seg_raw=seg_raw, seg=segmentations.data,
        chunk_sw=(csw.start, csw.duration, csw.step),
        count=count.data.reshape(-1),
        count_sw=(ksw.start, ksw.duration, ksw.step),
        embeddings=embeddings, meta=meta,
    )


# ---------------------------------------------------------------------------
# stage C: clustering, replicated verbosely (deterministic; parity-checked)
# ---------------------------------------------------------------------------
@dataclass
class ClusterResult:
    threshold: float
    fa: float
    fb: float
    hard_clusters: np.ndarray        # (chunks, local_spk) final labels, -2 = inactive
    train_chunk_idx: np.ndarray      # which embeddings entered AHC/VBx training
    train_speaker_idx: np.ndarray
    ahc_labels: np.ndarray           # per train embedding, pre-VBx
    sp: np.ndarray                   # VBx posterior mixture weights per AHC cluster dim
    n_ahc: int
    n_vbx: int                       # clusters surviving the sp > 1e-7 gate
    n_final: int
    discrete: np.ndarray             # (total_frames, n_final) 0/1 diarization
    discrete_sw: Tuple[float, float, float]
    annotation: object               # pyannote Annotation (final output)

    def tag(self) -> str:
        return f"thr{self.threshold:.2f}_Fa{self.fa:g}_Fb{self.fb:g}"


def run_clustering_verbose(pipeline, cache: StageCache, ahc_threshold: float,
                           Fa: Optional[float] = None, Fb: Optional[float] = None,
                           verify: bool = False) -> ClusterResult:
    """VBxClustering.__call__ + pipeline tail, with every intermediate kept.

    Mirrors external/DiariZen/pyannote-audio/.../clustering.py::VBxClustering
    and diarizen/pipelines/inference.py::__call__ line by line; deterministic,
    so ``verify=True`` can assert parity against the untouched upstream call.
    """
    from pyannote.core import SlidingWindow, SlidingWindowFeature
    from pyannote.audio.utils.signal import Binarize
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import cdist
    from einops import rearrange
    from diarizen.clustering.VBx import vbx_setup, cluster_vbx

    clustering = pipeline.clustering
    fa = float(clustering.Fa) if Fa is None else Fa
    fb = float(clustering.Fb) if Fb is None else Fb
    embeddings = cache.embeddings
    s, d, st = cache.chunk_sw  # window-relative, as produced by the pipeline
    seg_sw = SlidingWindow(start=s, duration=d, step=st)
    segmentations = SlidingWindowFeature(cache.seg.astype(np.float64), seg_sw)

    train_embeddings, chunk_idx, speaker_idx = clustering.filter_embeddings(
        embeddings, segmentations=segmentations, min_frames_ratio=0.1)

    num_chunks, num_speakers, dim = embeddings.shape
    if train_embeddings.shape[0] < 2:
        hard = np.zeros((num_chunks, num_speakers), dtype=np.int8)
        ahc = np.zeros(len(chunk_idx), dtype=int)
        sp = np.array([1.0])
    else:
        normed = train_embeddings / np.linalg.norm(train_embeddings, axis=1, keepdims=True)
        dendrogram = linkage(normed, method="centroid", metric="euclidean")
        ahc = fcluster(dendrogram, ahc_threshold, criterion=clustering.ahc_criterion) - 1
        _, ahc = np.unique(ahc, return_inverse=True)

        x_tf, plda_tf, plda_psi = vbx_setup(clustering.plda_dir)
        fea = plda_tf(x_tf(train_embeddings), lda_dim=clustering.lda_dim)
        Phi = plda_psi[:clustering.lda_dim]
        q, sp = cluster_vbx(ahc, fea, Phi, Fa=fa, Fb=fb,
                            maxIters=clustering.maxIters)

        centroids = (q[:, sp > 1e-7].T @ train_embeddings.reshape(-1, dim))
        e2k = rearrange(
            cdist(rearrange(embeddings, "c s d -> (c s) d"), centroids,
                  metric=clustering.metric),
            "(c s) k -> c s k", c=num_chunks, s=num_speakers)
        soft = 2 - e2k
        if clustering.constrained_assignment:
            hard = clustering.constrained_argmax(soft, const_location=None)
        else:
            hard = np.argmax(soft, axis=2)
        _, hard = np.unique(hard, return_inverse=True)
        hard = hard.reshape(num_chunks, num_speakers)

    if verify:
        ref_hard, _, _ = clustering(
            embeddings=embeddings, segmentations=segmentations,
            min_clusters=pipeline.min_speakers, max_clusters=pipeline.max_speakers)
        assert np.array_equal(ref_hard, hard), \
            "replicated clustering diverged from upstream -- upstream changed?"
        print("[stage C] parity with upstream clustering: OK")

    # ---- pipeline tail (inference.py lines 160-184) ----
    ksw = SlidingWindow(start=cache.count_sw[0], duration=cache.count_sw[1],
                        step=cache.count_sw[2])
    count = SlidingWindowFeature(
        np.minimum(cache.count.reshape(-1, 1), pipeline.max_speakers).astype(np.int8), ksw)

    inactive = cache.seg.sum(axis=1) == 0     # (chunks, local_spk)
    hard = hard.copy()
    hard[inactive] = -2

    if np.max(hard) < 0:
        # nothing was ever active: upstream reconstruct would allocate a
        # (chunks, frames, -1) array; short-circuit to an empty diarization
        discrete = SlidingWindowFeature(
            np.zeros((len(cache.count), 1), dtype=np.float64), ksw)
    else:
        discrete, _ = pipeline.reconstruct(segmentations, hard, count)
    annotation = Binarize(onset=0.5, offset=0.5,
                          min_duration_on=0.0, min_duration_off=0.0)(discrete)

    n_ahc = int(len(np.unique(ahc)))
    n_vbx = int((sp > 1e-7).sum())
    n_final = int(discrete.data.shape[1])
    dsw = discrete.sliding_window
    return ClusterResult(
        threshold=ahc_threshold, fa=fa, fb=fb, hard_clusters=hard,
        train_chunk_idx=chunk_idx, train_speaker_idx=speaker_idx,
        ahc_labels=np.asarray(ahc), sp=np.asarray(sp),
        n_ahc=n_ahc, n_vbx=n_vbx, n_final=n_final,
        discrete=discrete.data, discrete_sw=(dsw.start, dsw.duration, dsw.step),
        annotation=annotation,
    )


def save_cluster_result(res: ClusterResult, out_dir: Path, session: str,
                        offset: float) -> None:
    d = out_dir / f"cluster_{res.tag()}"
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        d / "clusters.npz",
        hard_clusters=res.hard_clusters.astype(np.int8),
        train_chunk_idx=res.train_chunk_idx, train_speaker_idx=res.train_speaker_idx,
        ahc_labels=res.ahc_labels, sp=res.sp,
        discrete=res.discrete.astype(np.uint8),
        discrete_sw=np.array(res.discrete_sw),
        stats=np.array([res.n_ahc, res.n_vbx, res.n_final]),
    )
    # RTTM in absolute time so it lines up with the weak-label CSV
    with open(d / f"{session}.rttm", "w") as f:
        for seg, _, label in res.annotation.itertracks(yield_label=True):
            f.write(f"SPEAKER {session} 1 {seg.start + offset:.3f} "
                    f"{seg.duration:.3f} <NA> <NA> {label} <NA> <NA>\n")


# ---------------------------------------------------------------------------
# diagnosis
# ---------------------------------------------------------------------------
@dataclass
class IntervalDiag:
    interval: Interval
    verdict: str
    seg_ratio_raw: float       # any-activity coverage before median filter
    seg_ratio: float           # count>=1 coverage (what clustering sees)
    max_concurrent: int
    n_emb: int                 # embeddings whose active frames mostly fall here
    n_train: int               # ... of which entered clustering training
    final_clusters: List[Tuple[int, float, float]]  # (k, coverage_in_iv, ownership)
    note: str = ""


def _interval_index(times: np.ndarray, intervals: Sequence[Interval]) -> np.ndarray:
    """Map each time to the interval covering it, -1 if in a gap.

    CSV intervals may overlap (e.g. 51-98 and 83-229); ties go to the interval
    that starts last, which is fine for majority-assignment.  Per-interval
    coverage metrics use explicit masks instead (see ``_mask``).
    """
    starts = np.array([iv.t0 for iv in intervals])
    ends = np.array([iv.t1 for iv in intervals])
    idx = np.searchsorted(starts, times, side="right") - 1
    idx[idx < 0] = -1
    ok = (idx >= 0) & (times <= ends[np.clip(idx, 0, None)])
    idx[~ok] = -1
    return idx


def _mask(times: np.ndarray, iv: Interval) -> np.ndarray:
    return (times >= iv.t0) & (times <= iv.t1)


def diagnose(cache: StageCache, res: ClusterResult,
             intervals: Sequence[Interval]) -> List[IntervalDiag]:
    offset = cache.offset
    ct = cache.count_times()
    dt_s, dt_d, dt_st = res.discrete_sw
    dtimes = offset + dt_s + dt_st * np.arange(res.discrete.shape[0]) + dt_d / 2

    # raw any-activity on the count grid: scatter chunk frames onto it
    raw_any = np.zeros(len(ct), dtype=bool)
    n_chunks, n_frames, n_spk = cache.seg_raw.shape
    fstep = cache.frame_step()
    for c in range(n_chunks):
        f = np.flatnonzero(cache.seg_raw[c].any(axis=1))
        if len(f):
            t = cache.chunk_start(c) + (f + 0.5) * fstep
            j = np.clip(np.round((t - ct[0]) / cache.count_sw[2]).astype(int),
                        0, len(ct) - 1)
            raw_any[j] = True

    # assign every valid embedding to its majority interval
    valid = ~np.isnan(cache.embeddings).any(axis=2)
    emb_interval = -np.ones((n_chunks, n_spk), dtype=int)
    for c, s in zip(*np.where(valid)):
        t = cache.active_frame_times(c, s)
        if not len(t):
            continue
        idx = _interval_index(t, intervals)
        idx = idx[idx >= 0]
        if len(idx):
            emb_interval[c, s] = np.bincount(idx).argmax()

    trained = np.zeros((n_chunks, n_spk), dtype=bool)
    trained[res.train_chunk_idx, res.train_speaker_idx] = True

    # cluster time totals for ownership
    cluster_total = res.discrete.sum(axis=0) * dt_st  # seconds per final cluster

    # which intervals each ID spans (ownership over the ID, not just one interval)
    id_intervals: Dict[str, List[int]] = {}
    for i, iv in enumerate(intervals):
        for sid in iv.ids:
            id_intervals.setdefault(sid, []).append(i)

    out: List[IntervalDiag] = []

    # analyzed window in absolute time: verdicts are only meaningful inside it
    w0 = offset
    w1 = offset + float(cache.meta.get("real_duration") or (ct[-1] - offset))

    for i, iv in enumerate(intervals):
        overlap = min(iv.t1, w1) - max(iv.t0, w0)
        if overlap < min(1.0, 0.5 * iv.dur):
            out.append(IntervalDiag(
                interval=iv, verdict="OUT_OF_WINDOW", seg_ratio_raw=0.0,
                seg_ratio=0.0, max_concurrent=0, n_emb=0, n_train=0,
                final_clusters=[], note="outside analyzed window"))
            continue
        partial = "" if overlap >= 0.9 * iv.dur else \
            f"only {overlap:.0f}s/{iv.dur:.0f}s inside window; "

        cm = _mask(ct, iv)
        dm = _mask(dtimes, iv)
        seg_ratio = float((cache.count[cm] >= 1).mean()) if cm.any() else 0.0
        seg_ratio_raw = float(raw_any[cm].mean()) if cm.any() else 0.0
        max_conc = int(cache.count[cm].max()) if cm.any() else 0

        emb_here = list(zip(*np.where(emb_interval == i)))
        n_emb = len(emb_here)
        n_train = sum(trained[c, s] for c, s in emb_here)

        finals: List[Tuple[int, float, float]] = []
        if dm.any():
            in_iv = res.discrete[dm].sum(axis=0) * dt_st         # sec per cluster here
            for k in np.flatnonzero(in_iv > max(1.0, 0.02 * iv.dur)):
                cov = in_iv[k] / iv.dur
                own = in_iv[k] / cluster_total[k] if cluster_total[k] > 0 else 0.0
                finals.append((int(k), float(cov), float(own)))
        finals.sort(key=lambda x: -x[1])

        # ---- verdict ----
        note = ""
        if not iv.ids and iv.n_label not in ("many",) and not iv.n_label.isdigit():
            verdict = "NO_SPEECH_ANNOTATED"
        elif iv.n_int != 1:
            verdict = "MULTI"
            note = (f"annotated N={iv.n_label}, predicted max concurrent={max_conc}, "
                    f"final clusters here={len(finals)}")
        elif seg_ratio < 0.25 and seg_ratio_raw < 0.25:
            verdict = "SEG_MISS"
        elif n_emb == 0:
            verdict = "NO_EMBEDDING"
        elif n_train == 0:
            verdict = "NOT_IN_TRAINSET"
        else:
            # ownership computed over ALL of this ID's intervals, so a recurring
            # speaker whose cluster spans its other intervals still counts as own
            sid = iv.ids[0]
            ivs_of_id = id_intervals.get(sid, [i])
            id_mask = np.zeros(len(dtimes), dtype=bool)
            for j in ivs_of_id:
                id_mask |= _mask(dtimes, intervals[j])
            best_own = 0.0
            for k, cov, _ in finals:
                sec_id = res.discrete[id_mask, k].sum() * dt_st
                best_own = max(best_own, sec_id / cluster_total[k]
                               if cluster_total[k] > 0 else 0.0)
            if best_own >= 0.5 and finals:
                verdict = "DETECTED"
            else:
                # was it at least separate after AHC?
                tmask = trained[res.train_chunk_idx, res.train_speaker_idx] & \
                    (emb_interval[res.train_chunk_idx, res.train_speaker_idx] == i)
                labels_here = res.ahc_labels[tmask]
                if len(labels_here):
                    maj = np.bincount(labels_here).argmax()
                    purity = (labels_here == maj).sum() / max(
                        (res.ahc_labels == maj).sum(), 1)
                    if purity >= 0.5:
                        verdict = "CLUSTER_DROPPED"
                        note = f"own AHC cluster {maj} (purity {purity:.2f}) lost in VBx/assignment"
                    else:
                        verdict = "AHC_MERGED"
                        note = f"AHC cluster {maj} shared (purity {purity:.2f})"
                else:
                    verdict = "ABSORBED"

        out.append(IntervalDiag(
            interval=iv, verdict=verdict, seg_ratio_raw=seg_ratio_raw,
            seg_ratio=seg_ratio, max_concurrent=max_conc,
            n_emb=n_emb, n_train=n_train, final_clusters=finals,
            note=partial + note))
    return out


def write_diagnosis(diags: List[IntervalDiag], counts: Dict[str, int],
                    res: ClusterResult, out_dir: Path) -> None:
    path = out_dir / f"diagnosis_{res.tag()}.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["start", "end", "ids", "one_off", "tv", "n_annotated",
                    "verdict", "seg_ratio_raw", "seg_ratio", "max_concurrent",
                    "n_emb", "n_train", "final_clusters(k:cov:own)", "note"])
        for d in diags:
            iv = d.interval
            oneoff = any(counts.get(s, 0) == 1 for s in iv.ids)
            tv = any("_tv" in s for s in iv.ids)
            w.writerow([
                f"{iv.t0:.0f}", f"{iv.t1:.0f}", "|".join(iv.ids),
                int(oneoff), int(tv), iv.n_label, d.verdict,
                f"{d.seg_ratio_raw:.2f}", f"{d.seg_ratio:.2f}", d.max_concurrent,
                d.n_emb, d.n_train,
                " ".join(f"{k}:{c:.2f}:{o:.2f}" for k, c, o in d.final_clusters),
                d.note,
            ])
    print(f"[diagnosis] -> {path}")


def print_summary(diags: List[IntervalDiag], counts: Dict[str, int],
                  res: ClusterResult) -> None:
    print(f"\n=== diagnosis @ ahc_threshold={res.threshold:.2f} "
          f"Fa={res.fa:g} Fb={res.fb:g} ===")
    print(f"clusters: AHC={res.n_ahc} -> VBx survivors={res.n_vbx} -> final={res.n_final}")
    from collections import Counter
    diags = [d for d in diags if d.verdict != "OUT_OF_WINDOW"]
    single = [d for d in diags if d.interval.n_int == 1]
    oneoff_tv = [d for d in single
                 if any(counts.get(s, 0) == 1 and "_tv" in s for s in d.interval.ids)]
    print(f"single-speaker intervals: {len(single)}  (one-off TV: {len(oneoff_tv)})")
    for name, group in [("ALL single-spk", single), ("one-off TV", oneoff_tv)]:
        c = Counter(d.verdict for d in group)
        print(f"  {name:>14}: " + "  ".join(f"{k}={v}" for k, v in c.most_common()))
    print("\none-off TV detail:")
    for d in oneoff_tv:
        iv = d.interval
        fc = " ".join(f"c{k}(cov{c:.0%},own{o:.0%})" for k, c, o in d.final_clusters[:3])
        print(f"  {iv.t0:6.0f}-{iv.t1:6.0f}s {'/'.join(iv.ids):<24} "
              f"{d.verdict:<16} segraw={d.seg_ratio_raw:.2f} seg={d.seg_ratio:.2f} "
              f"emb={d.n_emb}/{d.n_train}tr  {fc} {d.note}")


# ---------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------
def _style(ax):
    ax.set_facecolor(SURFACE)
    for sp in ax.spines.values():
        sp.set_color(BASELINE)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _mmss(x, _pos=None):
    return f"{int(x)//60}:{int(x)%60:02d}"


def plot_stage_timeline(cache: StageCache, res: ClusterResult,
                        diags: List[IntervalDiag], counts: Dict[str, int],
                        out_dir: Path, session: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter

    ct = cache.count_times()
    dt_s, dt_d, dt_st = res.discrete_sw
    dtimes = cache.offset + dt_s + dt_st * np.arange(res.discrete.shape[0]) + dt_d / 2
    n_final = res.discrete.shape[1]

    h_clusters = max(1.2, 0.32 * n_final)
    fig, axes = plt.subplots(
        3, 1, sharex=True, figsize=(16, 3.2 + h_clusters),
        gridspec_kw={"height_ratios": [1.1, 0.7, h_clusters]},
        facecolor=SURFACE, constrained_layout=True)
    ax_v, ax_c, ax_k = axes

    # (1) annotated intervals colored by verdict (window-external ones skipped)
    for d in diags:
        if d.verdict == "OUT_OF_WINDOW":
            continue
        iv = d.interval
        ax_v.axvspan(iv.t0, iv.t1, color=VERDICT_COLOR[d.verdict], alpha=0.9)
        ax_v.axvline(iv.t0, color=SURFACE, lw=0.8)
        if any(counts.get(s, 0) == 1 and "_tv" in s for s in iv.ids):
            ax_v.text((iv.t0 + iv.t1) / 2, 0.5,
                      "/".join(s for s in iv.ids if counts.get(s, 0) == 1),
                      rotation=90, ha="center", va="center",
                      fontsize=6.5, color=INK)
    ax_v.set_ylim(0, 1); ax_v.set_yticks([])
    ax_v.set_ylabel("weak label\n(verdict)", fontsize=8, color=INK2)

    # (2) segmentation-stage speaker count (the pipeline's own VAD)
    cnt = np.clip(cache.count, 0, 4)
    ax_c.pcolormesh(
        np.append(ct - cache.count_sw[2] / 2, ct[-1] + cache.count_sw[2] / 2),
        [0, 1], cnt.reshape(1, -1),
        cmap=matplotlib.colors.ListedColormap(SEQ_BLUES), vmin=0, vmax=4,
        rasterized=True)
    ax_c.set_yticks([]); ax_c.set_ylabel("seg stage\n#spk", fontsize=8, color=INK2)

    # (3) clustering-stage output: one lane per final cluster
    for k in range(n_final):
        on = res.discrete[:, k] > 0.5
        if not on.any():
            continue
        edges = np.flatnonzero(np.diff(np.r_[0, on.view(np.int8), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            ax_k.barh(k, dtimes[b - 1] - dtimes[a] + dt_st, left=dtimes[a],
                      height=0.72, color=cluster_color(k), linewidth=0)
    ax_k.set_ylim(-0.6, n_final - 0.4)
    ax_k.set_yticks(range(n_final))
    ax_k.set_yticklabels([f"cluster {k}" for k in range(n_final)], fontsize=8)
    ax_k.invert_yaxis()
    ax_k.set_ylabel("final clusters", fontsize=8, color=INK2)
    ax_k.set_xlabel("time (mm:ss)", fontsize=9, color=INK2)
    ax_k.xaxis.set_major_formatter(FuncFormatter(_mmss))

    # zoom to the analyzed window, not the whole recording's annotations
    w0 = cache.offset
    w1 = cache.offset + float(cache.meta.get("real_duration") or (ct[-1] - w0))
    ax_k.set_xlim(w0 - 2, w1 + 2)

    for ax in axes:
        _style(ax)

    used = sorted({d.verdict for d in diags})
    fig.legend(handles=[Patch(color=VERDICT_COLOR[v], label=v) for v in used],
               loc="outside upper right", ncol=min(len(used), 5), fontsize=7.5,
               frameon=False)
    fig.suptitle(f"{session} — stage-by-stage @ ahc_threshold={res.threshold:.2f} "
                 f"Fa={res.fa:g} Fb={res.fb:g} "
                 f"(AHC {res.n_ahc} → VBx {res.n_vbx} → final {res.n_final})",
                 fontsize=11, color=INK, x=0.02, ha="left")
    p = out_dir / f"01_stage_timeline_{res.tag()}.png"
    fig.savefig(p, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    print(f"[plot] -> {p}")


def plot_embedding_space(cache: StageCache, res: ClusterResult,
                         intervals: Sequence[Interval], counts: Dict[str, int],
                         out_dir: Path, session: str, tsne: bool = False) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from sklearn.decomposition import PCA

    valid = ~np.isnan(cache.embeddings).any(axis=2)
    cs = np.array(list(zip(*np.where(valid))))
    if not len(cs):
        print("[plot] no valid embeddings, skipping embedding space")
        return
    X = cache.embeddings[cs[:, 0], cs[:, 1]]
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    labels = res.hard_clusters[cs[:, 0], cs[:, 1]]
    trained = np.zeros(len(cs), dtype=bool)
    tset = set(zip(res.train_chunk_idx.tolist(), res.train_speaker_idx.tolist()))
    for j, (c, s) in enumerate(cs):
        trained[j] = (c, s) in tset

    # interval of each embedding + one-off tv flag
    iv_idx = np.full(len(cs), -1)
    for j, (c, s) in enumerate(cs):
        t = cache.active_frame_times(c, s)
        if len(t):
            k = _interval_index(t, intervals)
            k = k[k >= 0]
            if len(k):
                iv_idx[j] = np.bincount(k).argmax()
    oneoff_tv = np.zeros(len(cs), dtype=bool)
    for j, ii in enumerate(iv_idx):
        if ii >= 0:
            oneoff_tv[j] = any(counts.get(s, 0) == 1 and "_tv" in s
                               for s in intervals[ii].ids)

    if tsne:
        from sklearn.manifold import TSNE
        Y = TSNE(n_components=2, init="pca", perplexity=min(30, len(X) - 1),
                 random_state=0).fit_transform(X)
        xl, yl = "t-SNE 1", "t-SNE 2"
    else:
        pca = PCA(n_components=2).fit(X)
        Y = pca.transform(X)
        xl = f"PC1 ({pca.explained_variance_ratio_[0]:.0%})"
        yl = f"PC2 ({pca.explained_variance_ratio_[1]:.0%})"

    fig, ax = plt.subplots(figsize=(9.5, 8), facecolor=SURFACE)
    for k in sorted(set(labels)):
        m = labels == k
        col = cluster_color(k) if k >= 0 else MUTED
        # trained = filled; filtered-out-of-training = hollow
        ax.scatter(Y[m & trained, 0], Y[m & trained, 1], s=26, c=col,
                   edgecolors=SURFACE, linewidths=0.7, label=f"cluster {k}")
        ax.scatter(Y[m & ~trained, 0], Y[m & ~trained, 1], s=26,
                   facecolors="none", edgecolors=col, linewidths=1.1)
    # ring one-off tv embeddings + label once per interval
    ax.scatter(Y[oneoff_tv, 0], Y[oneoff_tv, 1], s=110, facecolors="none",
               edgecolors=INK, linewidths=1.2)
    seen = set()
    for j in np.flatnonzero(oneoff_tv):
        ii = iv_idx[j]
        if ii in seen:
            continue
        seen.add(ii)
        ids = "/".join(s for s in intervals[ii].ids if counts.get(s, 0) == 1)
        ax.annotate(ids, Y[j], textcoords="offset points", xytext=(6, 6),
                    fontsize=7.5, color=INK)
    # centroids of final clusters
    for k in sorted(set(labels[labels >= 0])):
        c = Y[labels == k].mean(axis=0)
        ax.scatter(*c, marker="X", s=90, c=cluster_color(k), edgecolors=INK,
                   linewidths=0.8, zorder=5)

    _style(ax)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_xlabel(xl, fontsize=9, color=INK2)
    ax.set_ylabel(yl, fontsize=9, color=INK2)
    handles, labels_ = ax.get_legend_handles_labels()
    handles += [
        Line2D([], [], marker="o", ls="", markerfacecolor=INK2,
               markeredgecolor=SURFACE, label="in AHC/VBx training"),
        Line2D([], [], marker="o", ls="", markerfacecolor="none",
               markeredgecolor=INK2, label="filtered out (assigned only)"),
        Line2D([], [], marker="o", ls="", markerfacecolor="none",
               markeredgecolor=INK, markersize=11, label="one-off TV interval"),
    ]
    ax.legend(handles=handles, fontsize=7.5, frameon=False, loc="best")
    method = "tsne" if tsne else "pca"
    ax.set_title(f"{session} — WeSpeaker embedding space ({method}), "
                 f"color = final cluster @ thr={res.threshold:.2f}",
                 fontsize=10, color=INK, loc="left")
    p = out_dir / f"02_embedding_{method}_{res.tag()}.png"
    fig.savefig(p, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] -> {p}")


def plot_chunk_matrix(cache: StageCache, res: ClusterResult, out_dir: Path,
                      session: str) -> None:
    """Local (chunk x local-speaker) view: which final cluster did each local
    activation get assigned to?  Absorption is visible as a lane that never
    changes color even when a new voice appears."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter

    n_chunks, _, n_spk = cache.seg.shape
    hard = res.hard_clusters
    n_final = res.n_final

    img = np.full((n_spk, n_chunks), -1.0)
    for c in range(n_chunks):
        for s in range(n_spk):
            if cache.seg[c, :, s].any():
                img[s, c] = hard[c, s] if hard[c, s] >= 0 else -1

    colors = [SURFACE] + [cluster_color(k) for k in range(max(n_final, 1))]
    cmap = matplotlib.colors.ListedColormap(colors)
    starts = np.array([cache.chunk_start(c) for c in range(n_chunks)])

    fig, ax = plt.subplots(figsize=(16, 1.2 + 0.5 * n_spk), facecolor=SURFACE)
    ax.pcolormesh(np.append(starts, starts[-1] + cache.chunk_sw[2]),
                  np.arange(n_spk + 1) - 0.5, img + 1,
                  cmap=cmap, vmin=0, vmax=len(colors) - 1, rasterized=True)
    # hollow dots where the embedding was excluded from clustering training
    tset = set(zip(res.train_chunk_idx.tolist(), res.train_speaker_idx.tolist()))
    xs, ys = [], []
    for c in range(n_chunks):
        for s in range(n_spk):
            if img[s, c] >= 0 and (c, s) not in tset:
                xs.append(starts[c] + cache.chunk_sw[2] / 2)
                ys.append(s)
    ax.scatter(xs, ys, s=3, facecolors="none", edgecolors=INK, linewidths=0.4)

    ax.set_yticks(range(n_spk))
    ax.set_yticklabels([f"local spk {s}" for s in range(n_spk)], fontsize=8)
    ax.set_xlabel("chunk start time (mm:ss)", fontsize=9, color=INK2)
    ax.xaxis.set_major_formatter(FuncFormatter(_mmss))
    _style(ax)
    ax.legend(handles=[Patch(color=cluster_color(k), label=f"cluster {k}")
                       for k in range(n_final)] +
              [Patch(facecolor="none", edgecolor=INK,
                     label="dot = excluded from training")],
              fontsize=7.5, ncol=min(n_final + 1, 6), frameon=False,
              loc="upper right")
    ax.set_title(f"{session} — local EEND activations → final cluster assignment "
                 f"@ thr={res.threshold:.2f}", fontsize=10, color=INK, loc="left")
    p = out_dir / f"03_chunk_assignment_{res.tag()}.png"
    fig.savefig(p, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] -> {p}")


def plot_sweep(sweep_rows: List[dict], oneoff_matrix: Dict[str, Dict[float, str]],
               out_dir: Path, session: str, param: str = "ahc_threshold") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    thrs = [r["x"] for r in sweep_rows]
    ids = sorted(oneoff_matrix)
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10, 4 + 0.28 * len(ids)), facecolor=SURFACE,
        gridspec_kw={"height_ratios": [1, max(1, 0.12 * len(ids))]},
        constrained_layout=True)

    ax1.plot(thrs, [r["n_ahc"] for r in sweep_rows], "-o", color=CATEGORICAL[0],
             ms=5, label="AHC clusters")
    ax1.plot(thrs, [r["n_vbx"] for r in sweep_rows], "-o", color=CATEGORICAL[1],
             ms=5, label="VBx survivors")
    ax1.plot(thrs, [r["n_final"] for r in sweep_rows], "-o", color=CATEGORICAL[2],
             ms=5, label="final clusters")
    ax1.set_xlabel(param, fontsize=9, color=INK2)
    ax1.set_ylabel("# clusters", fontsize=9, color=INK2)
    ax1.legend(fontsize=8, frameon=False)
    _style(ax1); ax1.grid(color=GRID, linewidth=0.6)

    # verdict per one-off TV id x threshold
    for yi, sid in enumerate(ids):
        for xi, t in enumerate(thrs):
            v = oneoff_matrix[sid].get(t, "SEG_MISS")
            ax2.add_patch(plt.Rectangle((xi + 0.03, yi + 0.06), 0.94, 0.88,
                                        color=VERDICT_COLOR.get(v, MUTED)))
    ax2.set_xlim(0, len(thrs)); ax2.set_ylim(0, len(ids))
    ax2.set_xticks(np.arange(len(thrs)) + 0.5)
    ax2.set_xticklabels([f"{t:.2f}" for t in thrs], fontsize=8)
    ax2.set_yticks(np.arange(len(ids)) + 0.5)
    ax2.set_yticklabels(ids, fontsize=7.5)
    ax2.invert_yaxis()
    ax2.set_xlabel(param, fontsize=9, color=INK2)
    _style(ax2); ax2.grid(False)
    used = sorted({v for row in oneoff_matrix.values() for v in row.values()})
    ax2.legend(handles=[Patch(color=VERDICT_COLOR[v], label=v) for v in used],
               fontsize=7, ncol=3, frameon=False,
               loc="upper left", bbox_to_anchor=(0, -0.18 * 5 / max(len(ids), 5)))
    fig.suptitle(f"{session} — {param} sweep (one-off TV verdicts)",
                 fontsize=11, color=INK, x=0.02, ha="left")
    p = out_dir / f"04_sweep_{param}.png"
    fig.savefig(p, dpi=160, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] -> {p}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--wav", type=Path, default=None,
                    help="audio OUTSIDE the repo; only needed for the first "
                         "(neural) pass, afterwards the cache is reused")
    ap.add_argument("--session", required=True)
    ap.add_argument("--csv", type=Path, required=True, help="weak-label CSV")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--ahc-threshold", type=float, default=None,
                    help="override hub default (0.6) for the main run")
    ap.add_argument("--fa", type=float, default=None,
                    help="override VBx Fa (hub default 0.07); higher = acoustic "
                         "evidence counts more, small clusters survive VBx")
    ap.add_argument("--fb", type=float, default=None,
                    help="override VBx Fb (hub default 0.8)")
    ap.add_argument("--sweep", default=None,
                    help="comma list of ahc thresholds to re-cluster from cache")
    ap.add_argument("--sweep-fa", default=None,
                    help="comma list of VBx Fa values to re-cluster from cache "
                         "(at the main ahc threshold)")
    ap.add_argument("--tsne", action="store_true",
                    help="additionally plot t-SNE of the embedding space")
    ap.add_argument("--recompute", action="store_true",
                    help="ignore existing neural-stage cache")
    ap.add_argument("--verify", action="store_true",
                    help="assert replicated clustering == upstream clustering")
    args = ap.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "cache"

    intervals = load_weak_csv(args.csv, args.session)
    if not intervals:
        sys.exit(f"no rows for session {args.session} in {args.csv}")
    counts = one_off_ids(intervals)
    print(f"[csv] {len(intervals)} intervals, {len(counts)} ids, "
          f"{sum(1 for v in counts.values() if v == 1)} one-off "
          f"({sum(1 for s, v in counts.items() if v == 1 and '_tv' in s)} one-off TV)")

    # ---- neural stages (cached) ----
    handles = None
    have_cache = (cache_dir / "stage_cache.npz").is_file() and not args.recompute
    if have_cache:
        cache = StageCache.load(cache_dir)
        print(f"[cache] reusing {cache_dir} "
              f"(window start={cache.offset:.0f}s dur={cache.meta.get('real_duration')})")
    elif args.wav is None:
        sys.exit("no cache found and no --wav given")
    else:
        wav = args.wav.expanduser().resolve()
        if PROJECT_ROOT in wav.parents:
            sys.exit("confidentiality: keep audio OUTSIDE the project tree")
        from src.inference.diarizen_runner import build_pipeline
        handles = build_pipeline(device=args.device, verbose=True)
        cache = run_neural_stages(
            handles.pipeline, wav, args.start, args.duration,
            meta={"session": args.session, "wav": str(wav),
                  "start": args.start, "duration": args.duration,
                  "device": str(handles.segmentation_device)})
        cache.save(cache_dir)
        print(f"[cache] saved -> {cache_dir}")

    # pipeline object is still needed for clustering (numpy/scipy, fast)
    if handles is None:
        from src.inference.diarizen_runner import build_pipeline
        handles = build_pipeline(device="cpu", embedding_device="cpu", verbose=False)
    pipeline = handles.pipeline

    default_thr = float(pipeline.clustering.ahc_threshold)
    main_thr = args.ahc_threshold if args.ahc_threshold is not None else default_thr

    # runs: (thr, fa) tuples; main run first, then whichever sweep was asked for
    runs: List[Tuple[float, Optional[float]]] = [(main_thr, args.fa)]
    param, xs = None, []
    if args.sweep:
        param = "ahc_threshold"
        for t in (float(t) for t in args.sweep.split(",")):
            if abs(t - main_thr) > 1e-9:
                runs.append((t, args.fa))
    if args.sweep_fa:
        param = "VBx_Fa"
        main_fa = args.fa if args.fa is not None else float(pipeline.clustering.Fa)
        for fa in (float(v) for v in args.sweep_fa.split(",")):
            if abs(fa - main_fa) > 1e-9:
                runs.append((main_thr, fa))

    sweep_rows: List[dict] = []
    oneoff_matrix: Dict[str, Dict[float, str]] = {}
    for ri, (thr, fa) in enumerate(runs):
        res = run_clustering_verbose(
            pipeline, cache, thr, Fa=fa, Fb=args.fb,
            verify=(args.verify and abs(thr - default_thr) < 1e-9
                    and fa is None and args.fb is None))
        save_cluster_result(res, out_dir, args.session, cache.offset)
        diags = diagnose(cache, res, intervals)
        write_diagnosis(diags, counts, res, out_dir)
        print_summary(diags, counts, res)

        x = thr if param != "VBx_Fa" else res.fa
        for d in diags:
            for sid in d.interval.ids:
                if counts.get(sid, 0) == 1 and "_tv" in sid and d.interval.n_int == 1:
                    oneoff_matrix.setdefault(sid, {})[x] = d.verdict
        sweep_rows.append({"x": x, "ahc_threshold": thr, "Fa": res.fa, "Fb": res.fb,
                           "n_ahc": res.n_ahc, "n_vbx": res.n_vbx,
                           "n_final": res.n_final})

        if ri == 0:  # full plot set only for the main run
            plot_stage_timeline(cache, res, diags, counts, out_dir, args.session)
            plot_embedding_space(cache, res, intervals, counts, out_dir,
                                 args.session, tsne=False)
            if args.tsne:
                plot_embedding_space(cache, res, intervals, counts, out_dir,
                                     args.session, tsne=True)
            plot_chunk_matrix(cache, res, out_dir, args.session)

    if len(runs) > 1:
        sweep_rows.sort(key=lambda r: r["x"])
        plot_sweep(sweep_rows, oneoff_matrix, out_dir, args.session, param=param)
        with open(out_dir / f"sweep_{param}.json", "w") as f:
            json.dump({"rows": sweep_rows,
                       "oneoff_tv_verdicts": {k: {f"{t:g}": v for t, v in d.items()}
                                              for k, d in oneoff_matrix.items()}},
                      f, indent=2)
        print(f"[sweep] -> {out_dir / f'sweep_{param}.json'}")


if __name__ == "__main__":
    main()
