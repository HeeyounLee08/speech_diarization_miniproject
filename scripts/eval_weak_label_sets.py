#!/usr/bin/env python3
"""Weak-label (interval-level) evaluation of a diarization RTTM.

Three metrics, all driven by the weak-label CSV
(`Recording ID, Start (s), End (s), N speaker, Speaker 1 ID, Speaker 1 type,
Speaker 2 ID, Speaker 2 type`), where the ID columns may themselves hold a
comma-separated list of IDs (e.g. "id1_tv, id1_live, id2_live"):

1. Interval-level speaker-set precision / recall / F1
   For every annotated interval, collect the system clusters that speak inside
   it, map clusters -> annotated IDs with a single *global* Hungarian matching,
   and compare the predicted ID set against the annotated ID set.
   Reports micro / macro P-R-F1 plus subset diagnostics (is the predicted set a
   subset of the annotated set? how many speakers were missed?).

   CAVEAT -- read `speaker_count` below before quoting these numbers.  The
   Hungarian matching is 1:1, so when a recording has far more annotated IDs
   than the system has clusters, most IDs can never be matched and are FN by
   construction.  `res["recall_ceiling"]` reports the resulting hard upper
   bound on micro recall; a recall near that ceiling means the metric has run
   out of headroom, not that the system is good or bad.

2. Cross-interval ID consistency
   Restricted to single-speaker intervals, checks whether the same annotated ID
   (e.g. id1_tv at 0-26s and again at 229-319s) is assigned the same system
   cluster every time.

3. Speaker-count accuracy (`N speaker` column)
   How many speakers does the system think are in each interval, versus how
   many the annotator wrote down?  This needs no cluster -> ID mapping at all,
   so unlike metric 1 it is immune to the 1:1 bottleneck above, and it is the
   only metric here that stays meaningful when #clusters << #annotated IDs.

   The column mixes two kinds of answer and they are scored separately:
     * an exact integer ("1", "2", ...)  -> scored with MAE / exact-match rate
       and an over- vs under-estimation split.
     * the literal "many"                -> the annotator declined to enumerate,
       so it is only a *lower bound* (>= MANY_MIN).  Scored as a censored
       observation: satisfied when the prediction reaches the bound, with the
       mean shortfall reported.  It is NOT folded into the MAE, and it is NOT
       replaced by len(ids) -- in real data "many" rows exist whose ID list is
       shorter than the bound.

Only the standard library is used (Hungarian matching is implemented below).

Usage:
    python scripts/eval_weak_label_sets.py \
        --csv "data/REC_ID_weak_label.csv" \
        --rttm outputs/wavlm_eend_rttm/val_rttm/REC_ID.rttm \
        --rttm outputs/community1_rttm/REC_ID.rttm \
        [--min-dur 0.5] [--min-ratio 0.0] [--sweep] [--json out.json]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter, defaultdict, OrderedDict
from itertools import combinations

INF = float("inf")

#: What the annotator's "many" is taken to mean.  They wrote 1 and 2 explicitly,
#: so "many" is read as "at least this many" rather than as an exact count.
MANY_MIN = 3


# --------------------------------------------------------------------------- #
# Parsing
# --------------------------------------------------------------------------- #
def split_ids(cell: str) -> list[str]:
    """'id1_tv, id1_live' -> ['id1_tv', 'id1_live']; '' / 'nan' -> []."""
    if cell is None:
        return []
    cell = cell.strip().strip('"')
    if not cell or cell.lower() in {"nan", "none", "na", "<na>", "-"}:
        return []
    return [tok.strip() for tok in cell.split(",") if tok.strip()]


def load_intervals(csv_path: str, recording: str | None = None) -> list[dict]:
    """Read the weak-label CSV into interval dicts with an annotated ID set."""
    intervals: list[dict] = []
    with open(csv_path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        id_cols = [c for c in (reader.fieldnames or []) if c and c.strip().startswith("Speaker")
                   and c.strip().endswith("ID")]
        if not id_cols:
            raise SystemExit(f"No 'Speaker N ID' columns found in {csv_path}")
        for row_idx, row in enumerate(reader, start=2):  # 2 = first data line
            rec = (row.get("Recording ID") or "").strip()
            start_raw = (row.get("Start (s)") or "").strip()
            end_raw = (row.get("End (s)") or "").strip()
            if not rec and not start_raw:  # trailing blank line
                continue
            if recording and rec and rec != recording:
                continue
            try:
                start, end = float(start_raw), float(end_raw)
            except ValueError:
                print(f"  [warn] line {row_idx}: unparsable Start/End, skipped")
                continue
            if end <= start:
                print(f"  [warn] line {row_idx}: non-positive duration, skipped")
                continue

            ids: list[str] = []
            for col in id_cols:
                for spk in split_ids(row.get(col, "")):
                    if spk not in ids:
                        ids.append(spk)
            if not ids:
                print(f"  [warn] line {row_idx}: no speaker IDs, skipped")
                continue

            n_field = (row.get("N speaker") or "").strip()
            intervals.append(
                {
                    "line": row_idx,
                    "recording": rec,
                    "start": start,
                    "end": end,
                    "dur": end - start,
                    "ids": ids,
                    "id_set": set(ids),
                    "n_field": n_field,
                }
            )
    if not intervals:
        raise SystemExit(f"No usable intervals in {csv_path}")
    return intervals


def load_rttm(rttm_path: str, recording: str | None = None) -> list[tuple[float, float, str]]:
    """Return [(start, end, cluster_label), ...] sorted by start."""
    segs: list[tuple[float, float, str]] = []
    with open(rttm_path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) < 8 or parts[0].upper() != "SPEAKER":
                continue
            rec, start, dur, label = parts[1], float(parts[3]), float(parts[4]), parts[7]
            if recording and rec != recording:
                continue
            if dur <= 0:
                continue
            segs.append((start, start + dur, label))
    if not segs:
        raise SystemExit(f"No SPEAKER lines in {rttm_path}")
    segs.sort()
    return segs


# --------------------------------------------------------------------------- #
# Hungarian matching (O(n^3) JV, rectangular, minimizes cost)
# --------------------------------------------------------------------------- #
def hungarian_min(cost: list[list[float]]) -> list[int]:
    """cost is n x m with n <= m. Returns assign[i] = j (column for row i)."""
    n, m = len(cost), len(cost[0])
    assert n <= m
    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], INF, -1
            for j in range(1, m + 1):
                if used[j]:
                    continue
                cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j], way[j] = cur, j0
                if minv[j] < delta:
                    delta, j1 = minv[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    assign = [-1] * n
    for j in range(1, m + 1):
        if p[j] != 0:
            assign[p[j] - 1] = j - 1
    return assign


def hungarian_max(weight: list[list[float]]) -> list[int]:
    """Maximizing variant; handles n > m by transposing."""
    n, m = len(weight), len(weight[0])
    if n <= m:
        hi = max(max(r) for r in weight)
        assign = hungarian_min([[hi - w for w in row] for row in weight])
        return assign
    tw = [[weight[i][j] for i in range(n)] for j in range(m)]
    hi = max(max(r) for r in tw)
    tassign = hungarian_min([[hi - w for w in row] for row in tw])
    assign = [-1] * n
    for j, i in enumerate(tassign):
        if i >= 0:
            assign[i] = j
    return assign


# --------------------------------------------------------------------------- #
# Core computation
# --------------------------------------------------------------------------- #
def overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def cluster_durations(interval: dict, segs) -> dict[str, float]:
    """Speaking time of each system cluster inside one annotated interval."""
    out: dict[str, float] = defaultdict(float)
    for s, e, lab in segs:
        if s >= interval["end"]:
            break
        ov = overlap(s, e, interval["start"], interval["end"])
        if ov > 0:
            out[lab] += ov
    return dict(out)


def build_mapping(intervals, per_interval_dur, ann_ids, clusters):
    """Global cluster -> annotated-ID mapping via Hungarian matching.

    Affinity W[a][c] = sum over intervals containing `a` of
    (time cluster c speaks in that interval) / (number of annotated IDs there).
    The 1/|ann| split spreads an ambiguous multi-speaker interval evenly instead
    of letting it vote for every co-occurring ID at full strength.
    """
    ai = {a: i for i, a in enumerate(ann_ids)}
    ci = {c: j for j, c in enumerate(clusters)}
    W = [[0.0] * len(clusters) for _ in ann_ids]
    for itv, durs in zip(intervals, per_interval_dur):
        share = 1.0 / len(itv["id_set"])
        for a in itv["id_set"]:
            for c, d in durs.items():
                W[ai[a]][ci[c]] += d * share

    assign = hungarian_max(W)
    cl2ann, ann2cl = {}, {}
    for i, j in enumerate(assign):
        if j >= 0 and W[i][j] > 0:  # never map on zero affinity
            cl2ann[clusters[j]] = ann_ids[i]
            ann2cl[ann_ids[i]] = clusters[j]
    return cl2ann, ann2cl, W


def parse_n_speaker(n_field: str) -> tuple[str, int]:
    """'2' -> ('exact', 2);  'many' -> ('atleast', MANY_MIN);  else ('none', 0).

    Deliberately does NOT fall back to len(id_set) for 'many': the ID list is a
    partial enumeration, and rows exist where the annotator wrote "many" while
    naming only one or two IDs.  Substituting the list length would silently
    score those rows against a target the annotator never asserted.
    """
    f = (n_field or "").strip().lower()
    if f.isdigit():
        return ("exact", int(f))
    if f in {"many", "multi", "multiple", "3+", ">3", ">=3"}:
        return ("atleast", MANY_MIN)
    return ("none", 0)


def speaker_count(intervals, per_interval_dur, min_dur: float, min_ratio: float) -> dict:
    """Metric 3 -- how many speakers, ignoring which ones.

    The predicted count is the number of system clusters clearing the same
    detection threshold used by metric 1, so the two metrics always describe the
    same predicted sets.  No cluster -> ID mapping is involved, which is the
    whole point: this survives a recording with 37 annotated IDs and 5 clusters.
    """
    rows, errs = [], []
    exact_hit = over = under = 0
    short: list[int] = []          # shortfall on the censored ("many") rows
    by_target: dict[str, dict] = {}

    for itv, durs in zip(intervals, per_interval_dur):
        thr = max(min_dur, min_ratio * itv["dur"])
        k = sum(1 for d in durs.values() if d >= thr)
        kind, target = parse_n_speaker(itv["n_field"])

        row = {"line": itv["line"], "start": itv["start"], "end": itv["end"],
               "n_field": itv["n_field"], "kind": kind, "target": target,
               "predicted": k, "n_ids_listed": len(itv["id_set"])}
        if kind == "exact":
            err = k - target
            errs.append(abs(err))
            exact_hit += (err == 0)
            over += (err > 0)
            under += (err < 0)
            row["error"] = err
            b = by_target.setdefault(str(target), {"n": 0, "hit": 0, "sum_pred": 0})
            b["n"] += 1
            b["hit"] += (err == 0)
            b["sum_pred"] += k
        elif kind == "atleast":
            gap = max(0, target - k)
            short.append(gap)
            row["shortfall"] = gap
            b = by_target.setdefault(f">={target}", {"n": 0, "hit": 0, "sum_pred": 0})
            b["n"] += 1
            b["hit"] += (gap == 0)
            b["sum_pred"] += k
        rows.append(row)

    n_ex = len(errs)
    n_cen = len(short)
    signed = [r["error"] for r in rows if r["kind"] == "exact"]

    # A constant predictor ("always say k speakers") is the honest floor for this
    # metric.  If a system cannot beat it, its count accuracy carries no signal:
    # most intervals in a broadcast are single-speaker, so "always 1" scores well
    # for reasons that have nothing to do with diarization.
    strata = {k: {**v, "hit_rate": v["hit"] / v["n"],
                  "mean_predicted": v["sum_pred"] / v["n"]}
              for k, v in sorted(by_target.items())}
    targets = [r["target"] for r in rows if r["kind"] == "exact"]
    base = {}
    for k in range(1, 5):
        if not targets:
            break
        base[k] = {"mae": sum(abs(k - t) for t in targets) / len(targets),
                   "exact_rate": sum(1 for t in targets if t == k) / len(targets)}
    best_k = min(base, key=lambda k: base[k]["mae"]) if base else None

    return {
        "baseline_constant": base,
        "baseline_best_k": best_k,
        "baseline_mae": base[best_k]["mae"] if best_k else None,
        "baseline_exact_rate": base[best_k]["exact_rate"] if best_k else None,
        "many_min": MANY_MIN,
        "n_exact": n_ex,
        "n_censored": n_cen,
        "n_unscored": sum(1 for r in rows if r["kind"] == "none"),
        # exact-count rows
        "mae": (sum(errs) / n_ex) if n_ex else None,
        "exact_rate": (exact_hit / n_ex) if n_ex else None,
        "over_rate": (over / n_ex) if n_ex else None,
        "under_rate": (under / n_ex) if n_ex else None,
        "mean_signed_error": (sum(signed) / n_ex) if n_ex else None,
        "n_hit": exact_hit, "n_over": over, "n_under": under,
        # censored ("many") rows
        "censored_satisfied_rate": (sum(1 for g in short if g == 0) / n_cen) if n_cen else None,
        "censored_mean_shortfall": (sum(short) / n_cen) if n_cen else None,
        "by_target": strata,
        # Macro-average over the count strata.  20 of the 33 exact rows are
        # single-speaker, so the plain rates are dominated by the one case a
        # constant predictor already solves; averaging the strata equally is what
        # actually asks "does the prediction track the speaker count as it grows?"
        "balanced_exact_rate": (sum(v["hit_rate"] for v in strata.values()) / len(strata))
                               if strata else None,
        "rows": rows,
    }


def evaluate(intervals, segs, min_dur: float, min_ratio: float) -> dict:
    per_interval_dur = [cluster_durations(itv, segs) for itv in intervals]
    ann_ids = sorted({a for itv in intervals for a in itv["id_set"]})
    clusters = sorted({lab for _, _, lab in segs})
    cl2ann, ann2cl, W = build_mapping(intervals, per_interval_dur, ann_ids, clusters)

    rows, tp_t, fp_t, fn_t = [], 0, 0, 0
    p_list, r_list, f_list = [], [], []
    subset_ok = superset_ok = exact = 0
    missed_by_spk: Counter = Counter()
    spurious_by_cl: Counter = Counter()

    for itv, durs in zip(intervals, per_interval_dur):
        thr = max(min_dur, min_ratio * itv["dur"])
        det = {c: d for c, d in durs.items() if d >= thr}
        pred_names = {cl2ann.get(c, f"?{c}") for c in det}
        ann = itv["id_set"]

        tp_set = pred_names & ann
        fp_set = pred_names - ann
        fn_set = ann - pred_names
        tp, fp, fn = len(tp_set), len(fp_set), len(fn_set)
        tp_t, fp_t, fn_t = tp_t + tp, fp_t + fp, fn_t + fn

        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        p_list.append(p)
        r_list.append(r)
        f_list.append(f)

        if not fp_set:
            subset_ok += 1
        if not fn_set:
            superset_ok += 1
        if not fp_set and not fn_set:
            exact += 1
        for s in fn_set:
            missed_by_spk[s] += 1
        for s in fp_set:
            spurious_by_cl[s] += 1

        rows.append(
            {
                "line": itv["line"],
                "start": itv["start"],
                "end": itv["end"],
                "n_field": itv["n_field"],
                "ann": sorted(ann),
                "clusters_raw": sorted(det, key=lambda c: -det[c]),
                "cluster_dur": {c: round(d, 2) for c, d in sorted(det.items(), key=lambda kv: -kv[1])},
                "pred": sorted(pred_names),
                "tp": tp, "fp": fp, "fn": fn,
                "missed": sorted(fn_set),
                "spurious": sorted(fp_set),
                "precision": p, "recall": r, "f1": f,
                "subset": not fp_set,
            }
        )

    n = len(intervals)
    micro_p = tp_t / (tp_t + fp_t) if (tp_t + fp_t) else 0.0
    micro_r = tp_t / (tp_t + fn_t) if (tp_t + fn_t) else 0.0
    micro_f = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) else 0.0

    # Hard ceiling on micro recall: only IDs that won a cluster in the 1:1
    # matching can ever be a TP, so every annotation slot belonging to an
    # unmapped ID is a FN no matter how good the system is.
    slots = sum(len(itv["id_set"]) for itv in intervals)
    reachable = sum(len(itv["id_set"] & set(ann2cl)) for itv in intervals)
    counts = speaker_count(intervals, per_interval_dur, min_dur, min_ratio)

    return {
        "recall_ceiling": (reachable / slots) if slots else 0.0,
        "n_slots": slots, "n_reachable_slots": reachable,
        "count": counts,
        "threshold": {"min_dur": min_dur, "min_ratio": min_ratio},
        "n_intervals": n,
        "ann_ids": ann_ids,
        "clusters": clusters,
        "mapping": OrderedDict((c, cl2ann[c]) for c in clusters if c in cl2ann),
        "unmapped_clusters": [c for c in clusters if c not in cl2ann],
        "unmapped_ann_ids": [a for a in ann_ids if a not in ann2cl],
        "affinity": {a: {c: round(W[i][j], 2) for j, c in enumerate(clusters)}
                     for i, a in enumerate(ann_ids)},
        "micro": {"precision": micro_p, "recall": micro_r, "f1": micro_f,
                  "tp": tp_t, "fp": fp_t, "fn": fn_t},
        "macro": {"precision": sum(p_list) / n, "recall": sum(r_list) / n,
                  "f1": sum(f_list) / n},
        "subset_rate": subset_ok / n,
        "superset_rate": superset_ok / n,
        "exact_match_rate": exact / n,
        "n_subset": subset_ok, "n_superset": superset_ok, "n_exact": exact,
        "missed_by_speaker": dict(missed_by_spk.most_common()),
        "spurious_by_cluster": dict(spurious_by_cl.most_common()),
        "rows": rows,
        "per_interval_dur": per_interval_dur,
    }


def consistency(intervals, per_interval_dur, cl2ann) -> dict:
    """Cross-interval ID consistency over single-speaker intervals."""
    by_spk: dict[str, list[dict]] = defaultdict(list)
    for itv, durs in zip(intervals, per_interval_dur):
        if len(itv["id_set"]) != 1:
            continue
        spk = next(iter(itv["id_set"]))
        dom = max(durs, key=durs.get) if durs else None
        by_spk[spk].append(
            {
                "line": itv["line"],
                "start": itv["start"],
                "end": itv["end"],
                "dominant": dom,
                "dominant_dur": round(durs[dom], 2) if dom else 0.0,
                "total_dur": round(sum(durs.values()), 2),
                "dist": {c: round(d, 2) for c, d in sorted(durs.items(), key=lambda kv: -kv[1])},
            }
        )

    speakers = {}
    for spk, occs in sorted(by_spk.items()):
        doms = [o["dominant"] for o in occs if o["dominant"] is not None]
        modal, modal_n = (Counter(doms).most_common(1)[0] if doms else (None, 0))
        pairs = list(combinations(doms, 2))
        pair_agree = sum(1 for a, b in pairs if a == b)

        pooled: dict[str, float] = defaultdict(float)
        for o in occs:
            for c, d in o["dist"].items():
                pooled[c] += d
        pooled_total = sum(pooled.values())
        purity = max(pooled.values()) / pooled_total if pooled_total else 0.0
        pure_cl = max(pooled, key=pooled.get) if pooled else None

        speakers[spk] = {
            "n_intervals": len(occs),
            "n_with_speech": len(doms),
            "dominant_clusters": doms,
            "modal_cluster": modal,
            "modal_maps_to": cl2ann.get(modal),
            "interval_consistency": modal_n / len(doms) if doms else 0.0,
            "pairwise_consistency": pair_agree / len(pairs) if pairs else None,
            "duration_purity": purity,
            "purity_cluster": pure_cl,
            "pooled_dur": {c: round(d, 2) for c, d in sorted(pooled.items(), key=lambda kv: -kv[1])},
            "occurrences": occs,
        }

    multi = {s: v for s, v in speakers.items() if v["n_with_speech"] >= 2}
    if multi:
        tot_iv = sum(v["n_with_speech"] for v in multi.values())
        macro_ic = sum(v["interval_consistency"] for v in multi.values()) / len(multi)
        micro_ic = sum(v["interval_consistency"] * v["n_with_speech"] for v in multi.values()) / tot_iv
        pair_all = [(v["pairwise_consistency"], len(list(combinations(v["dominant_clusters"], 2))))
                    for v in multi.values()]
        pw_num = sum(pc * npair for pc, npair in pair_all)
        pw_den = sum(npair for _, npair in pair_all)
        macro_pur = sum(v["duration_purity"] for v in multi.values()) / len(multi)
    else:
        macro_ic = micro_ic = macro_pur = 0.0
        pw_num = pw_den = 0

    return {
        "speakers": speakers,
        "n_single_spk_intervals": sum(v["n_intervals"] for v in speakers.values()),
        "n_speakers_multi_interval": len(multi),
        "macro_interval_consistency": macro_ic,
        "micro_interval_consistency": micro_ic,
        "pairwise_consistency": (pw_num / pw_den) if pw_den else None,
        "macro_duration_purity": macro_pur,
    }


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def fmt_set(items) -> str:
    return "{" + ", ".join(items) + "}" if items else "{}"


def report(name: str, res: dict, cons: dict, verbose: bool) -> None:
    bar = "=" * 78
    print(f"\n{bar}\n SYSTEM: {name}\n{bar}")
    thr = res["threshold"]
    print(f"intervals={res['n_intervals']}  annotated IDs={len(res['ann_ids'])}  "
          f"system clusters={len(res['clusters'])}  "
          f"detection threshold: max({thr['min_dur']}s, {thr['min_ratio']}xlen)")

    print("\n-- Global Hungarian mapping (cluster -> annotated ID) --")
    for c, a in res["mapping"].items():
        print(f"   {c:>12} -> {a}")
    if res["unmapped_clusters"]:
        print(f"   unmapped clusters (always count as FP): {', '.join(res['unmapped_clusters'])}")
    if res["unmapped_ann_ids"]:
        print(f"   annotated IDs with no cluster (always FN): {', '.join(res['unmapped_ann_ids'])}")

    print("\n-- 1. Interval-level speaker-set P/R/F1 --")
    m, M = res["micro"], res["macro"]
    print(f"   micro  P={m['precision']:.3f}  R={m['recall']:.3f}  F1={m['f1']:.3f}   "
          f"(TP={m['tp']} FP={m['fp']} FN={m['fn']})")
    print(f"   macro  P={M['precision']:.3f}  R={M['recall']:.3f}  F1={M['f1']:.3f}")
    ceil = res["recall_ceiling"]
    used = (m["recall"] / ceil) if ceil else 0.0
    print(f"   !! micro recall CEILING = {ceil:.3f} "
          f"({res['n_reachable_slots']}/{res['n_slots']} annotation slots belong to a "
          f"mapped ID)")
    print(f"      this system reaches {used:.0%} of that ceiling -- with "
          f"{len(res['clusters'])} clusters vs {len(res['ann_ids'])} annotated IDs, "
          f"recall mostly measures the count mismatch, not the system.")
    n = res["n_intervals"]
    print(f"   predicted set is a SUBSET of annotated set : {res['n_subset']}/{n} "
          f"({res['subset_rate']:.1%})  [no spurious speaker]")
    print(f"   predicted set COVERS the annotated set     : {res['n_superset']}/{n} "
          f"({res['superset_rate']:.1%})  [no missed speaker]")
    print(f"   exact set match                            : {res['n_exact']}/{n} "
          f"({res['exact_match_rate']:.1%})")
    if res["missed_by_speaker"]:
        print("   missed speakers (FN) by ID: " +
              ", ".join(f"{k}x{v}" for k, v in res["missed_by_speaker"].items()))
    if res["spurious_by_cluster"]:
        print("   spurious labels (FP) by name: " +
              ", ".join(f"{k}x{v}" for k, v in res["spurious_by_cluster"].items()))

    print("\n   per-interval detail:")
    print(f"   {'interval':>16}  {'annotated':<34} {'predicted':<34} {'P':>5} {'R':>5} {'F1':>5}  sub")
    for r in res["rows"]:
        iv = f"{r['start']:.0f}-{r['end']:.0f}s"
        print(f"   {iv:>16}  {fmt_set(r['ann']):<34} {fmt_set(r['pred']):<34} "
              f"{r['precision']:5.2f} {r['recall']:5.2f} {r['f1']:5.2f}  {'Y' if r['subset'] else 'N'}")
        if verbose:
            print(f"   {'':>16}  raw cluster time: {r['cluster_dur']}")
        if r["missed"] or r["spurious"]:
            note = []
            if r["missed"]:
                note.append("missed " + fmt_set(r["missed"]))
            if r["spurious"]:
                note.append("spurious " + fmt_set(r["spurious"]))
            print(f"   {'':>16}  -> " + "; ".join(note))

    c = res["count"]
    print("\n-- 3. Speaker-count accuracy (no cluster->ID mapping involved) --")
    if c["n_exact"]:
        print(f"   exact-count rows (N speaker is a number): {c['n_exact']}")
        print(f"      MAE = {c['mae']:.3f}   exact match = {c['n_hit']}/{c['n_exact']} "
              f"({c['exact_rate']:.1%})   mean signed error = {c['mean_signed_error']:+.3f}")
        print(f"      over-estimated  {c['n_over']}/{c['n_exact']} ({c['over_rate']:.1%})   "
              f"under-estimated {c['n_under']}/{c['n_exact']} ({c['under_rate']:.1%})")
        if c["baseline_best_k"] is not None:
            verdict = "BEATS the system" if c["baseline_mae"] < c["mae"] else "is beaten"
            print(f"      baseline 'always say {c['baseline_best_k']}':  "
                  f"MAE = {c['baseline_mae']:.3f}  exact = {c['baseline_exact_rate']:.1%}"
                  f"   -> the trivial constant {verdict}")
    if c["n_censored"]:
        print(f"   censored rows (N speaker = 'many' -> >= {c['many_min']}): {c['n_censored']}")
        print(f"      bound satisfied = {c['censored_satisfied_rate']:.1%}   "
              f"mean shortfall = {c['censored_mean_shortfall']:.2f} speakers")
    if c["by_target"]:
        print("   by annotated count (does the prediction track N as it grows?):")
        for k, v in c["by_target"].items():
            print(f"      N={k:<4} n={v['n']:<3} hit={v['hit']}/{v['n']} "
                  f"({v['hit_rate']:.0%})  mean predicted={v['mean_predicted']:.2f}")
        print(f"      balanced (macro over strata) exact rate = "
              f"{c['balanced_exact_rate']:.3f}   <- use this, not the raw rates")
    if c["n_unscored"]:
        print(f"   [{c['n_unscored']} interval(s) had an unusable 'N speaker' field -> not scored]")

    print("\n-- 2. Cross-interval ID consistency (single-speaker intervals only) --")
    print(f"   single-speaker intervals={cons['n_single_spk_intervals']}  "
          f"IDs recurring in >=2 of them={cons['n_speakers_multi_interval']}")
    if cons["n_speakers_multi_interval"]:
        pw = cons["pairwise_consistency"]
        print(f"   interval-level consistency  macro={cons['macro_interval_consistency']:.3f}  "
              f"micro={cons['micro_interval_consistency']:.3f}")
        print(f"   pairwise agreement (same cluster for two occurrences) = "
              f"{pw:.3f}" if pw is not None else "   pairwise agreement = n/a")
        print(f"   duration-weighted purity (macro) = {cons['macro_duration_purity']:.3f}")
    else:
        print("   [no annotated ID appears in 2+ single-speaker intervals -> "
              "consistency undefined; per-ID detail below]")

    for spk, v in cons["speakers"].items():
        if v["n_with_speech"] >= 2:
            tag = ""
        elif v["n_intervals"] >= 2:
            tag = f"   (only {v['n_with_speech']} with detected speech -> consistency undefined)"
        else:
            tag = "   (single occurrence)"
        print(f"\n   {spk}: {v['n_intervals']} interval(s){tag}")
        for o in v["occurrences"]:
            dom = o["dominant"] or "-none-"
            print(f"      {o['start']:>6.0f}-{o['end']:<6.0f}s  dominant={dom:<12} "
                  f"({o['dominant_dur']}s of {o['total_dur']}s speech)  dist={o['dist']}")
        if v["n_with_speech"] >= 2:
            print(f"      modal cluster={v['modal_cluster']}  "
                  f"interval_consistency={v['interval_consistency']:.3f}  "
                  f"pairwise={v['pairwise_consistency']:.3f}  "
                  f"duration_purity={v['duration_purity']:.3f} ({v['purity_cluster']})")


def sweep(name: str, intervals, segs, thresholds) -> None:
    print(f"\n-- threshold sensitivity ({name}) --")
    print(f"   {'min_dur':>8} {'micro_P':>8} {'micro_R':>8} {'micro_F1':>9} "
          f"{'subset%':>8} {'exact%':>8} {'cntMAE':>8} {'cntEx%':>8}")
    for t in thresholds:
        r = evaluate(intervals, segs, t, 0.0)
        print(f"   {t:8.2f} {r['micro']['precision']:8.3f} {r['micro']['recall']:8.3f} "
              f"{r['micro']['f1']:9.3f} {r['subset_rate']:8.1%} {r['exact_match_rate']:8.1%} "
              f"{r['count']['mae']:8.3f} {r['count']['exact_rate']:8.1%}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, help="weak-label CSV")
    ap.add_argument("--rttm", required=True, action="append",
                    help="system RTTM (repeat for several systems)")
    ap.add_argument("--recording", default=None,
                    help="filter to one recording ID (default: everything in the CSV)")
    ap.add_argument("--min-dur", type=float, default=0.5,
                    help="min speech time (s) for a cluster to count as present (default 0.5)")
    ap.add_argument("--min-ratio", type=float, default=0.0,
                    help="min fraction of interval length, combined with --min-dur via max()")
    ap.add_argument("--sweep", action="store_true", help="print a threshold sensitivity table")
    ap.add_argument("--verbose", action="store_true", help="print raw per-cluster times per interval")
    ap.add_argument("--json", default=None, help="write full results to this JSON file")
    args = ap.parse_args()

    intervals = load_intervals(args.csv, args.recording)
    print(f"Loaded {len(intervals)} annotated intervals from {os.path.basename(args.csv)} "
          f"(total annotated span {sum(i['dur'] for i in intervals):.1f}s, "
          f"{min(i['start'] for i in intervals):.0f}-{max(i['end'] for i in intervals):.0f}s)")

    out = {"csv": args.csv, "systems": {}}
    for rttm in args.rttm:
        segs = load_rttm(rttm, args.recording)
        res = evaluate(intervals, segs, args.min_dur, args.min_ratio)
        cons = consistency(intervals, res.pop("per_interval_dur"),
                           {c: a for c, a in res["mapping"].items()})
        name = os.path.basename(os.path.dirname(rttm)) or os.path.basename(rttm)
        report(f"{name}  ({rttm})", res, cons, args.verbose)
        if args.sweep:
            sweep(name, intervals, segs, [0.0, 0.1, 0.25, 0.5, 1.0, 2.0])
        out["systems"][rttm] = {"set_metrics": res, "consistency": cons}

    if len(args.rttm) > 1:
        print("\n" + "=" * 78 + "\n SUMMARY\n" + "=" * 78)
        print(f" {'system':<24} {'miP':>6} {'miR':>6} {'R.ceil':>7} {'miF1':>6} "
              f"{'subset':>7} {'IDcons':>7} | {'cntMAE':>7} {'cntEx':>6} {'balEx':>6} "
              f"{'over':>6} {'under':>6} {'many-ok':>8}")
        first = None
        for rttm, d in out["systems"].items():
            s = d["set_metrics"]
            m, c, k = s["micro"], d["consistency"], s["count"]
            first = first or k
            ic = (f"{c['micro_interval_consistency']:.3f}"
                  if c["n_speakers_multi_interval"] else "n/a")
            label = os.path.basename(os.path.dirname(rttm))
            print(f" {label:<24} {m['precision']:6.3f} {m['recall']:6.3f} "
                  f"{s['recall_ceiling']:7.3f} {m['f1']:6.3f} "
                  f"{s['subset_rate']:7.1%} {ic:>7} | "
                  f"{k['mae']:7.3f} {k['exact_rate']:6.1%} {k['balanced_exact_rate']:6.3f} "
                  f"{k['over_rate']:6.1%} {k['under_rate']:6.1%} "
                  f"{k['censored_satisfied_rate']:8.1%}")
        if first and first["baseline_best_k"] is not None:
            print(f" {'(baseline: always ' + str(first['baseline_best_k']) + ')':<24} "
                  f"{'':>6} {'':>6} {'':>7} {'':>6} {'':>7} {'':>7} | "
                  f"{first['baseline_mae']:7.3f} {first['baseline_exact_rate']:6.1%}")
        print("\n Left of the bar: identity metrics -- capped by 'R.ceil' and biased against")
        print(" systems that emit more speech.  Right of the bar: speaker-count metrics,")
        print(" mapping-free so they survive #clusters << #annotated IDs.  Compare against")
        print(" the constant baseline: raw cntMAE/cntEx are dominated by single-speaker")
        print(" intervals, so read 'balEx' (macro over count strata) and 'many-ok' instead.")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2, ensure_ascii=False, default=str)
        print(f"\nWrote {args.json}")


if __name__ == "__main__":
    main()
