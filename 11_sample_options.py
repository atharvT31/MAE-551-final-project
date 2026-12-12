"""Pose-sampling options 1-4 (per-part budget K), all on the same units and gates.

Unit = one unique field (part, unique_index); representative = symmetric variant with the best
geometric_score (FEM runs per unique field). Mass-based `score` is not used.

  --option 1  score-stratified quota: within each part bin units by geometric_score percentile
              (top 20% / middle 50% / bottom 30%), draw 50/30/20 % of K at random from each bin.
  --option 2  quality gate + diversity: gate, then k-means into K clusters in the fixed-scale
              descriptor space, keep the best-score unit of each cluster.
  --option 3  global two-level stratification: part strata (gauge x planarity) x pose strata
              (score tercile x gap tercile); equal quota per occupied cell, water-filled,
              round-robin over parts with a per-part cap. Total = sum over parts of min(K, units).
  --option 4  score-weighted probability sampling: P ~ score_percentile ** alpha (alpha 0 is
              uniform), drawn without replacement (Gumbel top-K), K per part.

Budgets are drawn independently per K (not nested). Parts with at most K units contribute all.
Output: data/05_dataset/<out>/selection_K<k>.csv + manifest.json (new name per run, never overwritten).
The part split (hash of part id) is only a tag; test parts are not special-cased here.
"""
import argparse
import csv
import importlib.util
import json
import os
from collections import defaultdict

import numpy as np
from scipy.cluster.vq import kmeans2

spec = importlib.util.spec_from_file_location("sampler07", os.path.join(os.path.dirname(os.path.abspath(__file__)), "07_sample_per_part.py"))
s07 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s07)

PLACEHOLDER = set()                 # ids of degenerate placeholder parts to exclude everywhere


def load_units(a):
    units, variants = s07.read_descriptors(f"data/05_dataset/{a.desc}/descriptors.csv")
    parts = sorted({k[0] for k in units} - PLACEHOLDER)
    scores = s07.read_scores(a.run, parts)
    lo, span = s07.global_scales(units)
    by_part, gated = defaultdict(list), 0
    for k, r in units.items():
        if k[0] in PLACEHOLDER:
            continue
        z = s07.embed(r, lo, span)
        g, t = float(r["g_mean"]), float(r["t_mean"])
        bad = (not np.isfinite(z).all() or float(r["coverage"]) < a.min_coverage
               or (a.option == 2 and float(r["tilt_deg"]) > a.max_tilt)
               or (a.outlier_gate and (g < -0.1 or t > 20.0)))
        if bad:
            gated += 1
            continue
        g_best = max(variants[k], key=lambda v: scores[(k[0], v[0])])
        by_part[k[0]].append((k, z, scores[(k[0], g_best[0])], g_best, g))
    data = {}
    for p, lst in by_part.items():
        lst.sort(key=lambda x: x[0])
        data[p] = {"keys": [x[0] for x in lst], "Z": np.array([x[1] for x in lst]),
                   "score": np.array([x[2] for x in lst]), "rep": [x[3] for x in lst],
                   "gap": np.array([x[4] for x in lst])}
        sc = data[p]["score"]
        data[p]["pct"] = (np.argsort(np.argsort(sc, kind="stable"), kind="stable") + 1) / len(sc)
    return data, gated, lo, span


def option1(d, K, rng, a):
    n = len(d["keys"])
    if n <= K:
        return list(range(n))
    pct = d["pct"]
    bins = [np.where(pct > 0.8)[0], np.where((pct > 0.3) & (pct <= 0.8))[0], np.where(pct <= 0.3)[0]]
    share = [0.5, 0.3, 0.2]
    quota = [int(round(K * s)) for s in share]
    quota[0] += K - sum(quota)
    take = [min(q, len(b)) for q, b in zip(quota, bins)]
    short = K - sum(take)
    while short > 0:
        for i in range(3):
            if short > 0 and take[i] < len(bins[i]):
                take[i] += 1
                short -= 1
    return [int(i) for b, t in zip(bins, take) for i in rng.choice(b, t, replace=False)]


def option2(d, K, rng, a):
    n = len(d["keys"])
    if n <= K:
        return list(range(n))
    Z, sc = d["Z"], d["score"]
    _, lab = kmeans2(Z, K, minit="++", seed=int(rng.integers(1 << 31)), missing="warn")
    chosen = [int(np.where(lab == c)[0][np.argmax(sc[lab == c])]) for c in np.unique(lab)]
    if len(chosen) < K:                                  # empty clusters: add farthest units
        dmin = np.min(np.linalg.norm(Z[:, None] - Z[chosen][None], axis=2), axis=1)
        while len(chosen) < K:
            i = int(np.argmax(dmin))
            chosen.append(i)
            dmin = np.minimum(dmin, np.linalg.norm(Z - Z[i], axis=1))
            dmin[i] = -1
    return chosen


def option4(d, K, rng, a):
    n = len(d["keys"])
    if n <= K:
        return list(range(n))
    w = np.maximum(d["pct"], 1e-6) ** a.alpha
    key = np.log(w) + rng.gumbel(size=n)
    return [int(i) for i in np.argsort(-key)[:K]]


def part_strata(parts):
    feats = {}
    with open("data/01_parts/features_full.csv") as fh:
        for r in csv.DictReader(fh):
            feats[r["part_number"]] = (float(r["t_med"] or "nan"), float(r["planar_area_frac"] or "nan"))
    t = np.array([feats.get(p, (np.nan, np.nan))[0] for p in parts])
    f = np.array([feats.get(p, (np.nan, np.nan))[1] for p in parts])

    def tert(v):
        e = np.nanquantile(v, [1 / 3, 2 / 3])
        return np.where(np.isnan(v), 3, np.searchsorted(e, v, side="right"))
    ts, fs = tert(t), tert(f)
    return {p: (int(a), int(b)) for p, a, b in zip(parts, ts, fs)}


def option3(data, K, rng, a):
    parts = sorted(data)
    pstr = part_strata(parts)
    all_gap = np.concatenate([d["gap"] for d in data.values()])
    gedge = np.quantile(all_gap, [1 / 3, 2 / 3])
    cells = defaultdict(lambda: defaultdict(list))
    for p in parts:
        d = data[p]
        sb = np.where(d["pct"] > 2 / 3, 2, np.where(d["pct"] > 1 / 3, 1, 0))
        gb = np.searchsorted(gedge, d["gap"], side="right")
        for i in rng.permutation(len(d["keys"])):
            cells[pstr[p] + (int(sb[i]), int(gb[i]))][p].append(int(i))
    budget = sum(min(K, len(data[p]["keys"])) for p in parts)
    cap = a.part_cap * K
    sizes = {c: sum(len(v) for v in byp.values()) for c, byp in cells.items()}
    quota = s07_waterfill(sizes, budget)
    chosen = {p: [] for p in parts}
    for c in sorted(cells):
        queues = {p: list(v) for p, v in cells[c].items()}
        q = quota[c]
        while q > 0 and any(queues.values()):
            for p in sorted(queues):
                if q > 0 and queues[p] and len(chosen[p]) < cap:
                    chosen[p].append(queues[p].pop())
                    q -= 1
            if all(not queues[p] or len(chosen[p]) >= cap for p in queues):
                break
    return chosen, len(cells)


def s07_waterfill(sizes, budget):
    quota = {c: 0 for c in sizes}
    open_cells, left = set(sizes), budget
    while open_cells and left > 0:
        share = max(left // len(open_cells), 1)
        for c in sorted(open_cells):
            t = min(share, sizes[c] - quota[c], left)
            quota[c] += t
            left -= t
            if quota[c] >= sizes[c]:
                open_cells.discard(c)
            if left == 0:
                break
    return quota


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--option", type=int, choices=[1, 2, 3, 4], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--desc", default="descriptors_v2")
    ap.add_argument("--run", default="run0")
    ap.add_argument("--budgets", type=int, nargs="+", default=[50])
    ap.add_argument("--min-coverage", type=float, default=0.1)
    ap.add_argument("--max-tilt", type=float, default=45.0, help="option 2 hard gate [deg]")
    ap.add_argument("--outlier-gate", action="store_true", help="drop g_mean < -0.1 mm or t_mean > 20 mm")
    ap.add_argument("--alpha", type=float, default=1.0, help="option 4 score exponent")
    ap.add_argument("--part-cap", type=float, default=2.0, help="option 3 per-part cap, x K")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--axes", nargs="+", default=s07.AXES, help="descriptor columns used as sampling axes")
    a = ap.parse_args()
    s07.AXES[:] = a.axes
    out_dir = f"data/05_dataset/{a.out}"
    if os.path.exists(out_dir):
        raise SystemExit(f"{out_dir} exists; use a new --out name")
    data, gated, lo, span = load_units(a)
    os.makedirs(out_dir)
    totals, cells_used = {}, None
    for K in a.budgets:
        rng = np.random.default_rng(a.seed + K)
        if a.option == 3:
            picks, cells_used = option3(data, K, rng, a)
        else:
            fn = {1: option1, 2: option2, 4: option4}[a.option]
            picks = {p: fn(d, K, rng, a) for p, d in data.items()}
        n = 0
        with open(f"{out_dir}/selection_K{K}.csv", "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["split", "part", "grasp_id", "sym_op", "unique_index", "geometric_score"])
            for p in sorted(picks):
                d = data[p]
                for i in picks[p]:
                    g, s = d["rep"][i]
                    wr.writerow([s07.split_of(p), p, g, s, d["keys"][i][1], round(float(d["score"][i]), 6)])
                    n += 1
        totals[K] = n
        print(f"option {a.option} K={K}: {n} fields from {len(picks)} parts")
    with open(f"{out_dir}/manifest.json", "w") as fh:
        json.dump({"option": a.option, "args": vars(a), "units_gated_out": gated, "parts": len(data),
                   "unique_fields_selected": totals, "option3_cells": cells_used,
                   "axes": s07.AXES}, fh, indent=1)


if __name__ == "__main__":
    main()
