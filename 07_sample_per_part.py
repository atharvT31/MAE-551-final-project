"""Per-part pose sampling: nested budgets (e.g. 50 < 100 < 200 < 500 unique fields per part).

Input : descriptors.csv from 06_descriptors.py and geometric_score from data/03_grasps/<run>.
Output: data/05_dataset/<out>/selection_K<k>.csv + order.csv + manifest.json.

Unit of selection = one unique field (part, unique_index). Symmetric variants share the same
physical field, so one representative (best geometric_score) is kept; FEM is run per unique field.

Algorithm (per part):
  1. Gate: drop units whose iron coverage of the pole face is below --min-coverage.
  2. Describe each unit by a vector of g1/t1 descriptors, mapped to [0, 1] with FIXED global
     scales (p1-p99 over all parts, log for curvature). Never rescaled per part or per grasp.
  3. Greedy weighted farthest-point ordering: start from the best-scoring unit, then repeatedly
     take the unit maximizing  d_min(i) * (alpha + score_pct_i), where d_min is the distance to
     the already chosen set and score_pct is the within-part geometric_score percentile.
  4. Budget K = first K units of that order. Orders are nested, so 50 within 100 within 200 within 500.
     A part with at most K units contributes all of them.
"""
import argparse
import csv
import glob
import hashlib
import json
import os
from collections import defaultdict

import numpy as np

AXES = ["g_mean", "g_p95", "t_mean", "tilt_deg", "H_absp95", "contact_frac", "coverage"]
LOG_AXES = {"H_absp95"}


def split_of(part, val_pct=10, test_pct=10):
    h = int(hashlib.sha1(part.encode()).hexdigest(), 16) % 100
    return "test" if h < test_pct else "val" if h < test_pct + val_pct else "train"


def read_descriptors(path):
    units = {}
    variants = defaultdict(list)
    with open(path) as fh:
        for r in csv.DictReader(fh):
            k = (r["part"], int(r["unique_index"]))
            variants[k].append((int(r["grasp_id"]), int(r["sym_op"])))
            units.setdefault(k, r)
    return units, variants


def read_scores(run, parts):
    scores = {}
    for p in parts:
        f = glob.glob(f"data/03_grasps/{run}/{p}/*/grasps.json")[0]
        for g in json.load(open(f))["grasps"]:
            scores[(p, g["id"])] = g["geometric_score"]
    return scores


def global_scales(units):
    X = np.array([[float(r[c]) for c in AXES] for r in units.values()])
    X = np.where(np.isfinite(X), X, np.nan)
    for j, c in enumerate(AXES):
        if c in LOG_AXES:
            X[:, j] = np.log10(X[:, j] + 1e-4)
    lo, hi = np.nanpercentile(X, 1, axis=0), np.nanpercentile(X, 99, axis=0)
    return lo, np.maximum(hi - lo, 1e-9)


def embed(r, lo, span):
    v = np.array([float(r[c]) for c in AXES])
    for j, c in enumerate(AXES):
        if c in LOG_AXES:
            v[j] = np.log10(v[j] + 1e-4)
    return np.clip((v - lo) / span, 0.0, 1.0)


def order_units(Z, score, alpha):
    """Greedy weighted farthest-point order over all rows of Z."""
    n = len(Z)
    pct = (np.argsort(np.argsort(score)) + 1) / n
    weight = alpha + pct
    order = [int(np.argmax(score))]
    dmin = np.linalg.norm(Z - Z[order[0]], axis=1)
    dmin[order[0]] = -1
    while len(order) < n:
        i = int(np.argmax(dmin * weight))
        if dmin[i] <= 0:
            break
        order.append(i)
        dmin = np.minimum(dmin, np.linalg.norm(Z - Z[i], axis=1))
        dmin[i] = -1
    return order


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--desc", default="descriptors_v2")
    ap.add_argument("--run", default="run0")
    ap.add_argument("--out", required=True, help="new name under data/05_dataset/")
    ap.add_argument("--budgets", type=int, nargs="+", default=[50, 100, 200, 500])
    ap.add_argument("--alpha", type=float, default=0.5, help="score weight floor (large: ignore score)")
    ap.add_argument("--min-coverage", type=float, default=0.1)
    ap.add_argument("--axes", nargs="+", default=AXES, help="descriptor columns used as sampling axes")
    a = ap.parse_args()
    AXES[:] = a.axes

    out_dir = f"data/05_dataset/{a.out}"
    if os.path.exists(out_dir):
        raise SystemExit(f"{out_dir} exists; use a new --out name")
    units, variants = read_descriptors(f"data/05_dataset/{a.desc}/descriptors.csv")
    parts = sorted({k[0] for k in units})
    scores = read_scores(a.run, parts)
    lo, span = global_scales(units)

    by_part = defaultdict(list)
    n_gated = 0
    for k, r in units.items():
        vec = embed(r, lo, span)
        if not np.isfinite(vec).all() or float(r["coverage"]) < a.min_coverage:
            n_gated += 1
            continue
        by_part[k[0]].append(k)

    kmax = max(a.budgets)
    order_rows, picks = [], {}
    stats = {}
    for p in sorted(by_part):
        keys = sorted(by_part[p])
        Z = np.array([embed(units[k], lo, span) for k in keys])
        rep = []
        for k in keys:
            best = max(variants[k], key=lambda v: scores[(p, v[0])])
            rep.append(best)
        sc = np.array([scores[(p, g)] for g, _ in rep])
        order = order_units(Z, sc, a.alpha)
        picks[p] = [(keys[i], rep[i], float(sc[i])) for i in order[:kmax]]
        stats[p] = len(keys)
        for rank, i in enumerate(order[:kmax]):
            order_rows.append([p, rank, rep[i][0], rep[i][1], keys[i][1], round(float(sc[i]), 6)])

    os.makedirs(out_dir)
    with open(f"{out_dir}/order.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["part", "rank", "grasp_id", "sym_op", "unique_index", "geometric_score"])
        wr.writerows(order_rows)
    totals = {}
    for K in a.budgets:
        n = 0
        with open(f"{out_dir}/selection_K{K}.csv", "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["split", "part", "grasp_id", "sym_op", "unique_index", "rank", "geometric_score"])
            for p, lst in picks.items():
                for rank, (k, (g, s), sc) in enumerate(lst[:K]):
                    wr.writerow([split_of(p), p, g, s, k[1], rank, round(sc, 6)])
                    n += 1
        totals[K] = n
    n_part = {K: sum(min(K, v) for v in stats.values()) for K in a.budgets}
    with open(f"{out_dir}/manifest.json", "w") as fh:
        json.dump({"descriptors": a.desc, "axes": AXES, "log_axes": sorted(LOG_AXES),
                   "scale_lo": lo.tolist(), "scale_span": span.tolist(), "args": vars(a),
                   "units_gated_out": n_gated, "parts_sampled": len(by_part),
                   "unique_fields_selected": totals,
                   "parts_saturated": {K: sum(v <= K for v in stats.values()) for K in a.budgets},
                   "test_parts": [p for p in by_part if split_of(p) == "test"]}, fh, indent=1)
    print(json.dumps({"parts": len(by_part), "gated": n_gated, "selected": totals,
                      "saturated_parts": {K: sum(v <= K for v in stats.values()) for K in a.budgets}}, indent=1))


if __name__ == "__main__":
    main()
