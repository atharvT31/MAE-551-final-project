"""Per-part pose sampling: cap (B) + global strata (C) + g1/t1 farthest-point diversity (D).

Input : data/05_dataset/<quality>/units.csv (06c_quality.py), <desc>/descriptors.csv (06_descriptors.py),
        data/03_grasps/<run>/*/fields.npz
Output: data/05_dataset/<out>/order.csv, selection_K<k>.csv, manifest.json

C. Strata: g_mean x t_mean x log10(H_absp95) (curvature), each cut into --bins quantile bins with
   FIXED global edges computed once over all candidate units (never per part, never per grasp).
D. Diversity: embedding = g1 and t1 average-pooled by --pool, g clipped to [0, g_cap] / g_cap,
   t1 clipped to [0, t_scale] / t_scale (no material -> t = 0, g = g_cap). Fixed physical scales.
B. Cap: per part, greedy order, K = first K. Orders are nested (50 within 100 within ...).

Per-part order: at each step take the stratum with the fewest picks so far (ties: the stratum
whose best candidate is farthest from the picks), then within it the candidate with the largest
min-distance to everything already picked in the part. Equal quota per populated stratum keeps rare
cases (large gap, high curvature) represented; farthest-point keeps picks distinct.
"""
import argparse
import csv
import glob
import hashlib
import json
import os
from collections import defaultdict

import numpy as np


def split_of(part, val_pct=10, test_pct=10):
    h = int(hashlib.sha1(part.encode()).hexdigest(), 16) % 100
    return "test" if h < test_pct else "val" if h < test_pct + val_pct else "train"


def embed(raw, g_cap, t_scale, pool):
    g = np.nan_to_num(raw[:, 0].astype(np.float32), nan=g_cap)
    t = np.nan_to_num(raw[:, 1].astype(np.float32), nan=0.0)
    g = np.clip(g, 0.0, g_cap) / g_cap
    t = np.clip(t, 0.0, t_scale) / t_scale
    n, h, w = g.shape
    h, w = h // pool * pool, w // pool * pool

    def down(x):
        return x[:, :h, :w].reshape(n, h // pool, pool, w // pool, pool).mean(axis=(2, 4)).reshape(n, -1)

    return np.concatenate([down(g), down(t)], axis=1)


def waterfill(sizes, budget):
    quota = {c: 0 for c in sizes}
    open_cells = set(sizes)
    left = budget
    while open_cells and left > 0:
        share = max(left // len(open_cells), 1)
        for c in sorted(open_cells):
            take = min(share, sizes[c] - quota[c], left)
            quota[c] += take
            left -= take
            if quota[c] >= sizes[c]:
                open_cells.discard(c)
            if left == 0:
                break
    return quota


def order_part(Z, cell, limit):
    n = len(Z)
    limit = min(n, limit)
    cell = np.asarray(cell)
    cells = np.unique(cell)
    count = {c: 0 for c in cells}
    chosen = np.zeros(n, bool)
    dmin = np.full(n, np.inf, np.float32)
    order = []
    while len(order) < limit:
        best_c, best_key = None, None
        for c in cells:
            m = (cell == c) & ~chosen
            if not m.any():
                continue
            far = float(dmin[m].max()) if order else 0.0
            key = (count[c], -far)
            if best_key is None or key < best_key:
                best_c, best_key = c, key
        m = np.where((cell == best_c) & ~chosen)[0]
        i = int(m[np.argmax(dmin[m])]) if order else int(m[0])
        order.append(i)
        chosen[i] = True
        count[best_c] += 1
        dmin = np.minimum(dmin, np.linalg.norm(Z - Z[i], axis=1))
    return order


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality", default="quality_v1")
    ap.add_argument("--desc", default="descriptors_v2")
    ap.add_argument("--run", default="run0")
    ap.add_argument("--out", required=True, help="new name under data/05_dataset/")
    ap.add_argument("--budgets", type=int, nargs="+", default=[50, 100, 200, 500])
    ap.add_argument("--total", type=int, help="global budget: water-fill quotas over parts (small parts "
                    "taken whole), writes selection_N<total>.csv; replaces --budgets")
    ap.add_argument("--bins", type=int, default=3)
    ap.add_argument("--pool", type=int, default=4)
    ap.add_argument("--t-scale", type=float, default=2.0, help="mm, fixed")
    a = ap.parse_args()
    out_dir = f"data/05_dataset/{a.out}"
    if os.path.exists(out_dir):
        raise SystemExit(f"{out_dir} exists; use a new --out name")

    with open(f"data/05_dataset/{a.desc}/descriptors.csv") as fh:
        desc = {(r["part"], int(r["grasp_id"])): r for r in csv.DictReader(fh)}
    with open(f"data/05_dataset/{a.quality}/units.csv") as fh:
        units = list(csv.DictReader(fh))
    for u in units:
        d = desc[(u["part"], int(u["grasp_id"]))]
        u["axes"] = [float(d["g_mean"]), float(d["t_mean"]), float(np.log10(float(d["H_absp95"]) + 1e-4))]
    A = np.array([u["axes"] for u in units])
    edges = [np.nanquantile(A[:, j], np.linspace(0, 1, a.bins + 1)[1:-1]) for j in range(3)]
    for u, row in zip(units, A):
        b = [int(np.searchsorted(edges[j], row[j])) if np.isfinite(row[j]) else 0 for j in range(3)]
        u["cell"] = (b[0] * a.bins + b[1]) * a.bins + b[2]

    by_part = defaultdict(list)
    for u in units:
        by_part[u["part"]].append(u)

    quota = None
    if a.total:
        quota = waterfill({p: len(v) for p, v in by_part.items()}, a.total)
        a.budgets = []
        kmax = max(quota.values())
    else:
        kmax = max(a.budgets)
    picks, sizes = {}, {}
    for p in sorted(by_part):
        us = sorted(by_part[p], key=lambda u: int(u["unique_index"]))
        d = np.load(glob.glob(f"data/03_grasps/{a.run}/{p}/*/fields.npz")[0])
        g_cap = json.loads(str(d["meta"]))["spec"]["g_cap_mm"]
        raw = d["raw"]
        Z = embed(raw[[int(u["unique_index"]) for u in us], :2], g_cap, a.t_scale, a.pool)
        order = order_part(Z, [u["cell"] for u in us], kmax) if len(us) > 1 else [0]
        picks[p] = [us[i] for i in order[:kmax]]
        sizes[p] = len(us)

    os.makedirs(out_dir)
    hdr = ["split", "part", "grasp_id", "sym_op", "unique_index", "digest", "rank", "cell", "geometric_score"]

    def row(p, r, u):
        return [split_of(p), p, u["grasp_id"], u["sym_op"], u["unique_index"], u["digest"], r, u["cell"],
                u["geometric_score"]]

    with open(f"{out_dir}/order.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(hdr)
        for p, lst in picks.items():
            wr.writerows(row(p, r, u) for r, u in enumerate(lst))
    totals = {}
    if quota:
        with open(f"{out_dir}/selection_N{a.total}.csv", "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(hdr)
            for p, lst in picks.items():
                wr.writerows(row(p, r, u) for r, u in enumerate(lst[:quota[p]]))
        totals["total"] = sum(quota.values())
    for K in a.budgets:
        with open(f"{out_dir}/selection_K{K}.csv", "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(hdr)
            for p, lst in picks.items():
                wr.writerows(row(p, r, u) for r, u in enumerate(lst[:K]))
        totals[K] = sum(min(K, v) for v in sizes.values())
    man = {"args": vars(a), "strata_axes": ["g_mean", "t_mean", "log10_H_absp95"],
           "strata_edges": [e.tolist() for e in edges], "n_candidates": len(units), "parts": len(by_part),
           "unique_fields_selected": totals,
           "parts_saturated": {K: sum(v <= K for v in sizes.values()) for K in a.budgets},
           "per_part_quota": quota,
           "embedding": "g1,t1 pooled; g/g_cap clipped, t/t_scale clipped, fixed scales",
           "test_parts": [p for p in by_part if split_of(p) == "test"]}
    json.dump(man, open(f"{out_dir}/manifest.json", "w"), indent=1)
    print(json.dumps({k: man[k] for k in ("n_candidates", "parts", "unique_fields_selected", "parts_saturated")}, indent=1))


if __name__ == "__main__":
    main()
