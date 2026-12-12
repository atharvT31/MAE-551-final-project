"""Compare pose-sampling options at the same budget K (default 50).

Metrics are computed per part over all gated units of the part (same fixed-scale descriptor
space as the samplers) and averaged over parts with more than K units:
  fill distance  mean distance from every unit to its nearest pick (lower = better representation)
  redundancy     mean nearest-neighbour distance among picks (higher = fewer near-duplicates)
  span retained  p5-p95 span of picks / of all units, for gap, thickness, curvature, tilt
  cell coverage  share of occupied 4-D descriptor cells (6 quantile bins each, pooled) that are hit
  score          mean geometric_score percentile of picks (0.5 = no preference)
  outliers       share of picks with g_mean < -0.1 mm or t_mean > 20 mm
Writes reports/sampling/options_v1/{compare.json, fig_compare.png}. Aggregate statistics only.
"""
import argparse
import csv
import importlib.util
import json
import os
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

spec = importlib.util.spec_from_file_location("opts11", os.path.join(os.path.dirname(os.path.abspath(__file__)), "11_sample_options.py"))
m11 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m11)

SAMPLES = {
    "1 score-quota": "sample_opt1_v1",
    "2 gate+kmeans": "sample_opt2_v1",
    "3 global strata": "sample_opt3_v1",
    "4 score-weighted": "sample_opt4_v1",
    "farthest-point (v1)": "sample_perpart_v1",
}
AXES = ["g_mean", "t_mean", "H_absp95", "tilt_deg"]


def span(v):
    return np.percentile(v, 95) - np.percentile(v, 5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--out", default="reports/sampling/options_v1")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    args = SimpleNamespace(desc="descriptors_v2", run="run0", min_coverage=0.1, option=1,
                           max_tilt=45.0, outlier_gate=False)
    data, _, _, _ = m11.load_units(args)
    raw = {}
    with open("data/05_dataset/descriptors_v2/descriptors.csv") as fh:
        for r in csv.DictReader(fh):
            if r["part"] in data:
                raw[(r["part"], int(r["grasp_id"]))] = {c: float(r[c]) if r[c] else np.nan for c in AXES}
    idx = {p: {int(d["rep"][i][0]): i for i in range(len(d["keys"]))} for p, d in data.items()}
    desc = {p: {c: np.array([raw[(p, d["rep"][i][0])][c] for i in range(len(d["keys"]))]) for c in AXES}
            for p, d in data.items()}
    pool = {c: np.concatenate([desc[p][c] for p in data]) for c in AXES}
    edges = {c: np.quantile(pool[c][np.isfinite(pool[c])], np.linspace(0, 1, 7)[1:-1]) for c in AXES}

    def cell(p, ii):
        return {tuple(int(np.searchsorted(edges[c], desc[p][c][i])) for c in AXES) for i in ii}

    res = {}
    for name, folder in SAMPLES.items():
        f = f"data/05_dataset/{folder}/selection_K{a.k}.csv"
        if not os.path.exists(f):
            continue
        sel = {}
        for r in csv.DictReader(open(f)):
            p = r["part"]
            if p in idx and int(r["grasp_id"]) in idx[p]:
                sel.setdefault(p, []).append(idx[p][int(r["grasp_id"])])
        fill, red, sc, outl, cells_hit, cells_all = [], [], [], [], 0, 0
        sp = {c: [] for c in AXES}
        for p, ii in sel.items():
            d = data[p]
            n = len(d["keys"])
            if n <= a.k:
                continue
            Z, ii = d["Z"], np.array(ii)
            dist = np.linalg.norm(Z[:, None] - Z[ii][None], axis=2)
            fill.append(dist.min(axis=1).mean())
            pp = np.linalg.norm(Z[ii][:, None] - Z[ii][None], axis=2)
            np.fill_diagonal(pp, np.inf)
            red.append(pp.min(axis=1).mean())
            sc.append(d["pct"][ii].mean())
            outl.append(np.mean((desc[p]["g_mean"][ii] < -0.1) | (desc[p]["t_mean"][ii] > 20)))
            for c in AXES:
                full = span(desc[p][c])
                if full > 1e-9:
                    sp[c].append(span(desc[p][c][ii]) / full)
            cells_hit += len(cell(p, ii))
            cells_all += len(cell(p, range(n)))
        res[name] = {"parts_compared": len(fill), "fields": int(sum(len(v) for v in sel.values())),
                     "fill_distance": float(np.mean(fill)), "redundancy_nn": float(np.mean(red)),
                     "score_pct_mean": float(np.mean(sc)), "outlier_share": float(np.mean(outl)),
                     "cell_coverage": cells_hit / cells_all,
                     "span_retained": {c: float(np.mean(v)) for c, v in sp.items()}}
        print(name, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[name].items()
                                if k != "span_retained"}))
    json.dump({"K": a.k, "metrics": res}, open(f"{a.out}/compare.json", "w"), indent=1)

    names = list(res)
    panels = [("fill_distance", "fill distance (lower better)"), ("redundancy_nn", "pick-to-pick NN distance (higher better)"),
              ("cell_coverage", "4-D cell coverage (higher better)"), ("score_pct_mean", "mean score percentile of picks"),
              ("outlier_share", "outlier share of picks (lower better)")]
    fig, axs = plt.subplots(1, 6, figsize=(21, 4.2))
    for ax_, (k, lab) in zip(axs, panels):
        ax_.bar(range(len(names)), [res[n][k] for n in names], color=[f"C{i}" for i in range(len(names))])
        ax_.set_xticks(range(len(names)))
        ax_.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
        ax_.set_title(lab, fontsize=9)
    w = 0.16
    for i, n in enumerate(names):
        axs[5].bar(np.arange(len(AXES)) + i * w, [res[n]["span_retained"][c] for c in AXES], w, color=f"C{i}", label=n)
    axs[5].axhline(1, color="k", lw=0.8, ls="--")
    axs[5].set_xticks(np.arange(len(AXES)) + 2 * w)
    axs[5].set_xticklabels(AXES, fontsize=8)
    axs[5].set_title("p5-p95 span retained", fontsize=9)
    axs[5].legend(fontsize=6)
    fig.suptitle(f"Sampling options at K={a.k} per part (parts with more than {a.k} unique fields)")
    fig.tight_layout()
    fig.savefig(f"{a.out}/fig_compare.png", dpi=120)


if __name__ == "__main__":
    main()
