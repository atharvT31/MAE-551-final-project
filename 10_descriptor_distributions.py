"""Histograms and probability densities of the per-grasp g1 / t1 / curvature descriptors.

Reads data/05_dataset/<desc>/descriptors.csv; writes reports/sampling/<sample>/fig8_distributions.png
and distributions.json (percentiles). All grasps pooled; aggregate statistics only.
"""
import argparse
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

# column, label, log10 axis (x -> log10(x + eps))
ROWS = [
    ("g_mean", "gap g1, mean over the pole face [mm]", False),
    ("g_p95", "gap g1, p95 over the pole face [mm]", False),
    ("t_mean", "thickness t1, mean [mm]", False),
    ("H_absp95", "mean curvature |H|, p95 [1/mm]", True),
    ("K_absp95", "Gaussian curvature |K|, p95 [1/mm^2]", True),
    ("tilt_deg", "gap-plane tilt [deg]", False),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--desc", default="descriptors_v2")
    ap.add_argument("--sample", default="sample_perpart_v1")
    a = ap.parse_args()
    with open(f"data/05_dataset/{a.desc}/descriptors.csv") as fh:
        rd = csv.reader(fh)
        h = next(rd)
        rows = list(rd)
    rng = np.random.default_rng(0)
    out, stats = f"reports/sampling/{a.sample}", {}
    fig, axs = plt.subplots(len(ROWS), 2, figsize=(12, 3.1 * len(ROWS)))
    for (c, lab, lg), (ax_h, ax_p) in zip(ROWS, axs):
        v = np.array([float(r[h.index(c)]) if r[h.index(c)] else np.nan for r in rows])
        v = v[np.isfinite(v)]
        stats[c] = {"n": int(v.size), "mean": float(v.mean()),
                    **{f"p{q}": float(np.percentile(v, q)) for q in (1, 5, 25, 50, 75, 95, 99)}}
        x = np.log10(v + 1e-6) if lg else v
        lo, hi = np.percentile(x, [0.5, 99.5])
        xl = ("log10 " if lg else "") + lab
        ax_h.hist(x, bins=np.linspace(lo, hi, 80), color="C0")
        ax_h.set_ylabel("grasps"); ax_h.set_xlabel(xl); ax_h.set_title("histogram")
        grid = np.linspace(lo, hi, 400)
        kde = gaussian_kde(rng.choice(x, 40000, replace=False))
        ax_p.plot(grid, kde(grid), color="C3")
        ax_p.fill_between(grid, kde(grid), alpha=0.2, color="C3")
        for q, ls in ((5, ":"), (50, "-"), (95, ":")):
            ax_p.axvline(np.percentile(x, q), color="k", ls=ls, lw=0.9)
        ax_p.set_ylabel("probability density"); ax_p.set_xlabel(xl)
        ax_p.set_title("PDF (Gaussian KDE); lines: p5, median, p95")
    fig.suptitle(f"Descriptor distributions over all {len(rows):,} grasps", y=1.0)
    fig.tight_layout()
    fig.savefig(f"{out}/fig8_distributions.png", dpi=120)
    json.dump(stats, open(f"{out}/distributions.json", "w"), indent=1)
    print(json.dumps({k: {q: round(x, 5) for q, x in v.items() if q in ("p5", "p50", "p95", "p99")} for k, v in stats.items()}, indent=1))


if __name__ == "__main__":
    main()
