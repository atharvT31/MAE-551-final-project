"""Stage 09: sampling report (plots + numbers) for a per-part sample from 07_sample_per_part.py.

Writes reports/sampling/<sample>/fig_*.png and stats.json. Aggregate statistics only: no part
list, no geometry renders. report.md is written by hand around these figures.
"""
import argparse
import csv
import glob
import json
import os
from collections import Counter, defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

D = "data/05_dataset"
AX = [("g_mean", "mean gap g1 [mm]", False), ("t_mean", "mean thickness t1 [mm]", False),
      ("H_absp95", "|mean curvature| p95 [1/mm]", True), ("tilt_deg", "gap-plane tilt [deg]", False)]


def load_desc(path):
    cols, rows = None, []
    with open(path) as fh:
        rd = csv.reader(fh)
        cols = next(rd)
        rows = list(rd)
    part = np.array([r[0] for r in rows])
    gid = np.array([int(r[1]) for r in rows])
    num = {c: np.array([float(r[i]) if r[i] not in ("", "nan") else np.nan for r in rows])
           for i, c in enumerate(cols) if i >= 4}
    return part, gid, num


def run_summary(root):
    """grasps per part and reasons for empty parts, from health.json files."""
    n, why = {}, Counter()
    for f in glob.glob(f"{root}/*/*/health.json"):
        h = json.load(open(f))
        p = h["part_id"]
        n[p] = h["grasps"]["n"]
        if not n[p]:
            codes = [r["code"] for r in h["prefilter"].get("reasons", [])]
            why[codes[0] if codes else "no candidates found"] += 1
    return n, why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="sample_perpart_v1")
    ap.add_argument("--desc", default="descriptors_v2")
    ap.add_argument("--run", default="run0")
    ap.add_argument("--old-run", default="")
    ap.add_argument("--k", type=int, default=50)
    a = ap.parse_args()
    out = f"reports/sampling/{a.sample}"
    os.makedirs(out, exist_ok=True)
    stats = {}

    part, gid, num = load_desc(f"{D}/{a.desc}/descriptors.csv")
    sel = {k: list(csv.DictReader(open(f"{D}/{a.sample}/selection_K{k}.csv"))) for k in (50, 100, 200, 500)}
    key = {(p, g): i for i, (p, g) in enumerate(zip(part, gid))}
    idx = {k: np.array([key[(r["part"], int(r["grasp_id"]))] for r in rows]) for k, rows in sel.items()}
    sc = {k: np.array([float(r["geometric_score"]) for r in rows]) for k, rows in sel.items()}
    K = a.k

    # 1. grasps per part, before and after the mass-gate change
    new_n, new_why = run_summary(f"data/03_grasps/{a.run}")
    old_n, old_why = run_summary(a.old_run) if os.path.isdir(a.old_run) else ({}, Counter())
    stats["run"] = {"grasps_new": sum(new_n.values()), "parts_empty_new": dict(new_why),
                    "grasps_old": sum(old_n.values()), "parts_empty_old": dict(old_why)}
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    bins = np.logspace(0, np.log10(max(new_n.values()) + 1), 30)
    if old_n:
        ax[0].hist([v for v in old_n.values() if v], bins=bins, alpha=0.5, label=f"before ({sum(old_n.values()):,})")
    ax[0].hist([v for v in new_n.values() if v], bins=bins, alpha=0.5, label=f"after ({sum(new_n.values()):,})")
    ax[0].axvline(K, color="k", ls="--", lw=1, label=f"K={K}")
    ax[0].set_xscale("log"); ax[0].set_xlabel("grasps per part"); ax[0].set_ylabel("parts")
    ax[0].set_title("Grasps per part, before/after dropping the mass gate"); ax[0].legend()
    labs = sorted(set(old_why) | set(new_why))
    w = 0.4; x = np.arange(len(labs))
    ax[1].bar(x - w / 2, [old_why.get(l, 0) for l in labs], w, label="before")
    ax[1].bar(x + w / 2, [new_why.get(l, 0) for l in labs], w, label="after")
    ax[1].set_xticks(x); ax[1].set_xticklabels(labs, rotation=20, ha="right")
    ax[1].set_ylabel("parts with no grasp"); ax[1].set_title("Why a part has no grasp"); ax[1].legend()
    fig.tight_layout(); fig.savefig(f"{out}/fig1_grasps_per_part.png", dpi=130); plt.close(fig)

    # 2. descriptor distributions, all vs K selected
    fig, axs = plt.subplots(1, 4, figsize=(16, 3.6))
    for ax_, (c, lab, lg) in zip(axs, AX):
        v = num[c]; s = num[c][idx[K]]
        v, s = v[np.isfinite(v)], s[np.isfinite(s)]
        if lg:
            v, s = np.log10(v + 1e-4), np.log10(s + 1e-4); lab = "log10 " + lab
        lo, hi = np.percentile(v, [0.5, 99.5])
        b = np.linspace(lo, hi, 50)
        ax_.hist(v, b, density=True, alpha=0.5, label="all grasps")
        ax_.hist(s, b, density=True, alpha=0.5, label=f"K={K} sample")
        ax_.set_xlabel(lab)
    axs[0].legend(); axs[0].set_ylabel("density")
    fig.suptitle("Descriptor distributions: all grasps vs the sample (pooled over parts)")
    fig.tight_layout(); fig.savefig(f"{out}/fig2_descriptor_hist.png", dpi=130); plt.close(fig)

    # 3. gap vs thickness and gap vs curvature, pooled
    rng = np.random.default_rng(0)
    bg = rng.choice(len(part), 40000, replace=False)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax_, (cx, cy, lg) in zip(axs, [("g_mean", "t_mean", False), ("g_mean", "H_absp95", True)]):
        yb = num[cy][bg]; ys = num[cy][idx[K]]
        if lg: yb, ys = np.log10(yb + 1e-4), np.log10(ys + 1e-4)
        ax_.scatter(num[cx][bg], yb, s=2, alpha=0.2, label="all (40k random)")
        ax_.scatter(num[cx][idx[K]], ys, s=2, alpha=0.3, c="C3", label=f"K={K} sample")
        ax_.set_xlabel(cx + " [mm]"); ax_.set_ylabel(("log10 " if lg else "") + cy)
    axs[0].legend(markerscale=5)
    fig.suptitle("Where the sample sits in descriptor space"); fig.tight_layout()
    fig.savefig(f"{out}/fig3_scatter.png", dpi=130); plt.close(fig)

    # 4. span retained per part: sampler vs random (parts with more than K units)
    by_part = defaultdict(list)
    for i, p in enumerate(part):
        by_part[p].append(i)
    sel_by = defaultdict(list)
    for i in idx[K]:
        sel_by[part[i]].append(i)
    res = {c: [] for c, _, _ in AX}; rnd = {c: [] for c, _, _ in AX}
    spanf = lambda v: (np.nanpercentile(v, 95) - np.nanpercentile(v, 5)) if np.isfinite(v).any() else 0.0
    for p, ii in by_part.items():
        if len(ii) <= K or p not in sel_by:
            continue
        ii = np.array(ii); si = np.array(sel_by[p]); ri = rng.choice(ii, len(si), replace=False)
        for c, _, _ in AX:
            f = spanf(num[c][ii])
            if f > 1e-9:
                res[c].append(spanf(num[c][si]) / f); rnd[c].append(spanf(num[c][ri]) / f)
    stats["span_retained"] = {c: {"sampler": float(np.mean(res[c])), "random": float(np.mean(rnd[c]))} for c in res}
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(AX)); w = 0.38
    ax.bar(x - w / 2, [np.mean(rnd[c]) for c, _, _ in AX], w, label="random K")
    ax.bar(x + w / 2, [np.mean(res[c]) for c, _, _ in AX], w, label="this sampler")
    ax.axhline(1, color="k", lw=0.8, ls="--")
    ax.set_xticks(x); ax.set_xticklabels([c for c, _, _ in AX]); ax.set_ylabel("p5-p95 span of sample / span of all grasps of the part")
    ax.set_title(f"Spread within a part, K={K} (parts with more than {K} unique fields)"); ax.legend()
    fig.tight_layout(); fig.savefig(f"{out}/fig4_span_retained.png", dpi=130); plt.close(fig)

    # 5. budgets: fields selected and saturated parts
    man = json.load(open(f"{D}/{a.sample}/manifest.json"))
    ks = sorted(int(k) for k in man["unique_fields_selected"])
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    axs[0].bar([str(k) for k in ks], [man["unique_fields_selected"][str(k)] for k in ks])
    for i, k in enumerate(ks):
        axs[0].text(i, man["unique_fields_selected"][str(k)], f'{man["unique_fields_selected"][str(k)]:,}', ha="center", va="bottom")
    axs[0].set_xlabel("K per part"); axs[0].set_ylabel("unique fields to label (FEM runs)")
    axs[0].set_title("Selected fields by budget (about 1 h FEM each)")
    axs[1].bar([str(k) for k in ks], [man["parts_saturated"][str(k)] for k in ks], color="C1")
    axs[1].set_xlabel("K per part"); axs[1].set_ylabel("parts with at most K fields (take all)")
    axs[1].set_title(f"Parts out of {man['parts_sampled']} that run out of fields")
    fig.tight_layout(); fig.savefig(f"{out}/fig5_budgets.png", dpi=130); plt.close(fig)

    # 6. geometric score: all vs sample, and selected per part
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    axs[0].hist(sc[K], 50, alpha=0.7, label=f"K={K} sample")
    axs[0].set_xlabel("geometric_score"); axs[0].set_ylabel("selected fields"); axs[0].legend()
    axs[0].set_title("Score of selected grasps")
    cnt = Counter(r["part"] for r in sel[K])
    axs[1].hist(list(cnt.values()), bins=np.arange(0, K + 3, 2))
    axs[1].set_xlabel("selected fields per part"); axs[1].set_ylabel("parts")
    axs[1].set_title(f"Fields per part at K={K}")
    fig.tight_layout(); fig.savefig(f"{out}/fig6_score_and_counts.png", dpi=130); plt.close(fig)

    # 7. one dense part: gap vs curvature, all grasps and the selected K
    big = max(by_part, key=lambda p: len(by_part[p]))
    ii = np.array(by_part[big]); si = np.array(sel_by[big])
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax_, (cx, cy) in zip(axs, [("g_mean", "t_mean"), ("g_mean", "H_absp95")]):
        yy = lambda v: np.log10(v + 1e-4) if cy == "H_absp95" else v
        ax_.scatter(num[cx][ii], yy(num[cy][ii]), s=4, alpha=0.3, label=f"all ({len(ii):,} grasps)")
        ax_.scatter(num[cx][si], yy(num[cy][si]), s=14, c="C3", label=f"selected ({len(si)})")
        ax_.set_xlabel(cx); ax_.set_ylabel(("log10 " if cy == "H_absp95" else "") + cy)
    axs[0].legend(); fig.suptitle("Part with the most grasps: selection spreads over the part's own cloud")
    fig.tight_layout(); fig.savefig(f"{out}/fig7_dense_part.png", dpi=130); plt.close(fig)

    stats.update({"sample": a.sample, "K": K, "n_grasps_total": int(len(part)),
                  "parts_with_descriptors": len(by_part), "selected": man["unique_fields_selected"],
                  "saturated": man["parts_saturated"], "gated_out": man["units_gated_out"],
                  "sel_split_counts": dict(Counter(r["split"] for r in sel[K])),
                  "selected_per_part_K": {"min": min(cnt.values()), "median": float(np.median(list(cnt.values()))),
                                          "max": max(cnt.values())},
                  "descriptor_all": {c: [float(np.nanpercentile(num[c], q)) for q in (5, 50, 95)] for c, _, _ in AX},
                  "descriptor_sel": {c: [float(np.nanpercentile(num[c][idx[K]], q)) for q in (5, 50, 95)] for c, _, _ in AX}})
    json.dump(stats, open(f"{out}/stats.json", "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
