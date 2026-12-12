"""Build figures and a LaTeX/PDF report for a trained run (validation split only).

uv run python unet/make_report.py --run unet_v1 --dataset v1
Output (git-ignored): unet/reports/<run>/{report.tex,report.pdf,fig_*.png}
"""
import argparse, json, subprocess
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, torch
from train_unet import ROOT, UNet, load, load_force, evaluate, force_proxy, pole_flux, B_CLIP, select

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--dataset", required=True)
ap.add_argument("--n", type=int, default=6)
a = ap.parse_args()
run = ROOT / "unet/runs" / a.run
out = ROOT / "unet/reports" / a.run
out.mkdir(parents=True, exist_ok=True)
cfg = json.loads((run / "config.json").read_text())
man = json.loads((ROOT / "data/05_dataset" / a.dataset / "manifest.json").read_text())
hist = json.loads((run / "history.json").read_text())
met = json.loads((run / "val_metrics.json").read_text())

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = UNet(base=cfg["base"], depth=cfg.get("depth", 4)).to(dev)
model.load_state_dict(torch.load(run / "best.pt"))
nparam = sum(p.numel() for p in model.parameters())
X, B, pid = load(a.dataset, 1)
Fz = load_force(a.dataset, 1)
_, P = evaluate(model, X, B, dev, k=cfg.get("pool", 1), fill=json.loads((ROOT / "data/05_dataset" / a.dataset / "manifest.json").read_text())["g_cap_mm"] / 5.0)
ref = B.clamp(-B_CLIP, B_CLIP)
mask = X[:, 4] > 0
mae = torch.stack([(P[i] - ref[i]).abs()[mask[i]].mean() if mask[i].any() else torch.tensor(0.) for i in range(len(P))])
fp, fr = force_proxy(P).sum(1), force_proxy(ref).sum(1)
dF = (fp - fr).numpy()

# 1. prediction grid: examples spread from best to worst field error, plus the worst
order = np.argsort(mae.numpy())
pick = list(order[np.linspace(0, len(order) - 1, a.n - 1).round().astype(int)])
pick = list(dict.fromkeys(pick + [order[-1]]))
fig, ax = plt.subplots(len(pick), 4, figsize=(10, 2.9 * len(pick)), squeeze=False)
for r, k in enumerate(pick):
    panels = [(X[k, 4], "iron mask", dict(cmap="gray")),
              (ref[k], "FEM $B_n$ [T]", dict(cmap="RdBu_r", vmin=-B_CLIP, vmax=B_CLIP)),
              (P[k], "U-Net $B_n$ [T]", dict(cmap="RdBu_r", vmin=-B_CLIP, vmax=B_CLIP)),
              (P[k] - ref[k], "error [T]", dict(cmap="RdBu_r", vmin=-1, vmax=1))]
    for c, (im, t, kw) in enumerate(panels):
        h = ax[r, c].imshow(im.numpy(), origin="lower", **kw)
        ax[r, c].set_title((f"part {pid[k]}, MAE {mae[k]:.3f} T\n" if c == 0 else "") + t, fontsize=8)
        ax[r, c].axis("off")
        if c:
            fig.colorbar(h, ax=ax[r, c], fraction=0.046)
fig.tight_layout(); fig.savefig(out / "fig_pred.png", dpi=110); plt.close(fig)

# 2. training history
fig, ax = plt.subplots(figsize=(5, 3.3))
ax.semilogy([h["train_loss"] for h in hist], label="train loss")
ax.semilogy([h["val_mae_iron_median"] for h in hist], label="val median MAE on iron [T]")
ax.set_xlabel("epoch"); ax.legend(); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(out / "fig_history.png", dpi=130); plt.close(fig)

# 3. force proxy parity and error distribution (N)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
ax[0].scatter(fr, fp, s=5, alpha=.5)
lim = [0, max(fr.max(), fp.max()).item() * 1.05]
ax[0].plot(lim, lim, "k--", lw=1); ax[0].set(xlim=lim, ylim=lim, xlabel="FEM $B_n$ force proxy [N]",
                                              ylabel="U-Net force proxy [N]")
ax[1].hist(dF, bins=60); ax[1].axvline(0, color="k", lw=1)
ax[1].set(xlabel="U-Net minus FEM proxy [N] (positive = overprediction)", ylabel="count")
for x_ in ax: x_.grid(alpha=.3)
fig.tight_layout(); fig.savefig(out / "fig_force.png", dpi=130); plt.close(fig)

# 4. sensitivity section (architecture, resolution, seed noise) from the other finished runs
variants = [("Baseline, seed 0", a.run), ("Baseline, seed 1", "seed_b16d4_s1"), ("Baseline, seed 2", "seed_b16d4_s2"),
            ("Base 8", "sens_b8"), ("Base 32", "sens_b32"), ("Depth 3", "sens_d3"), ("Depth 2", "sens_d2"),
            ("1 mm cells, depth 4", "res_p2_d4"), ("1 mm cells, depth 3", "res_p2_d3"),
            ("2 mm cells, depth 3", "res_p4_d3"), ("2 mm cells, depth 2", "res_p4_d2")]
srows, labels, maes = [], [], []
for name, rn in variants:
    rp = ROOT / "unet/runs" / rn
    if not (rp / "val_metrics.json").exists():
        continue
    c, m = json.loads((rp / "config.json").read_text()), json.loads((rp / "val_metrics.json").read_text())
    n_par = sum(p.numel() for p in UNet(base=c["base"], depth=c.get("depth", 4)).parameters())
    mv = m["vs_clipped"]
    cell = 0.5 * c.get("pool", 1)
    srows.append(f"{name} & {n_par/1e6:.2f} & {cell:g} & {mv['field_mae_T_iron']['median']:.4f} & "
                 f"{mv['field_mae_T_iron']['p95']:.4f} & {mv['force_proxy_rel_err']['median']*100:.1f} & "
                 f"{mv['force_proxy_rel_err']['p95']*100:.1f} & {mv['force_proxy_rel_err']['max']*100:.0f} & "
                 f"{mv['force_overprediction_rel_p95']*100:.1f} \\\\")
    labels.append(name); maes.append(mv["field_mae_T_iron"]["median"])
seed_m = [mm for (nm, _), mm in zip([(l, 0) for l in labels], maes) if nm.startswith("Baseline")]
sens_tex = ""
if len(labels) > 3:
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh(range(len(labels)), maes, color=["C0"] * len(seed_m) + ["C1"] * (len(maes) - len(seed_m)))
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8); ax.invert_yaxis()
    ax.set_xscale("log"); ax.set_xlabel("validation median field MAE on iron [T] (log)"); ax.grid(alpha=.3, axis="x")
    fig.tight_layout(); fig.savefig(out / "fig_sens.png", dpi=130); plt.close(fig)
    mu, sd = np.mean(seed_m), np.std(seed_m, ddof=1)
    sens_tex = rf"""
\clearpage
\section*{{Sensitivity to architecture, resolution and seed}}
One-at-a-time variants of the baseline (base width 16, depth 4, \SI{{0.5}}{{mm}} cells), same split and settings,
validation metrics at full \SI{{0.5}}{{mm}} resolution. For coarser cells the inputs are pooled (gaps and thicknesses averaged over
iron cells, mask = iron fraction), the target is average pooled, and the prediction is bilinearly upsampled before scoring.
\begin{{center}}\scriptsize
\begin{{tabular}}{{lrrrrrrrr}}\toprule
 & params & cell & \multicolumn{{2}}{{c}}{{field MAE [T]}} & \multicolumn{{3}}{{c}}{{force proxy err. [\%]}} & overpred. \\
Variant & [M] & [mm] & median & p95 & median & p95 & worst & p95 [\%] \\ \midrule
{chr(10).join(srows)}
\bottomrule\end{{tabular}}
\end{{center}}
\begin{{figure}}[h]\centering\includegraphics[width=.75\linewidth]{{fig_sens.png}}
\caption{{Median field MAE per variant (blue: baseline seeds).}}\end{{figure}}
\textbf{{Seed noise.}} Over {len(seed_m)} baseline seeds the median field MAE is {mu:.4f} $\pm$ {sd:.4f}\,T
({sd/mu*100:.1f}\%); worst-case proxy errors vary much more between seeds, so they should be read with caution.
Differences of a few percent are not significant.

\textbf{{Findings.}} Depth is the most sensitive parameter: depth 3 is about four times worse and depth 2 barely learns.
Width has a smaller but real effect (base 8 worse, base 32 better, both beyond the seed noise). Cell size matters strongly:
1\,mm cells are about 1.7 times and 2\,mm cells about 2.7 times worse. At equal physical reach the coarse grids do not
recover, so the loss is from resolution itself. Coarse models underpredict peaks, which lowers overprediction while
raising force error. Single seed per variant except the baseline.
"""

# 5. worst cases
dd = np.load(ROOT / "data/05_dataset" / a.dataset / "dataset.npz")
bmax = dd["B_absmax"][select(dd, 1)]
Fn, e = Fz.numpy(), (fp - fr).numpy()
relFz = ((fp - Fz) / Fz).abs()
cases = [("largest force-proxy error", int(np.abs(e).argmax())), ("largest field MAE", int(mae.argmax())),
         ("largest relative error vs $F_z$", int(relFz.argmax()))]
fig, ax = plt.subplots(3, 5, figsize=(13, 8.5))
for r, (_, i) in enumerate(cases):
    for c, (im, t, kw) in enumerate([
            (X[i, 0] * 5, "$g_1$ [mm]", dict(cmap="viridis")), (X[i, 4], "iron mask", dict(cmap="gray")),
            (ref[i], "FEM $B_n$ [T]", dict(cmap="RdBu_r", vmin=-B_CLIP, vmax=B_CLIP)),
            (P[i], "U-Net $B_n$ [T]", dict(cmap="RdBu_r", vmin=-B_CLIP, vmax=B_CLIP)),
            (P[i] - ref[i], "error [T]", dict(cmap="RdBu_r", vmin=-1.5, vmax=1.5))]):
        h = ax[r, c].imshow(im.numpy(), origin="lower", **kw); fig.colorbar(h, ax=ax[r, c], fraction=0.04)
        ax[r, c].set_title((f"part {pid[i]}\n" if c == 0 else "") + t, fontsize=8)
fig.tight_layout(); fig.savefig(out / "fig_worst.png", dpi=110); plt.close(fig)
case_rows = "\n".join(
    f"{n} & {pid[i]} & {Fn[i]:.0f} & {fr[i]:.0f} & {fp[i]:.0f} & {e[i]:+.0f} & {mae[i]:.3f} & {bmax[i]:.2f} \\\\"
    for n, i in cases)
bins = [(0, 100), (100, 200), (200, 300), (300, 600)]
bin_rows = "\n".join(
    f"{lo}--{hi} & {int(((Fn >= lo) & (Fn < hi)).sum())} & {np.median(np.abs(e[(Fn >= lo) & (Fn < hi)])):.1f} & "
    f"{np.percentile(np.abs(e[(Fn >= lo) & (Fn < hi)]), 95):.1f} \\\\" for lo, hi in bins)
hi_b = bmax > 2.5
worst_tex = rf"""
\clearpage
\section*{{Worst cases (validation)}}
\begin{{center}}\scriptsize
\begin{{tabular}}{{llrrrrrr}}\toprule
Case & part & FEM $|F_z|$ [N] & FEM proxy [N] & U-Net proxy [N] & error [N] & MAE [T] & $\max|B_n|$ [T] \\ \midrule
{case_rows}
\bottomrule\end{{tabular}}
\end{{center}}
\begin{{figure}}[h]\centering\includegraphics[width=\linewidth]{{fig_worst.png}}
\caption{{The three worst validation fields. Columns: $g_1$, iron mask, FEM, U-Net, error.}}\end{{figure}}
The worst parts are not in the training set. Errors concentrate at plate edges and strip ends where FEM has saturated hot
spots, which the U-Net blurs or misplaces. The largest relative error against $F_z$ occurs at a weak force and is small in
newtons, so a relative metric needs a floor. Absolute proxy error grows with force:
\begin{{center}}\small\begin{{tabular}}{{lrrr}}\toprule
FEM $|F_z|$ [N] & fields & median $|$err$|$ [N] & p95 $|$err$|$ [N] \\ \midrule
{bin_rows}
\bottomrule\end{{tabular}}\end{{center}}
Fields with $\max|B_n|>\SI{{2.5}}{{T}}$ ({int(hi_b.sum())} fields) have a median absolute proxy error of
{np.median(np.abs(e[hi_b])):.1f}\,N against {np.median(np.abs(e[~hi_b])):.1f}\,N for the rest.
"""

# 6. k-fold cross-validation
cv_runs = [ROOT / "unet/runs" / f"cv5_f{k}" for k in range(5)]
cv_tex = ""
if all((r_ / "val_metrics.json").exists() for r_ in cv_runs):
    cm = [json.loads((r_ / "val_metrics.json").read_text()) for r_ in cv_runs]
    items = [("Field MAE on iron, median [T]", lambda m: m["vs_clipped"]["field_mae_T_iron"]["median"], "{:.4f}"),
             ("Field MAE on iron, p95 [T]", lambda m: m["vs_clipped"]["field_mae_T_iron"]["p95"], "{:.4f}"),
             ("Pole flux error, median [$\\mu$Wb]", lambda m: m["vs_clipped"]["pole_flux_abs_err_Wb"]["median"] * 1e6, "{:.1f}"),
             ("Proxy error vs FEM proxy, median [\\%]", lambda m: m["vs_clipped"]["force_proxy_rel_err"]["median"] * 100, "{:.1f}"),
             ("Proxy error vs FEM proxy, p95 [\\%]", lambda m: m["vs_clipped"]["force_proxy_rel_err"]["p95"] * 100, "{:.1f}"),
             ("Proxy error vs FEM proxy, worst [\\%]", lambda m: m["vs_clipped"]["force_proxy_rel_err"]["max"] * 100, "{:.0f}"),
             ("Overprediction, p95 [\\%]", lambda m: m["vs_clipped"]["force_overprediction_rel_p95"] * 100, "{:.1f}"),
             ("Proxy error vs full FEM $F_z$, median [\\%]", lambda m: m["force_proxy_vs_FEM_Fz"]["rel_err"]["median"] * 100, "{:.1f}"),
             ("Proxy error vs full FEM $F_z$, p95 [\\%]", lambda m: m["force_proxy_vs_FEM_Fz"]["rel_err"]["p95"] * 100, "{:.1f}")]
    cv_rows = []
    for n, fn, fmt in items:
        v_ = np.array([fn(m) for m in cm])
        cv_rows.append(n + " & " + " & ".join(fmt.format(x) for x in v_) + f" & {fmt.format(v_.mean())} $\\pm$ {fmt.format(v_.std(ddof=1))} \\\\")
    cv_tex = rf"""
\section*{{5-fold cross-validation}}
The baseline was trained five times, with whole parts assigned to folds (balanced, about 4000 train and 1000 validation
examples each) over the train and validation examples. The {man['split_counts']['test']} frozen test examples were excluded.
\begin{{center}}\scriptsize
\begin{{tabular}}{{lrrrrrr}}\toprule
 & fold 0 & fold 1 & fold 2 & fold 3 & fold 4 & mean $\pm$ SD \\ \midrule
{chr(10).join(cv_rows)}
\bottomrule\end{{tabular}}
\end{{center}}
Typical errors (medians, p95) vary by about 7--13\% between folds, so the single split is representative. The variation
between folds ($\pm$7\% in median field MAE) is larger than between seeds on one split ($\pm$2.6\%). Worst-case values vary
much more (worst proxy error 41--98\%), so tail claims need error bars or a larger held-out set.
"""

v, f = met["vs_clipped"], met["force_proxy_vs_FEM_Fz"]
absd = np.abs(dF)
dFz = (fp - Fz).numpy()
rows = [
    ("Field MAE on iron pixels [T]", v["field_mae_T_iron"], "{:.4f}"),
    ("Pole flux abs. error [$\\mu$Wb]", {k: x * 1e6 for k, x in v["pole_flux_abs_err_Wb"].items()}, "{:.1f}"),
    ("Force proxy rel. error vs FEM $B_n$ proxy [\\%]", {k: x * 100 for k, x in v["force_proxy_rel_err"].items()}, "{:.1f}"),
    ("Force proxy rel. error vs full FEM $F_z$ [\\%]", {k: x * 100 for k, x in f["rel_err"].items()}, "{:.1f}"),
    ("Force proxy abs. error vs FEM $B_n$ proxy [N]",
     {"median": np.median(absd), "p95": np.percentile(absd, 95), "max": absd.max()}, "{:.1f}"),
    ("Force proxy abs. error vs full FEM $F_z$ [N]",
     {"median": np.median(np.abs(dFz)), "p95": np.percentile(np.abs(dFz), 95), "max": np.abs(dFz).max()}, "{:.1f}"),
]
table = "\n".join(f"{n} & {fmt.format(d['median'])} & {fmt.format(d['p95'])} & {fmt.format(d['max'])} \\\\"
                  for n, d, fmt in rows)
wi = int(np.abs(dF).argmax())
sc = man["split_counts"]; sp = man["split_parts"]
best_ep = int(np.argmin([h["val_mae_iron_median"] for h in hist]))

tex = rf"""\documentclass[11pt]{{article}}
\usepackage[margin=2.2cm]{{geometry}}
\usepackage{{graphicx,booktabs,siunitx}}
\title{{U-Net surrogate for pole-face flux density $B_n(x,y)$\\ \large Run \texttt{{{a.run.replace('_', chr(92)+'_')}}} (validation results)}}
\date{{}}
\begin{{document}}
\maketitle
\section*{{Data}}
FEM labels: {man['n_examples']} unique fields on {man['n_parts']} parts,
$192\times160$ cells at \SI{{0.5}}{{mm}}. Dataset \texttt{{{a.dataset.replace('_', chr(92)+'_')}}}, split by part:
{sc['train']} train ({sp['train']} parts), {sc['val']} validation ({sp['val']} parts), {sc['test']} frozen test ({sp['test']} parts).
The test split has not been evaluated. {man['n_B_absmax_gt_3T']} labels have $|B_n|>\SI{{3}}{{T}}$; training targets are clipped at
\SI{{3}}{{T}}, and the validation metrics are identical against clipped and raw labels.

\section*{{Model and training}}
U-Net with 5 input channels ($g_1,t_1,g_{{12}},t_2$, iron mask), depth {cfg.get('depth', 4)}, base width {cfg['base']}, \num{{{nparam}}} parameters.
Inputs use fixed physical scales (\SI{{5}}{{mm}} for gaps, \SI{{20}}{{mm}} for thicknesses). Loss: Huber on $B_n/\SI{{3}}{{T}}$ with
iron pixels weighted 5$\times$, plus a pole-flux term. AdamW, learning rate {cfg['lr']}, cosine schedule, batch {cfg['bs']},
{len(hist)} epochs (best checkpoint at epoch {best_ep}), seed {cfg['seed']}.

\begin{{figure}}[h]\centering\includegraphics[width=.5\linewidth]{{fig_history.png}}\caption{{Training history.}}\end{{figure}}

\section*{{Validation metrics ({sc['val']} fields)}}
\begin{{center}}\small
\begin{{tabular}}{{lrrr}}\toprule
Metric & median & p95 & worst \\ \midrule
{table}
\bottomrule\end{{tabular}}
\end{{center}}
The force proxy is $\sum B_n^2/(2\mu_0)\,A$ over both poles and is an approximation of the full FEM force.
Overprediction: p95 of the relative proxy overprediction is {v['force_overprediction_rel_p95']*100:.1f}\%
against the $B_n$ proxy and {f['overprediction_rel_p95']*100:.1f}\% against full FEM $F_z$.
The largest proxy error is {dF[wi]:+.1f}\,N (part {pid[wi]}: U-Net {fp[wi]:.0f}\,N, FEM proxy {fr[wi]:.0f}\,N).

\begin{{figure}}[h]\centering\includegraphics[width=\linewidth]{{fig_force.png}}
\caption{{Force proxy: parity plot and error distribution on the validation set.}}\end{{figure}}

\clearpage
\begin{{figure}}[p]\centering\includegraphics[height=.88\textheight]{{fig_pred.png}}
\caption{{Validation fields ordered from lowest to highest field error, ending with the worst. Columns: iron mask,
FEM, U-Net, error.}}\end{{figure}}
{sens_tex}
{worst_tex}
{cv_tex}
\end{{document}}
"""
(out / "report.tex").write_text(tex)
for _ in range(2):
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "report.tex"], cwd=out, stdout=subprocess.DEVNULL, check=False)
for ext in ("aux", "log"):
    (out / f"report.{ext}").unlink(missing_ok=True)
print(out / "report.pdf")
