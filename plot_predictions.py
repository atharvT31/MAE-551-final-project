"""Plot prediction vs FEM Bn for a split (default val). Output is git-ignored.

uv run python unet/plot_predictions.py --run unet_v1 [--split 1] [--n 6]
"""
import argparse, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, torch
from train_unet import ROOT, UNet, load, evaluate, B_CLIP

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--dataset", default="v1")
ap.add_argument("--split", type=int, default=1)
ap.add_argument("--n", type=int, default=6)
a = ap.parse_args()
run = ROOT / "unet/runs" / a.run
cfg = json.loads((run / "config.json").read_text())
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = UNet(base=cfg["base"], depth=cfg.get("depth", 4)).to(dev)
model.load_state_dict(torch.load(run / "best.pt"))
X, B, pid = load(a.dataset, a.split)
_, P = evaluate(model, X, B, dev, k=cfg.get("pool", 1), fill=json.loads((ROOT / "data/05_dataset" / a.dataset / "manifest.json").read_text())["g_cap_mm"] / 5.0)
ref = B.clamp(-B_CLIP, B_CLIP)
mae = (P - ref).abs().mean((1, 2))
order = np.argsort(mae.numpy())
pick = np.unique(np.linspace(0, len(order) - 1, min(a.n, len(order))).round().astype(int))
out = ROOT / "unet/reports" / a.run
out.mkdir(parents=True, exist_ok=True)
fig, ax = plt.subplots(len(pick), 4, figsize=(11, 3.2 * len(pick)), squeeze=False)
for r, k in enumerate(order[pick]):
    e = P[k] - ref[k]
    for c, (im, t, kw) in enumerate([
            (X[k, 4], "iron mask", dict(cmap="gray")),
            (ref[k], "FEM Bn [T]", dict(cmap="RdBu_r", vmin=-B_CLIP, vmax=B_CLIP)),
            (P[k], "pred Bn [T]", dict(cmap="RdBu_r", vmin=-B_CLIP, vmax=B_CLIP)),
            (e, "error [T]", dict(cmap="RdBu_r", vmin=-1, vmax=1))]):
        h = ax[r, c].imshow(im.numpy(), origin="lower", **kw)
        ax[r, c].set_title(f"{pid[k]} {t}" if c == 0 else t, fontsize=8)
        ax[r, c].axis("off")
        if c:
            fig.colorbar(h, ax=ax[r, c], fraction=0.046)
fig.tight_layout()
fig.savefig(out / f"pred_split{a.split}.png", dpi=110)
hist = json.loads((run / "history.json").read_text())
f2, a2 = plt.subplots(figsize=(5, 3.5))
a2.semilogy([h["train_loss"] for h in hist], label="train loss")
a2.semilogy([h["val_mae_iron_median"] for h in hist], label="val MAE (iron, T)")
a2.legend(); a2.set_xlabel("epoch"); f2.tight_layout()
f2.savefig(out / "history.png", dpi=110)
print(out)
