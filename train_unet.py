"""Train a small U-Net: (g1,t1,g12,t2,iron mask) -> Bn on the pole face.

uv run python unet/train_unet.py --run unet_v1 [--test]
Test split is only evaluated with --test (do this once, at the end).
"""
import argparse, json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
G_SCALE, T_SCALE = 5.0, 20.0   # fixed physical scales (mm); never per-grasp
B_CLIP = 3.0                   # T; training labels clipped (see manifest n_B_absmax_gt_3T)
CELL_M = 0.5e-3
MU0 = 4e-7 * np.pi


def fold_of_parts(parts, folds, seed=0):
    """Balanced grouped k-fold: whole parts are assigned to the fold with the fewest examples so far."""
    names, counts = np.unique(parts, return_counts=True)
    order = np.random.default_rng(seed).permutation(len(names))
    load_, fold = np.zeros(folds), {}
    for i in order[np.argsort(-counts[order], kind="stable")]:
        f = int(load_.argmin())
        fold[names[i]] = f
        load_[f] += counts[i]
    return fold


def select(d, split, folds=0, fold=0):
    """Mask of converged examples in `split`. With folds > 0 the dataset's train+val examples (not the frozen
    test split) are re-split by part: split 1 = fold `fold`, split 0 = the other folds."""
    if not folds or split == 2:
        return (d["split"] == split) & d["converged"]
    use = (d["split"] != 2) & d["converged"]
    of = fold_of_parts(d["part_id"][use], folds)
    f = np.array([of.get(p, -1) for p in d["part_id"]])
    return use & ((f == fold) if split == 1 else (f != fold))


def load(dataset, split, folds=0, fold=0):
    d = np.load(ROOT / "data/05_dataset" / dataset / "dataset.npz")
    m = select(d, split, folds, fold)
    X = d["X"][m].copy()
    X[:, [0, 2]] /= G_SCALE
    X[:, [1, 3]] /= T_SCALE
    B = d["B_normal"][m]
    return torch.from_numpy(X), torch.from_numpy(B), d["part_id"][m]


def load_force(dataset, split, folds=0, fold=0):
    d = np.load(ROOT / "data/05_dataset" / dataset / "dataset.npz")
    m = select(d, split, folds, fold)
    return torch.from_numpy(np.abs(d["force_N"][m][:, 2]))


def pool_inputs(X, k, fill):
    """Coarsen (N,5,H,W) inputs by k: gaps/thicknesses averaged over iron cells only, mask = iron fraction."""
    if k == 1:
        return X
    m1, m2 = X[:, 4:5], (X[:, 3:4] > 0).float()
    ap = lambda t: F.avg_pool2d(t, k)

    def wavg(v, m, f):
        s = ap(m)
        return torch.where(s > 0, ap(v * m) / s.clamp(min=1e-6), torch.full_like(s, f))
    return torch.cat([wavg(X[:, 0:1], m1, fill), wavg(X[:, 1:2], m1, 0.0), wavg(X[:, 2:3], m2, fill),
                      wavg(X[:, 3:4], m2, 0.0), ap(m1)], 1)


def upsample(P, k):
    return P if k == 1 else F.interpolate(P[:, None], scale_factor=k, mode="bilinear", align_corners=False)[:, 0]


def block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU(),
        nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU())


class UNet(nn.Module):
    def __init__(self, cin=5, base=16, depth=4, drop=0.1):
        super().__init__()
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.enc = nn.ModuleList([block(cin, ch[0])] + [block(ch[i], ch[i + 1]) for i in range(depth)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2) for i in range(depth)])
        self.dec = nn.ModuleList([block(2 * ch[i], ch[i]) for i in range(depth)])
        self.drop = nn.Dropout2d(drop)
        self.out = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, e in enumerate(self.enc):
            x = e(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = self.drop(skips.pop())
        for i in reversed(range(len(self.dec))):
            x = self.dec[i](torch.cat([self.up[i](x), skips[i]], 1))
        return self.out(x)[:, 0]


def pole_flux(B):  # assumption: poles are the two halves along y (iy)
    h = B.shape[1] // 2
    return torch.stack([B[:, :h].sum((1, 2)), B[:, h:].sum((1, 2))], 1) * CELL_M ** 2


def force_proxy(B):  # N per pole from Bn^2/(2 mu0), summed per pole
    h = B.shape[1] // 2
    f = B ** 2 / (2 * MU0) * CELL_M ** 2
    return torch.stack([f[:, :h].sum((1, 2)), f[:, h:].sum((1, 2))], 1)


def loss_fn(p, y, mask, force_w=0.0):
    w = 1 + 4 * mask  # emphasise iron-covered pixels
    huber = (F.smooth_l1_loss(p, y, reduction="none", beta=0.1) * w).mean()
    flux = F.l1_loss(pole_flux(p), pole_flux(y)) / CELL_M ** 2 / p[0].numel() * 10
    loss = huber + flux
    if force_w:
        fp, fy = force_proxy(p * B_CLIP).sum(1), force_proxy(y * B_CLIP).sum(1)
        rel = (fp - fy) / fy
        loss = loss + force_w * (rel.abs() + rel.clamp(min=0)).mean()  # extra weight on overprediction
    return loss


def q(a):
    a = np.asarray(a)
    return {"median": float(np.median(a)), "p95": float(np.percentile(a, 95)), "max": float(a.max())}


@torch.no_grad()
def evaluate(model, X, B, dev, F=None, ch=(0, 1, 2, 3, 4), k=1, fill=1.0):
    model.eval()
    P = torch.cat([upsample(model(pool_inputs(X[i:i + 16].to(dev), k, fill)[:, list(ch)]), k).cpu()
                   for i in range(0, len(X), 16)]) * B_CLIP
    out = {}
    for name, ref in (("vs_clipped", B.clamp(-B_CLIP, B_CLIP)), ("vs_raw", B)):
        mask = X[:, 4] > 0
        out[name] = {
            "field_mae_T_iron": q([(P[i] - ref[i]).abs()[mask[i]].mean().item() for i in range(len(P))]),
            "pole_flux_abs_err_Wb": q((pole_flux(P) - pole_flux(ref)).abs().flatten()),
            "force_proxy_rel_err": q(((force_proxy(P).sum(1) - force_proxy(ref).sum(1)) / force_proxy(ref).sum(1)).abs()),
            "force_overprediction_rel_p95": float(np.percentile(((force_proxy(P).sum(1) - force_proxy(ref).sum(1)) / force_proxy(ref).sum(1)).clamp(min=0), 95)),
        }
    if F is not None:
        rel = (force_proxy(P).sum(1) - F) / F
        out["force_proxy_vs_FEM_Fz"] = {"rel_err": q(rel.abs()), "overprediction_rel_p95": float(np.percentile(rel.clamp(min=0), 95))}
    return out, P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="v1")
    ap.add_argument("--run", required=True)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--pool", type=int, default=1, help="coarsen the grid by this factor (cell = 0.5 mm x pool); metrics are always at full resolution")
    ap.add_argument("--patience", type=int, default=60)
    ap.add_argument("--force_w", type=float, default=0.0)
    ap.add_argument("--channels", default="0,1,2,3,4", help="input channel indices, e.g. 0,1 for g1,t1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=int, default=0, help="k-fold CV by part over train+val (test split excluded)")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--test", action="store_true", help="evaluate frozen test split with best checkpoint")
    a = ap.parse_args()
    run = ROOT / "unet/runs" / a.run
    torch.manual_seed(a.seed)
    ch = [int(c) for c in a.channels.split(",")]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fill = json.loads((ROOT / "data/05_dataset" / a.dataset / "manifest.json").read_text())["g_cap_mm"] / G_SCALE

    if a.test:
        model = UNet(cin=len(ch), base=a.base, depth=a.depth).to(dev)
        model.load_state_dict(torch.load(run / "best.pt"))
        X, B, _ = load(a.dataset, 2)
        res, _ = evaluate(model, X, B, dev, load_force(a.dataset, 2), ch, a.pool, fill)
        (run / "test_metrics.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
        return

    run.mkdir(parents=True, exist_ok=False)  # never overwrite a run
    (run / "config.json").write_text(json.dumps(vars(a)))
    Xtr, Btr, _ = load(a.dataset, 0, a.folds, a.fold)
    Xva, Bva, _ = load(a.dataset, 1, a.folds, a.fold)
    Ytr = Btr.clamp(-B_CLIP, B_CLIP) / B_CLIP
    if a.pool > 1:
        Xtr = torch.cat([pool_inputs(Xtr[i:i + 256], a.pool, fill) for i in range(0, len(Xtr), 256)])
        Ytr = F.avg_pool2d(Ytr[:, None], a.pool)[:, 0]
    model = UNet(cin=len(ch), base=a.base, depth=a.depth).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    best, bad, hist = 1e9, 0, []
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        tl = 0
        for i in range(0, len(perm), a.bs):
            idx = perm[i:i + a.bs]
            x, y = Xtr[idx].to(dev), Ytr[idx].to(dev)
            l = loss_fn(model(x[:, ch]), y, x[:, 4], a.force_w)
            opt.zero_grad(); l.backward(); opt.step()
            tl += l.item() * len(idx)
        sched.step()
        m, _ = evaluate(model, Xva, Bva, dev, ch=ch, k=a.pool, fill=fill)
        v = m["vs_clipped"]["field_mae_T_iron"]["median"]
        hist.append({"epoch": ep, "train_loss": tl / len(Xtr), "val_mae_iron_median": v})
        if v < best:
            best, bad = v, 0
            torch.save(model.state_dict(), run / "best.pt")
        else:
            bad += 1
        if ep % 10 == 0:
            print(f"ep {ep} train {tl/len(Xtr):.4f} val_mae {v:.4f} best {best:.4f}", flush=True)
        if bad >= a.patience:
            break
    (run / "history.json").write_text(json.dumps(hist))
    model.load_state_dict(torch.load(run / "best.pt"))
    res, _ = evaluate(model, Xva, Bva, dev, load_force(a.dataset, 1, a.folds, a.fold), ch, a.pool, fill)
    (run / "val_metrics.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
