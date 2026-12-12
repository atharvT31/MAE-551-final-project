"""Per-grasp g1/t1 geometry descriptors for stratified pose sampling.

Reads data/03_grasps/<run>/*/*/fields.npz (accepted grasps only, kind == 'grasp') and writes
data/05_dataset/<out>/descriptors.csv. Only the g1 (gap) and t1 (thickness) channels are used,
restricted to the pole-face footprint (+ optional padding). NaN in raw = no iron.
"""
import argparse
import csv
import glob
import json
import os

import numpy as np
from scipy.ndimage import gaussian_filter

COLS = [
    "part", "grasp_id", "sym_op", "unique_index",
    "coverage", "contact_frac", "gap_lt05_frac", "gap_lt2_frac",
    "g_mean", "g_std", "g_p5", "g_p50", "g_p95", "g_integral_mm3",
    "tilt_deg", "grad_mean", "grad_p95",
    "H_med", "H_absp95", "K_med", "K_absp95",
    "t_mean", "t_std", "t_p5", "t_p50", "thin_frac",
]


def footprint(meta, pad_mm):
    ny, nx = meta["spec"]["shape"]
    cell = meta["spec"]["cell_mm"]
    hx = meta["shoe"]["pole_face_x_mm"] / 2 + pad_mm
    hy = meta["shoe"]["pole_face_y_mm"] / 2 + pad_mm
    x = (np.arange(nx) + 0.5 - nx / 2) * cell
    y = (np.arange(ny) + 0.5 - ny / 2) * cell
    return (np.abs(y)[:, None] <= hy) & (np.abs(x)[None, :] <= hx), x, y, cell


def pct(v, q):
    return float(np.percentile(v, q)) if v.size else np.nan


def describe(g, t, fp, x, y, cell, g_cap, sigma, thin_mm):
    iron = fp & np.isfinite(g)
    n_fp = int(fp.sum())
    out = dict.fromkeys(COLS[4:], np.nan)
    out["coverage"] = iron.sum() / n_fp
    if iron.sum() < 10:
        return out
    gv, tv = g[iron], t[iron]
    out.update(
        contact_frac=float((gv < 0.1).mean()), gap_lt05_frac=float((gv < 0.5).mean()),
        gap_lt2_frac=float((gv < 2.0).mean()),
        g_mean=gv.mean(), g_std=gv.std(), g_p5=pct(gv, 5), g_p50=pct(gv, 50), g_p95=pct(gv, 95),
        # no-material pixels count as g_cap, so the integral is the excluded volume under the footprint
        g_integral_mm3=float(np.where(iron, g, g_cap)[fp].sum() * cell**2),
        t_mean=tv.mean(), t_std=tv.std(), t_p5=pct(tv, 5), t_p50=pct(tv, 50),
        thin_frac=float((tv < thin_mm).mean()),
    )
    X, Y = np.meshgrid(x, y)
    A = np.c_[X[iron], Y[iron], np.ones(gv.size)]
    a, b, _ = np.linalg.lstsq(A, gv, rcond=None)[0]
    out["tilt_deg"] = float(np.degrees(np.arctan(np.hypot(a, b))))

    # normalized convolution so no-material pixels do not leak into the smoothed field
    w = gaussian_filter(iron.astype(float), sigma)
    gs = gaussian_filter(np.where(iron, g, 0.0), sigma) / np.maximum(w, 1e-6)
    gy, gx = np.gradient(gs, cell)
    gyy, gyx = np.gradient(gy, cell)
    gxy, gxx = np.gradient(gx, cell)
    inner = iron & (gaussian_filter(iron.astype(float), 1.0, mode="nearest") > 0.99)
    if inner.sum() >= 10:
        p = gx**2 + gy**2
        K = (gxx * gyy - gxy**2) / (1 + p) ** 2
        H = ((1 + gx**2) * gyy - 2 * gx * gy * gxy + (1 + gy**2) * gxx) / (2 * (1 + p) ** 1.5)
        gm = np.sqrt(p)[inner]
        out.update(
            grad_mean=gm.mean(), grad_p95=pct(gm, 95),
            H_med=float(np.median(H[inner])), H_absp95=pct(np.abs(H[inner]), 95),
            K_med=float(np.median(K[inner])), K_absp95=pct(np.abs(K[inner]), 95),
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="run0")
    ap.add_argument("--out", default="descriptors_v1")
    ap.add_argument("--pad-mm", type=float, default=0.0, help="padding around the pole face")
    ap.add_argument("--sigma", type=float, default=1.5, help="curvature smoothing, in cells")
    ap.add_argument("--thin-mm", type=float, default=1.0)
    a = ap.parse_args()

    out_dir = f"data/05_dataset/{a.out}"
    out_csv = f"{out_dir}/descriptors.csv"
    if os.path.exists(out_csv):
        raise SystemExit(f"{out_csv} exists; use a new --out name")
    os.makedirs(out_dir)

    files = sorted(glob.glob(f"data/03_grasps/{a.run}/*/*/fields.npz"))
    n = 0
    with open(out_csv, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(COLS)
        for f in files:
            d = np.load(f)
            idx = np.where(d["kind"] == "grasp")[0]
            if idx.size == 0:
                continue
            meta = json.loads(str(d["meta"]))
            fp, x, y, cell = footprint(meta, a.pad_mm)
            part = f.split("/")[-3]
            # NpzFile re-reads the array on every access, so load each one once.
            # raw is stored per unique field; symmetric variants share it via unique_index, and the
            # descriptors are flip-invariant (magnitudes only), so one computation serves them all.
            raw, gid, sym, uidx = d["raw"], d["grasp_id"][idx], d["sym_op"][idx], d["unique_index"][idx]
            cache = {}
            for j in range(idx.size):
                u = int(uidx[j])
                if u not in cache:
                    r = raw[u, :2].astype(np.float32)
                    cache[u] = describe(r[0], r[1], fp, x, y, cell, meta["spec"]["g_cap_mm"], a.sigma, a.thin_mm)
                m = cache[u]
                wr.writerow([part, gid[j], sym[j], uidx[j]] + [m[c] for c in COLS[4:]])
                n += 1
    with open(f"{out_dir}/manifest.json", "w") as fh:
        json.dump({"run": a.run, "n_grasps": n, "args": vars(a), "channels": ["g1", "t1"]}, fh, indent=1)
    print(f"{n} grasps -> {out_csv}")


if __name__ == "__main__":
    main()
