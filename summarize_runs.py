"""Re-evaluate runs on the val split (never test) and print a comparison table."""
import json, sys, torch
from train_unet import ROOT, UNet, load, load_force, evaluate
dev = "cuda"
X, B, _ = load("v1", 1); F = load_force("v1", 1)
print(f"{'run':14}{'MAE_med':>9}{'MAE_p95':>9}{'Fproxy_med':>11}{'Fproxy_p95':>11}{'FEMF_med':>9}{'FEMF_p95':>9}{'FEMF_max':>9}")
for name in sys.argv[1:]:
    cfg = json.loads((ROOT / "unet/runs" / name / "config.json").read_text())
    m = UNet(base=cfg["base"]).to(dev)
    m.load_state_dict(torch.load(ROOT / "unet/runs" / name / "best.pt"))
    r, _ = evaluate(m, X, B, dev, F)
    a, f, g = r["vs_clipped"]["field_mae_T_iron"], r["vs_clipped"]["force_proxy_rel_err"], r["force_proxy_vs_FEM_Fz"]["rel_err"]
    print(f"{name:14}{a['median']:9.4f}{a['p95']:9.4f}{f['median']:11.3f}{f['p95']:11.3f}{g['median']:9.3f}{g['p95']:9.3f}{g['max']:9.3f}")
