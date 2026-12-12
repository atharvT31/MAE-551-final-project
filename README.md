# sampling_unet

Two independent tools, kept in separate folders:

- `sampling/`: choose which candidate grasp poses to label, per part, using fixed-scale geometry descriptors.
- `unet/`: a U-Net that maps geometry channels to the signed normal flux density `Bn(x, y)` on a pole face.

No data, labels or model weights are included. Run everything from the repository root; paths are relative to it.

```
uv sync
```

## sampling/

Input layout (not included): `data/03_grasps/<run>/<part>/<package>/{fields.npz, grasps.json}`, where `fields.npz` holds the
per-grasp gap/thickness fields (`g1`, `t1`, ...) and `grasps.json` holds a `geometric_score` per grasp.

| Script | Purpose |
| --- | --- |
| `06_descriptors.py` | Gap, thickness and curvature descriptors per grasp (g1/t1 only) -> `data/05_dataset/<out>/descriptors.csv` |
| `06b_dedupe.py` | Collapse symmetric duplicates to unique fields |
| `06c_quality.py` | Drop poor grasps (tilt, pole coverage) and write the reasons |
| `07_sample_per_part.py` | Nested per-part budgets (K = 50/100/200/...) by weighted farthest-point selection on fixed-scale descriptors |
| `07c_stratified_fps.py` | Variant with a cap, global strata and farthest-point diversity |
| `11_sample_options.py` | Four alternative samplers (score quota, gate + k-means, global strata, score-weighted) |
| `12_compare_options.py` | Compare the samplers at equal K (fill distance, redundancy, cell coverage) |
| `09_sampling_report.py`, `10_descriptor_distributions.py` | Figures and aggregate statistics under `reports/sampling/` |

```
uv run python sampling/06_descriptors.py --run run0 --out descriptors_v1
uv run python sampling/07_sample_per_part.py --run run0 --desc descriptors_v1 --out sample_v1
uv run python sampling/12_compare_options.py
```

Design rules: descriptor scales are fixed (percentiles over all parts), never per part or per grasp; splits are by part hash.

## unet/

Input (not included): `data/05_dataset/<name>/dataset.npz` with `X (N,5,H,W)` channels `[g1, t1, g12, t2, mask]`,
`B_normal (N,H,W)` [T], `force_N (N,3)`, `part_id`, `split` (0 train / 1 val / 2 test), `converged`, `B_absmax`, plus `manifest.json`.

```
uv run python unet/train_unet.py --dataset <name> --run unet_v1 [--test]
uv run python unet/make_report.py --run unet_v1 --dataset <name>
uv run python unet/plot_predictions.py --run unet_v1
```

Model: U-Net (depth 4, base width 16, GroupNorm, GELU). Loss: Huber with iron pixels weighted 5x plus a pole-flux term.
Distances use fixed physical scales (gap / 5 mm, thickness / 20 mm). Splits are by part, with an optional grouped k-fold
(`--folds 5 --fold k`). The test split is evaluated only with `--test`. Metrics (field MAE, pole flux, force proxy
`sum Bn^2 / (2 mu0) dA`) are reported as median, p95 and worst case.
