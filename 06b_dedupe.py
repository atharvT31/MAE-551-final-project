"""Stage A of pose sampling: one grasp per unique field, before any selection.

Input : data/03_grasps/<run>/<part>/*/fields.npz  (kind == 'grasp' rows only)
Output: data/05_dataset/<out>/units.csv + manifest.json

A unit is one unique digest. Symmetric variants (sym_op) and any other grasp with the same digest
collapse to one representative: the best geometric_score (ties: lowest grasp_id). Also reports
whether the digest matches unique_index, and digests shared across parts (kept per part, flagged;
split by part would otherwise leak identical fields between train and test).
"""
import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np

COLS = ["part", "digest", "unique_index", "grasp_id", "sym_op", "geometric_score", "n_variants",
        "roi_connected", "ferro_fraction_roi", "shared_across_parts"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="run0")
    ap.add_argument("--out", default="dedupe_v1")
    a = ap.parse_args()
    out_dir = f"data/05_dataset/{a.out}"
    if os.path.exists(out_dir):
        raise SystemExit(f"{out_dir} exists; use a new --out name")
    os.makedirs(out_dir)

    units, digest_parts = [], defaultdict(set)
    n_grasps = n_idx_mismatch = 0
    for f in sorted(glob.glob(f"data/03_grasps/{a.run}/*/*/fields.npz")):
        part = f.split("/")[-3]
        d = np.load(f)
        # digest and raw are stored per unique field; the other arrays per grasp/reject row.
        kind, digest, gid = d["kind"], d["digest"], d["grasp_id"]
        sym, uidx, roi, ff = d["sym_op"], d["unique_index"], d["roi_connected"], d["ferro_fraction_roi"]
        gj = json.load(open(f.replace("fields.npz", "grasps.json")))["grasps"]
        score = {g["id"]: g["geometric_score"] for g in gj}
        groups = defaultdict(list)
        for i in np.where(kind == "grasp")[0]:
            groups[str(digest[int(uidx[i])])].append(i)
            n_grasps += 1
        for dg, rows in groups.items():
            if len({int(uidx[i]) for i in rows}) > 1:
                n_idx_mismatch += 1
            best = min(rows, key=lambda i: (-score[int(gid[i])], int(gid[i])))
            digest_parts[dg].add(part)
            units.append([part, dg, int(uidx[best]), int(gid[best]), int(sym[best]),
                          score[int(gid[best])], len(rows), bool(roi[best]), float(ff[best]), 0])
    for u in units:
        u[-1] = int(len(digest_parts[u[1]]) > 1)

    with open(f"{out_dir}/units.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(COLS)
        wr.writerows(units)

    per_part = defaultdict(int)
    for u in units:
        per_part[u[0]] += 1
    counts = np.array(list(per_part.values()))
    man = {
        "run": a.run, "n_grasps": n_grasps, "n_units": len(units), "n_parts": len(per_part),
        "removed": n_grasps - len(units),
        "digests_spanning_uniques": n_idx_mismatch,
        "units_shared_across_parts": int(sum(u[-1] for u in units)),
        "units_per_part": {"min": int(counts.min()), "median": float(np.median(counts)),
                           "p95": float(np.percentile(counts, 95)), "max": int(counts.max())},
        "representative_rule": "max geometric_score, tie lowest grasp_id",
    }
    json.dump(man, open(f"{out_dir}/manifest.json", "w"), indent=1)
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
