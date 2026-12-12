"""Stage E of pose sampling: explicit quality filter on the deduplicated units.

Input : data/05_dataset/<dedupe>/units.csv (06b_dedupe.py) + data/03_grasps/<run>
Output: data/05_dataset/<out>/units.csv (kept, with tilt/pole_cov added), dropped.csv (reason),
        rejects_pool.csv, manifest.json

Gates (a unit is dropped on the first one it fails; thresholds are CLI args, recorded in the manifest):
  not_roi_connected : roi_connected is False
  low_ferro_roi     : ferro_fraction_roi < --min-ferro-roi   (mostly empty ROI)
  high_tilt         : tilt_deg > --max-tilt                  (face not seated)
  low_pole_cov      : min over the two poles of pole_coverage < --min-pole-cov

Rejects (kind == 'reject', codes coverage / collision) are NOT selected. They are listed in
rejects_pool.csv, restricted to fields whose digest is not already an accepted unit, so a later
stage can draw a capped hard-negative share by code. Collision rejects have valid fields (only the
robot cannot reach them); coverage rejects are physically valid but weakly coupled.
"""
import argparse
import csv
import glob
import json
import os
from collections import Counter, defaultdict

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="run0")
    ap.add_argument("--dedupe", default="dedupe_v1")
    ap.add_argument("--out", default="quality_v1")
    ap.add_argument("--min-ferro-roi", type=float, default=0.2)
    ap.add_argument("--max-tilt", type=float, default=5.0)
    ap.add_argument("--min-pole-cov", type=float, default=0.1)
    a = ap.parse_args()
    out_dir = f"data/05_dataset/{a.out}"
    if os.path.exists(out_dir):
        raise SystemExit(f"{out_dir} exists; use a new --out name")
    os.makedirs(out_dir)

    with open(f"data/05_dataset/{a.dedupe}/units.csv") as fh:
        rows = list(csv.DictReader(fh))
    by_part = defaultdict(list)
    for r in rows:
        by_part[r["part"]].append(r)

    kept, dropped, reasons = [], [], Counter()
    rejects, accepted_digests = [], {r["digest"] for r in rows}
    for part, rs in by_part.items():
        g = {x["id"]: x for x in json.load(open(glob.glob(f"data/03_grasps/{a.run}/{part}/*/grasps.json")[0]))["grasps"]}
        for r in rs:
            x = g[int(r["grasp_id"])]
            tilt, cov = float(x["tilt_deg"]), float(min(x["pole_coverage"]))
            if r["roi_connected"] != "True":
                why = "not_roi_connected"
            elif float(r["ferro_fraction_roi"]) < a.min_ferro_roi:
                why = "low_ferro_roi"
            elif tilt > a.max_tilt:
                why = "high_tilt"
            elif cov < a.min_pole_cov:
                why = "low_pole_cov"
            else:
                why = None
            r = {**r, "tilt_deg": tilt, "pole_cov_min": cov}
            if why:
                reasons[why] += 1
                dropped.append({**r, "reason": why})
            else:
                kept.append(r)

    # Reject pool: one row per unique digest not already accepted.
    seen = set()
    for f in sorted(glob.glob(f"data/03_grasps/{a.run}/*/*/fields.npz")):
        part = f.split("/")[-3]
        d = np.load(f)
        kind, code, uidx, ff, roi = d["kind"], d["code"], d["unique_index"], d["ferro_fraction_roi"], d["roi_connected"]
        digest = d["digest"]
        for i in np.where(kind == "reject")[0]:
            dg = str(digest[int(uidx[i])])
            if dg in accepted_digests or (part, dg) in seen:
                continue
            seen.add((part, dg))
            rejects.append({"part": part, "digest": dg, "unique_index": int(uidx[i]), "code": str(code[i]),
                            "roi_connected": bool(roi[i]), "ferro_fraction_roi": float(ff[i])})

    def dump(name, recs):
        with open(f"{out_dir}/{name}", "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(recs[0]) if recs else [])
            wr.writeheader()
            wr.writerows(recs)

    dump("units.csv", kept)
    dump("dropped.csv", dropped)
    dump("rejects_pool.csv", rejects)
    kept_parts = Counter(r["part"] for r in kept)
    man = {
        "args": vars(a), "n_in": len(rows), "n_kept": len(kept), "dropped_by_reason": dict(reasons),
        "n_parts_in": len(by_part), "n_parts_kept": len(kept_parts),
        "parts_lost": sorted(set(by_part) - set(kept_parts)),
        "rejects_pool": dict(Counter(r["code"] for r in rejects)),
        "reject_policy": "excluded from selection; pool listed for capped hard-negative draw later",
    }
    json.dump(man, open(f"{out_dir}/manifest.json", "w"), indent=1)
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
