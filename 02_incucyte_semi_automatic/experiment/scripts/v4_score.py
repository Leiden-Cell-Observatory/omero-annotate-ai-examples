"""Score every v4 run's patch predictions, and the uncorrected proposals, against the corrected masks.

Per val/test patch and per source: matched nuclei (one-to-one Hungarian matching, IoU >= 0.5),
labelled and predicted counts; also matched at IoU 0.3 and by centroid (scores() in v4_frames.py). Sources: results/v4/runs/<run>/pred_full (full frame, cropped),
pred_patch (160 px patch alone), and 'proposals' (v4/incucyte_nuclei_v4_proposals, the automatic
Cellpose-SAM iRFP masks before correction). Smoke runs are skipped.

Writes results/v4/scores_per_patch.csv. Usage (cellpose env): python scripts/v4_score.py
"""
import csv
import json
import sys
from pathlib import Path

import tifffile

sys.path.insert(0, str(Path(__file__).parent))
from v4_check import DATA, PROPOSALS  # noqa: E402
from v4_models import RESULTS, patches  # noqa: E402
from v4_frames import scores  # noqa: E402

KEYS = ("annotation_id", "split", "well", "field", "timepoint", "cellline", "treatment")


def sources():
    yield {"run": "proposals", "arm": "proposals", "hand_weight": "", "seed": "", "mode": "proposal"}, PROPOSALS
    for d in sorted((RESULTS / "runs").iterdir()):
        if d.name.startswith("smoke") or not (d / "predicted.txt").exists():
            continue
        s = json.loads((d / "settings.json").read_text())
        for mode in ("full", "patch"):
            yield {"run": s["run"], "arm": s["arm"], "hand_weight": s["hand_weight"], "seed": s["seed"], "mode": mode}, d / f"pred_{mode}"


def main():
    rows = []
    held_out = [r for r in patches() if r["split"] != "train"]
    for src, folder in sources():
        for r in held_out:
            gt = tifffile.imread(DATA / f"{r['split']}_label/{r['annotation_id']}.tif")
            pred = tifffile.imread(folder / f"{r['annotation_id']}.tif")
            rows.append(dict(src, **{k: r[k] for k in KEYS}, **scores(gt, pred)))
    with open(RESULTS / "scores_per_patch.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "rows ->", RESULTS / "scores_per_patch.csv")


if __name__ == "__main__":
    main()
