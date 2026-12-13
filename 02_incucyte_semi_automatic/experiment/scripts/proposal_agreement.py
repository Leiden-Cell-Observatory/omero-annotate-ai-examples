"""Agreement of the automatic proposals with the hand-corrected annotations, per treatment.

Proposals: Cellpose-SAM (cpsam) on the iRFP channel, as shown to the annotator in omero-annotate-ai
(../../proposals, written by the notebook). Reference: the hand-corrected masks of
the annotated dataset (annotation_output), labels under 50 px dropped as in v4_score_flavo_frames.py.
Test subset only: the 48 patches (time points 2, 8 and 24) and the 12 whole flavopiridol frames (time
points 4, 16 and 20). Matching: one-to-one Hungarian at IoU 0.5; F1 from counts pooled per group.

Writes results/proposal_agreement.csv (per image) and prints the groups.
Needs numpy, scipy and tifffile.
"""
import csv
from pathlib import Path

import numpy as np
import tifffile
from scipy.optimize import linear_sum_assignment

SET = Path.home() / "omero_annotate_ai/omero.services.universiteitleiden.nl/149332_incucyte_nuclei_v4"
PROP = Path(__file__).resolve().parents[2] / "proposals"
OUT = Path(__file__).resolve().parents[1] / "results/proposal_agreement.csv"
MIN_AREA = 50


def counts(gt, pred, t=0.5):
    g, p = gt.ravel().astype(np.int64), pred.ravel().astype(np.int64)
    gi, ginv = np.unique(g, return_inverse=True)
    pi, pinv = np.unique(p, return_inverse=True)
    inter = np.zeros((len(gi), len(pi)), np.int64)
    np.add.at(inter, (ginv, pinv), 1)
    iou = inter / np.maximum(inter.sum(1, keepdims=True) + inter.sum(0, keepdims=True) - inter, 1)
    iou = iou[gi > 0][:, pi > 0]
    n_true, n_pred = iou.shape
    if not n_true or not n_pred:
        return 0, n_true, n_pred
    r, c = linear_sum_assignment(-np.where(iou >= t, iou, 0))
    return int((iou[r, c] >= t).sum()), n_true, n_pred


rows = []
for r in csv.DictReader(open(SET / "tracking_table.csv")):
    if r["category"] != "test":
        continue
    aid = r["annotation_id"]
    mask = SET / "annotation_output" / f"{aid}_mask.tif"
    prop = PROP / f"{aid}.tif"
    if not (mask.exists() and prop.exists()):
        print("skipped (no mask or proposal):", aid)
        continue
    gt = tifffile.imread(mask)
    ids, area = np.unique(gt[gt > 0], return_counts=True)
    gt[np.isin(gt, ids[area < MIN_AREA])] = 0
    tp, nt, npred = counts(gt, tifffile.imread(prop))
    treat = r["treatment"] if "treatment" in r and r["treatment"] else None
    if treat is None:
        import json
        treat = json.loads(r["well_metadata"])["treatment"]
    rows.append(dict(annotation_id=aid, kind="patch" if r["is_patch"] == "True" else "frame",
                     treatment=treat, timepoint=int(r["timepoint"]), tp=tp, n_true=nt, n_pred=npred))

OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)


def group(sel):
    tp, nt, npred = (sum(r[k] for r in sel) for k in ("tp", "n_true", "n_pred"))
    return len(sel), nt, npred, round(2 * tp / (nt + npred), 3) if nt + npred else float("nan")


for kind, treat in (("patch", "DMSO"), ("patch", "bosutinib"), ("patch", "flavopiridol")):
    print(kind, treat, "images, nuclei, objects, F1:", group([r for r in rows if r["kind"] == kind and r["treatment"] == treat]))
for t in (4, 16, 20):
    print("frame flavopiridol t", t, group([r for r in rows if r["kind"] == "frame" and r["timepoint"] == t]))
