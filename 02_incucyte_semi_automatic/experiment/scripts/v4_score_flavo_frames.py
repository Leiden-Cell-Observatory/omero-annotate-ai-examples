"""Score the v4 models on whole flavopiridol test frames corrected by hand (added to the set on 2026-12-11).

The test patches held only 9 flavopiridol nuclei. The four flavopiridol test fields were therefore added
as whole planes at timepoints 4, 16 and 20 (omero-annotate-ai add_units, whole_plane=True, same subset),
proposals made with Cellpose-SAM on iRFP and corrected by hand. Rule for a nucleus: intact, round or oval,
visible in iRFP or clearly outlined in phase contrast; fragments, debris and blebs left out; model
predictions not shown while correcting. Only frames recorded as reviewed are scored, so the script can be
rerun as more timepoints are finished.

No new training or prediction: the whole-frame predictions of test_frames/predictions (final checkpoint,
cellprob 0, flow 0.4) are scored as they are. Reference: the reviewed masks of the set's folder, each
checked against the mask checksum in the annotation table; labels under 50 px
(leftovers of erased labels) are dropped from it. Matching: one-to-one Hungarian at IoU 0.5 and
centroid hits (matching.py). For comparison, the same frames scored against the automatic iRFP masks
(test_frames/results/scores_per_frame.csv) are put next to it.

Writes results/v4/flavo_frames/scores.csv (per frame and run) and summary.csv (per arm and timepoint).
Usage (examples pixi env, for the package checksum): python scripts/v4_score_flavo_frames.py
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).parent))
from matching import PROJECT, match  # noqa: E402

ROOT = PROJECT.parent
SET = Path.home() / "omero_annotate_ai/omero.services.universiteitleiden.nl/149332_incucyte_nuclei_v4"
EXAMPLES = Path.home() / "Documents/GitHub/BIOMERO-repos/omero-annotate-ai-examples/03_incucyte_semi_automatic"
FRAMES = ROOT / "test_frames" / "predictions"
AUTO_SCORES = ROOT / "test_frames" / "results" / "scores_per_frame.csv"
OUT = PROJECT / "results" / "v4" / "flavo_frames"
RNG = np.random.default_rng(0)
MIN_AREA = 50   # px; nuclei here are about 90-400 px, smaller labels are leftovers of erasing


# copied from final_20261210_0807/scripts/matching.py (newer than project/scripts/matching.py)
def centroid_tp(gt, pred):
    """Labelled nuclei hit by at least one predicted centroid (one-to-one: each labelled nucleus once)."""
    ids = np.unique(pred)
    ids = ids[ids > 0]
    if len(ids) == 0:
        return 0
    lab = pred.ravel()
    ys, xs = np.divmod(np.arange(lab.size), pred.shape[1])
    keep = lab > 0
    n = np.bincount(lab[keep], minlength=ids.max() + 1)[ids]
    cy = np.rint(np.bincount(lab[keep], ys[keep], minlength=ids.max() + 1)[ids] / n).astype(int)
    cx = np.rint(np.bincount(lab[keep], xs[keep], minlength=ids.max() + 1)[ids] / n).astype(int)
    hit = gt[cy, cx]
    return len(np.unique(hit[hit > 0]))


def pixel_digest(path):
    sys.path.insert(0, str(Path.home() / "Documents/GitHub/BIOMERO-repos/omero_annotate_ai/src"))
    from omero_annotate_ai.bundle import file_digest
    return file_digest(path)


def frames():
    reviewed = set((EXAMPLES / "reviewed.txt").read_text().split())
    plate_file = {r["image_id"]: r["plate_file"] for r in csv.DictReader(open(AUTO_SCORES))}
    out = []
    for r in csv.DictReader(open(SET / "tracking_table.csv")):
        if r["category"] != "test" or r["is_patch"] != "False" or r["annotation_id"] not in reviewed:
            continue
        meta = json.loads(r["well_metadata"])
        out.append(dict(annotation_id=r["annotation_id"], well=r["well"], field=r["field"],
                        timepoint=int(r["timepoint"]), cellline=meta["cellline"], treatment=meta["treatment"],
                        image_id=r["image_id"], plate_file=plate_file[r["image_id"]], mask_digest=r["mask_digest"]))
    assert out and all(f["treatment"] == "flavopiridol" for f in out)
    return out


def runs():
    for d in sorted((ROOT / "runs").iterdir()):
        if not d.name.startswith("smoke") and (d / "predicted.txt").exists():
            yield json.loads((d / "settings.json").read_text())


def score(gt, pred):
    tp, n_true, n_pred, _ = match(gt, pred, 0.5)
    return dict(tp=tp, tp_centroid=centroid_tp(gt, pred), n_true=n_true, n_pred=n_pred)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fs = frames()
    keys = ("annotation_id", "well", "field", "timepoint", "cellline", "image_id", "plate_file")
    gts = {}
    for f in fs:
        path = SET / "annotation_output" / f"{f['annotation_id']}_mask.tif"
        assert pixel_digest(path) == f["mask_digest"], f"mask differs from the table: {path}"
        gt = tifffile.imread(path)
        ids, area = np.unique(gt[gt > 0], return_counts=True)
        gt[np.isin(gt, ids[area < MIN_AREA])] = 0   # leftovers of erased labels, not nuclei
        gts[f["annotation_id"]] = gt
        print(f["annotation_id"], "nuclei:", int((area >= MIN_AREA).sum()), "dropped:", int((area < MIN_AREA).sum()))
    rows = []
    for f in fs:
        prop = tifffile.imread(EXAMPLES / "proposals" / f"{f['annotation_id']}.tif")
        rows.append(dict(run="proposals", arm="proposals", seed="", **{k: f[k] for k in keys},
                         **score(gts[f["annotation_id"]], prop)))
    for s in runs():
        for f in fs:
            pred = tifffile.imread(FRAMES / s["run"] / f"{f['plate_file']}_t{f['timepoint']:02d}.tif")
            rows.append(dict(run=s["run"], arm=s["arm"], seed=s["seed"], **{k: f[k] for k in keys},
                             **score(gts[f["annotation_id"]], pred)))
    with open(OUT / "scores.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    auto = defaultdict(lambda: [0, 0, 0])   # (run, timepoint) -> tp, n_true, n_pred against automatic masks
    want = {(f["plate_file"], f["timepoint"]) for f in fs}
    for r in csv.DictReader(open(AUTO_SCORES)):
        if (r["plate_file"], int(r["timepoint"])) in want:
            a = auto[(r["run"], int(r["timepoint"]))]
            a[0] += int(r["tp"]); a[1] += int(r["n_true"]); a[2] += int(r["n_pred"])

    def f1(tp, nt, npred):
        return 2 * tp / (nt + npred) if nt + npred else float("nan")

    summary = []
    tps = sorted({f["timepoint"] for f in fs})
    for t in tps + ["all"]:
        sel = [r for r in rows if t == "all" or r["timepoint"] == t]
        per_run = defaultdict(lambda: [0, 0, 0, 0])
        for r in sel:
            c = per_run[(r["arm"], r["run"])]
            c[0] += r["tp"]; c[1] += r["n_true"]; c[2] += r["n_pred"]; c[3] += r["tp_centroid"]
        by_arm = defaultdict(list)
        for (arm, run), (tp, nt, npred, tc) in per_run.items():
            a = [sum(auto[(run, x)][i] for x in (tps if t == "all" else [t])) for i in range(3)]
            by_arm[arm].append((f1(tp, nt, npred), f1(tc, nt, npred), nt, npred / nt if nt else np.nan, f1(*a)))
        for arm, v in sorted(by_arm.items()):
            col = lambda i: np.array([x[i] for x in v])  # noqa: E731
            summary.append(dict(timepoint=t, arm=arm, n_runs=len(v), n_true=v[0][2],
                                f1=round(float(np.nanmean(col(0))), 3), f1_min=round(float(np.nanmin(col(0))), 3),
                                f1_max=round(float(np.nanmax(col(0))), 3),
                                f1_centroid=round(float(np.nanmean(col(1))), 3),
                                pred_per_true=round(float(np.nanmean(col(3))), 2),
                                f1_vs_automatic=round(float(np.nanmean(col(4))), 3) if arm != "proposals" else ""))
    with open(OUT / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    # paired bootstrap A1 - A2 over frames (runs pooled), per timepoint and all
    for t in tps + ["all"]:
        ids = sorted({r["annotation_id"] for r in rows if t == "all" or r["timepoint"] == t})
        c = {arm: {i: np.zeros(3) for i in ids} for arm in ("A1", "A2")}
        for r in rows:
            if r["arm"] in c and r["annotation_id"] in ids:
                c[r["arm"]][r["annotation_id"]] += (r["tp"], r["n_true"], r["n_pred"])
        A = {arm: np.array([c[arm][i] for i in ids]) for arm in c}

        def d(idx):
            a, b = A["A1"][idx].sum(0), A["A2"][idx].sum(0)
            return f1(*a) - f1(*b)
        boot = [d(RNG.integers(0, len(ids), len(ids))) for _ in range(10000)]
        print(f"t={t}: frames {len(ids)}, A1 - A2 = {d(np.arange(len(ids))):+.3f} "
              f"[{np.nanpercentile(boot, 2.5):+.3f}, {np.nanpercentile(boot, 97.5):+.3f}]")
    for s in summary:
        print(s)


if __name__ == "__main__":
    main()
