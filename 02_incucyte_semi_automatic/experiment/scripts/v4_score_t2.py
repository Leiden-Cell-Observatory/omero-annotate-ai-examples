"""Score the 17 v4 models on the 16 test patches of timepoint 2, added to the set on 2026-12-11.

Timepoint 2 was added to all 32 fields after the first test (omero-annotate-ai add_units, same patch
position per field, same subset). The models are not retrained: they were trained on the patches of
timepoints 8 and 24. No new prediction either: the whole-frame predictions of test_frames/ (final
checkpoint, cellprob 0, flow 0.4) are cropped to the patch, which reproduces pred_full of the patch
scoring exactly (checked 2026-12-11 on all 544 test patches of t8 and t24: identical foreground).
Reference: the reviewed masks of the set's folder, each checked against the mask checksum in the
annotation table. Matching: one-to-one Hungarian, IoU >= 0.5 (matching.py), as before.

Writes results/v4/t2/scores_t2.csv (per patch and source) and results/v4/t2/summary_t2.csv
(per arm and group, t2 / t8+t24 / all three). Usage: python scripts/v4_score_t2.py
"""
import csv
import hashlib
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
FINAL = ROOT / "final_20261210_0807" / "results" / "v4"  # the patch result of t8 and t24 in the paper
RESULTS = PROJECT / "results" / "v4"
OUT = RESULTS / "t2"
SIZE = 160
GROUPS = ("all", "DMSO", "bosutinib", "flavopiridol")


def pixel_digest(path):
    """The package's mask checksum (bundle.file_digest): SHA-256 of the pixel bytes."""
    sys.path.insert(0, str(Path.home() / "Documents/GitHub/BIOMERO-repos/omero_annotate_ai/src"))
    from omero_annotate_ai.bundle import file_digest
    return file_digest(path)


def test_patches_t2():
    plate_file = {r["image_id"]: r["plate_file"] for r in csv.DictReader(open(FINAL / "patches.csv"))}
    out = []
    for r in csv.DictReader(open(SET / "tracking_table.csv")):
        if r["timepoint"] != "2" or r["category"] != "test":
            continue
        meta = json.loads(r["well_metadata"])
        assert isinstance(meta, dict) and r["well"], r["annotation_id"]
        out.append(dict(annotation_id=r["annotation_id"], split="test", well=r["well"], field=r["field"],
                        timepoint=2, cellline=meta["cellline"], treatment=meta["treatment"],
                        image_id=r["image_id"], plate_file=plate_file[r["image_id"]],
                        x=int(r["patch_x"]), y=int(r["patch_y"]), mask_digest=r["mask_digest"],
                        processed=r["processed"]))
    assert len(out) == 16 and all(p["processed"] == "True" for p in out), len(out)
    return out


def runs():
    for d in sorted((ROOT / "runs").iterdir()):
        if d.name.startswith("smoke") or not (d / "predicted.txt").exists():
            continue
        yield json.loads((d / "settings.json").read_text())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    patches = test_patches_t2()
    gts = {}
    for p in patches:
        path = SET / "annotation_output" / f"{p['annotation_id']}_mask.tif"
        assert pixel_digest(path) == p["mask_digest"], f"mask differs from the table: {path}"
        gts[p["annotation_id"]] = tifffile.imread(path)
    keys = ("annotation_id", "split", "well", "field", "timepoint", "cellline", "treatment")
    rows = []
    for p in patches:
        gt = gts[p["annotation_id"]]
        prop = tifffile.imread(EXAMPLES / "proposals" / f"{p['annotation_id']}.tif")
        tp, n_true, n_pred, _ = match(gt, prop, 0.5)
        rows.append(dict(run="proposals", arm="proposals", hand_weight="", seed="", mode="proposal",
                         **{k: p[k] for k in keys}, tp=tp, n_true=n_true, n_pred=n_pred))
    for s in runs():
        for p in patches:
            frame = tifffile.imread(FRAMES / s["run"] / f"{p['plate_file']}_t02.tif")
            pred = frame[p["y"]:p["y"] + SIZE, p["x"]:p["x"] + SIZE]
            tp, n_true, n_pred, _ = match(gts[p["annotation_id"]], pred, 0.5)
            rows.append(dict(run=s["run"], arm=s["arm"], hand_weight=s["hand_weight"], seed=s["seed"],
                             mode="full", **{k: p[k] for k in keys}, tp=tp, n_true=n_true, n_pred=n_pred))
    with open(OUT / "scores_t2.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    earlier = [r for r in csv.DictReader(open(FINAL / "scores_per_patch.csv"))
               if r["split"] == "test" and r["mode"] in ("full", "proposal")]
    summary = []
    for label, data in (("t2", rows), ("t8+t24", earlier), ("t2+t8+t24", rows + earlier)):
        pooled = defaultdict(lambda: [0, 0, 0, 0])  # (arm, hand_weight, group, run) -> tp, n_true, n_pred, n_patches
        for r in data:
            for g in GROUPS:
                if g == "all" or r["treatment"] == g:
                    c = pooled[(r["arm"], str(r["hand_weight"]), g, r["run"])]
                    c[0] += int(r["tp"]); c[1] += int(r["n_true"]); c[2] += int(r["n_pred"]); c[3] += 1
        by_arm = defaultdict(list)
        for (arm, hw, g, run), (tp, nt, npred, n) in pooled.items():
            by_arm[(arm, hw, g)].append((2 * tp / (nt + npred) if nt + npred else np.nan, nt, npred, n))
        for (arm, hw, g), v in sorted(by_arm.items()):
            f1 = np.array([x[0] for x in v])
            summary.append(dict(timepoints=label, arm=arm, hand_weight=hw, group=g, n_seeds=len(v),
                                n_patches=v[0][3], n_true=v[0][1],
                                f1_mean=round(float(np.nanmean(f1)), 3),
                                f1_std=round(float(np.nanstd(f1, ddof=1)), 3) if len(v) > 1 else "",
                                pred_per_true=round(float(np.mean([x[2] / x[1] for x in v if x[1]])), 3)))
    with open(OUT / "summary_t2.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    # per run, the three time points pooled: the layout of summary_per_run.csv, for Figure 5b
    per_run = defaultdict(lambda: [0, 0, 0, 0])
    meta = {}
    for r in rows + earlier:
        for g in GROUPS:
            if g == "all" or r["treatment"] == g:
                c = per_run[(r["run"], g)]
                c[0] += int(r["tp"]); c[1] += int(r["n_true"]); c[2] += int(r["n_pred"]); c[3] += 1
                meta[r["run"]] = (r["arm"], r["hand_weight"], r["seed"], r["mode"])
    out = []
    for (run, g), (tp, nt, npred, n) in sorted(per_run.items()):
        arm, hw, seed, mode = meta[run]
        out.append(dict(split="test", run=run, arm=arm, hand_weight=hw, seed=seed, mode=mode, group=g,
                        n_patches=n, n_true=nt, n_pred=npred, tp=tp,
                        precision=tp / npred if npred else "", recall=tp / nt if nt else "",
                        f1=2 * tp / (nt + npred) if nt + npred else "",
                        count_ratio=npred / nt if nt else "", pred_per_patch=npred / n))
    with open(OUT / "summary_per_run_t2_t8_t24.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(len(rows), "rows ->", OUT / "scores_t2.csv")


if __name__ == "__main__":
    main()
