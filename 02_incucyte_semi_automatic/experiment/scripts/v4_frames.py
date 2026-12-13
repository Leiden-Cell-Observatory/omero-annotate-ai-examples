"""Extra scoring of the 17 v4 models on whole test-field frames against automatic labels (Maarten, 2026-12-10).

Added after the patch results were seen. No training, no tuning: final checkpoints, Cellpose defaults
(cellprob 0, flow 0.4). Test frames = every timepoint 1-36 of the 16 test fields (2 per well, category
'test' in incucyte_nuclei_v4_split.csv), phase contrast (channel 1) in. Label = the automatic
Cellpose-SAM iRFP mask (gt_irfp_cpsam), not corrected by hand.

Per frame and model: one-to-one Hungarian matching at IoU 0.5 and 0.3, and centroid matching (a
predicted object's centroid pixel lies inside a labelled nucleus; each labelled nucleus counts once).

Subcommands (cellpose env, from the project folder):
  check          test fields against every run's training list (settings.json) -> results/v4/frames/check.txt
  predict RUN    predict the 576 test frames -> /data/nextflow/incucyte_nuclei_biapy/v4/test_frames_pred/RUN/
  score          score all predicted runs -> results/v4/frames/scores_per_frame.csv
Tables and bootstrap: scripts/v4_frames_report.py.
"""
import argparse
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).parent))
from matching import PROJECT, centroid_tp, match  # noqa: E402
from v4_check import AUTO, PLATE  # noqa: E402
from v4_models import RESULTS, SCRATCH, TIMEPOINTS, patches  # noqa: E402

OUT = RESULTS / "frames"
PRED = SCRATCH / "test_frames_pred"
KEYS = ("plate_file", "image_id", "well", "field", "cellline", "treatment")


def test_fields():
    split = [r for r in csv.DictReader(open(PROJECT / "incucyte_nuclei_v4_split.csv")) if r["category"] == "test"]
    out = {r["plate_file"]: {k: r[k] for k in KEYS} for r in patches("test")}
    assert len(out) == 16 and {(r["well"], r["field"]) for r in split} == {(f["well"], f["field"]) for f in out.values()}
    return sorted(out.values(), key=lambda f: f["plate_file"])


def runs():
    return sorted(d for d in (RESULTS / "runs").iterdir() if (d / "done.txt").exists() and not d.name.startswith("smoke"))


def scores(gt, pred):
    tp5, n_true, n_pred, _ = match(gt, pred, 0.5)
    tp3 = match(gt, pred, 0.3)[0]
    return {"tp": tp5, "tp_iou03": tp3, "tp_centroid": centroid_tp(gt, pred), "n_true": n_true, "n_pred": n_pred}


def cmd_check(args):
    test = {f["plate_file"] for f in test_fields()}
    val = {r["plate_file"] for r in patches("val")}
    patch_field = {r["annotation_id"]: r["plate_file"] for r in patches()}
    lines = [f"test fields: {len(test)} ({', '.join(sorted(test))}); validation fields: {len(val)}"]
    bad = 0
    for d in runs():
        names = json.loads((d / "settings.json").read_text())["training_images"]
        fields = {patch_field[n.split(":", 1)[1]] if ":" in n else n.rsplit("_t", 1)[0] for n in names}
        overlap = fields & (test | val)
        bad += bool(overlap)
        lines.append(f"{d.name}: {len(names)} training images from {len(fields)} fields; "
                     f"overlap with test or validation fields: {sorted(overlap) or 'none'}")
    missing = [f"{f['image_id']}_{t}" for f in test_fields() for t in TIMEPOINTS
               if not (AUTO / f"{f['image_id']}_{t}_0_mask.tif").exists()]
    lines.append(f"automatic labels for the {16 * len(TIMEPOINTS)} test frames: {len(missing)} missing")
    lines.append("RESULT: " + ("no test or validation field in any training list" if not bad and not missing else "PROBLEM"))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "check.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    assert not bad and not missing


def cmd_predict(args):
    from cellpose import core, models
    d = RESULTS / "runs" / args.run
    model = models.CellposeModel(gpu=core.use_gpu(), pretrained_model=str(SCRATCH / "models" / args.run / "models" / args.run))
    out = PRED / args.run
    out.mkdir(parents=True, exist_ok=True)
    for f in test_fields():
        stack = tifffile.imread(f"{PLATE}{f['plate_file']}.ome.tiff")
        for t in TIMEPOINTS:
            p = out / f"{f['plate_file']}_t{t:02d}.tif"
            if not p.exists():
                m = model.eval(stack[t, 1, 0].astype(np.float32), cellprob_threshold=0.0, flow_threshold=0.4)[0]
                tifffile.imwrite(p, m.astype(np.uint16), compression="zlib")
    (out / "predicted.txt").write_text("cellprob 0.0, flow 0.4, final checkpoint\n")
    print("predicted", args.run, flush=True)
    assert d.exists()


def score_frame(job):
    run, f, t = job
    gt = tifffile.imread(AUTO / f"{f['image_id']}_{t}_0_mask.tif")
    pred = tifffile.imread(PRED / run / f"{f['plate_file']}_t{t:02d}.tif")
    return {"run": run, **f, "timepoint": t, **scores(gt, pred)}


def cmd_score(args):
    done = [d for d in runs() if (PRED / d.name / "predicted.txt").exists()]
    meta = {d.name: json.loads((d / "settings.json").read_text()) for d in done}
    jobs = [(d.name, f, t) for d in done for f in test_fields() for t in TIMEPOINTS]
    with Pool(24) as pool:
        rows = pool.map(score_frame, jobs, chunksize=8)
    for r in rows:
        s = meta[r["run"]]
        r.update(arm=s["arm"], hand_weight=s["hand_weight"], seed=s["seed"])
    with open(OUT / "scores_per_frame.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "rows from", len(done), "runs ->", OUT / "scores_per_frame.csv")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check")
    s = sub.add_parser("predict"); s.add_argument("run")
    sub.add_parser("score")
    args = ap.parse_args()
    {"check": cmd_check, "predict": cmd_predict, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
