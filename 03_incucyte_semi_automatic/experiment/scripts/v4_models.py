"""Paper experiment on incucyte_nuclei_v4: Cellpose-SAM on automatic iRFP labels with and without
hand-corrected patches (Maarten, 2026-12-09).

Arms (all start from the built-in cpsam weights, cpsam_v2 in Cellpose 4.2.1):
  A1        automatic frames of the DMSO training fields (4 fields x t 1-36 = 144 frames)
  A2        automatic frames of all 8 training fields (288 frames)
  B         A2's frames + the 16 hand-corrected training patches, one run
  Bctl      as B, but the 16 patches carry their uncorrected proposals (v4/incucyte_nuclei_v4_proposals)
  Bnoflavo  B without the automatic frames of the flavopiridol fields (216 frames + 16 patches)
Automatic frames = phase (channel 1) + Cellpose-SAM iRFP mask (sister project gt_irfp_cpsam) of the
fields with category 'training' in incucyte_nuclei_v4_split.csv. Validation and test fields never
enter training.

Recipe, identical for every arm: 100 epochs x 576 images sampled per epoch, batch 8, lr 1e-5,
weight decay 0.1, min_train_masks 0, Cellpose's own augmentation and per-image normalisation.
B, Bctl, Bnoflavo: the 16 patches together get sampling probability W (default 0.25) through
train_probs, the frames share 1 - W. The final checkpoint is used; no tuning, Cellpose defaults
(cellprob 0, flow 0.4) at inference.

Subcommands (cellpose env, from the project folder):
  prep                      training frames to scratch, and the full phase frame behind every
                            val/test patch
  train ARM --seed K [--w W] [--epochs N]   (N != 100: run named smoke_eN_..., test only)
  predict RUN               predict val + test patches: on the full frame then cropped
                            (pred_full/) and on the 160 px patch alone (pred_patch/)
Runs: results/v4/runs/<run>/ (settings.json, losses.csv, predictions); weights on scratch.
Scoring: scripts/v4_score.py.
"""
import argparse
import csv
import json
import socket
import sys
import time
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).parent))
from matching import PROJECT  # noqa: E402
from v4_check import AUTO, DATA, PLATE, PROPOSALS, SIZE  # noqa: E402

SCRATCH = Path("/data/nextflow/incucyte_nuclei_biapy/v4")
RESULTS = PROJECT / "results" / "v4"
PATCHES = RESULTS / "patches.csv"
INIT, EPOCHS, PER_EPOCH, BATCH, LR, WD = "cpsam_v2", 100, 576, 8, 1e-5, 0.1
TIMEPOINTS = range(1, 37)
ARMS = {
    "A1": ({"DMSO"}, None),
    "A2": (None, None),
    "B": (None, "corrected"),
    "Bctl": (None, "proposal"),
    "Bnoflavo": ({"DMSO", "bosutinib"}, "corrected"),
}


def patches(split=None):
    rows = list(csv.DictReader(open(PATCHES)))
    return [r for r in rows if split is None or r["split"] == split]


def training_fields():
    """One row per training field (plate file, image id, treatment), from the patch table."""
    out = {}
    for r in patches("train"):
        out[r["plate_file"]] = {k: r[k] for k in ("plate_file", "image_id", "well", "field", "cellline", "treatment")}
    held_out = {r["plate_file"] for r in patches() if r["split"] != "train"}
    assert len(out) == 8 and not set(out) & held_out
    return sorted(out.values(), key=lambda r: r["plate_file"])


def cmd_prep(args):
    (SCRATCH / "frames" / "input").mkdir(parents=True, exist_ok=True)
    (SCRATCH / "frames" / "label").mkdir(parents=True, exist_ok=True)
    (SCRATCH / "full").mkdir(parents=True, exist_ok=True)
    for f in training_fields():
        stack = tifffile.imread(f"{PLATE}{f['plate_file']}.ome.tiff")  # t, c, z, y, x
        for t in TIMEPOINTS:
            name = f"{f['plate_file']}_t{t:02d}.tif"
            tifffile.imwrite(SCRATCH / "frames" / "input" / name, stack[t, 1, 0])
            tifffile.imwrite(SCRATCH / "frames" / "label" / name,
                             tifffile.imread(AUTO / f"{f['image_id']}_{t}_0_mask.tif").astype(np.uint32))
    for r in patches():
        if r["split"] == "train":
            continue
        stack = tifffile.imread(f"{PLATE}{r['plate_file']}.ome.tiff")
        full = stack[int(r["timepoint"]), 1, 0]
        x, y = int(r["patch_x"]), int(r["patch_y"])
        assert np.array_equal(full[y:y + SIZE, x:x + SIZE], tifffile.imread(DATA / f"{r['split']}_input/{r['annotation_id']}.tif"))
        tifffile.imwrite(SCRATCH / "full" / f"{r['annotation_id']}.tif", full)
    print("prepared", len(list((SCRATCH / "frames" / "input").glob("*.tif"))), "frames")


def training_set(arm, w):
    treatments, hand = ARMS[arm]
    fields = [f for f in training_fields() if treatments is None or f["treatment"] in treatments]
    names = [p.name for f in fields for p in sorted((SCRATCH / "frames" / "input").glob(f"{f['plate_file']}_t*.tif"))]
    assert len(names) == 36 * len(fields)
    xs = [tifffile.imread(SCRATCH / "frames" / "input" / n).astype(np.float32) for n in names]
    ys = [tifffile.imread(SCRATCH / "frames" / "label" / n).astype(np.int32) for n in names]
    probs = None
    if hand:
        ids = [r["annotation_id"] for r in patches("train")]
        xs += [tifffile.imread(DATA / f"train_input/{a}.tif").astype(np.float32) for a in ids]
        src = (lambda a: DATA / f"train_label/{a}.tif") if hand == "corrected" else (lambda a: PROPOSALS / f"{a}.tif")
        ys += [tifffile.imread(src(a)).astype(np.int32) for a in ids]
        names += [f"{hand}:{a}" for a in ids]
        probs = np.r_[np.full(len(xs) - len(ids), (1 - w) / (len(xs) - len(ids))), np.full(len(ids), w / len(ids))]
    return xs, ys, names, probs


def run_name(arm, seed, w, epochs=EPOCHS):
    name = f"{arm}__seed{seed}" if ARMS[arm][1] is None else f"{arm}__w{round(w * 100):02d}__seed{seed}"
    return name if epochs == EPOCHS else f"smoke_e{epochs}_{name}"


def cmd_train(args):
    import logging

    import cellpose
    import torch
    from cellpose import core, models, train
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")  # Cellpose's per-epoch loss lines
    run = run_name(args.arm, args.seed, args.w, args.epochs)
    out = RESULTS / "runs" / run
    if (out / "done.txt").exists():
        return print(run, "done already")
    t0 = time.time()
    xs, ys, names, probs = training_set(args.arm, args.w)
    print(run, len(xs), "training images", flush=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = models.CellposeModel(gpu=core.use_gpu(), pretrained_model=INIT)
    save = SCRATCH / "models" / run
    save.mkdir(parents=True, exist_ok=True)
    path, losses, _ = train.train_seg(
        model.net, train_data=xs, train_labels=ys, train_probs=probs, batch_size=BATCH, n_epochs=args.epochs,
        learning_rate=LR, weight_decay=WD, nimg_per_epoch=PER_EPOCH, min_train_masks=0,
        save_path=str(save), model_name=run)
    out.mkdir(parents=True, exist_ok=True)
    np.savetxt(out / "losses.csv", np.c_[np.arange(len(losses)), losses], delimiter=",",
               header="epoch,train_loss", comments="", fmt="%g")
    settings = {
        "run": run, "arm": args.arm, "seed": args.seed, "hand_weight": args.w if ARMS[args.arm][1] else 0.0,
        "init": INIT, "epochs": args.epochs, "images_per_epoch": PER_EPOCH, "batch_size": BATCH, "learning_rate": LR,
        "weight_decay": WD, "min_train_masks": 0, "cellpose": cellpose.version, "torch": torch.__version__,
        "n_frames": sum(not n.startswith(("corrected:", "proposal:")) for n in names),
        "n_patches": sum(n.startswith(("corrected:", "proposal:")) for n in names),
        "train_probs": None if probs is None else {"frame": probs[0], "patch": probs[-1]},
        "model_path": str(path), "host": socket.gethostname(), "gpu": torch.cuda.get_device_name(), "minutes": round((time.time() - t0) / 60, 1), "training_images": names,
    }
    (out / "settings.json").write_text(json.dumps(settings, indent=1))
    (out / "done.txt").write_text(f"minutes {settings['minutes']}\n")


def cmd_predict(args):
    from cellpose import core, models
    out = RESULTS / "runs" / args.run
    model_path = json.loads((out / "settings.json").read_text())["model_path"]
    model = models.CellposeModel(gpu=core.use_gpu(), pretrained_model=model_path)
    for mode in ("full", "patch"):
        (out / f"pred_{mode}").mkdir(exist_ok=True)
    for r in patches():
        if r["split"] == "train":
            continue
        aid, x, y = r["annotation_id"], int(r["patch_x"]), int(r["patch_y"])
        full = tifffile.imread(SCRATCH / "full" / f"{aid}.tif").astype(np.float32)
        m = model.eval(full, cellprob_threshold=0.0, flow_threshold=0.4)[0]
        tifffile.imwrite(out / "pred_full" / f"{aid}.tif", m[y:y + SIZE, x:x + SIZE].astype(np.uint16), compression="zlib")
        m = model.eval(full[y:y + SIZE, x:x + SIZE], cellprob_threshold=0.0, flow_threshold=0.4)[0]
        tifffile.imwrite(out / "pred_patch" / f"{aid}.tif", m.astype(np.uint16), compression="zlib")
    (out / "predicted.txt").write_text("cellprob 0.0, flow 0.4, final checkpoint\n")
    print("predicted", args.run)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prep")
    s = sub.add_parser("train"); s.add_argument("arm", choices=list(ARMS)); s.add_argument("--seed", type=int, default=0)
    s.add_argument("--w", type=float, default=0.25)
    s.add_argument("--epochs", type=int, default=EPOCHS)
    s = sub.add_parser("predict"); s.add_argument("run")
    args = ap.parse_args()
    {"prep": cmd_prep, "train": cmd_train, "predict": cmd_predict}[args.cmd](args)


if __name__ == "__main__":
    main()
