"""Collect the predictions on the test subset into one file, ../../scores/test_predictions.npz.

For every unit of the test subset of the annotated dataset (60 units: 48 patches of 160 x 160 pixels
and 12 whole flavopiridol frames) it stores the label image of each source:
- the six fine-tuned models (A1__seed0-2, A2__seed0-2): predicted on the whole phase-contrast
  frame by v4_models.py (predict RUN), then cut to the patch, so a patch sees its context;
- the proposals: Cellpose-SAM (cpsam weights) on the nuclear marker, as made in annotate.ipynb.
Keys are "<source>/<annotation_id>". score_models.ipynb reads only this file and the dataset record.

Paths point to where the predictions were kept after the runs (PREDICTIONS, PATCHES, FRAMES) and to
the local folder of the annotated dataset (SET); run once, with numpy and tifffile.
"""
import csv
from pathlib import Path

import numpy as np
import tifffile

RUNS = [f"{arm}__seed{seed}" for arm in ("A1", "A2") for seed in range(3)]
EXPERIMENT = Path("/var/home/maartenpaul/Nextcloud2/LACDR_NL-Bioimaging (Projectfolder)/Maarten Paul/Projects/"
                  "omero_annotate_ai_incucyte_v4")
PREDICTIONS = EXPERIMENT / "test_frames/predictions"          # <run>/<plate file>_tNN.tif, whole frames
PATCHES = EXPERIMENT / "final_20261210_0807/results/v4/patches.csv"   # image_id -> plate file
FRAMES = EXPERIMENT / "test_frames/results/scores_per_frame.csv"     # same, for the whole frames
SET = Path.home() / "omero_annotate_ai/omero.services.universiteitleiden.nl/149332_incucyte_nuclei_v4"
PROPOSALS = Path(__file__).resolve().parents[2] / "proposals"
OUT = Path(__file__).resolve().parents[2] / "scores/test_predictions.npz"

plate_file = {r["image_id"]: r["plate_file"] for f in (PATCHES, FRAMES) for r in csv.DictReader(open(f))}
arrays = {}
for unit in csv.DictReader(open(SET / "tracking_table.csv")):
    if unit["category"] != "test":
        continue
    aid, t = unit["annotation_id"], int(unit["timepoint"])
    reference = tifffile.imread(SET / "annotation_output" / f"{aid}_mask.tif")
    arrays[f"proposals/{aid}"] = tifffile.imread(PROPOSALS / f"{aid}.tif")
    for run in RUNS:
        frame = tifffile.imread(PREDICTIONS / run / f"{plate_file[unit['image_id']]}_t{t:02d}.tif")
        if unit["is_patch"] == "True":
            x, y = int(unit["patch_x"]), int(unit["patch_y"])
            frame = frame[y:y + int(unit["patch_height"]), x:x + int(unit["patch_width"])]
        arrays[f"{run}/{aid}"] = frame
    for key in [k for k in arrays if k.endswith(aid)]:
        assert arrays[key].shape == reference.shape, (key, arrays[key].shape, reference.shape)
        arrays[key] = arrays[key].astype(np.uint16)

OUT.parent.mkdir(exist_ok=True)
np.savez_compressed(OUT, **arrays)
print(len(arrays), "label images ->", OUT, f"{OUT.stat().st_size / 1e6:.1f} MB")
