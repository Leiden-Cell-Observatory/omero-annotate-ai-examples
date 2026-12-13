"""Check the incucyte_nuclei_v4 patches against the plate files and build the patch table.

For each of the 64 patches (table_149332.csv + incucyte_nuclei_v4_split.csv):
  - the split file and the OMERO table agree on well, field, timepoint and category;
  - *_input is byte-identical to the phase crop of the plate file (channel 1, stack[t]) at
    (patch_x, patch_y), *_annotation_input to the iRFP crop (channel 0);
  - how the proposal (uncorrected Cellpose-SAM iRFP mask) relates to the crop of the full-frame
    automatic mask of the same frame (information only).
Well names: OMERO (split file) D5 = plate file E06; split field f (0-based) = file index f = 'Field #f+1'.

Writes results/v4/patches.csv. Usage (cellpose env): python scripts/v4_check.py
"""
import csv
import re
import sys
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).parent))
from matching import PROJECT, match  # noqa: E402

SISTER = Path.home() / "data/nextflow/project_incucyte_AI_segmentation_data"
PLATE = SISTER / "20251111_morphology_XW/ometiff/plate_1406/20251111_morphology_XW_plate1406_"
AUTO = SISTER / "gt_irfp_cpsam" / "annotation_output"
V4 = PROJECT / "v4"
DATA = V4 / "training_data_v4"
PROPOSALS = V4 / "incucyte_nuclei_v4_proposals"
SPLIT = {"training": "train", "validation": "val", "test": "test"}
SIZE = 160


def plate_file(image_name):
    row, col, fld = re.search(r"Well (\w)(\d+), Field #(\d+)", image_name).groups()
    return f"{row}{int(col):02d}_{int(fld) - 1:02d}", int(fld) - 1


def main():
    split = {r["annotation_id"]: r for r in csv.DictReader(open(PROJECT / "incucyte_nuclei_v4_split.csv"))}
    table = {r["annotation_id"]: r for r in csv.DictReader(open(DATA / "table_149332.csv"))}
    assert set(split) == set(table) and len(split) == 64
    out = []
    for aid in sorted(split, key=lambda a: (SPLIT[split[a]["category"]], a)):
        s, t = split[aid], table[aid]
        pfile, pfield = plate_file(t["image_name"])
        assert (s["well"], s["field"], s["timepoint"], s["category"]) == (t["well"], t["field"], t["timepoint"], t["category"]), aid
        assert int(s["field"]) == pfield, aid
        sp, tp, x, y = SPLIT[s["category"]], int(s["timepoint"]), int(t["patch_x"]), int(t["patch_y"])
        assert int(t["patch_width"]) == int(t["patch_height"]) == SIZE
        stack = tifffile.imread(f"{PLATE}{pfile}.ome.tiff")  # t, c, z, y, x
        phase_ok = np.array_equal(stack[tp, 1, 0, y:y + SIZE, x:x + SIZE], tifffile.imread(DATA / f"{sp}_input/{aid}.tif"))
        irfp_ok = np.array_equal(stack[tp, 0, 0, y:y + SIZE, x:x + SIZE], tifffile.imread(DATA / f"{sp}_annotation_input/{aid}.tif"))
        label = tifffile.imread(DATA / f"{sp}_label/{aid}.tif")
        prop = tifffile.imread(PROPOSALS / f"{aid}.tif")
        auto = tifffile.imread(AUTO / f"{t['image_id']}_{tp}_0_mask.tif")[y:y + SIZE, x:x + SIZE]
        tp_pa, n_prop, n_auto, _ = match(prop, auto, 0.5)
        out.append({
            "annotation_id": aid, "split": sp, "well": s["well"], "field": s["field"], "plate_file": pfile,
            "image_id": t["image_id"], "timepoint": tp, "patch_x": x, "patch_y": y,
            "cellline": s["cellline"], "treatment": s["treatment"],
            "n_label": len(np.unique(label[label > 0])), "n_proposal": n_prop, "n_auto_crop": n_auto,
            "proposal_eq_auto_fg": bool(np.array_equal(prop > 0, auto > 0)), "proposal_auto_matched": tp_pa,
            "phase_exact": phase_ok, "irfp_exact": irfp_ok,
        })
        print(aid, sp, pfile, tp, phase_ok, irfp_ok, out[-1]["n_label"], n_prop, n_auto, tp_pa, flush=True)
    dest = PROJECT / "results" / "v4"
    dest.mkdir(parents=True, exist_ok=True)
    with open(dest / "patches.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print("phase exact", sum(r["phase_exact"] for r in out), "/ 64; iRFP exact", sum(r["irfp_exact"] for r in out), "/ 64")


if __name__ == "__main__":
    main()
