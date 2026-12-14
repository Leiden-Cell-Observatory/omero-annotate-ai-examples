"""Scoring of the phase-contrast models of the paper against the hand-reviewed test subset.

score_models.ipynb calls these functions. The reference is the hand-reviewed masks of the test
subset in the dataset record on Zenodo; the predictions are in scores/test_predictions.npz
(experiment/scripts/collect_test_predictions.py). The rule is the paper's:
- objects under MIN_AREA pixels are left out of both the reference and the prediction;
- one-to-one matching of predicted to annotated nuclei (Hungarian, on IoU), a pair counts at IoU >= 0.5;
- F1 = 2 TP / (annotated + predicted), from the counts summed over the units of a group.
"""
import io
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
DOI = "10.5281/zenodo.25129361"
RECORD_FILE = "149332_incucyte_nuclei_v4.zip"
DATASET = HERE / "data" / RECORD_FILE
PREDICTIONS = HERE / "scores" / "test_predictions.npz"
RUNS = [f"{arm}__seed{seed}" for arm in ("A1", "A2") for seed in range(3)]
MIN_AREA = 20
IOU = 0.5


def download_dataset():
    """The dataset record's zip (about 90 MB) in data/, downloaded once from the DOI."""
    if DATASET.exists():
        return DATASET
    DATASET.parent.mkdir(exist_ok=True)
    url = f"https://zenodo.org/records/{DOI.rsplit('.', 1)[1]}/files/{RECORD_FILE}?download=1"
    part = DATASET.with_suffix(".part")
    try:
        with urllib.request.urlopen(url) as response, open(part, "wb") as f:
            shutil.copyfileobj(response, f)
    except OSError as error:
        raise RuntimeError(f"Could not download {url} ({error}). Download {RECORD_FILE} from "
                           f"https://doi.org/{DOI} and put it in {DATASET.parent}.") from error
    zipfile.ZipFile(part).testzip()
    part.rename(DATASET)
    return DATASET


def test_units(dataset=DATASET):
    """The units of the test subset, from the annotation table in the record."""
    with zipfile.ZipFile(dataset) as z:
        name = next(n for n in z.namelist() if n.endswith("/tracking_table.csv"))
        table = pd.read_csv(z.open(name))
    units = table[table["category"] == "test"].copy()
    units["treatment"] = units["well_metadata"].map(lambda m: json.loads(m)["treatment"])
    units["kind"] = np.where(units["is_patch"], "patch", "frame")
    return units[["annotation_id", "kind", "treatment", "timepoint", "image_id"]].reset_index(drop=True)


def reference_masks(units, dataset=DATASET):
    """The hand-reviewed mask of each test unit, by annotation_id."""
    with zipfile.ZipFile(dataset) as z:
        names = {Path(n).name: n for n in z.namelist() if "/annotation_output/" in n}
        return {a: tifffile.imread(io.BytesIO(z.read(names[f"{a}_mask.tif"]))) for a in units["annotation_id"]}


def predictions():
    """The label images of the six models and the proposals, by (source, annotation_id)."""
    with np.load(PREDICTIONS) as npz:
        return {tuple(key.split("/")): npz[key] for key in npz.files}


def drop_small(labels, min_area):
    if not min_area:
        return labels
    ids, area = np.unique(labels[labels > 0], return_counts=True)
    return np.where(np.isin(labels, ids[area < min_area]), 0, labels)


def match(reference, prediction, threshold=IOU):
    """Matched pairs (TP), annotated and predicted objects, one-to-one at IoU >= threshold."""
    r_ids, r_inv = np.unique(reference.ravel(), return_inverse=True)
    p_ids, p_inv = np.unique(prediction.ravel(), return_inverse=True)
    overlap = np.zeros((len(r_ids), len(p_ids)), np.int64)
    np.add.at(overlap, (r_inv, p_inv), 1)
    union = overlap.sum(1, keepdims=True) + overlap.sum(0, keepdims=True) - overlap
    iou = (overlap / np.maximum(union, 1))[r_ids > 0][:, p_ids > 0]
    n_true, n_pred = iou.shape
    if n_true == 0 or n_pred == 0:
        return 0, n_true, n_pred
    rows, cols = linear_sum_assignment(-np.where(iou >= threshold, iou, 0.0))
    return int((iou[rows, cols] >= threshold).sum()), n_true, n_pred


def score_units(units, references, predicted, min_area=MIN_AREA):
    """Counts per unit and source: tp, n_true, n_pred."""
    rows = []
    for unit in units.itertuples():
        reference = drop_small(references[unit.annotation_id], min_area)
        for source in ["proposals", *RUNS]:
            tp, n_true, n_pred = match(reference, drop_small(predicted[source, unit.annotation_id], min_area))
            rows.append(dict(source=source, annotation_id=unit.annotation_id, kind=unit.kind,
                             treatment=unit.treatment, timepoint=unit.timepoint,
                             tp=tp, n_true=n_true, n_pred=n_pred))
    return pd.DataFrame(rows)


def per_group(counts):
    """F1 per source and group: the patches (all, and per treatment) and the frames per time point."""
    patches = counts[counts["kind"] == "patch"]
    frames = counts[counts["kind"] == "frame"]
    groups = [("patches t2/t8/t24", "all", None, patches)]
    groups += [("patches t2/t8/t24", t, None, patches[patches["treatment"] == t]) for t in ("DMSO", "bosutinib", "flavopiridol")]
    groups += [("flavopiridol whole frames", "flavopiridol", t, frames[frames["timepoint"] == t]) for t in sorted(frames["timepoint"].unique())]
    rows = []
    for test_data, group, timepoint, part in groups:
        for source, c in part.groupby("source", sort=False)[["n_true", "n_pred", "tp"]].sum().iterrows():
            arm, _, seed = source.partition("__seed")
            rows.append(dict(test_data=test_data, run=source, arm=arm if seed else "", seed=seed, group=group,
                             timepoint="" if timepoint is None else timepoint, n_true=c.n_true, n_pred=c.n_pred,
                             tp=c.tp, f1=round(2 * c.tp / (c.n_true + c.n_pred), 4) if c.n_true + c.n_pred else np.nan))
    return pd.DataFrame(rows)


def mean_per_arm(scores):
    """Mean F1 of the three runs of each arm (and the proposals), one row per group."""
    s = scores.assign(source=np.where(scores["arm"] == "", "proposals", scores["arm"]),
                      timepoint=scores["timepoint"].astype(str))
    table = s.pivot_table(index=["test_data", "group", "timepoint", "n_true"], columns="source",
                          values="f1", aggfunc="mean", sort=False)
    return table[["A1", "A2", "proposals"]].round(3)


def figure_5c(scores, arm="A2"):
    """Figure 5c: F1 per treatment; bars the mean of the three runs, dots the single runs."""
    s = scores[scores["arm"] == arm]
    bars = [("DMSO", s[(s["test_data"].str.startswith("patches")) & (s["group"] == "DMSO")])]
    bars += [("bosutinib", s[(s["test_data"].str.startswith("patches")) & (s["group"] == "bosutinib")])]
    frames = s[s["test_data"].str.startswith("flavopiridol")]
    bars += [(f"{4 * int(t)} h", frames[frames["timepoint"] == t]) for t in sorted(frames["timepoint"].unique(), key=int)]
    fig, ax = plt.subplots(figsize=(4.5, 2.4), layout="constrained")
    xs = [0, 1, 2.4, 3.4, 4.4]
    for x, (name, part) in zip(xs, bars):
        f1 = part["f1"].to_numpy()
        ax.bar(x, f1.mean(), width=0.62, color="#1c1e54")
        ax.scatter(x + np.linspace(-0.14, 0.14, len(f1)), f1, s=14, color="#e6a323", edgecolors="white", zorder=3)
        ax.text(x, f1.max() + 0.04, f"{f1.mean():.2f}", ha="center", fontsize=8)
    ax.set_xticks(xs, [f"{name}\n{part['n_true'].iloc[0]}" for name, part in bars])
    ax.set_ylim(0, 1.2)
    ax.set_ylabel(f"F1 (IoU {IOU})")
    ax.set_xlabel("annotated nuclei")
    ax.text(0.5, 1.12, "test patches", ha="center", fontsize=8)
    ax.text(3.4, 1.12, "flavopiridol fields", ha="center", fontsize=8)
    ax.set_title(f"Cellpose-SAM fine-tuned on automatic labels ({arm}), objects under {MIN_AREA} px left out",
                 fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def show_unit(annotation_id, references, predicted, source="A2__seed1", dataset=DATASET):
    """Phase contrast of one test unit with the outlines of the hand-reviewed (green) and predicted (magenta) nuclei."""
    from skimage.segmentation import find_boundaries

    with zipfile.ZipFile(dataset) as z:
        name = next(n for n in z.namelist() if n.endswith(f"/model_input/{annotation_id}.tif"))
        image = np.squeeze(tifffile.imread(io.BytesIO(z.read(name)))).astype(float)
    low, high = np.percentile(image, (1, 99.5))
    rgb = np.repeat(np.clip((image - low) / (high - low), 0, 1)[..., None], 3, axis=-1)
    rgb[find_boundaries(references[annotation_id], mode="thick")] = (0.2, 0.9, 0.3)
    rgb[find_boundaries(predicted[source, annotation_id], mode="thick")] = (0.95, 0.2, 0.8)
    fig, ax = plt.subplots(figsize=(7, 5.2), layout="constrained")
    ax.imshow(rgb)
    ax.set_title(f"{annotation_id}: hand-reviewed (green), {source} (magenta)", fontsize=9)
    ax.axis("off")
    return fig


def filter_effect(units, references, predicted, arm="A2", min_areas=(0, 10, 20, 50)):
    """Mean F1 of one arm and the number of annotated nuclei per group, for several size filters."""
    out = {}
    for m in min_areas:
        t = mean_per_arm(per_group(score_units(units, references, predicted, min_area=m))).reset_index()
        t = t.set_index(["test_data", "group", "timepoint"])
        out[(f"{m} px", "F1")] = t[arm]
        out[(f"{m} px", "nuclei")] = t["n_true"]
    return pd.DataFrame(out)
