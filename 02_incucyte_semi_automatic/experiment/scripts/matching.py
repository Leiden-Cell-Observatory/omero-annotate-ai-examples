"""Matching of predicted to true nuclei (numpy + scipy only, so every env can import it).

match(): one-to-one Hungarian matching on IoU; a pair counts when IoU >= t.
centroid_tp(): labelled nuclei hit by a predicted centroid, each once.
prf(): precision, recall, F1 and AP = TP / (TP + FP + FN) from the counts.
"""
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "training_data"
THRESHOLDS = (0.3, 0.5, 0.75)


def iou_matrix(gt, pred):
    g = gt.ravel().astype(np.int64)
    p = pred.ravel().astype(np.int64)
    gi, g_inv = np.unique(g, return_inverse=True)
    pi, p_inv = np.unique(p, return_inverse=True)
    inter = np.zeros((len(gi), len(pi)), np.int64)
    np.add.at(inter, (g_inv, p_inv), 1)
    area_g = inter.sum(1, keepdims=True)
    area_p = inter.sum(0, keepdims=True)
    iou = inter / np.maximum(area_g + area_p - inter, 1)
    return iou[gi > 0][:, pi > 0]


def match(gt, pred, t):
    iou = iou_matrix(gt, pred)
    n_true, n_pred = iou.shape
    if n_true == 0 or n_pred == 0:
        return 0, n_true, n_pred, []
    cost = -np.where(iou >= t, iou, 0.0)  # maximise total IoU among pairs above t
    r, c = linear_sum_assignment(cost)
    ok = iou[r, c] >= t
    return int(ok.sum()), n_true, n_pred, list(iou[r, c][ok])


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


def prf(tp, n_true, n_pred):
    fp, fn = n_pred - tp, n_true - tp
    p = tp / n_pred if n_pred else np.nan
    r = tp / n_true if n_true else np.nan
    f1 = 2 * tp / (n_true + n_pred) if (n_true + n_pred) else np.nan
    ap = tp / (tp + fp + fn) if (tp + fp + fn) else np.nan
    return p, r, f1, ap
