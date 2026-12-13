"""Paired bootstraps of the paper: models trained on the DMSO wells (A1) against all wells (A2).

Per arm, matched, labelled and predicted nuclei are summed over its three runs per unit; the units are
resampled with replacement (the same draw for both arms), and F1 at IoU 0.5 is computed from the
pooled counts; 10,000 draws, seed 0. Reports the observed difference A1 - A2 and the 2.5 to 97.5 %
interval.

  48 test patches (time points 2, 8 and 24)      unit: patch
  flavopiridol test fields, whole frames
    corrected by hand at time points 4, 16, 20   unit: field (4), per time point
    automatic iRFP masks at time points 1 to 36  unit: field (4), all time points of a field together

Reads the tables in ../results only. Usage: python scripts/paper_bootstrap.py (needs numpy and pandas).
"""
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"
N = 10000
COUNTS = ["tp", "n_true", "n_pred"]


def a1_minus_a2(scores, unit):
    per = scores.groupby(["arm", unit])[COUNTS].sum()
    ids = sorted(scores[unit].unique())
    draws = np.random.default_rng(0).integers(0, len(ids), size=(N, len(ids)))
    a1, a2 = (per.loc[arm].reindex(ids).to_numpy() for arm in ("A1", "A2"))

    def f1(m, idx):
        return 2 * m[idx, 0].sum(-1) / (m[idx, 1].sum(-1) + m[idx, 2].sum(-1))

    everything = np.arange(len(ids))
    diff = f1(a1, draws) - f1(a2, draws)
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {"f1_difference": round(f1(a1, everything) - f1(a2, everything), 3),
            "ci_low": round(lo, 3), "ci_high": round(hi, 3), "n_units": len(ids)}


def main():
    arms = ["A1", "A2"]
    t8_t24 = pd.read_csv(RESULTS / "patches_t8_t24/scores_per_patch.csv")
    t2 = pd.read_csv(RESULTS / "patches_t2/scores_t2.csv")
    cols = ["arm", "annotation_id", "split", "mode"] + COUNTS
    patches = pd.concat([t8_t24[cols], t2[cols]])
    patches = patches[(patches.split == "test") & (patches["mode"] == "full") & patches.arm.isin(arms)]

    hand = pd.read_csv(RESULTS / "flavopiridol_frames/scores.csv")
    hand = hand[hand.arm.isin(arms)]

    auto = pd.read_csv(RESULTS / "frames_automatic/scores_per_frame.csv")
    auto = auto[auto.arm.isin(arms) & (auto.treatment == "flavopiridol")]

    rows = [{"test": "48 test patches, time points 2, 8 and 24", **a1_minus_a2(patches, "annotation_id")}]
    for t in (4, 16, 20):
        rows.append({"test": f"flavopiridol frames corrected by hand, time point {t}",
                     **a1_minus_a2(hand[hand.timepoint == t], "annotation_id")})
    rows.append({"test": "flavopiridol frames, automatic masks, time points 1 to 36",
                 **a1_minus_a2(auto, "plate_file")})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "paper_bootstrap.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
