"""Paired bootstrap over test patches for the v4 comparisons (uncertainty only, nothing is chosen with it).

Per arm, matched / labelled / predicted counts are summed over its seeds per patch; the 32 test patches are
resampled with replacement (the same draw for both arms of a pair) and pooled F1@0.5 recomputed. Reports the
observed difference and the 2.5-97.5 % interval. Full-frame mode only (the main numbers).

Writes results/v4/bootstrap_test.csv. Usage (biapy env): python scripts/v4_bootstrap.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from v4_models import RESULTS  # noqa: E402

PAIRS = [("A1", "A2"), ("B", "A2"), ("B", "Bctl"), ("Bctl", "A2"), ("Bnoflavo", "B")]
N = 10000


def main():
    s = pd.read_csv(RESULTS / "scores_per_patch.csv")
    s = s[(s.split == "test") & (s["mode"] == "full") & (s.hand_weight.fillna(0).isin([0, 0.25]))]
    per = s.groupby(["arm", "annotation_id"])[["tp", "n_true", "n_pred"]].sum()
    ids = sorted(s.annotation_id.unique())
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(ids), size=(N, len(ids)))
    rows = []
    for a, b in PAIRS:
        fa, fb = (per.loc[x].reindex(ids).to_numpy() for x in (a, b))
        f1 = lambda m, idx: 2 * m[idx, 0].sum(-1) / (m[idx, 1].sum(-1) + m[idx, 2].sum(-1))
        obs = f1(fa, np.arange(len(ids))) - f1(fb, np.arange(len(ids)))
        d = f1(fa, draws) - f1(fb, draws)
        lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append({"comparison": f"{a} - {b}", "f1_difference": round(obs, 4), "ci_low": round(lo, 4),
                     "ci_high": round(hi, 4), "share_above_0": round((d > 0).mean(), 3), "n_patches": len(ids)})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "bootstrap_test.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
