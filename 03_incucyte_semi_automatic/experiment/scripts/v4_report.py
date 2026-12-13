"""Summary tables and figure of the v4 experiment, from results/v4/scores_per_patch.csv.

Per run (and for the proposals) and per group of patches: matched nuclei at IoU 0.5, labelled and
predicted counts, precision, recall, F1, predicted / labelled, predicted objects per patch.
Groups: all, per treatment, per cell line, per cell line x treatment, patches without nuclei.
Then mean, sd and n over seeds per arm (and hand weight) and mode.

Writes results/v4/summary_per_run.csv, summary_by_arm.csv, table_<split>_<mode>.md and
figures/v4_<split>_<mode>.png. Usage (biapy env, which has pandas): python scripts/v4_report.py [--split test]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from v4_models import RESULTS  # noqa: E402
from matching import PROJECT  # noqa: E402

MAIN = [("A1", 0.0), ("A2", 0.0), ("B", 0.25), ("Bctl", 0.25)]
LABEL = {"A1": "A1", "A2": "A2", "B": "B", "Bctl": "B-control", "Bnoflavo": "B no flavo"}
CELL = {"HCC_iRFP": "HCC", "MDA_iRFP": "MDA"}


def groups(df):
    yield "all", df
    for t in ("DMSO", "bosutinib", "flavopiridol"):
        yield t, df[df.treatment == t]
    for c in sorted(df.cellline.unique()):
        yield CELL[c], df[df.cellline == c]
    for c in sorted(df.cellline.unique()):
        for t in ("DMSO", "bosutinib", "flavopiridol"):
            yield f"{CELL[c]} {t}", df[(df.cellline == c) & (df.treatment == t)]
    yield "no nuclei", df[df.n_true == 0]


def per_run(scores):
    rows = []
    keys = ["split", "run", "arm", "hand_weight", "seed", "mode"]
    for k, df in scores.groupby(keys, dropna=False, sort=False):
        for g, sel in groups(df):
            tp, nt, npred = sel.tp.sum(), sel.n_true.sum(), sel.n_pred.sum()
            rows.append(dict(zip(keys, k), group=g, n_patches=len(sel), n_true=nt, n_pred=npred, tp=tp,
                             precision=tp / npred if npred else np.nan, recall=tp / nt if nt else np.nan,
                             f1=2 * tp / (nt + npred) if nt + npred else np.nan,
                             count_ratio=npred / nt if nt else np.nan, pred_per_patch=npred / len(sel)))
    return pd.DataFrame(rows)


def by_arm(runs):
    keys = ["split", "arm", "hand_weight", "mode", "group", "n_patches", "n_true"]
    metrics = ["f1", "precision", "recall", "count_ratio", "pred_per_patch"]
    agg = runs.groupby(keys, dropna=False, sort=False)[metrics].agg(["mean", "std", "count"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg = agg.rename(columns={"f1_count": "n_seeds"})
    agg = agg.drop(columns=[c for c in agg.columns if c.endswith("_count")])
    return agg.reset_index()


def cell(row, metric, digits=3):
    m, s = row[f"{metric}_mean"], row[f"{metric}_std"]
    if np.isnan(m):
        return "-"
    return f"{m:.{digits}f}" if np.isnan(s) else f"{m:.{digits}f} ± {s:.{digits}f}"


def table(arms, split, mode):
    """Markdown: arms x groups; F1 mean ± sd (n seeds), objects per patch for flavopiridol / no-nuclei."""
    sel = arms[(arms.split == split) & (arms["mode"].isin([mode, "proposal"]))]
    cols = ["all", "DMSO", "bosutinib", "HCC", "MDA"] + [f"{c} {t}" for c in ("HCC", "MDA") for t in ("DMSO", "bosutinib")]
    header = sel[sel.arm == "proposals"].set_index("group")
    head = ["model (seeds)"] + [f"{c} F1 (n={int(header.loc[c, 'n_true'])})" for c in cols]
    head += [f"flavopiridol F1 (n={int(header.loc['flavopiridol', 'n_true'])})",
             f"flavopiridol objects / patch ({int(header.loc['flavopiridol', 'n_patches'])} patches)",
             f"no-nuclei objects / patch ({int(header.loc['no nuclei', 'n_patches'])} patches)", "pred / labelled (all)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    order = MAIN + sorted({(a, w) for a, w in zip(sel.arm, sel.hand_weight) if (a, w) not in MAIN and a != "proposals"}) + [("proposals", None)]
    for arm, w in order:
        r = sel[(sel.arm == arm) & ((sel.hand_weight == w) if w is not None else True)].set_index("group")
        if r.empty:
            continue
        name = "proposals (uncorrected automatic labels)" if arm == "proposals" else f"{LABEL[arm]}" + (f" w{w:.2f}" if w else "")
        n = "" if arm == "proposals" else f" ({int(r.loc['all', 'n_seeds'])})"
        vals = [cell(r.loc[c], "f1") for c in cols] + [cell(r.loc["flavopiridol"], "f1"),
                cell(r.loc["flavopiridol"], "pred_per_patch", 2), cell(r.loc["no nuclei"], "pred_per_patch", 2),
                cell(r.loc["all"], "count_ratio", 2)]
        lines.append(f"| {name}{n} | " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def table_seeds(runs, split, mode):
    """Markdown: one row per run (every seed), F1 with precision / recall for all patches, F1 per group."""
    sel = runs[(runs.split == split) & (runs["mode"].isin([mode, "proposal"]))]
    cols = ["DMSO", "bosutinib", "HCC", "MDA"] + [f"{c} {t}" for c in ("HCC", "MDA") for t in ("DMSO", "bosutinib")]
    head = ["run", "all F1", "precision", "recall", "pred / labelled"] + [f"{c} F1" for c in cols] + \
           ["flavopiridol F1", "flavopiridol objects / patch", "no-nuclei objects / patch"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    rank = {a: i for i, (a, _) in enumerate(MAIN)}
    first = sel.drop_duplicates("run")
    keys = sorted(zip(first.run, first.arm, first.hand_weight, first.seed),
                  key=lambda k: (k[1] == "proposals", rank.get(k[1], 9), str(k[2]), str(k[3])))
    f = lambda v, d=3: "-" if pd.isna(v) else f"{v:.{d}f}"
    for run, *_ in keys:
        r = sel[sel.run == run].set_index("group")
        a = r.loc["all"]
        vals = [f(a.f1), f(a.precision), f(a.recall), f"{int(a.n_pred)} / {int(a.n_true)}"] + [f(r.loc[c].f1) for c in cols]
        vals += [f(r.loc["flavopiridol"].f1), f(r.loc["flavopiridol"].pred_per_patch, 2), f(r.loc["no nuclei"].pred_per_patch, 2)]
        lines.append(f"| {run} | " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def figure(runs, split, mode, path):
    panels = ["all", "DMSO", "bosutinib", "HCC", "MDA", "flavopiridol", "no nuclei"]
    sel = runs[(runs.split == split)]
    fig, axes = plt.subplots(1, len(panels), figsize=(2.1 * len(panels), 3.0), sharey=False)
    ink, mark, ref = "#191919", "#257de0", "#666666"
    for ax, g in zip(axes, panels):
        prop = sel[(sel.arm == "proposals") & (sel.group == g)].iloc[0]
        metric = "pred_per_patch" if g in ("flavopiridol", "no nuclei") else "f1"
        for i, (arm, w) in enumerate(MAIN):
            v = sel[(sel.arm == arm) & (sel.hand_weight == w) & (sel["mode"] == mode) & (sel.group == g)][metric].to_numpy()
            if len(v):
                ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, s=22, color=mark, zorder=3, linewidths=0)
                ax.hlines(v.mean(), i - 0.28, i + 0.28, color=ink, lw=2, zorder=4)
        ax.axhline(prop[metric], color=ref, lw=1, ls="--", zorder=1)
        ax.set_xticks(range(len(MAIN)), [LABEL[a] for a, _ in MAIN], rotation=45, ha="right", fontsize=8)
        title = f"{g}\nobjects / patch ({int(prop.n_patches)} patches)" if metric == "pred_per_patch" else f"{g}\nF1@0.5 (n={int(prop.n_true)} nuclei)"
        ax.set_title(title, fontsize=8, color=ink)
        ax.tick_params(axis="y", labelsize=8, colors=ref)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#bbbbbb")
        if metric == "f1":
            lo = min(sel[(sel["mode"] == mode) & (sel.group == g)][metric].min(), prop[metric])
            ax.set_ylim(max(0, lo - 0.05), 1.0)
        else:
            ax.set_ylim(0, max(1.0, ax.get_ylim()[1]))  # counts per patch: at least 0-1, so one object is not blown up
    fig.text(0.01, 0.01, f"{split} patches, prediction on {'the full frame, cropped' if mode == 'full' else 'the 160 px patch'}; "
             "dots = seeds, bar = mean, dashed = uncorrected proposals vs corrected masks", fontsize=7, color=ref)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["val", "test"])
    args = ap.parse_args()
    scores = pd.read_csv(RESULTS / "scores_per_patch.csv")
    runs = per_run(scores)
    runs.to_csv(RESULTS / "summary_per_run.csv", index=False)
    arms = by_arm(runs)
    arms.to_csv(RESULTS / "summary_by_arm.csv", index=False)
    for mode in ("full", "patch"):
        md = table(arms, args.split, mode)
        md += "\nEvery run (all seeds):\n\n" + table_seeds(runs, args.split, mode)
        (RESULTS / f"table_{args.split}_{mode}.md").write_text(md)
        figure(runs, args.split, mode, PROJECT / "figures" / f"v4_{args.split}_{mode}.png")
        print(f"## {args.split}, {mode}\n{md}")


if __name__ == "__main__":
    main()
