"""Draft figure for example 03: semi-automatic nuclei annotation on Incucyte plate 4176.

Reads only files in this folder:
  training_data_v4/            test patches (phase contrast, iRFP, reviewed labels)
  incucyte_nuclei_v4_proposals Cellpose-SAM proposals on iRFP, before review
  incucyte_nuclei_v4_proposal_vs_reviewed.csv   what the review changed
  results_v4/                  scores and predictions of the models trained on SURF Research Cloud
                               (copied from Research Drive, Projects/omero_annotate_ai_incucyte_v4)

Run: pixi run python 03_incucyte_semi_automatic/figure_v4.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from scipy.optimize import linear_sum_assignment
from skimage.measure import find_contours

HERE = Path(__file__).parent
DATA = HERE / "training_data_v4"
PROPOSALS = HERE / "incucyte_nuclei_v4_proposals"
RESULTS = HERE / "results_v4"
OUT = HERE / "figures"

# One test patch per cell line at 24 h in which the review changed something.
EXAMPLES = ["601989ea_24_0_0", "a922026d_24_0_0"]
EXAMPLE_RUN = "B__w25__seed0"
ARMS = {"A1": "automatic,\nDMSO wells", "A2": "automatic,\nall wells",
        "B": "automatic +\nreviewed", "Bctl": "automatic +\nunreviewed"}
ORANGE, BLUE, YELLOW, PINK, GREY = "#E69F00", "#56B4E9", "#F0E442", "#CC79A7", "#555555"
MM = 1 / 25.4


def stretch(image, low=1.0, high=99.8):
    """Display range from percentiles of the whole patch (linear, no gamma)."""
    lo, hi = np.percentile(image, [low, high])
    return np.clip((image.astype(float) - lo) / max(hi - lo, 1), 0, 1)


def iou_matrix(a, b):
    ia, ib = np.unique(a)[1:] if a.min() == 0 else np.unique(a), np.unique(b)[1:] if b.min() == 0 else np.unique(b)
    m = np.zeros((len(ia), len(ib)))
    for i, la in enumerate(ia):
        ma = a == la
        for lb in np.unique(b[ma]):
            if lb:
                mb = b == lb
                m[i, np.searchsorted(ib, lb)] = (ma & mb).sum() / (ma | mb).sum()
    return ia, ib, m


def unchanged_pairs(proposal, reviewed):
    """Labels of objects that are pixel-identical before and after the review."""
    ia, ib, m = iou_matrix(proposal, reviewed)
    if m.size == 0:
        return set(), set()
    r, c = linear_sum_assignment(-m)
    same = m[r, c] == 1
    return set(ia[r[same]]), set(ib[c[same]])


def outline(ax, labels, keep=None, **kw):
    for lab in np.unique(labels):
        if lab == 0 or (keep is not None and lab not in keep):
            continue
        for contour in find_contours(np.pad(labels == lab, 1).astype(float), 0.5):
            ax.plot(contour[:, 1] - 1, contour[:, 0] - 1, **kw)


def show(ax, image, cmap="gray"):
    ax.imshow(image, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    ax.set(xticks=[], yticks=[], xlim=(-0.5, image.shape[1] - 0.5), ylim=(image.shape[0] - 0.5, -0.5))


def pooled_f1(d):
    return 2 * d.tp.sum() / (d.n_true.sum() + d.n_pred.sum())


def patch_bootstrap(d, n=10_000, seed=0):
    """95 % interval of the pooled F1: seeds pooled, test patches resampled."""
    per = d.groupby("annotation_id")[["tp", "n_true", "n_pred"]].sum().to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(per), (n, len(per)))
    s = per[idx].sum(1)
    return np.percentile(2 * s[:, 0] / (s[:, 1] + s[:, 2]), [2.5, 97.5])


def main():
    plt.rcParams.update({"font.size": 7, "font.family": "sans-serif", "axes.linewidth": 0.6,
                         "pdf.fonttype": 42, "svg.fonttype": "none", "axes.spines.top": False,
                         "axes.spines.right": False, "xtick.major.width": 0.6, "xtick.labelsize": 6, "ytick.labelsize": 6, "ytick.major.width": 0.6})
    scores = pd.read_csv(RESULTS / "scores_per_patch.csv")
    review = pd.read_csv(HERE / "incucyte_nuclei_v4_proposal_vs_reviewed.csv")
    meta = review.set_index("annotation_id")

    fig = plt.figure(figsize=(180 * MM, 140 * MM), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[2.7, 1])
    axes = top.subplots(2, 4)
    titles = ["Phase contrast", "Nuclear marker (iRFP)", "Proposal and review", "Model on phase contrast"]
    for row, name in enumerate(EXAMPLES):
        phase = tifffile.imread(DATA / "test_input" / f"{name}.tif")
        irfp = tifffile.imread(DATA / "test_annotation_input" / f"{name}.tif")
        reviewed = tifffile.imread(DATA / "test_label" / f"{name}.tif")
        proposal = tifffile.imread(PROPOSALS / f"{name}.tif")
        predicted = tifffile.imread(RESULTS / "predictions" / EXAMPLE_RUN / f"{name}.tif")
        same_p, same_r = unchanged_pairs(proposal, reviewed)
        ax = axes[row]
        # iRFP: upper limit at the 99th percentile, so that a few bright dead cells do not hide the nuclei
        show(ax[0], stretch(phase)); show(ax[1], stretch(irfp, high=99)); show(ax[2], stretch(irfp, high=99)); show(ax[3], stretch(phase))
        outline(ax[2], proposal, keep=same_p, color="white", lw=0.5)
        outline(ax[2], proposal, keep=set(np.unique(proposal)) - same_p - {0}, color=ORANGE, lw=0.9, ls=(0, (2, 1)))
        outline(ax[2], reviewed, keep=set(np.unique(reviewed)) - same_r - {0}, color=BLUE, lw=0.9)
        outline(ax[3], reviewed, color=YELLOW, lw=0.6)
        outline(ax[3], predicted, color=PINK, lw=0.8, ls=(0, (2, 1)))
        m = meta.loc[name]
        ax[0].set_ylabel(f"{m.cellline.split('_')[0]}, {m.treatment}", fontsize=7)
        ax[0].plot([8, 58], [150, 150], color="white", lw=1.5, solid_capstyle="butt")
        ax[0].text(33, 146, "50 px", color="white", ha="center", va="bottom", fontsize=6)
        if row == 0:
            for a, t in zip(ax, titles):
                a.set_title(t, fontsize=7)
    handles = [plt.Line2D([], [], color="white", lw=0.8, label="proposal, kept"),
               plt.Line2D([], [], color=ORANGE, lw=0.9, ls=(0, (2, 1)), label="proposal, removed or redrawn"),
               plt.Line2D([], [], color=BLUE, lw=0.9, label="added or redrawn in review")]
    axes[1, 2].legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02), frameon=True, facecolor="#333333",
                      edgecolor="none", labelcolor="white", fontsize=5.5, handlelength=1.6, borderpad=0.4)
    handles = [plt.Line2D([], [], color=YELLOW, lw=0.8, label="reviewed nuclei"),
               plt.Line2D([], [], color=PINK, lw=0.9, ls=(0, (2, 1)), label="prediction")]
    axes[1, 3].legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02), frameon=True, facecolor="#333333",
                      edgecolor="none", labelcolor="white", fontsize=5.5, handlelength=1.6, borderpad=0.4)
    top.text(0.005, 0.985, "a", fontsize=9, fontweight="bold", va="top")

    ax_b, ax_c, ax_d = bottom.subplots(1, 3, width_ratios=[1, 1.5, 1.2])

    # b: what the review changed, all 64 patches
    order = ["training", "validation", "test"]
    tot = review.groupby("category")[["proposed", "removed", "added", "changed", "final"]].sum().loc[order]
    patches_changed = review.assign(c=review.changed > 0).groupby("category").c.agg(["sum", "size"]).loc[order]
    y = np.arange(len(order))
    kept = tot.proposed - tot.removed
    ax_b.barh(y, kept, color="#BBBBBB", label="proposals kept")
    ax_b.barh(y, tot.removed, left=kept, color=ORANGE, hatch="////", edgecolor="white", lw=0, label="removed")
    ax_b.barh(y, tot.added, left=tot.proposed + 4, color=BLUE, label="added")
    for i, cat in enumerate(order):
        ax_b.text(tot.proposed[cat] + tot.added[cat] + 12, i,
                  f"{patches_changed.loc[cat, 'sum']} of {patches_changed.loc[cat, 'size']}\npatches edited",
                  va="center", fontsize=5.5, color=GREY)
    ax_b.set(yticks=y, yticklabels=order, xlabel="Nuclei", xlim=(0, tot.proposed.max() * 1.45))
    ax_b.invert_yaxis()
    ax_b.legend(frameon=False, fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, 1.32), ncols=3,
                handlelength=1.2, columnspacing=0.8)
    ax_b.set_title("b", loc="left", fontweight="bold", fontsize=9, x=-0.35, y=1.12)

    # c: F1 on the 32 reviewed test patches
    s = scores[(scores["mode"] == "full") & (scores.split == "test") & scores.hand_weight.fillna(0).isin([0, 0.25])]
    prop = scores[(scores["mode"] == "proposal") & (scores.split == "test")]
    for i, arm in enumerate(ARMS):
        d = s[s.arm == arm]
        lo, hi = patch_bootstrap(d)
        ax_c.plot([i, i], [lo, hi], color=GREY, lw=0.8, zorder=1)
        per_seed = d.groupby("seed").apply(pooled_f1, include_groups=False)
        ax_c.scatter(i + np.linspace(-0.12, 0.12, len(per_seed)), per_seed, s=9, color="#0072B2", zorder=3, lw=0)
        ax_c.plot([i - 0.25, i + 0.25], [pooled_f1(d)] * 2, color="black", lw=1, zorder=2)
    ax_c.axhline(pooled_f1(prop), color=GREY, lw=0.8, ls="--")
    ax_c.text(len(ARMS) - 0.45, pooled_f1(prop) - 0.02, "proposals on iRFP,\nbefore review", ha="right", va="top",
              fontsize=5.5, color=GREY)
    ax_c.set(xticks=range(len(ARMS)), xlim=(-0.5, len(ARMS) - 0.5), ylim=(0, 1),
             ylabel="F1 at IoU 0.5\n(32 test patches, 452 nuclei)")
    ax_c.set_xticklabels(ARMS.values(), fontsize=5.5)
    ax_c.set_title("c", loc="left", fontweight="bold", fontsize=9, x=-0.3, y=1.12)

    # d: the same, per test patch (seeds pooled), B against its control
    per = s.groupby(["arm", "annotation_id"])[["tp", "n_true", "n_pred"]].sum()
    per["f1"] = 2 * per.tp / (per.n_true + per.n_pred)
    b, ctl = per.loc["B"], per.loc["Bctl"]
    ok = (b.n_true >= 3 * 5)  # patches with at least 5 nuclei (x 3 seeds); F1 of fewer is too coarse to show
    ax_d.plot([0, 1], [0, 1], color=GREY, lw=0.6, ls="--")
    ax_d.scatter(ctl.f1[ok], b.f1[ok], s=4 + b.n_true[ok] / 3 / 2, facecolor="none", edgecolor="#0072B2", lw=0.7)
    ax_d.set(xlim=(0.3, 1), ylim=(0.3, 1), aspect="equal", xlabel="F1, automatic + unreviewed",
             ylabel="F1, automatic + reviewed")
    ax_d.text(0.98, 0.03, f"{int(ok.sum())} test patches\nwith 5 or more nuclei", transform=ax_d.transAxes,
              ha="right", va="bottom", fontsize=5.5, color=GREY)
    ax_d.set(xticks=[0.4, 0.6, 0.8, 1.0], yticks=[0.4, 0.6, 0.8, 1.0])
    ax_d.set_title("d", loc="left", fontweight="bold", fontsize=9, x=-0.3, y=1.12)

    OUT.mkdir(exist_ok=True)
    for ext in ["pdf", "png"]:
        fig.savefig(OUT / f"figure_incucyte_v4.{ext}", dpi=400, facecolor="white")
    print("written to", OUT)


if __name__ == "__main__":
    main()
