# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Phase-contrast time-lapse: which wells should be annotated?
#
# Two cell lines with a fluorescent nuclear marker (MDA-MB-231 iRFP and HCC iRFP) were imaged in an
# Incucyte in phase contrast and fluorescence, untreated (DMSO) or treated with flavopiridol or
# bosutinib. Nuclei were segmented automatically in the fluorescence channel and the masks were used
# as labels for the phase-contrast channel.
#
# Cellpose-SAM was fine-tuned on 24 images, taken either from DMSO wells only or from DMSO and
# treated wells, and tested on 576 images (three training runs each).
#
# **Status of the data in this folder.** `f1_per_run.csv` holds the F1 per training run, read back
# from the chart of the Globias poster (10 November 2026). The result table of the experiment is on
# the training workspace (`models_frames/frames.csv` of `project_incucyte_AI_segmentation`, branch
# `showcase-pipeline`) and replaces this file when it is exported. The runs of a group were sorted in
# the poster chart, so `run` is a rank and not a seed.

# %%
import matplotlib.pyplot as plt
import pandas as pd

runs = pd.read_csv("f1_per_run.csv")
treatments = ["DMSO", "bosutinib", "flavopiridol"]
runs.pivot_table(index="training_set", columns="test_treatment", values="f1", aggfunc="mean")[treatments].round(2)

# %% [markdown]
# F1 at an intersection over union of 0.5, per treatment of the test images. Markers are the three
# training runs, lines their mean.

# %%
arms = {"DMSO wells only": ("#1c1e54", "o"), "DMSO and treated wells": ("#dc9427", "s")}
fig, ax = plt.subplots(figsize=(5, 3), layout="constrained")
for k, (arm, (colour, marker)) in enumerate(arms.items()):
    for i, treatment in enumerate(treatments):
        values = runs[(runs.training_set == arm) & (runs.test_treatment == treatment)].f1.sort_values()
        x = i + (k - 0.5) * 0.3
        ax.hlines(values.mean(), x - 0.11, x + 0.11, color=colour, lw=1.5)
        ax.scatter([x - 0.05, x, x + 0.05], values, s=28, color=colour, marker=marker, edgecolors="white",
                   linewidths=0.5, zorder=3, label=arm if i == 0 else None)
ax.set(ylim=(0, 0.8), xlim=(-0.55, 2.55), xlabel="treatment of the test images", ylabel="F1 (IoU 0.5)")
ax.set_xticks(range(3), treatments)
ax.yaxis.grid(True, color="#d4d6de", lw=0.5)
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(title="training images from", frameon=False, loc="lower left")
plt.show()

# %% [markdown]
# For DMSO and bosutinib the two training sets give the same score. For flavopiridol, which changes
# the shape of the cells, the model trained on DMSO wells only scores 0.10 and the model trained on
# all conditions 0.32.
#
# ## Caveats
#
# - Each drug and cell line is one well, so treated test images are other fields of the wells that
#   gave the treated training images. DMSO test wells are fully held out.
# - The automatic labels are weakest for flavopiridol (fragmented nuclei; background fluorescence in
#   HCC), so absolute F1 is low there in every arm.
# - Planned: correct the automatic masks by hand in the review step of omero-annotate-ai for part of
#   the images, and report how many were changed.
