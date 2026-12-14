# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Scoring the phase-contrast models against the hand-reviewed test subset (Figure 5c)
#
# The models of the paper find nuclei in phase contrast alone. The models are Cellpose-SAM, fine-tuned
# on automatic masks (Cellpose-SAM on the nuclear marker, not reviewed) of the training fields:
# arm A1 on the four DMSO wells, arm A2 on all eight wells, three runs each. The hand-reviewed
# masks of the test subset of the annotated dataset were used only to score the models.
#
# This notebook recomputes the scores of the paper from two files:
#
# - the dataset record on Zenodo (DOI 10.5281/zenodo.25129361): the hand-reviewed masks of the 60
#   test units (48 patches of 160 x 160 pixels at time points 2, 8 and 24, and 12 whole
#   flavopiridol fields at time points 4, 16 and 20) and the annotation table;
# - `scores/test_predictions.npz` in this repository: what the six models and the proposals
#   predicted for the same units. The models predicted on whole frames, cut to the patch
#   afterwards (`experiment/scripts/collect_test_predictions.py`); the models themselves are on
#   Zenodo (DOI 10.5281/zenodo.25164346).
#
# Rule: objects under 20 pixels (about 31 µm²) are left out of both the hand-reviewed and the
# predicted masks; a predicted nucleus matches an annotated one at IoU >= 0.5, one to one; F1 is
# computed from the counts summed over the units of a group. Needs no OMERO server and no GPU:
# `pixi run -e score jupyter lab`.

# %%
import scoring

scoring.download_dataset()
units = scoring.test_units()
references = scoring.reference_masks(units)
predicted = scoring.predictions()
units.groupby(["kind", "treatment", "timepoint"]).size()

# %% [markdown]
# ## F1 per run and group
#
# One row per run (and for the proposals) and group. `n_true` is the number of hand-reviewed
# nuclei of the group; the flavopiridol patches hold only 9, so the whole flavopiridol fields
# score that treatment.

# %%
counts = scoring.score_units(units, references, predicted)
scores = scoring.per_group(counts)
scores.to_csv("scores/model_scores_per_run.csv", index=False)
scores

# %% [markdown]
# ## Mean of the three runs per arm
#
# The numbers of the Results: the models score DMSO and bosutinib patches alike (F1 about 0.75),
# and fall on flavopiridol fields as the treatment goes on (time point t was imaged 4t hours
# after the first image). The proposals (Cellpose-SAM on the nuclear marker) agree with the
# review on DMSO and bosutinib, and also fall on flavopiridol fields, where the marker of dying
# cells stays bright.

# %%
scoring.mean_per_arm(scores)

# %% [markdown]
# ## Figure 5c

# %%
scoring.figure_5c(scores, arm="A2");

# %% [markdown]
# ## The 20 pixel rule
#
# Without it, slivers of nuclei cut by the patch edge count as missed or as false nuclei. The
# scores of arm A2 with no filter and with 10, 20 and 50 pixels: the rule changes the level a
# little, not the difference between the treatments.

# %%
scoring.filter_effect(units, references, predicted, arm="A2")

# %% [markdown]
# ## One flavopiridol field at time point 20
#
# Hand-reviewed nuclei in green and those of run A2__seed1 in magenta, on the phase-contrast image.

# %%
field = units[(units["kind"] == "frame") & (units["timepoint"] == 20)]["annotation_id"].iloc[0]
scoring.show_unit(field, references, predicted, source="A2__seed1");
