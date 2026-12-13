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
# # Nuclei in phase-contrast time-lapse images: proposals by Cellpose-SAM, reviewed by hand
#
# An annotated dataset from an Incucyte plate in OMERO, made and described with omero-annotate-ai:
#
# 1. **Make the set** from `incucyte_nuclei.yaml`: which wells, time points and patches, and how
#    the fields are divided into training, validation and test subsets.
# 2. **Proposals**: Cellpose-SAM segments the nuclear marker (iRFP) of every patch.
# 3. **Review** in napari (micro-SAM), with phase contrast shown next to the marker.
# 4. **Export** the phase-contrast patches with their masks, for training.
# 5. **Describe** the set as an RO-Crate and in Croissant.
#
# Every step is recorded in the set's annotation table and dataset document on OMERO.

# %%
from omero_annotate_ai import (
    TrainingSet,
    create_omero_connection_widget,
    export_training_set,
    load_config_from_yaml,
)
from omero_annotate_ai.trainingset import list_training_sets

from helpers import CellposeProposals, MicroSam1Annotator, not_reviewed, review, split_report

# %%
connection = create_omero_connection_widget()
connection.display()

# %% [markdown]
# ## 1. The set
#
# The first run creates the set on the plate; later runs open it by its name.

# %%
conn = connection.get_connection()
config = load_config_from_yaml("incucyte_nuclei.yaml")
existing = [s for s in list_training_sets(conn, "plate", 4176) if s.name == config.name]
ts = TrainingSet.open(existing[0].table_id, conn) if existing else TrainingSet.create(config, conn)

# %% [markdown]
# Two additions, each with its reason stored in the dataset document (units the set already has
# are skipped): a patch at time point 2 for every field, at the same position and in the same
# subset; and the whole frames of the flavopiridol test fields at time points 4, 16 and 20,
# because the test patches hold few flavopiridol nuclei.
#
# A nucleus here is intact, round or oval, and visible in iRFP or clearly outlined in phase
# contrast; fragments, debris and blebs are left out.

# %%
fields = list(dict.fromkeys(u.image_uri for u in ts.units()))
ts.add_units(fields, timepoints=[2],
             reason="More nuclei per patch in the treated wells than at timepoints 8 and 24")

flavopiridol_test = sorted({r.image_uri for r in ts.rows
                            if r.category == "test" and r.well_metadata.get("treatment") == "flavopiridol"})
ts.add_units(flavopiridol_test, timepoints=[4, 16, 20], whole_plane=True,
             reason="Only 9 annotated flavopiridol nuclei in the test patches; whole planes of the "
                    "flavopiridol test fields before (timepoint 4) and while (16, 20) the cells die")

# %% [markdown]
# The division into subsets, per well: one training, one validation and two test fields.
# `split_report.csv` is written next to the notebook, for training on automatic labels of the
# same plate without touching validation and test fields.

# %%
split_report(ts).drop_duplicates(["well", "field"]).pivot_table(
    index=["cellline", "treatment", "well"], columns="category",
    values="field", aggfunc="count", fill_value=0)

# %% [markdown]
# ## 2. Proposals
#
# Cellpose-SAM (`cpsam_v2`, default settings) on iRFP, without napari, for every unit without a
# mask.

# %%
proposer = CellposeProposals()
ts.annotate(proposer, note="Automatic proposals: Cellpose-SAM cpsam_v2 on iRFP, not reviewed")
proposer.close()

# %% [markdown]
# ## 3. Review
#
# Opens the units not accepted yet, test first, with the proposal as starting mask. Remove dead
# cells, add missed nuclei, fix outlines, and accept every unit, also when nothing needs changing.
# Masks are saved when a napari window closes; run the cell again to continue.

# %%
review(ts, MicroSam1Annotator(), not_reviewed(ts),
       note="Review of Cellpose-SAM proposals: dead cells removed, missed nuclei added")

# %% [markdown]
# ## 4. Training data
#
# Phase-contrast patches (channel 1) with the reviewed masks, in `train_*`, `val_*` and `test_*`
# folders.

# %%
export_training_set(ts.table_id, "training_data", conn)

# %% [markdown]
# ## 5. Describe the set
#
# The dataset document and annotation table of the Bioimage Annotation Schema go into the set's
# own folder, next to images and masks, and from them an RO-Crate and a Croissant description.

# %%
for unit in ts.units():  # every mask into the folder, also those reviewed on another computer
    ts.saved_mask(unit)
ts.write_ro_crate()
ts.write_croissant()
