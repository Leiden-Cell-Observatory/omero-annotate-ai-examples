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
# 5. **Describe** the set: RO-Crate, Croissant, bioimage.io and a BioImage Archive submission.
#
# Every step is recorded in the set's annotation table and dataset document on OMERO.

# %%
from pathlib import Path

from omero_annotate_ai import (
    TrainingSet,
    create_omero_connection_widget,
    export_training_set,
    load_config_from_yaml,
)
from omero_annotate_ai.trainingset import list_training_sets

from helpers import (
    CellposeProposals,
    MicroSam1Annotator,
    add_phase_contrast,
    not_reviewed,
    review,
    split_report,
)

TRAINING_DATA = Path("training_data")

# %%
connection = create_omero_connection_widget()
connection.display()  # host: omero.services.universiteitleiden.nl

# %% [markdown]
# ## 1. The set
#
# The first run creates the set on the plate; later runs open it by its name.

# %%
conn = connection.get_connection()
config = load_config_from_yaml("incucyte_nuclei.yaml")
existing = [s for s in list_training_sets(conn, "plate", 4176) if s.name == config.name]
ts = TrainingSet.open(existing[0].table_id, conn) if existing else TrainingSet.create(config, conn)
print("table ID:", ts.table_id, "| patches:", len(ts.units()))

# %% [markdown]
# A third, early time point for every field: the same patch position, the same subset. The
# reason is stored in the dataset document.

# %%
if not any(u.timepoint == 2 for u in ts.units()):
    ts.add_units(
        list(dict.fromkeys(u.image_uri for u in ts.units())),
        timepoints=[2],
        reason="More nuclei per patch in the treated wells than at timepoints 8 and 24",
    )

# %% [markdown]
# Per treatment, the test patches hold only 9 flavopiridol nuclei: too few to score a model.
# The recorded treatment and subset select the flavopiridol test fields; they are added as
# whole planes: timepoint 4, before the cells die, and timepoints 16 and 20, while they die.
#
# What counts as a nucleus here: an intact nucleus, round or oval, visible in iRFP or clearly
# outlined in phase contrast. Fragments, debris and blebs are left out. Model predictions are
# never shown while correcting.

# %%
flavopiridol_test = sorted({r.image_uri for r in ts.rows
                            if r.category == "test" and r.well_metadata.get("treatment") == "flavopiridol"})
print(flavopiridol_test)
ts.add_units(   # units the set already has are skipped
    flavopiridol_test,
    timepoints=[16, 20, 4],
    whole_plane=True,
    reason="Only 9 annotated flavopiridol nuclei in the test patches; whole planes of the "
           "flavopiridol test fields before (timepoint 4) and while (16, 20) the cells die",
)

# %% [markdown]
# Check the division before annotating: per well 1 training, 1 validation and 2 test fields,
# each at timepoints 2, 8 and 24. `split_report.csv` goes to whoever trains models on
# automatic labels of the same plate, so that those never see validation and test fields.

# %%
units = split_report(ts)
print(units.drop_duplicates(["well", "field"]).pivot_table(
    index=["cellline", "treatment", "well"], columns="category",
    values="field", aggfunc="count", fill_value=0))
print(units.groupby(["timepoint", "category"]).size().unstack())

# %% [markdown]
# ## 2. Proposals
#
# Cellpose-SAM (`cpsam_v2`, default settings) on iRFP, without napari. Only patches without a
# mask are done.

# %%
proposer = CellposeProposals()
try:
    ts.annotate(proposer, note="Automatic proposals: Cellpose-SAM cpsam_v2 on iRFP, not reviewed")
finally:
    proposer.close()

# %% [markdown]
# ## 3. Review
#
# Opens the patches you have not accepted yet, test first, with the proposal as starting mask.
# Remove dead cells, add missed nuclei, fix outlines, and accept every patch, also when nothing
# needs changing. Masks are saved when a napari window closes. Run again to continue.

# %%
todo = not_reviewed(ts)
print(len(todo), "patches to review")
# the flavopiridol whole planes one time point at a time: 16 first, then 20, then 4
REVIEW_TIMEPOINT = 16
at = {u.annotation_id: u.timepoint for u in ts.units()}
todo = [a for a in todo if at[a] == REVIEW_TIMEPOINT]
print(len(todo), "to review at timepoint", REVIEW_TIMEPOINT)
review(ts, MicroSam1Annotator(), todo[:32],
       note="Review of Cellpose-SAM proposals: dead cells removed, missed nuclei added")

# %% [markdown]
# To open a patch again, name it: `review(ts, MicroSam1Annotator(), ["3862de46_2_0_0"], note="...")`.
#
# ## 4. Training data
#
# Phase-contrast patches (channel 1) with the reviewed masks, in `train_*`, `val_*` and `test_*`
# folders.

# %%
assert not not_reviewed(ts), "not all patches are reviewed yet"
export_training_set(ts.table_id, TRAINING_DATA, conn)

# %% [markdown]
# ## 5. Describe the set
#
# The description goes into the set's own folder, next to images and masks: the dataset document
# and annotation table of the Bioimage Annotation Schema, and from them an RO-Crate. Croissant and
# bioimage.io need the address of the published record (and, for bioimage.io, a publication):
# the cell says what is missing. Add it with `ts.describe(url=...)` and run again.

# %%
from bioimage_annotation_schema.bioimageio import BioimageioNotReady  # noqa: E402
from bioimage_annotation_schema.croissant import CroissantNotReady  # noqa: E402

for u in ts.units():  # every mask into the folder, also those reviewed on another computer
    ts.saved_mask(u)
print("RO-Crate:", ts.write_ro_crate())
for write, not_ready in ((ts.write_croissant, CroissantNotReady),
                         (ts.write_bioimageio_dataset, BioimageioNotReady)):
    try:
        print(write())
    except not_ready as missing:
        print(missing)

# %% [markdown]
# ### BioImage Archive
#
# `bia_bundle/`: the MIFA metadata, file lists, the annotated patches (iRFP) and the masks,
# downloaded from OMERO again and checked against their checksums. The phase-contrast patches,
# the model input, are added from the training data. MIFA asks for a version, a description and
# funding statement of the study, and a link; fill them in once with `ts.describe(...)`, e.g.
#
# ```python
# study = ts.config.study.model_dump(exclude_none=True)
# study.update(description="...", funding_statement="...")
# ts.describe(version="1", study=study, links=[{"url": "https://github.com/...", "description": "Notebooks"}])
# ```
#
# The export needs the archive's metadata models:
# `pip install "git+https://github.com/BioImage-Archive/bia-mifa-models.git@v1.1.5"`.

# %%
from bioimage_annotation_schema.mifa import MifaNotReady  # noqa: E402
from omero_annotate_ai import prepare_bia_data_from_table  # noqa: E402
from omero_annotate_ai.schema_export import save_bia_package  # noqa: E402

stats = prepare_bia_data_from_table(conn, ts.table_id, "bia_staging", clean_existing=True)
try:
    summary = save_bia_package(ts.config, stats["rows"], "bia_staging", "bia_bundle", move_data=True)
except MifaNotReady as missing:
    print(missing)
else:
    n = add_phase_contrast("bia_bundle", stats["rows"], TRAINING_DATA)
    print(summary["dir"], "|", stats["n_masks"], "masks |", n, "phase-contrast patches")
