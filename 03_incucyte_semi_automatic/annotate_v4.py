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
# # Incucyte nuclei, set B: Cellpose-SAM proposes all patches, you review
#
# 1. Connect to OMERO.
# 2. Make the set `incucyte_nuclei_v4` (first run) or open it.
# 3. Split report: which field is training, validation or test. **Check it before going on**;
#    the models trained on automatic labels use the same fields.
# 4. Proposals: Cellpose-SAM segments the nuclear marker (iRFP) of every patch, without
#    napari. Recorded as the first session; a copy of every proposal is kept in
#    `incucyte_nuclei_v4_proposals/`, because a review replaces the mask on OMERO.
# 5. Review in napari (micro-SAM), a few patches at a time, test patches first. Remove
#    dead cells, add missed nuclei, fix outlines, then **Accept**. Recorded as review
#    sessions. Run the cell again for the next patches.
# 6. Export the phase-contrast patches with the reviewed labels.

# %%
import os
from pathlib import Path

import pandas as pd
import tifffile

from omero_annotate_ai import (
    TrainingSet,
    create_omero_connection_widget,
    export_training_set,
    load_config_from_yaml,
)
from omero_annotate_ai.annotators import MicroSamAnnotator
from omero_annotate_ai.trainingset import list_training_sets

# The model environments of napari-multi-segmenter (its ./setup.sh).
os.environ.setdefault(
    "SEGMENTER_ENVS", os.path.expanduser("~/Documents/GitHub/napari-multi-segmenter/envs")
)
from napari_multi_segmenter._widget import Presegmenter  # noqa: E402
from napari_multi_segmenter.models import defaults  # noqa: E402
from napari_multi_segmenter.provenance import describe  # noqa: E402

PROPOSALS = Path("incucyte_nuclei_v4_proposals")  # the masks as the model made them
REVIEWED = Path("incucyte_nuclei_v4_reviewed.txt")  # patches you have looked at
SPLIT_REPORT = Path("incucyte_nuclei_v4_split.csv")

# %%
connection = create_omero_connection_widget()
connection.display()  # host: omero.services.universiteitleiden.nl

# %% [markdown]
# ## The set
#
# Found by its `name` on the plate: the first run creates it, later runs open it.

# %%
conn = connection.get_connection()
config = load_config_from_yaml("incucyte_nuclei_v4.yaml")
existing = [s for s in list_training_sets(conn, "plate", 4176) if s.name == config.name]
if existing:
    ts = TrainingSet.open(existing[0].table_id, conn)  # the newest set with this name
else:
    ts = TrainingSet.create(config, conn)
print("table ID:", ts.table_id, "| patches:", len(ts.units()))

# %% [markdown]
# ## Split report
#
# Expect per well 1 training, 1 validation and 2 test fields, each at timepoints 8 and 24
# (64 patches: 16 / 16 / 32). The CSV goes to whoever trains the models on automatic
# labels, so that those models never see the validation and test fields.

# %%
units = pd.DataFrame(
    {
        "annotation_id": u.annotation_id,
        "well": u.well,
        "field": u.field,
        "cellline": u.well_metadata.get("cellline", ""),
        "treatment": u.well_metadata.get("treatment", ""),
        "timepoint": u.timepoint,
        "category": u.category,
    }
    for u in ts.units()
)
units.to_csv(SPLIT_REPORT, index=False)
fields = units.drop_duplicates(["well", "field"])
print(fields.pivot_table(index=["cellline", "treatment", "well"], columns="category",
                         values="field", aggfunc="count", fill_value=0))
print("\ntimepoints:", sorted(units.timepoint.unique()))
print(units.groupby("category").size())


# %% [markdown]
# ## Proposals (no napari)
#
# Cellpose-SAM (`cpsam_v2`, default settings) on iRFP: the same method that made the
# automatic labels of the first models. Safe to run again: only patches without a mask
# are done. The first patch takes about 20 s (model load), the rest under a second each.

# %%
class ProposalAnnotator:
    """Segments every patch of a batch with one model and keeps a copy of the result."""

    name = "cellpose-sam proposal"

    def __init__(self, model="cellpose4", **params):
        self.model = model
        self.params = {**defaults(model), **params}
        self.segmented_with = {}
        self._worker = Presegmenter()

    def annotate(self, batch):
        batch.mask_dir.mkdir(parents=True, exist_ok=True)
        PROPOSALS.mkdir(exist_ok=True)
        text = describe(self.model, self.params)
        result = {}
        for position, item in enumerate(batch.items):
            mask = self._worker.run(self.model, item.pixels.astype("float32"), self.params)
            path = batch.mask_dir / f"seg_{position:05}.tif"
            tifffile.imwrite(path, mask)
            tifffile.imwrite(PROPOSALS / f"{item.annotation_id}.tif", mask)
            result[item.annotation_id] = path
            self.segmented_with[item.annotation_id] = text
        return result

    def close(self):
        self._worker.close()


proposer = ProposalAnnotator()
try:
    n = ts.annotate(proposer, note="Automatic proposals: Cellpose-SAM cpsam_v2 on iRFP, not reviewed")
finally:
    proposer.close()
print(n, "patches proposed")

# %% [markdown]
# ## Review
#
# Opens the next `PORTION` patches you have not looked at, with the proposal as starting
# mask: test first, then validation, then training. Phase contrast is an extra layer;
# look at it for every object in the flavopiridol wells. Accept every patch, also when
# nothing needs changing: only accepted patches count as reviewed. Close napari to save.
# Run this cell again for the next portion.

# %%
PORTION = 16

seen = set(REVIEWED.read_text().split()) if REVIEWED.exists() else set()
order = {"test": 0, "validation": 1, "training": 2}
todo = sorted(
    (u for u in ts.units() if u.processed and not u.excluded and u.annotation_id not in seen),
    key=lambda u: (order[u.category], u.well, u.field, u.timepoint),
)
portion = [u.annotation_id for u in todo[:PORTION]]
print(len(seen), "reviewed,", len(todo), "to go; now:", len(portion))

if portion:
    session = ts.start_session(review=True, ids=portion)
    annotator = MicroSamAnnotator()
    try:
        while (batch := session.next_batch()) is not None:
            result = annotator.annotate(batch)
            report = session.commit(batch, result, segmented_with=annotator.segmented_with)
            session.release(batch)
            seen.update(report.committed, report.unchanged)
            REVIEWED.write_text("\n".join(sorted(seen)) + "\n")
            print("changed:", len(report.committed), "| unchanged:", len(report.unchanged),
                  "| failed:", len(report.failed), "| conflicts:", len(report.conflicts))
    except BaseException:
        session.finish(status="interrupted")
        raise
    session.finish("Review of Cellpose-SAM proposals: dead cells removed, missed nuclei added")

# %% [markdown]
# ## Training data
#
# Only when all 64 patches are reviewed. Phase-contrast patches (channel 1) with the
# reviewed labels, in `train_*`, `val_*` and `test_*` folders.

# %%
left = [u.annotation_id for u in ts.units() if u.processed and u.annotation_id not in seen]
assert not left, f"{len(left)} patches not reviewed yet"
export_training_set(ts.table_id, "training_data_v4", conn)

# %% [markdown]
# ## Describe the set for publication
#
# Writes the description of the set into its own folder (printed below), next to the images
# and masks: the Bioimage Annotation Schema documents (`annotation-set.yaml`,
# `annotation-records.csv`), `split-report.yaml` and an RO-Crate (`ro-crate-metadata.json`).
# That folder is what goes to the repository (Zenodo), together with `training_data_v4/`.
#
# Croissant and bioimage.io descriptions need more than the set has now: authors, the
# address of the published record and, for bioimage.io, a publication with a DOI. The
# cell says what is missing; fill it in with `ts.describe(...)` once the record exists,
# for example `ts.describe(url="https://doi.org/10.5281/zenodo.<number>")`, and run it again.

# %%
from bioimage_annotation_schema.bioimageio import BioimageioNotReady  # noqa: E402
from bioimage_annotation_schema.croissant import CroissantNotReady  # noqa: E402

# Every mask into the set's folder: a review on another computer, or after logging in
# under another server name, leaves part of them on OMERO only.
masks = [ts.saved_mask(u) for u in ts.units() if u.processed and not u.excluded]
print(sum(m is not None for m in masks), "of", len(masks), "masks in", ts.bundle_dir)

print("RO-Crate:", ts.write_ro_crate())
for write, not_ready in (
    (ts.write_croissant, CroissantNotReady),
    (ts.write_bioimageio_dataset, BioimageioNotReady),
):
    try:
        print(write())
    except not_ready as missing:
        print(missing)

# %% [markdown]
# ## BioImage Archive bundle
#
# Writes `bia_bundle/`, the folder for a submission to the BioImage Archive: the MIFA metadata
# (`metadata/`), the file lists, the annotated patches (`images/`, the iRFP channel that was
# drawn on) and the masks (`annotations/`). The patches and masks are downloaded from OMERO
# again and checked against the checksums recorded at annotation.
#
# The model input of this set is the phase-contrast channel, which the package does not put
# in the bundle. The phase-contrast patches of `training_data_v4/` are therefore added in
# `images_phase_contrast/`, with their own file list.
#
# MIFA needs more than the set has now: a version, a description and a funding statement of
# the study, and a link (or the address of the source data). The cell prints what is missing.
# Fill it in with `ts.describe(...)` below, which saves it locally and on OMERO, and run the
# export again. The export also needs the archive's metadata models:
# `pip install "git+https://github.com/BioImage-Archive/bia-mifa-models.git@v1.1.5"`.

# %%
# Fill in, remove the comment signs and run once.
# study = ts.config.study.model_dump(exclude_none=True)
# study.update(
#     description="...",          # what was imaged: cell lines, treatments, time points
#     funding_statement="...",    # as in the manuscript
# )
# ts.describe(
#     version="1",
#     study=study,
#     links=[{"url": "https://github.com/Leiden-Cell-Observatory/omero-annotate-ai-examples",
#             "description": "Notebooks and scripts"}],
# )

# %%
import shutil

from bioimage_annotation_schema.mifa import MifaNotReady
from omero_annotate_ai import prepare_bia_data_from_table
from omero_annotate_ai.schema_export import save_bia_package

BUNDLE = Path("bia_bundle")
SUBSET_FOLDER = {"training": "train", "validation": "val", "test": "test"}

stats = prepare_bia_data_from_table(conn, ts.table_id, "bia_staging", clean_existing=True)
print(stats["n_images"], "patches and", stats["n_masks"], "masks downloaded")
try:
    summary = save_bia_package(ts.config, stats["rows"], "bia_staging", BUNDLE, move_data=True)
except MifaNotReady as missing:
    print(missing)
else:
    # the phase-contrast patch of every annotated patch, from the training data export
    phase = BUNDLE / "images_phase_contrast"
    phase.mkdir(exist_ok=True)
    lines = ["Files\tannotated_image\tCategory\tChannel"]
    for row in stats["rows"]:
        source = (Path("training_data_v4") / f"{SUBSET_FOLDER[row.category]}_input"
                  / f"{row.annotation_id}.tif")
        shutil.copy2(source, phase / source.name)
        lines.append(f"images_phase_contrast/{source.name}\timages/{row.annotation_id}.tif"
                     f"\t{row.category}\tphase contrast")
    (BUNDLE / "file_list_phase_contrast.tsv").write_text("\n".join(lines) + "\n")
    print(summary["dir"], "|", len(lines) - 1, "phase-contrast patches added")
