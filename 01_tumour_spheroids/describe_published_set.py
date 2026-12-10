# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Tumour spheroids: describing a published training set afterwards
#
# The training data of Haspels et al. 2026 (Communications Medicine 6:94,
# [doi:10.1038/s43856-025-01359-8](https://doi.org/10.1038/s43856-025-01359-8)) are published on
# Zenodo ([10.5281/zenodo.14832406](https://doi.org/10.5281/zenodo.14832406), CC-BY 4.0): brightfield
# images of tumour spheroids with instance masks made in micro-SAM. The record has no description of
# how the images were chosen, annotated and divided.
#
# This notebook writes that description in the Bioimage Annotation Schema, without changing the
# published files:
#
# 1. download and unpack the two archives of the record;
# 2. make an inventory of the images and masks from the file names;
# 3. write the description of the set and one record per image;
# 4. validate it, and write it out as an RO-Crate, a Croissant description and a bioimage.io dataset
#    description.
#
# What was not recorded when the set was made is left out and listed at the end.

# %%
import csv
import hashlib
import json
import re
import subprocess
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from bioimage_annotation_schema import parse_records, parse_set, write_records, write_set
from bioimage_annotation_schema.io import check_documents

RECORD = "https://zenodo.org/records/14832406"
DOI = "https://doi.org/10.5281/zenodo.14832406"
DATA = Path("data")                     # not tracked in git
DATA.mkdir(exist_ok=True)

# %% [markdown]
# ## 1. Download the published record
#
# Two archives, about 260 MB together. They are downloaded once and unpacked next to each other.

# %%
for group in ("sensitive", "resistant"):
    archive = DATA / f"{group}_training_data.zip"
    if not archive.exists():
        print("downloading", archive.name)
        urllib.request.urlretrieve(f"{RECORD}/files/{archive.name}?download=1", archive)
    folder = DATA / archive.stem
    if not folder.exists():
        with zipfile.ZipFile(archive) as z:
            z.extractall(folder)
print(sorted(p.name for p in DATA.iterdir()))

# %% [markdown]
# ## 2. Inventory
#
# Tumour model, day and mold are in the file names. For every image we read its size and count the
# labelled spheroids in its mask.

# %%
NAME = re.compile(r"^(?P<model>C[SR][0-9A-B-]+)_d(?P<day>\d+)_(?P<mold>\d+)_(?P<original>.+)\.tif$")
rows = []
for group in ("sensitive", "resistant"):
    for split in ("training", "validation"):
        images = DATA / f"{group}_training_data" / f"{group}_{split}_input"
        masks = DATA / f"{group}_training_data" / f"{group}_{split}_labels"
        for f in sorted(images.glob("*.tif")):
            m = NAME.match(f.name)
            image, mask = tifffile.imread(f), tifffile.imread(masks / f.name)
            rows.append(dict(
                file=f.name, response=group, published_split=split, model=m["model"], day=int(m["day"]),
                mold=int(m["mold"]), width=image.shape[-1], height=image.shape[-2],
                mask_dtype=str(mask.dtype), n_spheroids=len(np.unique(mask[mask > 0])),
                input_path=str(f.relative_to(DATA)), mask_path=str((masks / f.name).relative_to(DATA))))
inventory = pd.DataFrame(rows)
inventory.to_csv(DATA / "metadata.csv", index=False)
print(len(inventory), "images,", inventory.n_spheroids.sum(), "spheroids")
inventory.groupby(["response", "model", "published_split"]).agg(images=("file", "size"),
                                                                 spheroids=("n_spheroids", "sum")).unstack()

# %% [markdown]
# The design is 8 tumour models x 3 days x 4 molds x 2 images. Of the two images of one model, day and
# mold, one is in the training folder and one in the validation folder:

# %%
per_combination = inventory.groupby(["model", "day", "mold"]).published_split.agg(lambda s: tuple(sorted(s)))
print(per_combination.value_counts().to_string())
print("days:", sorted(inventory.day.unique()), "| molds:", sorted(inventory.mold.unique()))
print("empty masks:", inventory.loc[inventory.n_spheroids == 0, "file"].tolist())
print("mask data types:", inventory.mask_dtype.value_counts().to_dict())

# %% [markdown]
# So every combination of model, day and mold is on both sides of the published split, and there is
# no test set. This is what the description records as the split and its rationale.
#
# ## 3. The description of the set
#
# The annotation set says what the set is, how the annotations were made and how the data are
# divided. Only what the paper, the record and the original analysis code state is filled in.

# %%
annotation_set = {
    "schema_version": "0.1.0",
    "name": "spheroid-brightfield-masks",
    "description": "Instance masks of tumour spheroids in brightfield images, made to fine-tune micro-SAM "
                   "(Haspels et al. 2026). Description written afterwards from the published record.",
    "created": "2025-02-07T00:00:00+00:00",
    "license": "CC-BY-4.0",
    "version": "1.0.0",
    "url": DOI,                        # where the set itself is published
    "authors": [{"first_name": f, "last_name": l, **({"roles": r} if r else {})} for f, l, r in (
        ("Ben", "Haspels", ["experimentalist", "data collector"]), ("Maarten W.", "Paul", ["annotator"]),
        ("Jayant", "Jagessar Tewari", None), ("Mieke", "Bavelaar", None), ("Jos", "Jonkers", None),
        ("Roland", "Kanaar", None), ("Dik C.", "van Gent", None), ("Maayke", "Kuijten", ["project manager"]))],
    "links": [{"url": "https://github.com/maartenpaul/spheroidAnalysis", "description": "Analysis code"}],
    "ai_models_trained": [DOI],
    "keywords": ["spheroids", "brightfield microscopy", "instance segmentation", "breast cancer", "micro-SAM"],
    "study": {
        "title": "High-throughput spheroid-based assay for functional breast cancer precision medicine "
                 "facilitated by deep learning",
        "description": "Spheroids of eight tumour models (four sensitive, four resistant), imaged in brightfield "
                       "on day 0, 4 and 7, in four molds per model.",
        "publications": [{
            "title": "High-throughput spheroid-based assay for functional breast cancer precision medicine "
                     "facilitated by deep learning",
            "authors": "Haspels B, Paul MW, Jagessar Tewari J, Bavelaar M, Komar ZM, Jonkers J, Kanaar R, "
                       "van Gent DC, Kuijten MMP",
            "doi": "https://doi.org/10.1038/s43856-025-01359-8", "year": 2026}],
        "imaging_method": "bright-field microscopy",
    },
    "source_dataset": {
        "description": "Brightfield images of spheroids (8-bit, converted from RGB), in two zip files of the record",
        "identifier": "10.5281/zenodo.14832406", "url": RECORD},
    "methodology": {
        "overview": "Instance masks of spheroids: the annotator drew a rectangle around each spheroid in the "
                    "micro-SAM napari plugin and the predicted mask was saved.",
        "annotation_types": ["segmentation_mask"],
        "mask_kind": "instance",
        "method": "semi_automatic",
        "criteria": "Spheroids in the image, each segmented from a rectangle prompt. Rules for which objects "
                    "to include were not recorded.",
        # the SAM model that made the proposals is not in the record
        "tools": [{"name": "micro-sam", "version": "1.0.1", "mode": "interactive"}],
        "annotators": [{"first_name": "Maarten W.", "last_name": "Paul"}],
    },
    "classes": [{"name": "spheroid"}],
    "sampling": {"label_channel": 0, "input_channels": [0]},
    "split": {
        "strategy": "random_split",
        "unit": "image",
        "rationale": "Two images were drawn at random for every tumour model, day and mold; one was put in "
                     "training and one in validation. Images of the same model, day and mold are therefore on "
                     "both sides of the split, and there is no test set. Reconstructed from the file names and "
                     "the original code; not recorded when the set was made.",
    },
}

# %% [markdown]
# ## 4. One record per image
#
# Each record names its image where it is published (the archive in the Zenodo record, with the path
# inside the archive after `#`) and carries a checksum of the pixels of image and mask, so that anyone
# can confirm the files after unpacking. Model, day and mold are stored as metadata of the record.

# %%
def pixel_digest(path):
    """SHA-256 of data type, shape and pixels, as omero-annotate-ai computes it."""
    a = np.ascontiguousarray(tifffile.imread(path))
    a = a.astype(a.dtype.newbyteorder("<"), copy=False)
    h = hashlib.sha256(f"{a.dtype.str}|{a.shape}|".encode())
    h.update(a.tobytes())
    return h.hexdigest()


records = []
for r in inventory.itertuples():
    records.append({
        "annotation_id": Path(r.file).stem,
        "image_uri": f"{RECORD}/files/{r.response}_training_data.zip#{r.input_path}",
        "image_name": r.file,
        "well_metadata": json.dumps({"tumour_model": r.model, "response": r.response, "day": r.day,
                                     "mold": r.mold}, separators=(",", ":")),
        "channel": 0,
        "split": r.published_split,
        "status": "annotated",
        "annotation_type": "segmentation_mask",
        "input_file": r.input_path,
        "mask_file": r.mask_path,
        "input_digest": pixel_digest(DATA / r.input_path),
        "mask_digest": pixel_digest(DATA / r.mask_path),
    })
pd.DataFrame(records).head(3).T

# %% [markdown]
# ## 5. Validate and write
#
# The two documents are checked against the schema and written next to the unpacked data.

# %%
annotation_set_doc, record_docs = parse_set(annotation_set), parse_records(records)
print("problems:", check_documents(annotation_set_doc, record_docs) or "none")
write_set(annotation_set_doc, DATA)
write_records(record_docs, DATA)
print(len(record_docs), "records written")

# %% [markdown]
# The command line tool of the schema library validates the folder, checks the fields that MIFA
# requires for a submission to the BioImage Archive, and writes the description in three other
# formats: an RO-Crate (`ro-crate-metadata.json`), Croissant (`croissant.json`) and a bioimage.io
# dataset description (`rdf.yaml`).

# %%
for command in (["bas", "validate", str(DATA)], ["bas", "validate", "--mifa", str(DATA)],
                ["bas", "ro-crate", str(DATA)], ["bas", "croissant", str(DATA)],
                ["bas", "bioimageio", str(DATA)]):
    done = subprocess.run(command, capture_output=True, text=True)
    print("$", " ".join(command), "\n" + (done.stdout + done.stderr).strip(), "\n")

# %% [markdown]
# ## What could not be described
#
# The description validates. For the MIFA export one field is missing, the funding statement of the
# study, which has to come from the paper.
#
# The following was not recorded when the set was made and is therefore not in the description:
#
# - the annotation sessions (when the masks were made, and in how many rounds);
# - the rules for which spheroids to include;
# - the Segment Anything model that proposed the masks;
# - how much of each image was annotated (coverage).
#
# The roles of the authors were added from memory. A description written afterwards shows what a set is and what
# is missing; it cannot supply what was never written down.
