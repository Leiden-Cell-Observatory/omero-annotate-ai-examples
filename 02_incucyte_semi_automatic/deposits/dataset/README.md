# Nuclei in phase-contrast time-lapse images of breast cancer cells: an annotated dataset

Instance masks of nuclei, corrected by hand, in phase-contrast and H2B-iRFP time-lapse images
(Incucyte S3, 10x, pixel size 1.24 µm, one image every 4 hours for 144 hours) of MDA-MB-231 and HCC38 cells, untreated (DMSO) or treated
with 1 µM bosutinib or 1 µM flavopiridol, in eight wells of one plate with four fields each. The
dataset was made with omero-annotate-ai from images in OMERO, and is described in the Bioimage
Annotation Schema: what was annotated, by whom and how, how the fields were divided into training,
validation and test subsets, and for every annotated image its well, cell line, treatment, time
point, subset and checksums of image and mask.

The masks were proposed by Cellpose-SAM in the iRFP channel and corrected by hand in micro-SAM; the
models are meant to find nuclei in phase contrast alone, so the phase-contrast channel is the model
input. It was used to test Cellpose-SAM models fine-tuned on automatic labels, per treatment
(Paul et al., manuscript in preparation; models: https://doi.org/10.5281/zenodo.25164346).

## Contents

| Part | What it holds |
|---|---|
| 96 patches of 160 x 160 pixels | one patch per field at time points 2, 8 and 24 (8, 32 and 96 h after the first image; time point t is 4t hours, first = 0): 24 training, 24 validation and 48 test patches |
| 12 whole frames (1408 x 1040) | the four flavopiridol test fields at time points 4, 16 and 20, added because the test patches held only 9 flavopiridol nuclei |
| Masks | one instance mask (label image, TIFF) per patch or frame; empty masks are kept |

## Files

`149332_incucyte_nuclei_v4.zip`, the annotated dataset's folder as omero-annotate-ai keeps it:

| File or folder | What it is |
|---|---|
| `annotation-set.yaml` | Dataset document (Bioimage Annotation Schema) |
| `annotation-records.csv` | Annotation table: one entry per annotated patch or frame |
| `ro-crate-metadata.json` | RO-Crate of the folder, with the digests of all files |
| `config.yaml` | Configuration of omero-annotate-ai that made the dataset |
| `tracking_table.csv` | The annotation table as stored in OMERO (table 149332) |
| `annotation_input/` | The annotated channel (H2B-iRFP) of each patch or frame |
| `model_input/` | The model input (phase contrast) of each patch or frame |
| `annotation_output/` | The masks |

`training_data.zip`: the same data in the layout training tools read: `train_input/`,
`train_label/`, `val_input/`, `val_label/`, `test_input/`, `test_label/` (phase contrast and masks),
written by `export_training_set` of omero-annotate-ai, which checked every mask against its checksum.

## Annotation rule

[copy from `methodology.criteria` in `annotation-set.yaml`] Every nucleus of a live cell, including
nuclei cut by the edge; dead cells and debris are not labelled; dividing cells get one mask while the
chromatin is one mass and two once it is separated. In the flavopiridol frames, leftover labels of
fewer than 50 pixels were removed before scoring (not from the masks).

## Licence

CC BY 4.0.
