# omero-annotate-ai: workflow examples

Notebooks for the workflow examples of the manuscript on
[omero-annotate-ai](https://github.com/Leiden-Cell-Observatory/omero_annotate_ai) and the
[Bioimage Annotation Schema](https://github.com/Leiden-Cell-Observatory/bioimage-annotation-schema).

## The workflow in a few calls

```python
from omero_annotate_ai import (TrainingSet, create_omero_connection_widget,
                               export_training_set, load_config_from_yaml)

connection = create_omero_connection_widget(); connection.display()      # log in to OMERO
conn = connection.get_connection()
ts = TrainingSet.create(load_config_from_yaml("my_set.yaml"), conn)       # select images, divide into subsets
ts.annotate()                                                              # micro-SAM in napari, saved to OMERO
export_training_set(ts.table_id, "training_data", conn)                   # images and masks for training
ts.write_ro_crate(); ts.write_croissant()                                  # the description, for sharing
```

The examples below follow these steps on real data.

| Folder | Example | State |
|---|---|---|
| `01_tumour_spheroids` | A published training set (Zenodo 10.5281/zenodo.14832406) described afterwards with the schema | Runs from the public record |
| `02_phase_contrast_automatic_labels` | Automatic labels from a nuclear marker; which wells to annotate | Chart from values read back from a poster chart, see the notebook |
| `03_incucyte_semi_automatic` | Cellpose-SAM proposes nuclei on the nuclear marker for all patches, you review them in micro-SAM with phase contrast alongside | Needs the OMERO server with the plate, a desktop session for napari |

## Run

```bash
pixi install
pixi run lab
```

Open a notebook from its own folder: paths in the notebooks are relative to it. The first notebook
downloads about 260 MB into `01_tumour_spheroids/data/`, which is not tracked in git.

Each notebook is paired with a `.py` file of the same name (jupytext, percent format), which is the
version to read in a diff.

## Example 3: what to install

Once, next to this repository:

```bash
git clone https://github.com/maartenpaul/napari-multi-segmenter.git ~/Documents/GitHub/napari-multi-segmenter
cd ~/Documents/GitHub/napari-multi-segmenter && ./setup.sh cellpose4   # the Cellpose-SAM model environment
```

Then `pixi install` here, `pixi run lab`, and open `03_incucyte_semi_automatic/annotate.ipynb`.
The notebook looks for the model environments in `~/Documents/GitHub/napari-multi-segmenter/envs`;
elsewhere, set `SEGMENTER_ENVS` to that `envs` folder.

## What is in the folders

- `01_tumour_spheroids/describe_published_set.ipynb`: download, inventory, description, validation,
  and the description as RO-Crate, Croissant and bioimage.io dataset description. `description/`
  holds the documents the notebook wrote.
- `02_phase_contrast_automatic_labels/which_wells.ipynb`: F1 per treatment for two training sets.
  The training scripts are in `project_incucyte_AI_segmentation` (branch `showcase-pipeline`).
- `03_incucyte_semi_automatic/annotate.ipynb`: make the set from `incucyte_nuclei.yaml`, let
  Cellpose-SAM propose the nuclei of all patches, review them in micro-SAM, export the
  phase-contrast patches with their masks, and describe the set. `helpers.py` holds the proposal
  and review code the notebook calls. Next to it: the division into subsets (`split_report.csv`),
  the patches reviewed (`reviewed.txt`) and proposals against reviewed masks
  (`proposal_vs_reviewed.csv`).
- `03_incucyte_semi_automatic/figure.py`: a figure of the first test (time points 8 and 24), from
  the scores in `results/`.
- `03_incucyte_semi_automatic/experiment/`: the training and scoring scripts of the paper's
  phase-contrast experiment, as they were run on SURF Research Cloud, the result tables, and
  `paper_bootstrap.py`, which gives the paper's intervals from those tables. See its README.
- `03_incucyte_semi_automatic/deposits/`: the scripts that built the Zenodo records of the annotated
  dataset (10.5281/zenodo.25129361) and of the six models (10.5281/zenodo.25164346).
- Not in this repository (git ignores them): the exported patches (`training_data/`, in the Zenodo
  record of the dataset), the proposals as the model made them (`proposals/`), the model predictions
  and the trained models (Zenodo). The notebook writes the first two; the figure script needs them.

## Licence

Code and notebooks: BSD 3-Clause, see `LICENSE`. Data files in this repository (tables, split and
configuration files): CC BY 4.0.
