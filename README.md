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

The two examples follow these steps on real data, one for each dataset of the paper.

| Folder | Example | Needs |
|---|---|---|
| `01_tumour_spheroids` | A published annotated dataset (Zenodo 10.5281/zenodo.14832406) described afterwards in the Bioimage Annotation Schema | Internet only: downloads the public record |
| `02_incucyte_semi_automatic` | Nuclei in phase-contrast time-lapse images: Cellpose-SAM proposes nuclei on the nuclear marker, you review them in micro-SAM with phase contrast alongside; plus the training and scoring of the paper's models | The OMERO server with the plate and a desktop session for napari; `score_models.ipynb`, which recomputes the scores of the paper, needs neither |

## Run

```bash
pixi install
pixi run lab
```

Open a notebook from its own folder: paths in the notebooks are relative to it. The first notebook
downloads about 260 MB into `01_tumour_spheroids/data/`, which is not tracked in git.

Each notebook is paired with a `.py` file of the same name (jupytext, percent format), which is the
version to read in a diff.

## The scores of the paper, without OMERO

`02_incucyte_semi_automatic/score_models.ipynb` recomputes the scores of the phase-contrast models
in the paper (Figure 5c, Results and Methods) from the dataset record on Zenodo
(10.5281/zenodo.25129361), which it downloads (about 90 MB), and the models' predictions on the
test subset in `02_incucyte_semi_automatic/scores/`. It needs no OMERO server, napari or GPU, and has
its own small environment:

```bash
pixi install -e score
pixi run -e score jupyter lab 02_incucyte_semi_automatic/score_models.ipynb
```

## Example 2: what to install

Once, next to this repository:

```bash
git clone https://github.com/maartenpaul/napari-multi-segmenter.git ~/Documents/GitHub/napari-multi-segmenter
cd ~/Documents/GitHub/napari-multi-segmenter && ./setup.sh cellpose4   # the Cellpose-SAM model environment
```

Then `pixi install` here, `pixi run lab`, and open `02_incucyte_semi_automatic/annotate.ipynb`.
The notebook looks for the model environments in `~/Documents/GitHub/napari-multi-segmenter/envs`;
elsewhere, set `SEGMENTER_ENVS` to that `envs` folder.

## What is in the folders

- `01_tumour_spheroids/describe_published_set.ipynb`: download, inventory, description, validation,
  and the description as RO-Crate, Croissant and bioimage.io dataset description. `description/`
  holds the documents the notebook wrote.
- `02_incucyte_semi_automatic/annotate.ipynb`: make the annotated dataset from
  `incucyte_nuclei.yaml`, let Cellpose-SAM propose the nuclei, review them in micro-SAM, export the
  phase-contrast patches with their masks, and describe the dataset. `helpers.py` holds the proposal
  and review code the notebook calls; `split_report.csv` is the division into subsets and
  `reviewed.txt` the units accepted in review.
- `02_incucyte_semi_automatic/score_models.ipynb`: the scores of the paper's phase-contrast models
  against the hand-reviewed test subset, per run and per treatment, and Figure 5c. `scoring.py`
  holds the functions it calls; `scores/` holds the predictions on the test subset
  (`test_predictions.npz`) and the table the notebook writes (`model_scores_per_run.csv`).
- `02_incucyte_semi_automatic/experiment/`: the training and scoring scripts of the paper's
  phase-contrast experiment, as they were run on SURF Research Cloud, and their result tables. See
  its README.
- `02_incucyte_semi_automatic/deposits/`: the scripts that built the Zenodo records of the annotated
  dataset (10.5281/zenodo.25129361) and of the six models (10.5281/zenodo.25164346).
- Not in this repository (git ignores them): the exported patches (`training_data/`, in the Zenodo
  record of the dataset), the proposals as the model made them (`proposals/`), the model predictions
  on whole frames and the trained models (Zenodo).

## Acknowledgements

Part of the work has been enabled by the [NL-BioImaging](https://github.com/NL-BioImaging)
infrastructure sponsored by NWO National Roadmap for Large-Scale Research Infrastructure
(NWO 184.036.012; https://doi.org/10.61686/WEVNV54215).

## Licence

Code and notebooks: BSD 3-Clause, see `LICENSE`. Data files in this repository (tables, split and
configuration files): CC BY 4.0.
