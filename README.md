# omero-annotate-ai: workflow examples

Notebooks for the workflow examples of the manuscript on
[omero-annotate-ai](https://github.com/Leiden-Cell-Observatory/omero_annotate_ai) and the
[Bioimage Annotation Schema](https://github.com/Leiden-Cell-Observatory/bioimage-annotation-schema).

**Private for now.** To be made public with the submission.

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

Then `pixi install` here, `pixi run lab`, and open `03_incucyte_semi_automatic/annotate_v4.ipynb`.
The notebook looks for the model environments in `~/Documents/GitHub/napari-multi-segmenter/envs`;
elsewhere, set `SEGMENTER_ENVS` to that `envs` folder.

## What is in the folders

- `01_tumour_spheroids/describe_published_set.ipynb`: download, inventory, description, validation,
  and the description as RO-Crate, Croissant and bioimage.io dataset description. `description/`
  holds the documents the notebook wrote.
- `02_phase_contrast_automatic_labels/which_wells.ipynb`: F1 per treatment for two training sets.
  The training scripts are in `project_incucyte_AI_segmentation` (branch `showcase-pipeline`).
- `03_incucyte_semi_automatic/annotate_v4.ipynb`: connect, make the training set from
  `incucyte_nuclei_v4.yaml`, check the split, let Cellpose-SAM propose the nuclei of all patches
  (first session), review them in micro-SAM (review sessions), export phase-contrast patches with
  their labels. Next to it: the split (`_split.csv`), the patches looked at (`_reviewed.txt`) and
  proposals against reviewed masks per patch (`_proposal_vs_reviewed.csv`).
- `03_incucyte_semi_automatic/figure_v4.py`: the figure, from the scores in `results_v4/` of the
  models trained on these patches.
- Not in this repository (git ignores them; to be published in the BioImage Archive and on
  Zenodo): the exported patches (`training_data_v4/`), the proposals as the model made them
  (`incucyte_nuclei_v4_proposals/`), model predictions and the trained models. The notebook
  writes the first two; the figure script needs them.

## Licence

Code and notebooks: BSD 3-Clause, see `LICENSE`. Data files in this repository (tables, split and
configuration files): CC BY 4.0.
