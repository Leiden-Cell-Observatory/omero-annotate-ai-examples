# Training and testing the phase-contrast models

The scripts and result tables behind the phase-contrast experiment of the paper: Cellpose-SAM
fine-tuned on automatic masks of the training fields of the four DMSO wells (arm A1) or of all
eight wells (arm A2), three runs each, and tested on the hand-corrected test patches and on whole
flavopiridol frames of the annotated dataset (OMERO table 149332, Zenodo 10.5281/zenodo.25129361).

The scripts are kept as they were run, on two virtual machines of SURF Research Cloud (NVIDIA RTX
PRO 6000, Cellpose 4.2.1), so their paths point to that setup: `SCRATCH` in `v4_models.py` (training
frames and predictions), `SISTER` in `v4_check.py` (the automatic iRFP masks of the training
frames), and `SET` in the two `v4_score_*` scripts (the local folder of the annotated dataset that
omero-annotate-ai keeps). `v4` is the name of the annotated dataset in OMERO (`incucyte_nuclei_v4`).
The scripts also train and score three arms that the paper does not report (B, Bctl, Bnoflavo:
hand-corrected patches added to A2's frames); their rows are in the tables.

`paper_bootstrap.py` needs only the tables in `results/` and gives the intervals of the paper.

## Scripts

| Script | What it does | Writes |
|---|---|---|
| `v4_check.py` | Checks the patches and the division into subsets (`incucyte_nuclei_v4_split.csv`) against the images | `results/patches_t8_t24/patches.csv` |
| `v4_models.py` | `prep`, `train ARM --seed K`, `predict RUN`: training data, fine-tuning (100 epochs of 576 images, batch 8, learning rate 1e-5, weight decay 0.1, final checkpoint), prediction | models, predictions |
| `v4_lane.sh` | Runs a list of training jobs on one GPU | |
| `matching.py` | One-to-one matching at IoU 0.5 (and at 0.3, and centroid hits), precision, recall, F1 | |
| `v4_score.py` | Matched, labelled and predicted nuclei per test patch of time points 8 and 24 | `results/patches_t8_t24/scores_per_patch.csv` |
| `v4_report.py` | F1 per run, arm and treatment from those counts | `results/patches_t8_t24/summary_per_run.csv` |
| `v4_bootstrap.py` | Paired bootstrap over the 32 patches of time points 8 and 24 | `results/patches_t8_t24/bootstrap_test.csv` |
| `v4_frames.py` | Predicts the whole test frames of all time points and scores them against the automatic iRFP masks | `results/frames_automatic/scores_per_frame.csv` |
| `v4_score_t2.py` | Scores the 16 test patches of time point 2 (added later), from the whole-frame predictions | `results/patches_t2/` |
| `v4_score_flavo_frames.py` | Scores the flavopiridol frames corrected by hand (time points 4, 16, 20) | `results/flavopiridol_frames/scores.csv`, `summary.csv` |
| `paper_bootstrap.py` | Paired bootstraps A1 - A2 of the paper: 48 test patches, flavopiridol frames | `results/paper_bootstrap.csv` |
| `proposal_agreement.py` | Proposals (Cellpose-SAM on iRFP) against the hand-corrected masks of the test subset | `results/proposal_agreement.csv` |

## Numbers in the paper and where they come from

| Paper | Table |
|---|---|
| F1 on the 48 test patches, per run and per treatment | `results/patches_t2/summary_per_run_t2_t8_t24.csv` |
| F1 on the flavopiridol frames corrected by hand | `results/flavopiridol_frames/scores_per_run.csv` (the counts of `scores.csv` summed over the four fields per run and time point) |
| F1 on the flavopiridol frames against the automatic masks, time points 1 to 36 | `results/frames_automatic/scores_per_frame.csv` |
| Differences A1 - A2 with 95 % intervals | `results/paper_bootstrap.csv` |

Time points count from 0; time point t was imaged 4t hours after the first image.

The automatic masks used for training, the models and their predictions are not in this
repository. The six models are on Zenodo (10.5281/zenodo.25164346); `../deposits/` holds the
scripts that built the two Zenodo records.
