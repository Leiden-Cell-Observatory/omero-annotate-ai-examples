# Cellpose-SAM models for nuclei in phase-contrast time-lapse images (Incucyte)

Six Cellpose-SAM models fine-tuned to find nuclei in phase-contrast images of MDA-MB-231 and HCC38
breast cancer cells, without a nuclear marker. They were trained for the comparison in Paul et al.
(manuscript in preparation): does adding treated wells to the training data
change how well a model finds nuclei in each treatment?

- **A1**: trained on the training fields of the four DMSO wells (144 frames).
- **A2**: trained on the training fields of all eight wells: DMSO, bosutinib and flavopiridol (288
  frames).

Each was trained three times with different seeds (`seed0`, `seed1`, `seed2`). The labels were made
automatically: nuclei segmented by Cellpose-SAM (cpsam_v2) in the H2B-iRFP channel of the same
frames. The models were tested on nuclei corrected by hand in fields of the test subset; the
annotated dataset is https://doi.org/10.5281/zenodo.25129361.

## Files

| File | What it is |
|---|---|
| `A1__seed0_bioimageio.zip` ... `A2__seed2_bioimageio.zip` | One bioimage.io model package (spec 0.5) per model |
| `test_results.csv` | F1 per model on the test data, per treatment and time point |
| `checksums.sha256` | SHA-256 of every file |

Each package holds:

- the Cellpose weights file (named after the run, e.g. `A1__seed0`), unchanged;
- `weights_torchscript.pt`, a TorchScript trace of the same network, which runs without Cellpose;
- `rdf.yaml`, the model description, with a test input and output;
- `README.md` with the training settings and test results of that model, and `cover.png`;
- `cellpose_sam_flows.py` and `environment.yaml`, to load the Cellpose weights as a PyTorch model.

## Use

With Cellpose 4.2 (as in the paper):

```python
from cellpose import models
model = models.CellposeModel(gpu=True, pretrained_model="A2__seed0")   # the weights file from the package
masks = model.eval(image, cellprob_threshold=0.0, flow_threshold=0.4)[0]
```

With bioimage.io tools (bioimage.io Python packages, ilastik, deepImageJ): the network takes a tile of
256 x 256 pixels of phase contrast, scaled from the 1st to the 99th percentile, and returns Cellpose's
flows (vertical, horizontal) and cell probability. Instance masks are made from these by Cellpose
(`cellpose.dynamics.compute_masks`), a step that bioimage.io tools do not run. For each package, the
nuclei computed from these outputs agree with Cellpose's own result on at least 99% of the pixels of
the test tile, and the package passed the bioimage.io model test for both weight formats.

## Training

Fine-tuned from the cpsam_v2 weights with Cellpose 4.2.1 and PyTorch 2.12: 100 epochs of 576 images
sampled from the training frames, batch size 8, learning rate 1e-5, weight decay 0.1, no validation
during training, final checkpoint kept; 96 to 108 minutes per model on one NVIDIA RTX PRO 6000 GPU
(SURF Research Cloud). Images: Incucyte, 10x, pixel size 1.24 µm, 1408 x 1040 pixels, time points 1
to 36. The training script is in [address of the examples repository].

## Limits

Trained and tested on one plate, two cell lines and one microscope. In the flavopiridol wells few
nuclei remain after about time point 16, and the models also outline debris there.

## Licence

[CC BY 4.0, to confirm]. The models are derived from Cellpose-SAM (Pachitariu, Rariden and Stringer
2025, https://doi.org/10.1101/2025.04.28.651001; Cellpose, BSD 3-Clause), which builds on Segment
Anything (Kirillov et al. 2023; Apache 2.0).
