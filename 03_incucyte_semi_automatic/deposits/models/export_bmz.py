"""Package one fine-tuned Cellpose-SAM model of the phase-contrast experiment as a bioimage.io model (spec 0.5).

The package holds the Cellpose weights file unchanged (pytorch_state_dict; Cellpose loads it with
CellposeModel(pretrained_model=...)) and a TorchScript trace of the same network, which runs without
Cellpose. Input: one phase-contrast tile of 256 x 256 pixels, scaled from the 1st to the 99th percentile
(Cellpose's default normalisation, used in training). Output: Cellpose flows (dY, dX) and cell
probability; turning them into instance masks is Cellpose's own step (cellpose.dynamics.compute_masks)
and is not part of the package. The script checks that path against CellposeModel.eval on the test tile.

Cellpose 4.2.1 ships cellpose/export.py, but it still assumes the earlier network (resnet_torch.py,
2-channel input), so this script uses the wrapper in cellpose_sam_flows.py instead.

Usage (micro_sam pixi environment: cellpose 4.2.1, bioimageio.spec 0.5.6, bioimageio.core 0.9.5):
    python export_bmz.py RUN_DIR OUT_DIR
RUN_DIR is runs/<run> of the experiment (settings.json, model/<run>); the package is written to
OUT_DIR/<run>_bioimageio.zip, with the files that went into it in OUT_DIR/<run>/.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import tifffile
import torch
from PIL import Image

from bioimageio.core import test_model
from bioimageio.spec import save_bioimageio_package
from bioimageio.spec.model.v0_5 import (
    ArchitectureFromFileDescr, Author, AxisId, BatchAxis, ChannelAxis, CiteEntry, Doi, EnsureDtypeDescr,
    EnsureDtypeKwargs, FileDescr, Identifier, InputTensorDescr, IntervalOrRatioDataDescr,
    LicenseId, ModelDescr, OutputTensorDescr, PytorchStateDictWeightsDescr, ScaleRangeDescr, ScaleRangeKwargs,
    SizeReference, SpaceInputAxis, SpaceOutputAxis, TensorId, TorchscriptWeightsDescr, Version, WeightsDescr,
)

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parents[1] / "analysis" / "incucyte_v4"
TEST_TILE = HERE / "test_tile_5039563_t04_y384_x448.tif"   # phase contrast, OMERO image 5039563, time point 4
TILE = 256                                                  # CPSAM position embeddings are fixed to 256 x 256
ARMS = {"A1": "the four DMSO wells (144 frames)", "A2": "all eight wells: DMSO, bosutinib and flavopiridol (288 frames)"}
LICENSE = "CC-BY-4.0"                                       # to confirm, see ZENODO_RECORD.md
AUTHORS = [Author(name="Maarten W. Paul", affiliation="Leiden Academic Centre for Drug Research, Leiden University; "
                  "Leiden University Medical Center")]
CITE = [
    CiteEntry(text="Pachitariu, Rariden and Stringer. Cellpose-SAM: superhuman generalization for cellular "
                   "segmentation. bioRxiv (2025)", doi=Doi("10.1101/2025.04.28.651001")),
    CiteEntry(text="Stringer et al. Cellpose: a generalist algorithm for cellular segmentation. "
                   "Nat. Methods 18, 100-106 (2021)", doi=Doi("10.1038/s41592-020-01018-x")),
]


def scores(run):
    """F1 at IoU 0.5 per group on the hand-corrected test patches, and on the flavopiridol frames."""
    rows = [r for r in csv.DictReader(open(ANALYSIS / "summary_per_run.csv"))
            if r["run"] == run and r["mode"] == "full" and r["split"] == "test"]
    patch = {r["group"]: (float(r["f1"]), int(r["n_true"])) for r in rows}
    frames = {int(r["timepoint"]): (float(r["f1"]), int(r["n_true"]))
              for r in csv.DictReader(open(ANALYSIS / "flavo_frames_per_run.csv")) if r["run"] == run}
    return patch, frames


def documentation(run, s, patch, frames):
    lines = [f"# Cellpose-SAM, phase-contrast nuclei, {run}", "",
             "Cellpose-SAM fine-tuned to find nuclei in phase-contrast time-lapse images (Incucyte, 10x, "
             "pixel size 1.24 µm) of MDA-MB-231 and HCC38 breast cancer cells, without a nuclear marker. "
             f"Training data: phase-contrast frames of the training fields of {ARMS[s['arm']]}, time points 1 "
             "to 36, with nuclei segmented automatically by Cellpose-SAM (cpsam_v2) in the H2B-iRFP channel as "
             "labels.", "",
             "## Use", "",
             "With Cellpose: unpack the package and load the weights file "
             f"(`{run}`) with `CellposeModel(pretrained_model=...)`; segment with cell probability threshold 0 "
             "and flow threshold 0.4 (as in the paper). With bioimage.io tools: the network takes one tile of "
             "256 x 256 pixels, scaled from the 1st to the 99th percentile, and returns the flows dY, dX and "
             "the cell probability. Instance masks are made from these by Cellpose "
             "(`cellpose.dynamics.compute_masks`), which bioimage.io consumers do not run; for larger images, "
             "tile with overlap as Cellpose does.", "",
             "## Training", "",
             f"Fine-tuned from cpsam_v2 with Cellpose {s['cellpose']} (PyTorch {s['torch']}): {s['epochs']} "
             f"epochs of {s['images_per_epoch']} images sampled from {s['n_frames']} frames, batch size "
             f"{s['batch_size']}, learning rate {s['learning_rate']}, weight decay {s['weight_decay']}, seed "
             f"{s['seed']}; no validation during training, final checkpoint kept; {s['minutes']} minutes on one "
             "NVIDIA RTX PRO 6000 GPU (SURF Research Cloud).", "",
             "## Test results", "",
             "F1 at an intersection over union of 0.5, against nuclei corrected by hand; fields of the test "
             "subset only (the division into subsets is per field).", "",
             "| Test data | Annotated nuclei | F1 |", "|---|---|---|"]
    for g in ("all", "DMSO", "bosutinib", "flavopiridol"):
        if g in patch:
            lines.append(f"| patches at time points 2, 8, 24: {g} | {patch[g][1]} | {patch[g][0]:.3f} |")
    for t in sorted(frames):
        lines.append(f"| flavopiridol whole frames, time point {t} | {frames[t][1]} | {frames[t][0]:.3f} |")
    lines += ["", "## Limits", "",
              "Trained and tested on one plate, two cell lines and one microscope. Few nuclei remain in the "
              "flavopiridol wells after about time point 16; there the model also outlines debris.", ""]
    return "\n".join(lines)


def main():
    run_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
    s = json.load(open(run_dir / "settings.json"))
    run = s["run"]
    weights = run_dir / "model" / run
    work = out / run
    work.mkdir(parents=True, exist_ok=True)

    from cellpose_sam_flows import CellposeSAMFlows
    net = CellposeSAMFlows()
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    net.eval()

    raw = tifffile.imread(TEST_TILE).astype(np.float32)
    assert raw.shape == (TILE, TILE)
    lo, hi = np.percentile(raw, (1, 99))
    x = ((raw - lo) / (hi - lo + 1e-6)).astype(np.float32)[None, None]
    with torch.no_grad():
        y = net(torch.from_numpy(x)).numpy()
    np.save(work / "test_input.npy", raw[None, None])
    np.save(work / "test_output.npy", y)

    # the flows give the same nuclei as Cellpose itself
    from cellpose import dynamics, models
    m_flow = dynamics.compute_masks(y[0, :2], y[0, 2], cellprob_threshold=0.0, flow_threshold=0.4, niter=200)
    m_flow = m_flow[0] if isinstance(m_flow, tuple) else m_flow
    m_cp = models.CellposeModel(gpu=False, pretrained_model=str(weights)).eval(
        raw, cellprob_threshold=0.0, flow_threshold=0.4)[0]
    agree = float(np.mean((m_flow > 0) == (m_cp > 0)))
    print(f"{run}: nuclei from flows {len(np.unique(m_flow)) - 1}, Cellpose eval {len(np.unique(m_cp)) - 1}, "
          f"foreground agreement {agree:.4f}")
    assert agree > 0.99

    traced = torch.jit.trace(net, torch.from_numpy(x))
    traced.save(work / "weights_torchscript.pt")

    g = np.clip(x[0, 0], 0, 1)
    prob = 1 / (1 + np.exp(-y[0, 2]))
    edge = np.zeros_like(m_flow, bool)
    edge[1:, :] |= m_flow[1:, :] != m_flow[:-1, :]
    edge[:, 1:] |= m_flow[:, 1:] != m_flow[:, :-1]
    over = np.stack([g] * 3, -1)
    over[edge & (m_flow > 0)] = (0.18, 0.61, 0.58)
    cover = np.concatenate([np.stack([g] * 3, -1), np.stack([prob] * 3, -1), over], 1)
    Image.fromarray((cover * 255).astype(np.uint8)).resize((3 * 2 * TILE, 2 * TILE), Image.NEAREST).save(work / "cover.png")
    (work / "README.md").write_text(documentation(run, s, *scores(run)))

    inp = InputTensorDescr(
        id=TensorId("phase"),
        description="phase-contrast image tile, any intensity range",
        axes=[BatchAxis(), ChannelAxis(channel_names=[Identifier("phase")]),
              SpaceInputAxis(id=AxisId("y"), size=TILE), SpaceInputAxis(id=AxisId("x"), size=TILE)],
        test_tensor=FileDescr(source=work / "test_input.npy"),
        data=IntervalOrRatioDataDescr(type="float32"),
        preprocessing=[
            EnsureDtypeDescr(kwargs=EnsureDtypeKwargs(dtype="float32")),
            ScaleRangeDescr(kwargs=ScaleRangeKwargs(axes=[AxisId("y"), AxisId("x")], min_percentile=1.0,
                                                    max_percentile=99.0, eps=1e-6)),
        ],
    )
    outp = OutputTensorDescr(
        id=TensorId("flows"),
        description="Cellpose flows: vertical and horizontal flow, and cell probability (logit)",
        axes=[BatchAxis(), ChannelAxis(channel_names=[Identifier("flow_y"), Identifier("flow_x"), Identifier("cellprob")]),
              SpaceOutputAxis(id=AxisId("y"), size=SizeReference(tensor_id=TensorId("phase"), axis_id=AxisId("y"))),
              SpaceOutputAxis(id=AxisId("x"), size=SizeReference(tensor_id=TensorId("phase"), axis_id=AxisId("x")))],
        test_tensor=FileDescr(source=work / "test_output.npy"),
    )
    pt_version = Version(torch.__version__.split("+")[0])
    descr = ModelDescr(
        name=f"Cellpose-SAM phase-contrast nuclei {run}",
        description=f"Cellpose-SAM fine-tuned on phase-contrast frames of {ARMS[s['arm']]} (Incucyte, "
                    f"MDA-MB-231 and HCC38), seed {s['seed']}; outputs Cellpose flows.",
        authors=AUTHORS,
        cite=CITE,
        license=LicenseId(LICENSE),
        documentation=work / "README.md",
        covers=[work / "cover.png"],
        tags=["cellpose", "cellpose-sam", "nuclei", "phase-contrast", "instance-segmentation", "2d",
              "label-free", "time-lapse", "pytorch"],
        version="1.0.0",
        inputs=[inp],
        outputs=[outp],
        weights=WeightsDescr(
            pytorch_state_dict=PytorchStateDictWeightsDescr(
                source=weights,
                architecture=ArchitectureFromFileDescr(source=HERE / "cellpose_sam_flows.py",
                                                       callable=Identifier("CellposeSAMFlows"), kwargs={}),
                pytorch_version=pt_version,
                dependencies=FileDescr(source=HERE / "environment.yaml"),
            ),
            torchscript=TorchscriptWeightsDescr(source=work / "weights_torchscript.pt",
                                                pytorch_version=pt_version, parent="pytorch_state_dict"),
        ),
    )
    for fmt in ("pytorch_state_dict", "torchscript"):
        summary = test_model(descr, weight_format=fmt)
        print(run, fmt, summary.status)
        if summary.status != "passed":
            summary.display()
            sys.exit(1)
    print("package:", save_bioimageio_package(descr, output_path=out / f"{run}_bioimageio.zip"))


if __name__ == "__main__":
    main()
