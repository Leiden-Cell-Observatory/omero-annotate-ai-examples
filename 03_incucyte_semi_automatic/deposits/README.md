# Scripts that built the Zenodo records of example 3

| Folder | Record | Script |
|---|---|---|
| `dataset/` | Phase-contrast annotated dataset, 10.5281/zenodo.25129361 | `export_dataset.py` reads OMERO table 149332 with a saved login of omero-annotate-ai, checks every mask and input against its checksum, and writes the two zip files, the README and the checksums. Run from this repository: `pixi run python 03_incucyte_semi_automatic/deposits/dataset/export_dataset.py` |
| `models/` | Six Cellpose-SAM models, 10.5281/zenodo.25164346 | `build.sh` packages each training run as a bioimage.io model with `export_bmz.py` (Cellpose weights unchanged, plus a TorchScript trace of the network in `cellpose_sam_flows.py`, tested against Cellpose on a test tile) and writes `test_results.csv` from `../experiment/results`. Set `RUNS` to the folder with the training runs. |

Each folder also holds the README of its record.
