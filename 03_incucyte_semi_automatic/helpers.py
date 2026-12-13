"""What the notebook needs beyond omero-annotate-ai: proposals, the micro-SAM 1.8 annotator, the
review list and the split report.

- ``CellposeProposals``: an annotator that lets Cellpose-SAM segment every patch, without napari,
  and keeps a copy of each proposal in ``proposals/`` (a review replaces the mask on OMERO).
- ``MicroSam1Annotator``: micro-SAM's image series annotator of micro-SAM 1.8, which runs the
  SAM1 model this set is reviewed with (``vit_b_lm``). The package's own annotator calls
  micro-SAM 2.0, which runs SAM2 models only.
- ``review``: opens patches with their proposal, records which ones you accepted in
  ``reviewed.txt``, so that the next run continues with the rest.
"""

import importlib
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from omero_annotate_ai import annotators, presegment
from omero_annotate_ai.annotators import MicroSamAnnotator
from omero_annotate_ai.bundle import collect_masks

HERE = Path(__file__).parent
PROPOSALS = HERE / "proposals"
REVIEWED = HERE / "reviewed.txt"
SPLIT_REPORT = HERE / "split_report.csv"
ORDER = {"test": 0, "validation": 1, "training": 2}

# The model environments of napari-multi-segmenter (its ./setup.sh).
os.environ.setdefault(
    "SEGMENTER_ENVS", os.path.expanduser("~/Documents/GitHub/napari-multi-segmenter/envs")
)


def split_report(ts):
    """One row per patch: well, field, cell line, treatment, timepoint and subset."""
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
    return units


class CellposeProposals:
    """Segments every patch of a batch with Cellpose-SAM and keeps a copy of each result."""

    name = "cellpose-sam proposal"

    def __init__(self, model="cellpose4", **params):
        from napari_multi_segmenter._widget import Presegmenter
        from napari_multi_segmenter.models import defaults

        self.model = model
        self.params = {**defaults(model), **params}
        self.segmented_with = {}
        self._worker = Presegmenter()

    def annotate(self, batch):
        from napari_multi_segmenter.provenance import describe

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


class MicroSam1Annotator(MicroSamAnnotator):
    """micro-SAM 1.8's image series annotator in napari, with the phase-contrast layer."""

    def annotate(self, batch):
        self.segmented_with = {}
        napari = importlib.import_module("napari")
        sam_annotator = importlib.import_module("micro_sam.sam_annotator")
        settings = napari.settings.get_settings()
        ipy_interactive = settings.application.ipy_interactive
        settings.application.ipy_interactive = False  # else napari returns at once
        settings.application.save_window_geometry = False
        tracker = None
        try:
            images = [item.pixels for item in batch.items]
            initial = None
            if any(item.initial_mask is not None for item in batch.items):
                initial = [
                    np.zeros(item.pixels.shape[:2], np.uint32)
                    if item.initial_mask is None
                    else item.initial_mask
                    for item in batch.items
                ]
            viewer = sam_annotator.image_series_annotator(
                images=images,
                initial_segmentations=initial,
                output_folder=str(batch.mask_dir),
                model_type=batch.model_type,
                viewer=None,
                return_viewer=True,
                embedding_path=None if batch.embedding_dir is None else str(batch.embedding_dir),
                is_volumetric=False,
                skip_segmented=True,
            )
            if "image" in viewer.layers:
                viewer.layers["image"].colormap = batch.colormap
            annotators.install_context_channel_hook(
                viewer, images, [item.context for item in batch.items], batch.context_colormaps
            )
            if presegment.available():
                tracker = presegment.PresegmentTracker()
                tracker.attach(viewer, annotators._annotation_id_of(viewer, batch))
            napari.run()
        finally:
            if tracker is not None:
                self.segmented_with = tracker.collected()
                tracker.detach()
            settings.application.ipy_interactive = ipy_interactive
        return collect_masks(batch.mask_dir, [item.annotation_id for item in batch.items])


def reviewed():
    return set(REVIEWED.read_text().split()) if REVIEWED.exists() else set()


def not_reviewed(ts):
    """Annotated patches you have not accepted yet: test first, then validation, training."""
    seen = reviewed()
    todo = [u for u in ts.units() if u.processed and not u.excluded and u.annotation_id not in seen]
    todo.sort(key=lambda u: (ORDER[u.category], u.well, u.field, u.timepoint))
    return [u.annotation_id for u in todo]


def review(ts, annotator, ids, note):
    """Open ``ids`` with their saved mask, batch by batch; record the accepted ones."""
    if not ids:
        print("nothing to review")
        return
    seen = reviewed()
    session = ts.start_session(review=True, ids=ids)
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
    session.finish(note)


def add_phase_contrast(bundle, rows, training_data):
    """Put the phase-contrast patch of every annotated patch next to the BioImage Archive bundle.

    The package puts the annotated channel (iRFP) in the bundle; the model input of this set is
    phase contrast, taken here from the training data export.
    """
    folder = {"training": "train", "validation": "val", "test": "test"}
    phase = Path(bundle) / "images_phase_contrast"
    phase.mkdir(exist_ok=True)
    lines = ["Files\tannotated_image\tCategory\tChannel"]
    for row in rows:
        source = Path(training_data) / f"{folder[row.category]}_input" / f"{row.annotation_id}.tif"
        shutil.copy2(source, phase / source.name)
        lines.append(f"images_phase_contrast/{source.name}\timages/{row.annotation_id}.tif"
                     f"\t{row.category}\tphase contrast")
    (Path(bundle) / "file_list_phase_contrast.tsv").write_text("\n".join(lines) + "\n")
    return len(lines) - 1
