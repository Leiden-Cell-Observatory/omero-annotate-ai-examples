"""Gather the phase-contrast annotated dataset (OMERO table 149332) for its Zenodo record.

Reads from OMERO only (saved login of omero-annotate-ai; nothing is written to the server):
1. every annotated unit's mask into the set's local folder (ts.saved_mask), also for units reviewed
   on another computer;
2. the training layout (train_/val_/test_ input and label folders, phase contrast as model input)
   with export_training_set, which checks every mask against its checksum on the way;
3. the inputs missing from the set folder, from that export, checked against the table's checksum;
4. the Bioimage Annotation Schema documents and the RO-Crate of the complete folder.
Then writes upload/ next to this script: the set folder and the training layout as two zip files,
README.md and checksums.sha256, i.e. exactly the files of the Zenodo record.

Usage, from the examples repository (its pixi environment has omero-annotate-ai):
    pixi run python <this file>
"""
import hashlib
import shutil
from pathlib import Path

import tifffile

from omero_annotate_ai import TrainingSet, export_training_set
from omero_annotate_ai.bundle import pixel_digest
from omero_annotate_ai.omero import tokens
from omero_annotate_ai.omero.simple_connection import SimpleOMEROConnection

TABLE = 149332
HOST = "universiteitleiden"

HERE = Path(__file__).resolve().parent
upload = HERE / "upload"
out = upload / "_build"
shutil.rmtree(upload, ignore_errors=True)
out.mkdir(parents=True)
login = [entry for entry in tokens.saved_logins() if HOST in entry.host][0]
conn = SimpleOMEROConnection().connect_saved(login)
conn.SERVICE_OPTS.setOmeroGroup(-1)

ts = TrainingSet.open(TABLE, conn)
units = ts.units()
print(len(units), "annotated units")
missing = [u.annotation_id for u in units if ts.saved_mask(u) is None]
assert not missing, f"no saved mask for {missing}"
result = export_training_set(TABLE, out / "training_data", conn)
print("training data:", {k: v for k, v in result.get("stats", {}).items() if k.startswith("n_")})

# The set folder holds the inputs only of units annotated on this computer (saved_mask fetches masks,
# not inputs). Fill the missing ones from the training export, which read them from OMERO, and keep
# only those whose pixels match the input checksum recorded in the table.
set_dir = Path(ts.bundle_dir)
subset = {"training": "train", "validation": "val", "test": "test"}
filled = 0
for u in units:
    src = out / "training_data"
    pairs = ((src / f"{subset[u.category]}_annotation_input" / f"{u.annotation_id}.tif",
              set_dir / "annotation_input" / f"{u.annotation_id}.tif"),
             (src / f"{subset[u.category]}_input" / f"{u.annotation_id}.tif",
              set_dir / "model_input" / f"{u.annotation_id}.tif"))
    for a, b in pairs:
        if b.exists():
            continue
        if b.parent.name == "annotation_input":
            assert pixel_digest(tifffile.imread(a)) == u.input_digest, f"checksum differs: {a}"
        shutil.copy2(a, b)
        filled += 1
print("inputs filled in from the training export:", filled)
print("RO-Crate:", ts.write_ro_crate())
print("Croissant:", ts.write_croissant())   # needs authors and url (ts.describe)
shutil.copytree(set_dir, out / set_dir.name, dirs_exist_ok=True)
for log in (out / "training_data").glob("training_preparation_*.log"):   # holds local paths
    log.unlink()
conn.close()

for part in (set_dir.name, "training_data"):
    shutil.make_archive(str(upload / part), "zip", out, part)
shutil.rmtree(out)
shutil.copy2(HERE / "README.md", upload / "README.md")
with open(upload / "checksums.sha256", "w") as f:
    for p in sorted(upload.iterdir()):
        if p.name != "checksums.sha256":
            f.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n")
print("upload:", sorted(p.name for p in upload.iterdir()))
