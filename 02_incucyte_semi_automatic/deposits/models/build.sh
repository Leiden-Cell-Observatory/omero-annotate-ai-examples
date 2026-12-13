#!/usr/bin/env bash
# Build the files of the models record in upload/ next to this script (see ZENODO_RECORD.md).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNS="${RUNS:?set RUNS to the folder with one training run per model (A1__seed0 ... A2__seed2)}"
OUT="$HERE/upload"
PY="$HOME/.pixi/envs/micro_sam/bin/python"
mkdir -p "$OUT"
cd "$HERE"
for run in A1__seed0 A1__seed1 A1__seed2 A2__seed0 A2__seed1 A2__seed2; do
  [ -f "$OUT/${run}_bioimageio.zip" ] && { echo "$run: exists"; continue; }
  "$PY" export_bmz.py "$RUNS/$run" "$OUT"
done
"$PY" - "$OUT" <<'PY'
import csv, sys
from pathlib import Path
out = Path(sys.argv[1]); a = Path("../../experiment/results")
rows = [dict(test_data="patches t2/t8/t24", run=r["run"], arm=r["arm"], seed=r["seed"], group=r["group"],
             timepoint="", n_true=r["n_true"], f1=r["f1"])
        for r in csv.DictReader(open(a / "patches_t2/summary_per_run_t2_t8_t24.csv"))
        if r["mode"] == "full" and r["split"] == "test" and r["arm"] in ("A1", "A2") and r["hand_weight"] == "0.0"]
rows += [dict(test_data="flavopiridol whole frames", run=r["run"], arm=r["arm"], seed=r["run"][-1], group="flavopiridol",
              timepoint=r["timepoint"], n_true=r["n_true"], f1=r["f1"])
         for r in csv.DictReader(open(a / "flavopiridol_frames/scores_per_run.csv")) if r["arm"] in ("A1", "A2")]
with open(out / "test_results.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(rows), "rows in test_results.csv")
PY
cp README.md "$OUT/README.md"
(cd "$OUT" && sha256sum ./*_bioimageio.zip test_results.csv README.md > checksums.sha256)
echo "done: $OUT"
