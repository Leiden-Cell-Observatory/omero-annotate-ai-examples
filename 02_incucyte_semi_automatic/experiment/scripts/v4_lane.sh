#!/bin/bash
# Train then predict a list of v4 runs one after the other: v4_lane.sh ARM:SEED[:W] ...
# Runs that are done already are skipped (v4_models.py checks done.txt / predicted.txt).
# Stops at the first failure. Two lanes at most on the 96 GB GPU (one Cellpose-SAM training peaks at ~32 GB).
cd "$(dirname "$0")/.." || exit 1
PY=${CP_PY:-~/AI_tools_pixi/cellpose/.pixi/envs/default/bin/python}  # CP_PY: same lock built elsewhere (second machine)
for job in "$@"; do
  IFS=: read -r arm seed w <<< "$job"
  w=${w:-0.25}
  run=$($PY -c "import sys; sys.path.insert(0, 'scripts'); from v4_models import run_name; print(run_name('$arm', $seed, $w))")
  echo "$(date '+%F %T') start $run"
  $PY scripts/v4_models.py train "$arm" --seed "$seed" --w "$w" || { echo "$(date '+%F %T') FAILED train $run"; exit 1; }
  [ -e "results/v4/runs/$run/predicted.txt" ] || $PY scripts/v4_models.py predict "$run" || { echo "$(date '+%F %T') FAILED predict $run"; exit 1; }
  echo "$(date '+%F %T') end $run"
done
