#!/usr/bin/env bash
# Experiment 7 (mesh scaling): 4x4 anchor, 8x8 (2 trials), 16x16 (1 trial, ~6 h per run, ~6 GB RSS each),
# ideal VOQ at 8x8. Each config rebuilds the installed model; do not run two stages at the same time.
set -eo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
GVSOC="$(cd -- "$HERE/../../.." && pwd -P)"
source "$GVSOC/build/reproduce_dramsys/env.sh"
export SOFTHIER_DATA_NOC=floonoc_v2
S="$GVSOC/experiments/common/exp7_sweep.py"
python3 "$S" m4 --jobs 3 --keep-model
python3 "$S" m8 --jobs 4 --keep-model
python3 "$S" m16 --jobs 3 --timeout 43200 --keep-model
python3 "$S" voq --jobs 2
python3 "$GVSOC/experiments/common/plot_exp7_scaling.py"
