#!/usr/bin/env bash
# Experiment 6: S1 (C2 E16: FIFO / shared VOQ / large VOQ), S2 (routing with shared VOQ), S3 (C2 at E = 4, 8),
# S4 (B with YX, C1, A), S5 (VOQ on the wide network only). Each config rebuilds the installed model;
# the default model is reinstalled at the end. Optional: `exp6_sweep.py ni` (large VOQ + NI 256).
set -eo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
GVSOC="$(cd -- "$HERE/../../.." && pwd -P)"
source "$GVSOC/build/reproduce_dramsys/env.sh"
export SOFTHIER_DATA_NOC=floonoc_v2
for s in s1 s2 s3 s4; do python3 "$GVSOC/experiments/common/exp6_sweep.py" $s --keep-model; done
python3 "$GVSOC/experiments/common/exp6_sweep.py" s5
python3 "$GVSOC/experiments/common/exp6_sweep.py" ni
