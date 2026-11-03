#!/usr/bin/env bash
# Experiment 4 stages P2A (router input FIFO depth under XY-mirrored routing, the best RTL mode
# from P1) and P4A (descriptors in flight x rows per descriptor, C1). Reinstalls the default model.
set -eo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
GVSOC="$(cd -- "$HERE/../../.." && pwd -P)"
source "$GVSOC/build/reproduce_dramsys/env.sh"
export SOFTHIER_DATA_NOC=floonoc_v2
python3 "$GVSOC/experiments/common/exp4_sweep.py" p2a --route xy_mirrored --keep-model
python3 "$GVSOC/experiments/common/exp4_sweep.py" p4a
