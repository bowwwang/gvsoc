#!/usr/bin/env bash
# Reproduce experiment 2b (see ../README.md). C = 1 spatial cluster per trace (2A: fragmentation does not matter). Builds points serially, runs simulations 6 in parallel.
# Raw runs: soft_hier_sdk/implementation/build/sparse_sweep/exp2/2b/ ; finished points are skipped.
set -eo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
GVSOC="$(cd -- "$HERE/../../.." && pwd -P)"
source "$GVSOC/build/reproduce_dramsys/env.sh"
export SOFTHIER_DATA_NOC=floonoc_v2
python3 "$GVSOC/experiments/common/exp2_sweep.py" 2b --fragments 1 --jobs 6
