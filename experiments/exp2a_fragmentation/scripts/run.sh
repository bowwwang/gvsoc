#!/usr/bin/env bash
# Reproduce experiment 2a (see ../README.md). Builds points serially, runs simulations 6 in parallel.
# Raw runs: soft_hier_sdk/implementation/build/sparse_sweep/exp2/2a/ ; finished points are skipped.
set -eo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
GVSOC="$(cd -- "$HERE/../../.." && pwd -P)"
source "$GVSOC/build/reproduce_dramsys/env.sh"
export SOFTHIER_DATA_NOC=floonoc_v2
python3 "$GVSOC/experiments/common/exp2_sweep.py" 2a --jobs 6
