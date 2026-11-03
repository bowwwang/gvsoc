#!/usr/bin/env bash
# Reproduce the locality experiment: C0 gathers K=1024 sorted 256 B entries from one spatial
# cluster of width W = (W/K)*K inside a 262,144-entry context stored contiguously in W0.
# Raw runs: soft_hier_sdk/implementation/build/sparse_sweep/locality/ ; output: experiments/locality/
set -eo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
GVSOC="$(cd -- "$HERE/../../.." && pwd -P)"
source "$GVSOC/build/reproduce_dramsys/env.sh"
export SOFTHIER_DATA_NOC=floonoc_v2
python3 "$GVSOC/experiments/common/locality_sweep.py" --ratios 1 2 4 8 16 32 64 256 --trials 3 --K 1024 --N 262144
