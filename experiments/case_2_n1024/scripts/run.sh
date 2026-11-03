#!/usr/bin/env bash
# Reproduce case_2_n1024 (workload case_2, N=1024 entries in total). Takes the env from build/reproduce_dramsys/env.sh.
# Raw runs: soft_hier_sdk/implementation/build/sparse_sweep/case_2_n1024/M_<k>k/ ; curated output: experiments/case_2_n1024/
set -eo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
GVSOC="$(cd -- "$HERE/../../.." && pwd -P)"
source "$GVSOC/build/reproduce_dramsys/env.sh"
export SOFTHIER_DATA_NOC=floonoc_v2
python3 "$GVSOC/experiments/common/sweep.py" case_2_n1024 --workload case_2 --selected 1024 --contexts 1024 2048 4096 8192 16384 32768 \
  --title "Case 2 (N=1024) · 1 cluster (C0) · context interleaved over 16 endpoints · gather 1024 of M (reference for 3b/3c N=1024)"
