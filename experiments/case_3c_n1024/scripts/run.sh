#!/usr/bin/env bash
# Reproduce case_3c_n1024 (workload case_3c, N=1024 entries in total). Takes the env from build/reproduce_dramsys/env.sh.
# Raw runs: soft_hier_sdk/implementation/build/sparse_sweep/case_3c_n1024/M_<k>k/ ; curated output: experiments/case_3c_n1024/
set -eo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
GVSOC="$(cd -- "$HERE/../../.." && pwd -P)"
source "$GVSOC/build/reproduce_dramsys/env.sh"
export SOFTHIER_DATA_NOC=floonoc_v2
python3 "$GVSOC/experiments/common/sweep.py" case_3c_n1024 --workload case_3c --selected 1024 --contexts 1024 2048 4096 8192 16384 32768 \
  --title "Case 3c (N=1024) · 16 clusters share one 1024-entry gather (random split, 64 each) · 16 endpoints" \
  --compare case_2_n1024 case_3b_n1024
