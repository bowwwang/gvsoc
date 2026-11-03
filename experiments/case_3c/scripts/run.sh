#!/usr/bin/env bash
# Reproduce case_3c. Run from anywhere; takes the SoftHier env from build/reproduce_dramsys/env.sh.
# Raw runs: soft_hier_sdk/implementation/build/sparse_sweep/case_3c/M_<k>k/ ; curated output: experiments/case_3c/
set -eo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
GVSOC="$(cd -- "$HERE/../../.." && pwd -P)"
source "$GVSOC/build/reproduce_dramsys/env.sh"
export SOFTHIER_DATA_NOC=floonoc_v2
python3 "$GVSOC/experiments/common/sweep.py" case_3c --contexts 1024 2048 4096 8192 16384 32768 \
  --title "Case 3c · 16 clusters share one 128-entry gather of M (random split, 8 each) · 16 endpoints" \
  --compare case_2 case_3b
