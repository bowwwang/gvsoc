#!/usr/bin/env bash
# Reproduce case_3b. Run from anywhere; takes the SoftHier env from build/reproduce_dramsys/env.sh.
# Raw runs: soft_hier_sdk/implementation/build/sparse_sweep/case_3b/M_<k>k/ ; curated output: experiments/case_3b/
set -eo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
GVSOC="$(cd -- "$HERE/../../.." && pwd -P)"
source "$GVSOC/build/reproduce_dramsys/env.sh"
export SOFTHIER_DATA_NOC=floonoc_v2
python3 "$GVSOC/experiments/common/sweep.py" case_3b --contexts 1024 2048 4096 8192 16384 32768 \
  --title "Case 3b · 16 clusters share one 128-entry gather of M (contiguous split, 8 each) · 16 endpoints" \
  --compare case_2
