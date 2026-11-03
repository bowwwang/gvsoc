#!/usr/bin/env bash
# Reproduce case_3a. Run from anywhere; takes the SoftHier env from build/reproduce_dramsys/env.sh.
# Raw runs: soft_hier_sdk/implementation/build/sparse_sweep/case_3a/M_<k>k/ ; curated output: experiments/case_3a/
set -eo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
GVSOC="$(cd -- "$HERE/../../.." && pwd -P)"
source "$GVSOC/build/reproduce_dramsys/env.sh"
export SOFTHIER_DATA_NOC=floonoc_v2
python3 "$GVSOC/experiments/common/sweep.py" case_3a --contexts 1024 2048 4096 8192 16384 32768 \
  --title "Case 3a · 16 clusters · disjoint private slices of M entries (16·M total) over 16 endpoints · 128 each" \
  --compare case_2
