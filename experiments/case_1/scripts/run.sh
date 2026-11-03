#!/usr/bin/env bash
# Reproduce case_1. Run from anywhere; takes the SoftHier env from build/reproduce_dramsys/env.sh.
# Raw runs: soft_hier_sdk/implementation/build/sparse_sweep/case_1/M_<k>k/ ; curated output: experiments/case_1/
set -eo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
GVSOC="$(cd -- "$HERE/../../.." && pwd -P)"
source "$GVSOC/build/reproduce_dramsys/env.sh"
export SOFTHIER_DATA_NOC=floonoc_v2
python3 "$GVSOC/experiments/common/sweep.py" case_1 --contexts 1024 2048 4096 8192 16384 32768 \
  --title "Case 1 · 1 cluster (C0) · 1 HBM endpoint (W0) · gather 128 of M entries"
