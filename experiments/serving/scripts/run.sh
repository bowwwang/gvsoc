#!/usr/bin/env bash
# Reproduce the serving experiment: 16 sparse attentions (512 of M entries each),
# served k at a time by 16/k clusters per request, M in {4k,8k,16k,32k}, k in {16,8,4,2,1}.
# Raw runs: soft_hier_sdk/implementation/build/sparse_serve/serving/M_<m>k/k<k>/ ; output: experiments/serving/
set -eo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
GVSOC="$(cd -- "$HERE/../../.." && pwd -P)"
source "$GVSOC/build/reproduce_dramsys/env.sh"
export SOFTHIER_DATA_NOC=floonoc_v2
python3 "$GVSOC/experiments/common/serve_sweep.py" serving --selected 512 --requests 16 \
  --contexts 4096 8192 16384 32768 --k 16 8 4 2 1
