#!/usr/bin/env bash
# Experiment 4 stages P0 (router instrumentation), P3A (destination concurrency), P1 (routing order).
# Each config rebuilds the installed model; the default model is reinstalled after P1.
set -eo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
GVSOC="$(cd -- "$HERE/../../.." && pwd -P)"
source "$GVSOC/build/reproduce_dramsys/env.sh"
export SOFTHIER_DATA_NOC=floonoc_v2
python3 "$GVSOC/experiments/common/exp4_sweep.py" p0 --keep-model
python3 "$GVSOC/experiments/common/exp4_sweep.py" p3a --keep-model
python3 "$GVSOC/experiments/common/exp4_sweep.py" p1
