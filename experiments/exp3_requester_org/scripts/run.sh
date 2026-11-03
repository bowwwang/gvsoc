#!/usr/bin/env bash
# Reproduce experiment 3 (see ../README.md): round 1 in-order DMA retirement, round 2 out-of-order.
# Each round rebuilds the hardware model with its arch file, builds the points serially and runs
# 6 simulations in parallel. Raw runs: soft_hier_sdk/implementation/build/sparse_sweep/exp3/<round>/ ;
# finished points are skipped. The rounds must run one after the other (one installed model).
set -eo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
GVSOC="$(cd -- "$HERE/../../.." && pwd -P)"
source "$GVSOC/build/reproduce_dramsys/env.sh"
export SOFTHIER_DATA_NOC=floonoc_v2
python3 "$GVSOC/experiments/common/exp3_sweep.py" inorder --jobs 6
python3 "$GVSOC/experiments/common/exp3_sweep.py" ooo --jobs 6
# Follow-up check: out-of-order DMA + NoC NI outstanding 64 -> 256, E = 16, trial 0.
python3 "$GVSOC/experiments/common/exp3_sweep.py" ni256 --jobs 4 --only A_E16/t0 B_E16/t0 C1_E16/t0 C2_E16/t0
python3 "$GVSOC/experiments/common/exp3_latency_split.py"
# Leave the default (in-order, NI 64) model installed.
IMPL="$GVSOC/soft_hier_sdk/implementation"
mkdir -p "$IMPL/build/sparse_sweep/exp3/_restore_hw"
SSW_OUTPUT="$IMPL/build/sparse_sweep/exp3/_restore_hw" SSW_ARCH="$IMPL/config/arch/sparse_sweep_hbm16_noc512.py" SSW_KERNEL=x \
    bash "$IMPL/scripts/sparse_sweep/step.sh" hw
