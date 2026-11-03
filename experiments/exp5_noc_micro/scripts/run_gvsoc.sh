#!/usr/bin/env bash
# Run the Experiment 5 GVSoC micro-benchmarks (build once, then each case with per-cycle router traces).
# Usage: bash run_gvsoc.sh [QUEUE] [RATE] [case ...]
set -eo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
GVSOC="$(cd -- "$HERE/../../.." && pwd -P)"
source "$GVSOC/build/reproduce_dramsys/env.sh"
QUEUE=${1:-2}; RATE=${2:-1.0}; shift 2 || true
CASES=${@:-p1 p2a p2b p2c p3 p4_3 p4_4 p5 p6a p6b p7_2 p7_3 p7_4 p7f_2 p7f_3 p7f_4}
TB="$HERE/../gvsoc_tb"
for c in $CASES; do
    MODE=${MODE:-0}
    W="$TB/build/work/${c}_q${QUEUE}_r${RATE}$([ "$MODE" != 0 ] && echo _m$MODE || true)"
    rm -rf "$W"; mkdir -p "$W"
    # every parameter set is its own target: build its platform library first
    make -C "$TB" build CASE=$c QUEUE=$QUEUE RATE=$RATE MODE=$MODE CMAKE_FLAGS='-j 8' > "$W.build.log" 2>&1
    FLOONOC_CYCLE_TRACE="$W" timeout 600 make -C "$TB" run CASE=$c QUEUE=$QUEUE RATE=$RATE MODE=$MODE > "$W.log" 2>&1 \
        && echo "RUN_OK $c q=$QUEUE r=$RATE m=$MODE" || echo "RUN_FAIL $c q=$QUEUE r=$RATE m=$MODE"
done
