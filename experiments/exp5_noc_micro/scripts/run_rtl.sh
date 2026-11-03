#!/usr/bin/env bash
# Run the Experiment 5 RTL micro-benchmarks (FlooNoC c48b645, tb_exp5) with Questa.
# Usage: bash run_rtl.sh <IN_FIFO> <OUT_FIFO> [case ...]
# Requires the compiled library in $FLOONOC/exp5/work (see README: compile.tcl).
set -eo pipefail
FLOONOC=${FLOONOC:-/scratch2/bowwang/spatz_nf/sparse-dma/FlooNoC}
IN=${1:-2}; OUT=${2:-2}; shift 2 || true
CASES=${@:-p1 p2a p2b p2c p3 p4_3 p4_4 p5 p6a p6b p7_2 p7_3 p7_4 p7f_2 p7f_3 p7f_4 h1 h2 h2d hc}
Z200=$(printf '0%.0s' $(seq 1 200))
args() {   # case -> "N plusargs"
    case $1 in
        p1)   echo "1 +SRC_W=1" ;;
        p2a)  echo "1 +SRC_W=1 +PATTERN=111001111111" ;;
        p2b)  echo "1 +SRC_W=1 +PATTERN=11110000 +REPEAT=1" ;;
        p2c)  echo "1 +SRC_W=1 +PATTERN=$Z200" ;;
        p3)   echo "1 +SRC_W=1 +SRC_S=1" ;;
        p4_3) echo "1 +SRC_W=1 +SRC_S=1 +SRC_U=1" ;;
        p4_4) echo "1 +SRC_W=1 +SRC_S=1 +SRC_U=1 +SRC_L=1" ;;
        p5)   echo "1 +SRC_W=1 +SRC_S=1 +PATTERN=$Z200" ;;
        p6a)  echo "2 +SRC_W=1" ;;
        p6b)  echo "2 +SRC_W=1 +SRC_S=2" ;;
        p7_*) n=${1#p7_};  echo "$n +SRC_W=1 +SRC_S=$(( (1<<n) - 2 ))" ;;
        p7f_*) n=${1#p7f_}; echo "$n +SRC_W=1 +SRC_S=$(( (1<<n) - 1 ))" ;;
        h1)   echo "1 +SRC_W=1 +DEST_MODE=1" ;;
        h2)   echo "1 +SRC_W=1 +SRC_S=1 +DEST_MODE=1" ;;
        h2d)  echo "1 +SRC_W=1 +SRC_S=1 +DEST_MODE=2" ;;
        hc)   echo "2 +SRC_W=1 +SRC_S=3 +DEST_MODE=1" ;;
        hc4)  echo "4 +SRC_W=1 +SRC_S=15 +DEST_MODE=1" ;;
    esac
}
OUTDIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)/rtl_runs/in${IN}_out${OUT}${RATE:+_r$RATE}"
mkdir -p "$OUTDIR"
cd "$FLOONOC/exp5"
for c in $CASES; do
    read -r n pa <<< "$(args $c)"
    questa-2023.4 vsim -64 -c -t 1ps -voptargs=+acc tb_exp5 -GN=$n -GInFifo=$IN -GOutFifo=$OUT \
        $pa +RATE=${RATE:-100} +END=6000 +LOG="$OUTDIR/$c.log" -do "run -all; quit -code 0" > "$OUTDIR/$c.vsim.log" 2>&1 \
        && echo "RTL_OK $c in=$IN out=$OUT" || echo "RTL_FAIL $c in=$IN out=$OUT"
done
