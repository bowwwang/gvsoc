#!/bin/bash
# Remove the by-products of finished sparse-sweep runs: the DRAMSys recordable databases (32 per run, read once by
# the analyzer), the raw simulation log (the Perfetto conversion reads it; file the trace under experiments/ first)
# and the empty trace file. Keeps saf.json, report.log, workload.json, perfetto.json. Also removes moved-aside
# t0_HHMM copies. A run without saf.json is left alone unless --all is given. Usage: clean_saf_byproducts.sh [--all]
set -e
SAF=/scratch2/bowwang/qs3d_3d_model/soft_hier_sdk/implementation/build/sparse_sweep/saf
before=$(df -k $SAF | tail -1 | awk '{print $4}')
n=0
for d in $(find $SAF -maxdepth 5 -type d -name "t0_[0-9][0-9][0-9][0-9]"); do rm -rf "$d"; n=$((n+1)); done
echo "removed $n moved-aside copies"
m=0
for d in $(find $SAF -maxdepth 5 -type d -name "t0*"); do
    if [ -f "$d/saf.json" ] || [ "$1" = "--all" ]; then
        rm -f "$d"/hw-gather/run/DRAMSysRecordable*.tdb "$d"/hw-gather/run/simulation.log "$d"/hw-gather/run/trace_file.txt
        m=$((m+1))
    fi
done
after=$(df -k $SAF | tail -1 | awk '{print $4}')
echo "cleaned $m runs; freed $(( (after - before) / 1024 / 1024 )) GB; free now $(( after / 1024 / 1024 )) GB"
