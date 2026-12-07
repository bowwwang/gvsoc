#!/bin/bash
# Remove the by-products of finished sparse-sweep runs of every stage: the DRAMSys recordable databases (read once by
# the analyzer; engine_issue_profile.py and dram_channel_latency.py need them, run those first), the raw simulation log (the
# Perfetto conversion reads it; file the trace under experiments/ first), the empty trace file, the preload binaries, the
# launch config and the disassembly dump. Keeps saf.json, report.log, workload.json, perfetto.json. Also removes moved-aside
# t0_HHMM copies. A run without saf.json is left alone unless --all is given. Usage: clean_saf_byproducts.sh [--all]
set -e
SAF=/scratch2/bowwang/qs3d_3d_model/soft_hier_sdk/implementation/build/sparse_sweep     # every stage (saf, exp7, exp8*, ...): the older stages held 128 GB of recorders until 2026-12-07
before=$(df -k $SAF | tail -1 | awk '{print $4}')
n=0
for d in $(find $SAF -maxdepth 5 -type d -name "t0_[0-9][0-9][0-9][0-9]"); do rm -rf "$d"; n=$((n+1)); done
echo "removed $n moved-aside copies"
m=0
for d in $(find $SAF -maxdepth 5 -type d -name "t0*"); do
    if [ -f "$d/saf.json" ] || [ -f "$d/exp8.json" ] || [ -f "$d/exp2.json" ] || [ "$1" = "--all" ]; then
        # a finished, analysed run: the recorders, the raw log, the preload binaries (rebuilt with the point), the launch
        # config and the disassembly dump go; saf.json / exp*.json / results.json / workload.json / figures / perfetto stay
        rm -f "$d"/hw-gather/run/DRAMSysRecordable*.tdb "$d"/hw-gather/run/simulation.log "$d"/hw-gather/run/trace_file.txt \
              "$d"/hw-gather/run/gvsoc_config.json "$d"/hw-gather/preload*.elf "$d"/hw-gather/sw/*.dump
        m=$((m+1))
    fi
done
after=$(df -k $SAF | tail -1 | awk '{print $4}')
echo "cleaned $m runs; freed $(( (after - before) / 1024 / 1024 )) GB; free now $(( after / 1024 / 1024 )) GB"
