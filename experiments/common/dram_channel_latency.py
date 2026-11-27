#!/usr/bin/env python3
"""In-channel view of a run from its DRAM recorder databases (one per channel, before clean_saf_byproducts.sh removes them):
per read transaction the time from its arrival at the channel controller to the end of its data (in-channel latency) and the
wait before its read command; per channel the busy span and the reads; chip-wide medians and the 90th percentile. Set against
the engine-side row latency (SLOT_ISSUE -> ROB_ARRIVE, latency_by_owner.py) this tells how much of a row's latency is spent
inside the channel and how much on the way to it. Usage: dram_channel_latency.py <run dir with hw-gather/run> [--channels 0,1,...]
"""
import argparse, sqlite3, statistics as st
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run'); ap.add_argument('--channels', default=None)
    a = ap.parse_args()
    run = Path(a.run) / 'hw-gather' / 'run'
    dbs = sorted(run.glob('DRAMSysRecordable*_ch0.tdb'), key=lambda p: int(p.name.split('Recordable')[1].split('_')[0]))
    want = set(int(c) for c in a.channels.split(',')) if a.channels else None
    lat_all, wait_all = [], []; per = []
    for p in dbs:
        idx = int(p.name.split('Recordable')[1].split('_')[0])
        db = sqlite3.connect(f'file:{p}?mode=ro', uri=True)
        rows = db.execute("SELECT t.TimeOfGeneration, p.PhaseBegin, p.DataStrobeEnd FROM Phases p JOIN Transactions t ON p.Transact = t.ID WHERE p.PhaseName IN ('RD','RDA')").fetchall()
        if not rows: continue
        if want is not None and len(per) not in want: per.append(None); continue
        lat = [(e - g) / 1000 for g, b, e in rows]; wait = [(b - g) / 1000 for g, b, e in rows]          # ps -> ns
        span = (max(e for g, b, e in rows) - min(g for g, b, e in rows)) / 1e6                              # us
        depth = db.execute('SELECT AVG(AverageBufferDepth), MAX(AverageBufferDepth) FROM BufferDepth').fetchone()
        per.append((idx, len(rows), st.median(lat), sorted(lat)[int(0.9 * len(lat))], st.median(wait), span, depth[0], depth[1]))
        lat_all += lat; wait_all += wait
    per = [x for x in per if x]
    print(f'{len(per)} channels with reads; chip-wide in-channel latency (arrival -> data end) median {st.median(lat_all):.0f} ns, p90 {sorted(lat_all)[int(0.9*len(lat_all))]:.0f} ns; wait before the read command median {st.median(wait_all):.0f} ns')
    print(f"{'db':>4s} {'reads':>7s} {'lat med':>8s} {'lat p90':>8s} {'wait med':>9s} {'span us':>8s} {'bank buf avg':>12s} {'max':>5s}")
    for idx, n, lm, l9, wm, span, davg, dmax in per[:6] + ([('...',) * 8] if len(per) > 12 else []) + per[-6:]:
        if idx == '...': print('  ...'); continue
        print(f'{idx:4d} {n:7d} {lm:8.0f} {l9:8.0f} {wm:9.0f} {span:8.1f} {davg:12.3f} {dmax:5.1f}')


if __name__ == '__main__':
    main()
