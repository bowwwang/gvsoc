#!/usr/bin/env python3
"""Where a gathered row spends its time, split in three, by matching the engine's slot trace (SLOT_ISSUE with the row's
address and cycle, ROB_ARRIVE when its data is back) with the DRAM recorder's transactions (TimeOfGeneration = arrival at the
channel controller, DataStrobeEnd = data sent back): (1) engine issue -> channel arrival (the request's way through the cluster's
wide port, the mesh interface, the router and the owning tile), (2) inside the channel, (3) channel -> engine (the data's way
back, landing in the reorder buffer). Per row the hop distance between the requesting cluster and the channel's cluster is known
from the address, so the split is given by distance. Run before clean_saf_byproducts.sh removes the raw log and the databases.
Usage: row_path_split.py <t0 dir> [--clusters 0,5,10] [--max-rows 200000]
"""
import argparse, json, re, sqlite3, bisect, statistics as st
from collections import defaultdict
from pathlib import Path

EV = re.compile(r'/chip/cluster_(\d+)/idma/axi_read/trace\s*\] (SLOT_ISSUE|ROB_ARRIVE) id=(\d+)(?: addr=(0x[0-9a-f]+))?.* cycle=(\d+)')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run'); ap.add_argument('--clusters', default=None); ap.add_argument('--max-rows', type=int, default=300000)
    a = ap.parse_args()
    t0 = Path(a.run); res = json.loads((t0 / 'results.json').read_text()); m = res['workload']; arch = m['architecture']
    base, space, nx = arch['mem3d_addr_base'], arch['mem3d_node_space'], arch['num_cluster_x']
    want = set(int(c) for c in a.clusters.split(',')) if a.clusters else None
    log = next(p for p in (t0 / 'hw-gather' / 'run').glob('*.log') if p.stat().st_size > 1000000)
    issue = {}; rows = []                                  # (cluster, id) -> (addr, issue_ns); rows: (cluster, channel, addr_local, issue_ns, arrive_ns)
    with log.open(errors='ignore') as f:
        for line in f:
            if 'axi_read' not in line: continue
            g = EV.search(line)
            if not g: continue
            c, kind, i, addr, cyc = int(g.group(1)), g.group(2), int(g.group(3)), g.group(4), int(g.group(5))
            if want is not None and c not in want: continue
            if kind == 'SLOT_ISSUE' and addr: issue[(c, i)] = (int(addr, 16), cyc)
            elif kind == 'ROB_ARRIVE' and (c, i) in issue:
                ad, ts = issue.pop((c, i))
                if ad >= base: rows.append((c, (ad - base) // space, (ad - base) % space, ts, cyc))
                if len(rows) >= a.max_rows: break
    print(f'{len(rows)} rows matched in the engine trace ({log.name})')
    run = t0 / 'hw-gather' / 'run'
    dbs = sorted(run.glob('DRAMSysRecordable*_ch0.tdb'), key=lambda p: int(p.name.split('Recordable')[1].split('_')[0]))
    chan_db = [p for p in dbs if sqlite3.connect(f'file:{p}?mode=ro', uri=True).execute("SELECT COUNT(*) FROM Phases WHERE PhaseName IN ('RD','RDA')").fetchone()[0] > 0]
    by_chan = defaultdict(list)
    for r in rows: by_chan[r[1]].append(r)
    out = defaultdict(lambda: ([], [], []))               # distance -> (to channel, inside, back)
    unmatched = 0
    for ch, rs in by_chan.items():
        if ch >= len(chan_db): continue
        db = sqlite3.connect(f'file:{chan_db[ch]}?mode=ro', uri=True)
        tx = defaultdict(list)
        for addr, gen, end in db.execute("SELECT t.Address, t.TimeOfGeneration, p.DataStrobeEnd FROM Phases p JOIN Transactions t ON p.Transact = t.ID WHERE p.PhaseName IN ('RD','RDA')"):
            tx[int(addr)].append((gen / 1000.0, end / 1000.0))   # ps -> ns
        for k in tx: tx[k].sort()
        for c, _, al, ts, ta in rs:
            cands = tx.get(al)
            if not cands: unmatched += 1; continue
            j = bisect.bisect_left(cands, (ts, 0))
            if j >= len(cands) or cands[j][0] > ta: unmatched += 1; continue
            gen, end = cands[j]
            d = abs(c % nx - ch % nx) + abs(c // nx - ch // nx)
            out[d][0].append(gen - ts); out[d][1].append(end - gen); out[d][2].append(ta - end)
    print(f'unmatched rows (address not found or outside the row\'s life): {unmatched}')
    print(f"{'hops':>4s} {'rows':>7s} {'engine->channel':>16s} {'inside channel':>15s} {'channel->engine':>16s} {'total':>7s}   (median ns, p90 in brackets)")
    for d in sorted(out):
        a_, b_, c_ = out[d]
        f = lambda v: f'{st.median(v):6.0f} [{sorted(v)[int(0.9*len(v))]:5.0f}]'
        print(f'{d:4d} {len(a_):7d} {f(a_):>16s} {f(b_):>15s} {f(c_):>16s} {st.median([x+y+z for x,y,z in zip(a_,b_,c_)]):7.0f}')


if __name__ == '__main__':
    main()
