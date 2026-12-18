"""The DRAM controller's queue and its page hits, from the DRAMSys recorder databases of one point (2026-12-14, for the
DRAM latency note). For every read transaction of a channel: its arrival at the controller, its completion, whether it
needed an activation (page empty), a precharge and an activation (page conflict), or neither (page hit), and the number
of transactions already in the controller when it arrived. Prints the shares per queue-depth bin and writes a JSON record.
Usage: dram_queue_hits.py <point dir with saf.json and hw-gather/run> <out.json> [cluster ids...]"""
import sys, json, sqlite3, glob, collections
import numpy as np

point, out = sys.argv[1], sys.argv[2]
want = [int(c) for c in sys.argv[3:]] or None
saf = json.load(open(point + "/saf.json"))
rec = {}
for e in saf["endpoints"]:
    node = e["node"]; idx = e.get("recording", node)
    if want is not None and node not in want: continue
    f = glob.glob(f"{point}/hw-gather/run/DRAMSysRecordable{idx}_*_ch0.tdb")
    if f: rec[node] = f[0]
result = {}
for node, f in sorted(rec.items()):
    db = sqlite3.connect("file:" + f + "?mode=ro", uri=True)
    unit, clk = db.execute("SELECT UnitOfTime, clk FROM GeneralInfo").fetchone()
    names = [r[0] for r in db.execute("SELECT DISTINCT PhaseName FROM Phases")]
    tx = {}
    for tid, addr, cmd, tgen in db.execute("SELECT ID, Address, Command, TimeOfGeneration FROM Transactions WHERE Command='R'"):
        tx[tid] = {"addr": addr, "gen": tgen, "arr": None, "done": None, "act": 0, "pre": 0, "rd_strobe": None}
    for name, b, e, sb, se, tid, rk, bg, bk in db.execute("SELECT PhaseName, PhaseBegin, PhaseEnd, DataStrobeBegin, DataStrobeEnd, Transact, Rank, BankGroup, Bank FROM Phases"):
        t = tx.get(tid)
        if t is None: continue
        if name in ("REQ", "BEGIN_REQ"): t["arr"] = b if t["arr"] is None else min(t["arr"], b)
        elif name in ("RESP", "BEGIN_RESP", "END_RESP"): t["done"] = e if t["done"] is None else max(t["done"], e)
        elif name == "ACT": t["act"] += 1
        elif name in ("PRE", "PREPB", "PREAB"): t["pre"] += 1
        elif name in ("RD", "RDA"): t["rd_strobe"] = (sb, se); t["bank"] = rk * 1000 + bg * 100 + bk
    # the controller holds a transaction from its REQ (accepted by DRAMSys) to the end of its read data strobe; the RESP phase
    # is the bridge taking the data, a little later. A transaction is one 32-byte burst: the bridge slices every 256-byte request
    # of the engine into eight. The controller's buffer holds at most 128 of them (MaxActiveTransactions): 4 KB, 16 requests.
    rows = [t for t in tx.values() if t["arr"] is not None and t["rd_strobe"] is not None]
    scale = 1e-3 if unit.lower() == "ps" else 1.0
    arr = np.array([t["arr"] for t in rows], dtype=float) * scale; done = np.array([t["rd_strobe"][1] for t in rows], dtype=float) * scale
    resp = np.array([t["done"] if t["done"] is not None else t["rd_strobe"][1] for t in rows], dtype=float) * scale
    order = np.argsort(arr); arr, done, resp = arr[order], done[order], resp[order]
    kind = np.array([2 if t["pre"] else (1 if t["act"] else 0) for t in rows])[order]       # 0 hit, 1 empty, 2 conflict
    depth = np.arange(len(arr)) - np.searchsorted(np.sort(done), arr, side="left")          # in the controller when this one arrived
    depth = np.clip(depth, 0, None)
    bins = [0, 1, 32, 64, 96, 128, 160, 192, 256, 320, 400, 10**9]
    table = []
    for lo, hi in zip(bins, bins[1:]):
        m = (depth >= lo) & (depth < hi)
        if m.sum() == 0: continue
        table.append({"depth_from": lo, "depth_to": hi, "n": int(m.sum()), "hit": float((kind[m] == 0).mean()), "empty": float((kind[m] == 1).mean()), "conflict": float((kind[m] == 2).mean()),
                      "residence_mean_ns": float((resp - arr)[m].mean())})
    # the number of bursts inside the controller over time (accepted and not yet drained), sampled every 50 ns
    t_ev = np.concatenate([arr, done]); d_ev = np.concatenate([np.ones(len(arr)), -np.ones(len(done))]); o = np.lexsort((d_ev, t_ev)); t_ev, occ = t_ev[o], np.cumsum(d_ev[o])
    grid = np.arange(arr.min() - 100, done.max() + 100, 50.0); occ_grid = occ[np.clip(np.searchsorted(t_ev, grid, side="right") - 1, 0, len(occ) - 1)]; occ_grid[grid < t_ev[0]] = 0
    series = {"t_ns": grid.round(1).tolist(), "depth": occ_grid.astype(int).tolist()}
    # the data bus's busy share per 50-ns cell (two pseudo channels), against the bursts inside the controller in that cell
    sb = np.array([t["rd_strobe"][0] for t in rows], dtype=float)[order] * scale; se = np.array([t["rd_strobe"][1] for t in rows], dtype=float)[order] * scale
    busy = np.zeros(len(grid)); cell = 50.0
    for b, e in zip(sb, se):                                                 # a strobe (1.1 ns) lies inside one cell, or straddles two
        i = int((b - grid[0]) // cell)
        if 0 <= i < len(grid):
            end_i = grid[i] + cell
            busy[i] += min(e, end_i) - b
            if e > end_i and i + 1 < len(grid): busy[i + 1] += e - end_i
    busy_share = busy / (cell * 2)
    # the distinct banks engaged by the bursts inside the controller, per cell
    bank = np.array([t["bank"] for t in rows])[order]
    banks = np.zeros(len(grid), dtype=int)
    for gi, tg in enumerate(grid):
        lo = np.searchsorted(arr, tg - 3000); hi = np.searchsorted(arr, tg, side="right")
        m = done[lo:hi] > tg
        banks[gi] = len(np.unique(bank[lo:hi][m])) if m.any() else 0
    mid = (grid > arr.min() + 2000) & (grid < arr.max() - 2000)
    bus_by_banks = []
    for lo_, hi_ in ((0, 1), (1, 8), (8, 16), (16, 24), (24, 32), (32, 40), (40, 48), (48, 65)):
        m = mid & (banks >= lo_) & (banks < hi_)
        if m.sum() >= 20: bus_by_banks.append({"banks_from": lo_, "banks_to": hi_, "share_of_time": float(m.sum() / mid.sum()), "bus_busy": float(busy_share[m].mean()), "bursts_inside": float(occ_grid[m].mean())})
    bus_by_depth = []
    for lo, hi in zip(bins, bins[1:]):
        m = mid & (occ_grid >= lo) & (occ_grid < hi)
        if m.sum() < 20: continue
        bus_by_depth.append({"depth_from": lo, "depth_to": hi, "cells": int(m.sum()), "share_of_time": float(m.sum() / mid.sum()), "bus_busy": float(busy_share[m].mean())})
    active = occ_grid[mid]
    at_cap = float(np.mean(active >= 128)) if len(active) else 0.0
    result[node] = {"unit": unit, "clk": clk, "phase_names": names, "bursts": len(rows), "hit": float((kind == 0).mean()), "empty": float((kind == 1).mean()), "conflict": float((kind == 2).mean()),
                    "depth_at_arrival_mean": float(depth.mean()), "residence_mean_ns": float((resp - arr).mean()), "inside_mean": float(np.mean(active)) if len(active) else 0.0, "inside_max": int(occ.max()), "share_above_128": at_cap,
                    "by_depth": table, "bus_by_depth": bus_by_depth, "bus_busy_mean": float(busy_share[mid].mean()), "banks_engaged_mean": float(banks[mid].mean()), "bus_by_banks": bus_by_banks, "series": dict(series, banks=banks.tolist())}
    print("cluster %d: %d bursts; hit %.1f %% empty %.1f %% conflict %.1f %%; bursts inside the controller: at arrival mean %.1f, over the middle of the step mean %.1f, max %d (%.0f %% of the time above 128); residence REQ->RESP mean %.0f ns" % (
        node, len(rows), 100 * result[node]["hit"], 100 * result[node]["empty"], 100 * result[node]["conflict"], depth.mean(), result[node]["inside_mean"], result[node]["inside_max"], 100 * at_cap, (resp - arr).mean()))
    for r in table: print("   depth %4d-%-4s n %6d  hit %.2f empty %.2f conflict %.2f  residence %.0f ns" % (r["depth_from"], r["depth_to"] if r["depth_to"] < 10**9 else "", r["n"], r["hit"], r["empty"], r["conflict"], r["residence_mean_ns"]))
    print("   banks engaged by the bursts inside: mean %.1f of 64; bus busy by banks engaged: %s" % (banks[mid].mean(), ", ".join("%d-%d: %.0f %% of the time, bus %.0f %%" % (r["banks_from"], r["banks_to"] - 1, 100 * r["share_of_time"], 100 * r["bus_busy"]) for r in bus_by_banks)))
    print("   bus busy over the middle of the step: %.1f %%; by bursts inside the controller: %s" % (100 * busy_share[mid].mean(), ", ".join("%d-%s: %.0f %% of the time, bus %.0f %%" % (r["depth_from"], r["depth_to"] if r["depth_to"] < 10**9 else "", 100 * r["share_of_time"], 100 * r["bus_busy"]) for r in bus_by_depth)))
    db.close()
json.dump(result, open(out, "w")); print("wrote", out)
