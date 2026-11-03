# Experiment 2C — analysis

All 28 runs passed every check (24 owner-computes, 4 index-chunk). Three runs first failed in
the *analysis*, not the simulation: on busy 16-cluster runs the program's start marker got
mixed into simulator trace output. The runner now starts capturing at the program's first
output; those runs were redone and pass.

**Answer: stripe at the 8 KiB region granularity.** Region striping keeps every endpoint's L32
exactly at the global value and balances load perfectly. It reaches 208 GB/s on 4 endpoints and
832 GB/s on 16, the same as the ideal 2B scaling. Entry striping loses 9–11%, chunk placement
loses up to 72%. With owner-computes, every placement is predicted to within 10% by one rule:
**the slowest endpoint's two-bus bound**.

## Results (owner-computes; GB/s, both trials)

| E, C | 256 B entry | 8 KiB region | chunk (N / E) | region, index-chunk check |
| --- | ---: | ---: | ---: | ---: |
| 4, 1 | 189–192 (η_load 0.96–0.98) | **208.3** (1.00) | 57–70 (0.27–0.33, 2 endpoints used) | 143 |
| 4, 32 | 185–186 (0.96–0.97) | **203–206** (1.00) | 140–185 (0.67–0.89) | 168 |
| 16, 1 | 737–749 (0.94–0.96) | **831.7** (1.00) | 421 (0.50, 9 endpoints used) | 302 |
| 16, 32 | 733–740 (0.94–0.98) | **814–816** (1.00) | 508–559 (0.61–0.67) | 336 |

Locality per endpoint (L32,e, from endpoint-local addresses): region and chunk exactly 4.00
everywhere. Entry striping gives 3.9–4.2 for C = 1 and **3.5–4.1 for C = 32** (L32,eff 3.74–3.81).

## What the results say

**1. 8 KiB region striping keeps both locality and balance (H2C-1, H2C-4 confirmed).** Each
region lands whole on one endpoint, so L32,e = 4.00 exactly. Regions are dealt round-robin, so
every endpoint gets exactly 1,024 entries. Bandwidth equals the clean 2B weak scaling (208.3 and
831.7 GB/s at C = 1). C = 32 costs 1–2.5%, the run-edge effect also seen in 2A.

**2. 256 B entry striping loses 9–11%, for two reasons (H2C-2 confirmed, mildly).**
- *Balance:* entries are dealt one by one, so endpoint loads vary with the index pattern
  (η_load 0.94–0.98). The slowest endpoint decides the finish time.
- *Locality:* consecutive entries go to different endpoints. An endpoint's 8 KiB local region
  then covers 32 × E global entries. A fragmented trace (C = 32) has run edges, so some local
  regions hold fewer entries: L32,e drops to 3.5–3.9. Regions with fewer entries are row-bus bound
  (2A: fewer than 3 entries per region is the expensive case).

**3. Chunk placement keeps locality but loses balance badly (H2C-3 confirmed).** One contiguous
chunk per endpoint keeps L32 = 4, but where the data lies decides the load. With C = 1 the one
spatial cluster covers only 2 of 4 (or 9 of 16) chunks: η_load = 0.27–0.50 and bandwidth falls to a
third or half. With C = 32 the pieces spread better (η_load 0.61–0.89), but it still loses 11–39%.

**4. One rule predicts all owner-computes runs.** For each endpoint, compute its two-bus bound
from its own regions (2A, `../exp2a_fragmentation/analysis.md`). The gather finishes when the
slowest endpoint finishes, so

    system bound = K_total × 256 B / max over endpoints of (K_e × 256 B / bound_e)

Measured / system bound = 0.88–0.92 for all 24 owner-computes runs, across all three placements,
both E and both C. The same ~0.9 factor appears in every single-endpoint run (2A). So
**per-endpoint L32 (really: entries per region) + per-endpoint load** predicts the system,
with no extra term, *as long as each endpoint's data is gathered by a nearby requester*.

**5. All-to-all gathering (index-chunk) is the exception: 33–73% of the bound.** Here each
requester takes a slice of the index list and fetches from every endpoint. DRAM locality is
unchanged (row opens 2.03 per entry, L32,e = 4), and NoC links stay below ~27 GB/s on average.
But each endpoint only delivers ~26 GB/s while busy (53 with owner-computes). The trace shows why:
- with owner-computes, a request waits a constant ~300 ns: a full queue at a saturated endpoint
  (Little's law: 64 requests in flight × 256 B / 53 GB/s ≈ 309 ns);
- with index-chunk, the median wait is only 92 ns (p90 236 ns, max 739 ns). The endpoints are
  *starved*, and each requester keeps only about 11 rows in flight instead of ~64.

Requests now cross 3.8 hops on average and see very different latencies. INFERRED, not
isolated: the SoftHier DMA backend retires rows in issue order, so one slow reply blocks the slots
of faster later ones, and the requester's effective window shrinks. It is worse at E = 16 (33–37% of
the bound) than at E = 4 (62–73%), where routes are shorter and latencies more uniform.

## Does it make sense?

Yes for points 1–4: they follow directly from the per-endpoint two-bus model plus load balance,
and the model reaches the same 0.9 factor as in 2A. Point 5 is a new, real effect. Its
measurements (endpoints starved, short waits, wide latency spread) are clear, but the exact
mechanism in the requester (in-order retirement vs NoC bridge limits) still needs an isolating
test, e.g. a larger burst queue or out-of-order retirement in the DMA model.

## Take-aways

- **Placement:** stripe KV data across HBM endpoints at the DRAM locality-region granularity
  (8 KiB here). It gives locality *and* balance; 256 B striping costs ~10%, coarse chunks up to 72%.
- **Requester assignment:** have each endpoint's data gathered by a nearby requester. Splitting
  one gather across requesters by index range makes every requester talk to every endpoint, and
  costs 2–3× in this model.
- **Model:** system bandwidth ≈ 0.9 × K_total × 256 B / max_e(time bound of endpoint e), where
  each endpoint's bound comes from its own entries-per-region counts.
