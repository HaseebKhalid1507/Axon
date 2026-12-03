# MoE pool tuning and the M3a measurement (M3a PR C)

- Date: 2026-12-03 (rules committed 2026-12-02, before any measured run). Branch: perf/moe-pool-tune. Base: main
  c0aeb44 (#291, PR B, merged). Status: draft PR.
- Pick / design: M3a of the multi-session / bigger-models plan (`specs/multiuser-bigmodels-plan.md` §M3a, amended
  12-01), designed in `specs/m3a-moe-pool-design.md` §5 PR C, with the foreman's decisions (§6.4): the TTFT bar is
  primary (§6.4.1), throughput secondary (§6.4.8: a 4090 at 2.2–2.5× closes M3a with the gap recorded, under 2.2×
  it doesn't), the chunk floor's MoE default from data (§6.4.6), the hand-over during a lone prefill
  (`adopt_prefill`) is M4's (§6.4.7), not here.

## Pre-registered rules (committed before the first measured run; not changed after)

### The anatomy (a normal bella job, first)
A normal job (co-tenants allowed, so its numbers decide which knobs to build, never a bar): gpt-oss-20b, both arms
pinned `--gpu-experts 14 --ctx 32768 --cache-ram 3G`, the pool at `--parallel 4`. `AXON_SERVE_TRACE` (step wall
time by rows, feeds by tokens) and `AXON_MOE_PROFILE` (this PR: a pool step's per-layer GPU segment, launch time,
round trip, CPU experts and distinct experts, summed by rows). It decides:
- **`Kind::Decode` for small CPU batches** (§4.2): built (a constant, no env) only if, at B = 2 and 4 rows, the CPU
  experts' ms per layer with `AXON_MOE_DECODE_NB=8` is ≥ 5 % below `Kind::Wide`'s (the profiled `experts` column,
  per step, at the same rows) **and** the timing run's `pool-256-d8` arm's classic C = 4 agg (median of the rounds)
  isn't below `pool-256`'s. Else dropped.
- **PR D (segment graphs)**: worth a design only if the launch column is ≥ 8 % of a mixed 4-row step's wall
  (design §5 PR D's threshold). The launch column is an upper bound (the host's issue time; the GPU runs kernels as
  they come), so below 8 % closes it.
- **The chunk floor's MoE default**: provisional from the anatomy (the same rule as below on its one pair a size),
  confirmed or replaced by the timing run's floor cells (below). The default applies to a MoE pool only; dense
  serving keeps 256.

### bella, `--timing bella` (the owner window, the CLEAN rule)
- Model and pins: gpt-oss-20b MXFP4, both arms `--gpu-experts 14 --ctx 32768 --cache-ram 3G` (the engine is
  compared, not the placement), default threads.
- Arms: **main** = main c0aeb44's binary, default serving (one request at a time on one cache, M1's tier);
  **pool-F** = this PR's binary, `--parallel 4 --prefill-chunk F`, F in {64, 128, 256}; **pool-256-d8** = pool-256
  with `AXON_MOE_DECODE_NB=8` (classic cells only; the `Kind` check above). One fresh server per arm per round;
  3 rounds; round r runs the arms in an order rotated by r. Prompts are seeded by (round, cell, request): every arm
  gets the same requests in the same order. The filler's tokens per word are calibrated once, on the job's first
  server (a function of the tokenizer alone).
- The measured binary is the PR's at the time the job is queued, its floor given by `--prefill-chunk` on every
  pool arm. If the floor default lands as a constant afterwards, that constant is the only change on the measured
  path (said in the PR, with the diff).
- Cells (`scripts/m3a_bench.py`, `/v1/completions`, streamed, greedy):
  - **classic** C = 1 / 2 / 4 / 8 (every arm): N = max(4, 2C) requests of 512 unique tokens, 256 out each; agg
    tok/s, TTFT p50/p99, ITL p50/p99. The bars read the default floor's arm.
  - **turn in flight** (every arm but pool-256-d8): 4 sessions of 6,000 tokens (the §6.4.2 cell, 4 × ≤ 8k), primed unmeasured;
    per round 3 pairs of each turn size N in {64, 256, 1,110} new tokens (16 out): alone (nothing else in
    flight) vs in flight (3 turns of 64 new tokens on sessions 1–3, 256 out, decoding; the measured turn goes once
    all 3 stream, or after 5 s on a one-at-a-time server). 9 pairs a size over the 3 rounds. Each turn's
    `cached_tokens` is recorded: a turn that didn't reuse its session's prefix is reported, not dropped.
- **Exactness first:** every request's text md5 must be equal across the arms and the rounds (greedy; the pool's
  contract is every reply bit-identical to its solo run). A mismatch stops the analysis: it's a bug, not a number.
- **Bars** (medians over the 3 rounds unless said):
  1. **TTFT (primary, §6.4.1):** at the default floor, for each turn size, the p50 of the 9 paired differences
     TTFT(in flight) − TTFT(alone) ≤ 0.5 s; and the 64-token turn's in-flight TTFT p50 ≤ 0.5 s absolute.
  2. **One stream:** pool classic C = 1 agg ≥ 0.95× main's C = 1.
  3. **Throughput (secondary):** pool classic C = 4 agg ≥ 1.4× the pool's own C = 1.
  - **Kill (the plan's):** pool C = 4 agg < 1.15× the pool's C = 1 **and** no TTFT gain (the pool's in-flight
    TTFT p50 not below main's for any turn size) → M3a stays opt-in and M3b doesn't flip the default.
- **The floor default:** among F in {64, 128, 256}, the one with the lowest background ITL p99 during an
  in-flight prefill among those meeting bar 1; if none meets it, the one with the lowest 1,110-token difference
  p50. Within 5 % of each other on the deciding number: the larger floor (fewer passes, more prefill throughput).
- CLEAN: a run the window rule marks TAINTED (owner input during it) is rerun; its numbers don't count.

### RTX 4090 pod (≤ $2, one booking, `--timing 4090`)
- Every binary built on bella and staged before booking (kernels are NVRTC-compiled on the GPU at first use; no
  rustc on the pod). Qwen3-30B-A3B-Instruct-2507 Q4_K_M, `--gpu-experts auto`: the banner must say 48 of 48
  resident, else `--ctx` shrinks until it does (said here). Arms: main c0aeb44 (one at a time) and this PR's
  `--parallel 8`, the same pod, 2 rounds, rotated.
- Cells: classic C = 1 / 4 / 8.
- Bars: C = 8 agg ≥ 2.5× the pool's own C = 1 (§6.4.8: 2.2–2.5× closes M3a with the gap recorded; below 2.2× it
  doesn't); pool C = 1 ≥ 0.95× main's; TTFT p50 at C = 8 < 1 s. Exactness as on bella. gpt-oss all resident at C =
  1 / 4 / 8 in the remaining minutes: informational.

## What changed
- `AXON_MOE_PROFILE` covers a pool's steps and feeds (`src/cuda/qwen2/moe.rs`): steps summed by their rows, a report
  every 64 steps of that many rows, with the `launch` (host issue time) and `used` (distinct experts a CPU layer ran)
  columns. A profiled step is never captured and gives the same bits (`moe_pool_graphs`).
- `AXON_MOE_DECODE_NB` (the anatomy's switch, f7c1325) is gone again (943e149): the rule below dropped `Kind::Decode`.
  `src/model/moe.rs` is main's.
- No floor constant: the provisional MoE default is 256, main's (below). The bella timing run confirms or replaces it.
- `serve_moe_short_ctx` (#291 review), `scripts/m3a_bench.py` (the bench client).

## Results

### The anatomy: 1202-220724-fa5d (normal bella job, RTX 5070 Ti Laptop, co-tenants allowed)
f7c1325 vs main c0aeb44. Every server's banner: `14 of 24 expert layers resident on the GPU (5.55 GiB)`, ctx 32768;
the pool's `4 slots over 512 KV pages x 64 = 32768 tokens (1.50 GiB)`. Job peak VRAM 9,756 MB, RAM 9,801 MB: the pinned
placement plus a 4-slot pool fits at `--ctx 32768`. (The first anatomy, 1202-213502-819f, is void: its scripts didn't
pass `--device cuda`, so serve ran on the CPU and the pool arms refused to start. Fixed, and a server that dies now
fails the job.) Exactness: every request's md5 equal across the 6 servers (main, pool at floors 64/128/256, the two
profiled ones): 31 of 31 keys, 124 replies.

Profiled pool steps (`AXON_MOE_PROFILE`, medians of the 64-step reports; experts = the 10 CPU layers' sum a step):

| rows | arm | n | wall ms | CPU experts ms | launch ms | launch % of wall |
|---|---|---|---|---|---|---|
| 2 | Wide (prof) | 8 | 38.41 | 22.66 | 0.396 | 1.02 |
| 2 | Decode, NB=8 (profd) | 8 | 40.00 | 24.13 | 0.448 | 1.13 |
| 4 | Wide (prof) | 7 | 48.47 | 31.80 | 0.414 | 0.86 (max 0.93) |
| 4 | Decode, NB=8 (profd) | 7 | 51.37 | 31.62 | 0.395 | 0.75 |

- **`Kind::Decode`: dropped.** The rule asks for >= 5 % less CPU-expert time at both 2 and 4 rows. Measured: +6.5 %
  (slower) at 2 rows, -0.6 % at 4. The timing run's `pool-256-d8` arm is informational now.
- **PR D (segment graphs): closed.** Launch is 0.86 % of a mixed 4-row step's wall (max 0.93 %), far under the 8 %
  threshold. The steps are CPU-expert bound: experts are 65 % of a 4-row step's wall, GPU segments 30 %.
- **The floor (provisional): 256, main's.** The turn in flight (one pair a size; diff = in-flight TTFT - alone TTFT,
  bg = the 3 decoding streams' ITL during the turn's prefill):

| floor | 64 diff | 256 diff | 1,110 diff | 64 in-flight TTFT | bg ITL p99 (64 / 256 / 1,110) |
|---|---|---|---|---|---|
| 64 | 161 ms | 99 ms | 1,824 ms | 694 ms | 539 / 1,777 / 856 ms |
| 128 | 28 ms | -6 ms | 1,057 ms | 636 ms | 583 / 1,832 / 997 ms |
| 256 | 109 ms | 173 ms | -85 ms | 682 ms | 625 / 2,030 / 2,486 ms |
| main | 11,713 ms | 12,345 ms | 12,812 ms | 12,367 ms | 25 / 23 / 24 ms |

  No floor meets bar 1: the 64-token turn's in-flight TTFT is 636-694 ms against the 0.5 s bar. At this placement
  the same turn alone already takes 533-654 ms (main 654 ms): 71 new tokens through 10 CPU expert layers. So the rule
  falls back to the lowest 1,110-token difference, which is floor 256. One pair a size is noisy (floor 256's alone
  TTFT was 8.30 s vs 7.34-7.83 s on the others), but the ordering fits the mechanism: a 1,110-token prompt waits for
  one decode step a chunk (5 chunks at 256, 9 at 128, 18 at 64). Reported, not changed after the fact: bar 1's
  absolute 0.5 s part can't be met at `--gpu-experts 14` on this laptop at any floor. The paired-difference part
  (<= 0.5 s) passes at 256 for every size here.

### RTX 4090 pod: 1202-221105-d8b7 (`--timing 4090`, secure, FOREIGN_GPU 0 % over 13 samples)
f7c1325 (pool, `--parallel 8`) vs main c0aeb44 (one at a time), Qwen3-30B-A3B-Instruct-2507 Q4_K_M at
`--gpu-experts auto`. The banner says `48 of 48 expert layers resident on the GPU (16.35 GiB)` at `--ctx 8192` (the
first probe). 2 rounds, rotated. Exactness: 84 of 84 requests have the same md5 on main and the pool, round by round.

| cell | main r0 / r1 | pool r0 / r1 | pool TTFT p50 | main TTFT p50 |
|---|---|---|---|---|
| C = 1 agg tok/s | 228.8 / 226.7 | 227.7 / 226.6 | 52 ms | 48 ms |
| C = 4 agg tok/s | 229.0 / 227.7 | 477.5 / 500.0 | 100-151 ms | 3.40 s |
| C = 8 agg tok/s | 229.0 / 227.2 | 820.4 / 820.4 | 203-206 ms | 7.87-7.91 s |

- **Bars: all met.** C = 8 / the pool's C = 1 = 820.4 / 227.1 = **3.61x** (bar 2.5x). Pool C = 1 / main's C = 1 =
  227.1 / 227.7 = 0.997 (bar 0.95). TTFT p50 at C = 8: 0.20 s (bar < 1 s). C = 4: 2.15x.
- The pool's ITL p99 at C = 8 is 56 ms (main 4.6 ms). That's decoding streams stalled behind newly admitted prompts'
  prefill chunks. Recorded, not a bar.
- gpt-oss-20b at 24 of 24 resident, `--ctx 8192`, one round (informational): pool C = 1 / 4 / 8 = 147.7 / 317.0 /
  549.5 tok/s (C = 8: 3.72x its C = 1) vs main 148.4 / 148.7 / 148.7. TTFT p50 at C = 8: 0.18 s vs 12.13 s. ITL p99
  at C = 8: 90 ms.

### bella, `--timing bella`: 1202-213922-594d
Queued for the owner window (01:30-10:00), on f7c1325, the measured binary. Its floor cells confirm or replace the
provisional 256.
